import re
import shutil
import subprocess
import json
import threading
import tempfile
import os
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Literal, Optional
from pydantic import BaseModel, Field
from .base import ToolResult

DEFAULT_IGNORES = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".next", "dist", "build",
}


class GlobInput(BaseModel):
    pattern: str = Field(..., description="Glob pattern to match files (e.g., '**/*.py').")
    path: Optional[str] = Field(None, description="Optional subdirectory to search within.")


class GrepInput(BaseModel):
    pattern: str = Field(..., min_length=1, description="Regex pattern to search for.")
    path: Optional[str] = Field(None, description="Optional file or subdirectory to search within.")
    glob: Optional[str] = Field(None, description="Optional file filter glob (e.g., '*.py').")
    case_sensitive: bool = Field(True, description="Whether the regex search is case-sensitive.")
    max_results: int = Field(20, ge=1, le=500, description="Maximum number of matching lines to return.")


class TodoItem(BaseModel):
    id: str = Field(..., description="Unique identifier for the todo item.")
    content: str = Field(..., description="Description of the task.")
    status: Literal["pending", "in_progress", "completed"] = Field("pending")
    dependencies: list[str] = Field(default_factory=list)
    assignee: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class TodoWriteInput(BaseModel):
    todos: list[TodoItem] = Field(..., description="Full updated list of todo items.")


class SearchAndTodoToolSet:
    """Glob, ripgrep-backed Grep, and TodoWrite tools (FR-02)."""

    def __init__(self, workspace_root: Path, todo_store_path: Optional[Path] = None) -> None:
        self.workspace_root = workspace_root.resolve()
        self._todos: list[TodoItem] = []
        self.todo_store_path = (
            todo_store_path.resolve() if todo_store_path is not None
            else (self.workspace_root / ".forge" / "todos.json")
        )
        self._todo_lock = threading.Lock()
        self._load_todos()

    def _load_todos(self) -> None:
        if not self.todo_store_path.is_file():
            return
        try:
            payload = json.loads(self.todo_store_path.read_text(encoding="utf-8"))
            self._todos = [TodoItem.model_validate(item) for item in payload]
        except (json.JSONDecodeError, OSError, ValueError):
            self._todos = []

    def _atomic_write_todos(self) -> None:
        self.todo_store_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=self.todo_store_path.parent, prefix=".forge_todos_", text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump([todo.model_dump() for todo in self._todos], handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.todo_store_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def _resolve_dir(self, raw_path: Optional[str]) -> Path:
        if not raw_path:
            return self.workspace_root
        if os.name != "nt" and (PureWindowsPath(raw_path).drive or raw_path.startswith("\\")):
            raise PermissionError(f"Search path is outside workspace: {raw_path}")
        p = Path(raw_path)
        resolved = p.resolve() if p.is_absolute() else (self.workspace_root / p).resolve()
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError:
            raise PermissionError(f"Search path is outside workspace: {raw_path}")
        return resolved

    @staticmethod
    def _outside_workspace_result(raw_path: Optional[str]) -> ToolResult:
        return ToolResult(
            ok=False,
            error_code="PATH_OUTSIDE_WORKSPACE",
            error_message=f"Refused search path outside workspace: {raw_path}",
            next_action="Use a path contained within the workspace root.",
        )

    def _is_ignored(self, path: Path) -> bool:
        try:
            rel_parts = path.relative_to(self.workspace_root).parts
        except ValueError:
            rel_parts = path.parts
        return any(part in DEFAULT_IGNORES for part in rel_parts)

    def glob(self, params: GlobInput) -> ToolResult:
        try:
            base = self._resolve_dir(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        if not base.exists():
            return ToolResult(
                ok=False,
                error_code="PATH_NOT_FOUND",
                error_message=f"Directory not found: {params.path}",
                next_action="Check the directory path and try again.",
            )

        matches = []
        for p in sorted(base.glob(params.pattern)):
            if p.is_file() and not self._is_ignored(p):
                rel = str(p.relative_to(self.workspace_root)).replace("\\", "/")
                matches.append(rel)

        return ToolResult(ok=True, output={"count": len(matches), "files": matches})

    def grep(self, params: GrepInput) -> ToolResult:
        try:
            target = self._resolve_dir(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        if not target.exists():
            return ToolResult(
                ok=False,
                error_code="PATH_NOT_FOUND",
                error_message=f"Path not found: {params.path}",
                next_action="Verify the path using Glob before running Grep.",
            )

        # Validate regex upfront so we return a clean structured error
        flags = 0 if params.case_sensitive else re.IGNORECASE
        try:
            compiled = re.compile(params.pattern, flags)
        except re.error as e:
            return ToolResult(
                ok=False,
                error_code="INVALID_REGEX",
                error_message=f"Invalid regular expression '{params.pattern}': {e}",
                next_action="Fix the regex syntax and retry Grep.",
            )

        rg_bin = shutil.which("rg")
        if rg_bin:
            return self._grep_with_ripgrep(rg_bin, target, params)
        return self._grep_with_python(target, compiled, params)

    def _grep_with_ripgrep(self, rg_bin: str, target: Path, params: GrepInput) -> ToolResult:
        cmd = [rg_bin, "--line-number", "--no-heading", "--color", "never"]
        if not params.case_sensitive:
            cmd.append("--ignore-case")
        if params.glob:
            cmd.extend(["--glob", params.glob])
        cmd.extend(["--", params.pattern, str(target)])

        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode not in (0, 1):
            return ToolResult(
                ok=False,
                error_code="GREP_EXECUTION_ERROR",
                error_message=proc.stderr.strip() or "ripgrep failed.",
                next_action="Check the pattern or path and retry.",
            )

        all_lines = proc.stdout.splitlines()
        truncated = len(all_lines) > params.max_results
        matches = all_lines[: params.max_results]

        output: dict = {
            "engine": "ripgrep",
            "count": len(matches),
            "matches": matches,
            "truncated": truncated,
        }
        if truncated:
            output["total_matches"] = len(all_lines)
            output["note"] = (
                f"Showing {len(matches)} of {len(all_lines)} matches. "
                "Narrow your pattern or path to see more."
            )

        return ToolResult(ok=True, output=output)

    def _grep_with_python(self, target: Path, compiled: re.Pattern, params: GrepInput) -> ToolResult:
        files = [target] if target.is_file() else sorted(target.rglob(params.glob or "*"))
        matches = []

        for file_path in files:
            if not file_path.is_file() or self._is_ignored(file_path):
                continue
            try:
                text = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue

            rel = str(file_path.relative_to(self.workspace_root)).replace("\\", "/")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if compiled.search(line):
                    matches.append(f"{rel}:{lineno}:{line}")
                    if len(matches) >= params.max_results:
                        return ToolResult(
                            ok=True,
                            output={
                                "engine": "python",
                                "count": len(matches),
                                "matches": matches,
                                "truncated": True,
                                "note": (
                                    f"Truncated at {params.max_results} matches. "
                                    "Narrow your pattern or path to see more."
                                ),
                            },
                        )

        return ToolResult(
            ok=True,
            output={"engine": "python", "count": len(matches), "matches": matches, "truncated": False},
        )

    def todo_write(self, params: TodoWriteInput) -> ToolResult:
        with self._todo_lock:
            now = datetime.now(timezone.utc).isoformat()
            updated: list[TodoItem] = []
            existing_by_id = {todo.id: todo for todo in self._todos}
            for todo in params.todos:
                previous = existing_by_id.get(todo.id)
                if previous is not None:
                    todo.created_at = previous.created_at
                    if todo.status != previous.status or todo.content != previous.content:
                        todo.updated_at = now
                    else:
                        todo.updated_at = previous.updated_at
                updated.append(todo)
            self._todos = updated
            self._atomic_write_todos()
            return ToolResult(
                ok=True,
                output={"count": len(self._todos), "todos": [t.model_dump() for t in self._todos]},
            )

    def get_todos(self) -> list[TodoItem]:
        with self._todo_lock:
            return list(self._todos)