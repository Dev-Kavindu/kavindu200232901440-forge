import hashlib
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
from .base import StaleWriteTracker, ToolResult, atomic_write_text


class ReadInput(BaseModel):
    path: str = Field(..., description="Path to the file to read.")
    start_line: Optional[int] = Field(None, ge=1, description="1-based start line (inclusive).")
    end_line: Optional[int] = Field(None, ge=1, description="1-based end line (inclusive).")
    force_refresh: bool = Field(False, description="Force re-reading full content even if unchanged since last read.")


class WriteInput(BaseModel):
    path: str = Field(..., description="Path to the file to write.")
    content: str = Field(..., description="Full text content to write.")


class EditInput(BaseModel):
    path: str = Field(..., description="Path to the file to edit.")
    old_string: str = Field(..., min_length=1, description="Exact unique string to replace.")
    new_string: str = Field(..., description="Replacement string.")


class EditOperation(BaseModel):
    old_string: str = Field(..., min_length=1, description="Exact unique string to replace.")
    new_string: str = Field(..., description="Replacement string.")


class MultiEditInput(BaseModel):
    path: str = Field(..., description="Path to the file to edit atomically.")
    edits: list[EditOperation] = Field(..., min_length=1, description="Ordered list of exact edits.")


class FileToolSet:
    """Core file tools with JSON-Schema inputs and stale-write protection."""

    def __init__(self, workspace_root: Path, tracker: Optional[StaleWriteTracker] = None) -> None:
        self.workspace_root = workspace_root.resolve()
        self.tracker = tracker or StaleWriteTracker()
        self._read_cache: dict[tuple[Path, Optional[int], Optional[int]], str] = {}

    def _invalidate_read_cache(self, path: Path) -> None:
        stale_keys = [key for key in self._read_cache if key[0] == path]
        for key in stale_keys:
            del self._read_cache[key]

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        resolved = p.resolve(strict=False) if p.is_absolute() else (self.workspace_root / p).resolve(strict=False)
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError:
            raise PermissionError(f"Path is outside workspace: {raw_path}")
        return resolved

    def _outside_workspace_result(self, raw_path: str) -> ToolResult:
        return ToolResult(
            ok=False,
            error_code="PATH_OUTSIDE_WORKSPACE",
            error_message=f"Refused path outside workspace: {raw_path}",
            next_action="Use a path contained within the workspace root.",
        )

    def read(self, params: ReadInput) -> ToolResult:
        try:
            path = self._resolve_path(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        if not path.is_file():
            return ToolResult(
                ok=False,
                error_code="FILE_NOT_FOUND",
                error_message=f"File not found: {params.path}",
                next_action="Use Glob to locate the correct file path.",
            )

        text = path.read_text(encoding="utf-8")
        self.tracker.record_read(path)
        lines = text.splitlines()

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        cache_key = (path, params.start_line, params.end_line)
        if not params.force_refresh and self._read_cache.get(cache_key) == digest:
            return ToolResult(
                ok=True,
                output={
                    "path": params.path,
                    "total_lines": len(lines),
                    "cached": True,
                    "content": (
                        f"[Cached] '{params.path}' is unchanged since last read (sha256:{digest}). "
                        "Refer to the earlier read in context, or pass force_refresh=true to re-read."
                    ),
                },
            )

        self._read_cache[cache_key] = digest

        start = (params.start_line - 1) if params.start_line else 0
        end = params.end_line if params.end_line else len(lines)
        selected = lines[start:end]

        numbered = [f"{i}: {line}" for i, line in enumerate(selected, start=start + 1)]
        return ToolResult(
            ok=True,
            output={
                "path": params.path,
                "total_lines": len(lines),
                "content": "\n".join(numbered),
            },
        )

    def write(self, params: WriteInput) -> ToolResult:
        try:
            path = self._resolve_path(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        if path.exists():
            stale_err = self.tracker.verify_fresh(path)
            if stale_err:
                return stale_err

        atomic_write_text(path, params.content)
        self.tracker.record_read(path)
        self._invalidate_read_cache(path)
        return ToolResult(
            ok=True,
            output={"path": params.path, "bytes_written": len(params.content.encode("utf-8"))},
        )

    def edit(self, params: EditInput) -> ToolResult:
        try:
            path = self._resolve_path(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        stale_err = self.tracker.verify_fresh(path)
        if stale_err:
            return stale_err

        content = path.read_text(encoding="utf-8")
        count = content.count(params.old_string)

        if count == 0:
            return ToolResult(
                ok=False,
                error_code="STRING_NOT_FOUND",
                error_message=f"old_string was not found in '{params.path}'.",
                next_action="Read the file again and provide an exact matching old_string.",
            )
        if count > 1:
            return ToolResult(
                ok=False,
                error_code="NON_UNIQUE_MATCH",
                error_message=f"old_string matched {count} times in '{params.path}'. Exact match must be unique.",
                next_action="Include more surrounding lines in old_string so it matches exactly once.",
            )

        updated = content.replace(params.old_string, params.new_string, 1)
        atomic_write_text(path, updated)
        self.tracker.record_read(path)
        self._invalidate_read_cache(path)
        return ToolResult(ok=True, output={"path": params.path, "replacements": 1})

    def multi_edit(self, params: MultiEditInput) -> ToolResult:
        try:
            path = self._resolve_path(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        stale_err = self.tracker.verify_fresh(path)
        if stale_err:
            return stale_err

        working = path.read_text(encoding="utf-8")

        for idx, op in enumerate(params.edits):
            count = working.count(op.old_string)
            if count == 0:
                return ToolResult(
                    ok=False,
                    error_code="STRING_NOT_FOUND",
                    error_message=f"Edit #{idx + 1} failed: old_string not found in '{params.path}'. No changes written.",
                    next_action="Read the file again and verify every old_string in the MultiEdit batch.",
                )
            if count > 1:
                return ToolResult(
                    ok=False,
                    error_code="NON_UNIQUE_MATCH",
                    error_message=f"Edit #{idx + 1} failed: old_string matched {count} times. No changes written.",
                    next_action="Add more surrounding context to make every old_string unique.",
                )
            working = working.replace(op.old_string, op.new_string, 1)

        atomic_write_text(path, working)
        self.tracker.record_read(path)
        self._invalidate_read_cache(path)
        return ToolResult(ok=True, output={"path": params.path, "edits_applied": len(params.edits)})