import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

from forge.workspace import WorkspaceRegistry

_START_MARKER = "<!-- forge:todos:start -->"
_END_MARKER = "<!-- forge:todos:end -->"
_MAX_CONTEXT_CHARS = 12_000


class TodoContextSync:
    """Synchronize structured todos with a managed section in workspace TODO.md."""

    def __init__(self, workspace_registry: WorkspaceRegistry) -> None:
        self.workspace_registry = workspace_registry

    @property
    def path(self) -> Path:
        return self.workspace_registry.resolve_path("TODO.md")

    @staticmethod
    def _render(todos: Iterable[dict[str, Any]]) -> str:
        lines = [_START_MARKER, "## FORGE task list"]
        for todo in todos:
            status = str(todo.get("status", "pending"))
            check = "x" if status == "completed" else " "
            identifier = str(todo.get("id", "")).strip()
            content = str(todo.get("content", "")).strip()
            label = f" `{identifier}`" if identifier else ""
            lines.append(f"- [{check}] {content}{label} ({status})")
        lines.append(_END_MARKER)
        return "\n".join(lines)

    def sync(self, todos: Iterable[dict[str, Any]]) -> None:
        todo_list = list(todos)
        path = self.path
        existing = path.read_text(encoding="utf-8") if path.is_file() else ""
        start = existing.find(_START_MARKER)
        end = existing.find(_END_MARKER)
        if (start >= 0) != (end >= 0) or (start >= 0 and end < start):
            raise ValueError("TODO.md contains an incomplete FORGE-managed section.")

        section = self._render(todo_list) if todo_list else ""
        if start >= 0:
            end += len(_END_MARKER)
            updated = f"{existing[:start]}{section}{existing[end:]}"
        elif section:
            if not existing:
                updated = f"{section}\n"
            else:
                separator = "" if existing.endswith("\n\n") else "\n"
                updated = f"{existing}{separator}{section}\n"
        else:
            return

        if updated == existing:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(
            dir=path.parent,
            prefix=".forge_todo_context_",
            text=True,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(updated)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
        except Exception:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise

    def load_context(self) -> str:
        path = self.path
        if not path.is_file():
            return ""
        content = path.read_text(encoding="utf-8").strip()
        if len(content) > _MAX_CONTEXT_CHARS:
            return content[:_MAX_CONTEXT_CHARS] + "\n[TODO.md context truncated]"
        return content
