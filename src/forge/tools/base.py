import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Optional
from pydantic import BaseModel


class ToolResult(BaseModel):
    """Structured tool response so the LLM can inspect errors and self-correct."""
    ok: bool
    output: Any = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    next_action: Optional[str] = None


def compute_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically using a temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".forge_tmp_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as tmp_file:
            tmp_file.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


class StaleWriteTracker:
    """Tracks SHA-256 hashes of files read in the current session (FR-03)."""

    def __init__(self) -> None:
        self._hashes: dict[Path, str] = {}

    def record_read(self, path: Path) -> str:
        resolved = path.resolve()
        digest = compute_sha256(resolved.read_bytes())
        self._hashes[resolved] = digest
        return digest

    def record_content(self, path: Path, content: str) -> str:
        resolved = path.resolve()
        digest = compute_sha256(content.encode("utf-8"))
        self._hashes[resolved] = digest
        return digest

    def verify_fresh(self, path: Path) -> Optional[ToolResult]:
        """Return a structured error ToolResult if the file is unread or stale."""
        resolved = path.resolve()

        if not resolved.exists():
            return ToolResult(
                ok=False,
                error_code="FILE_NOT_FOUND",
                error_message=f"File does not exist: {path}",
                next_action="Use Write to create a new file, or check the path with Glob.",
            )

        if resolved not in self._hashes:
            return ToolResult(
                ok=False,
                error_code="UNREAD_FILE",
                error_message=f"Refused to modify '{path}' because it has not been read in this session.",
                next_action=f"Call Read on '{path}' first to inspect its current contents.",
            )

        current_hash = compute_sha256(resolved.read_bytes())
        if current_hash != self._hashes[resolved]:
            return ToolResult(
                ok=False,
                error_code="STALE_FILE",
                error_message=f"Refused to modify '{path}' because it changed on disk since your last read.",
                next_action=f"Call Read on '{path}' again to refresh its content and hash before editing.",
            )

        return None