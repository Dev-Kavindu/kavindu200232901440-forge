import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically using temp file + os.replace to survive kill -9."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".forge_ckpt_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    _atomic_write_bytes(path, raw)


@dataclass
class SessionState:
    session_id: str
    current_turn: int
    messages: list[dict[str, Any]]
    tracked_files: list[str]


class CheckpointManager:
    """Crash-safe session store with per-turn file snapshots and /rewind support (FR-10)."""

    def __init__(self, workspace_root: Path, session_id: str, store_root: Optional[Path] = None) -> None:
        self.workspace_root = workspace_root.resolve()
        self.session_id = session_id
        self.session_dir = (
            (store_root or (self.workspace_root / ".forge" / "sessions")) / session_id
        ).resolve()
        self.blobs_dir = self.session_dir / "blobs"
        self.turns_dir = self.session_dir / "turns"
        self.session_file = self.session_dir / "session.json"

        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.turns_dir.mkdir(parents=True, exist_ok=True)
        self._tracked_files: set[str] = set()

    def _store_blob(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        blob_path = self.blobs_dir / digest
        if not blob_path.exists():
            _atomic_write_bytes(blob_path, data)
        return digest

    def _read_blob(self, digest: str) -> bytes:
        return (self.blobs_dir / digest).read_bytes()

    def save_checkpoint(
        self,
        turn: int,
        messages: list[dict[str, Any]],
        touched_files: list[str],
    ) -> None:
        """Snapshot all tracked + newly touched files and persist session state atomically."""
        for rel in touched_files:
            normalized = rel.replace("\\", "/")
            abs_path = (self.workspace_root / normalized).resolve()
            try:
                abs_path.relative_to(self.workspace_root)
            except ValueError:
                raise PermissionError(f"Checkpoint path is outside workspace: {rel}")
            self._tracked_files.add(normalized)

        file_manifest: dict[str, Optional[str]] = {}
        for rel in sorted(self._tracked_files):
            abs_path = (self.workspace_root / rel).resolve()
            if abs_path.is_file():
                file_manifest[rel] = self._store_blob(abs_path.read_bytes())
            else:
                file_manifest[rel] = None

        turn_payload = {
            "turn": turn,
            "messages": messages,
            "files": file_manifest,
        }
        _atomic_write_json(self.turns_dir / f"turn_{turn}.json", turn_payload)

        session_payload = {
            "session_id": self.session_id,
            "current_turn": turn,
            "messages": messages,
            "tracked_files": sorted(self._tracked_files),
        }
        _atomic_write_json(self.session_file, session_payload)

    def rewind(self, target_turn: int) -> SessionState:
        """Restore both conversation messages and workspace file state to target_turn (/rewind)."""
        turn_file = self.turns_dir / f"turn_{target_turn}.json"
        if not turn_file.exists():
            raise FileNotFoundError(f"Checkpoint for turn {target_turn} does not exist.")

        data = json.loads(turn_file.read_text(encoding="utf-8"))
        target_files: dict[str, Optional[str]] = data["files"]

        # Restore every file tracked across the session to its exact state at target_turn
        all_known_files = self._tracked_files.union(target_files.keys())
        for rel in all_known_files:
            abs_path = (self.workspace_root / rel).resolve()
            try:
                abs_path.relative_to(self.workspace_root)
            except ValueError:
                raise PermissionError(f"Checkpoint path is outside workspace: {rel}")
            digest = target_files.get(rel)
            if digest is None:
                if abs_path.exists():
                    abs_path.unlink()
            else:
                _atomic_write_bytes(abs_path, self._read_blob(digest))

        self._tracked_files = set(target_files.keys())
        session_payload = {
            "session_id": self.session_id,
            "current_turn": target_turn,
            "messages": data["messages"],
            "tracked_files": sorted(self._tracked_files),
        }
        _atomic_write_json(self.session_file, session_payload)

        return SessionState(
            session_id=self.session_id,
            current_turn=target_turn,
            messages=data["messages"],
            tracked_files=sorted(self._tracked_files),
        )

    @classmethod
    def resume(
        cls,
        workspace_root: Path,
        session_id: str,
        store_root: Optional[Path] = None,
    ) -> tuple["CheckpointManager", SessionState]:
        """Resume an interrupted or kill -9 terminated session from disk (forge --resume)."""
        manager = cls(workspace_root=workspace_root, session_id=session_id, store_root=store_root)
        if not manager.session_file.exists():
            raise FileNotFoundError(f"Session '{session_id}' not found for resume.")

        data = json.loads(manager.session_file.read_text(encoding="utf-8"))
        manager._tracked_files = set(data.get("tracked_files", []))
        state = SessionState(
            session_id=data["session_id"],
            current_turn=data["current_turn"],
            messages=data["messages"],
            tracked_files=sorted(manager._tracked_files),
        )
        return manager, state