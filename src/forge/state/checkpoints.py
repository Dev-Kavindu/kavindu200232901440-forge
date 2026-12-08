import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from forge.workspace import WorkspaceExclusionPolicy, WorkspaceRegistry


_WORKSPACE_IGNORED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".nox",
    ".forge", ".cache", ".next", ".nuxt", "dist", "build", "htmlcov",
}
_WORKSPACE_SECRET_NAMES = {
    "id_rsa", "id_ed25519", "credentials", ".netrc", ".npmrc", ".pypirc",
}
_WORKSPACE_SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}
_WORKSPACE_MAX_ENTRIES = 10_000
_WORKSPACE_MAX_FILES = 5_000
_WORKSPACE_MAX_FILE_BYTES = 1_048_576
_WORKSPACE_MAX_TOTAL_BYTES = 33_554_432


def snapshot_workspace(
    workspace_root: Path,
    exclusion_policy: WorkspaceExclusionPolicy | None = None,
) -> Optional[dict[str, Optional[str]]]:
    """Return bounded SHA-256 fingerprints, or None when a complete scan is unsafe."""
    root = workspace_root.resolve()
    exclusions = exclusion_policy or WorkspaceExclusionPolicy((root,))
    fingerprints: dict[str, Optional[str]] = {}
    pending = [root]
    entries_seen = 0
    total_bytes = 0
    try:
        while pending:
            current = pending.pop()
            with os.scandir(current) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
            for entry in entries:
                entries_seen += 1
                if entries_seen > _WORKSPACE_MAX_ENTRIES:
                    return None
                name = entry.name
                lowered = name.lower()
                path = Path(entry.path)
                if exclusions.is_excluded(path, root=root):
                    continue
                if entry.is_symlink():
                    if len(fingerprints) >= _WORKSPACE_MAX_FILES:
                        return None
                    fingerprints[path.relative_to(root).as_posix()] = None
                    continue
                resolved = path.resolve()
                resolved.relative_to(root)
                if entry.is_dir(follow_symlinks=False):
                    if lowered not in _WORKSPACE_IGNORED_DIRS:
                        pending.append(path)
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                if (
                    lowered.startswith(".env")
                    or lowered in _WORKSPACE_SECRET_NAMES
                    or lowered.endswith(tuple(_WORKSPACE_SECRET_SUFFIXES))
                    or lowered.startswith((".forge_ckpt_", ".forge_tmp_"))
                ):
                    continue
                if len(fingerprints) >= _WORKSPACE_MAX_FILES:
                    return None
                stat_before = entry.stat(follow_symlinks=False)
                if stat_before.st_size > _WORKSPACE_MAX_FILE_BYTES:
                    fingerprints[path.relative_to(root).as_posix()] = None
                    continue
                total_bytes += stat_before.st_size
                if total_bytes > _WORKSPACE_MAX_TOTAL_BYTES:
                    return None
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                stat_after = path.stat()
                if (
                    stat_before.st_size != stat_after.st_size
                    or stat_before.st_mtime_ns != stat_after.st_mtime_ns
                ):
                    return None
                fingerprints[path.relative_to(root).as_posix()] = digest
    except (OSError, RuntimeError, ValueError):
        return None
    return fingerprints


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
    plan_state: Optional[dict[str, Any]] = None


class CheckpointManager:
    """Crash-safe session store with per-turn file snapshots and /rewind support (FR-10)."""

    def __init__(
        self,
        workspace_root: Path,
        session_id: str,
        store_root: Optional[Path] = None,
        workspace_registry: WorkspaceRegistry | None = None,
    ) -> None:
        if (
            not isinstance(session_id, str)
            or not session_id.strip()
            or session_id in {".", ".."}
            or any(char in session_id for char in ("/", "\\", "\x00", ":"))
        ):
            raise ValueError("Session ID must be a non-empty path component without separators.")

        self.workspace_registry = workspace_registry or WorkspaceRegistry(workspace_root)
        self.workspace_root = self.workspace_registry.primary.path
        self.session_id = session_id
        store_path = (store_root or (self.workspace_root / ".forge" / "sessions")).resolve()
        if self.workspace_registry.exclusions.is_reference_tree(store_path):
            raise PermissionError("Checkpoint storage cannot use the excluded reference tree.")
        self.session_dir = (store_path / session_id).resolve()
        if self.workspace_registry.exclusions.is_reference_tree(self.session_dir):
            raise PermissionError("Checkpoint storage cannot use the excluded reference tree.")
        try:
            self.session_dir.relative_to(store_path)
        except ValueError:
            raise ValueError("Session ID resolves outside the checkpoint store.")
        self.blobs_dir = self.session_dir / "blobs"
        self.turns_dir = self.session_dir / "turns"
        self.session_file = self.session_dir / "session.json"

        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.turns_dir.mkdir(parents=True, exist_ok=True)
        self._tracked_files: set[str] = set()
        self.current_turn = 0

    def _resolve_workspace_file(self, rel: str) -> tuple[str, Path]:
        try:
            abs_path = self.workspace_registry.resolve_path(rel)
            normalized = self.workspace_registry.display_path(abs_path)
            if not self.workspace_registry.root_for(abs_path).writable:
                raise PermissionError(f"Checkpoint path is in a read-only workspace root: {rel}")
        except PermissionError:
            raise PermissionError(f"Checkpoint path is outside workspace or excluded: {rel}") from None
        return normalized, abs_path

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
        plan_state: Optional[dict[str, Any]] = None,
    ) -> None:
        """Snapshot all tracked + newly touched files and persist session state atomically."""
        if not isinstance(turn, int) or isinstance(turn, bool) or turn < 1:
            raise ValueError("Checkpoint turn must be a positive integer.")

        for rel in touched_files:
            normalized, _ = self._resolve_workspace_file(rel)
            self._tracked_files.add(normalized)

        file_manifest: dict[str, Optional[str]] = {}
        for rel in sorted(self._tracked_files):
            _, abs_path = self._resolve_workspace_file(rel)
            if abs_path.is_file():
                file_manifest[rel] = self._store_blob(abs_path.read_bytes())
            else:
                file_manifest[rel] = None

        turn_payload = {
            "turn": turn,
            "messages": messages,
            "files": file_manifest,
            "plan_state": plan_state,
        }
        _atomic_write_json(self.turns_dir / f"turn_{turn}.json", turn_payload)

        session_payload = {
            "session_id": self.session_id,
            "current_turn": turn,
            "messages": messages,
            "tracked_files": sorted(self._tracked_files),
            "plan_state": plan_state,
        }
        _atomic_write_json(self.session_file, session_payload)
        self.current_turn = turn

    def available_turns(self) -> list[int]:
        """Return the numeric checkpoint turns currently persisted for this session."""
        turns = []
        for path in self.turns_dir.glob("turn_*.json"):
            suffix = path.stem.removeprefix("turn_")
            if suffix.isdigit():
                turns.append(int(suffix))
        return sorted(turns)

    def update_plan_state(self, plan_state: dict[str, Any]) -> None:
        """Update session/plan metadata after a state change outside a loop checkpoint."""
        if self.current_turn < 1:
            return
        turn_file = self.turns_dir / f"turn_{self.current_turn}.json"
        if not turn_file.is_file():
            raise FileNotFoundError(
                f"Checkpoint for current turn {self.current_turn} does not exist."
            )

        turn_payload = json.loads(turn_file.read_text(encoding="utf-8"))
        turn_payload["plan_state"] = plan_state
        _atomic_write_json(turn_file, turn_payload)

        if self.session_file.is_file():
            session_payload = json.loads(self.session_file.read_text(encoding="utf-8"))
        else:
            session_payload = {
                "session_id": self.session_id,
                "current_turn": self.current_turn,
                "messages": turn_payload["messages"],
                "tracked_files": sorted(self._tracked_files),
            }
        session_payload["plan_state"] = plan_state
        _atomic_write_json(self.session_file, session_payload)

    def rewind(self, target_turn: int) -> SessionState:
        """Restore both conversation messages and workspace file state to target_turn (/rewind)."""
        if (
            not isinstance(target_turn, int)
            or isinstance(target_turn, bool)
            or target_turn < 1
        ):
            raise ValueError("Checkpoint turn must be a positive integer.")
        if target_turn > self.current_turn:
            raise ValueError(
                f"Checkpoint turn {target_turn} is later than current turn {self.current_turn}."
            )

        turn_file = self.turns_dir / f"turn_{target_turn}.json"
        if not turn_file.exists():
            raise FileNotFoundError(f"Checkpoint for turn {target_turn} does not exist.")

        data = json.loads(turn_file.read_text(encoding="utf-8"))
        target_files: dict[str, Optional[str]] = data["files"]
        plan_state = data.get("plan_state")

        # Restore every file tracked across the session to its exact state at target_turn
        all_known_files = self._tracked_files.union(target_files.keys())
        resolved_files = {
            rel: self._resolve_workspace_file(rel)[1]
            for rel in all_known_files
        }
        for rel, abs_path in resolved_files.items():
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
            "plan_state": plan_state,
        }
        _atomic_write_json(self.session_file, session_payload)
        self.current_turn = target_turn
        for later_turn in self.available_turns():
            if later_turn > target_turn:
                (self.turns_dir / f"turn_{later_turn}.json").unlink()

        return SessionState(
            session_id=self.session_id,
            current_turn=target_turn,
            messages=data["messages"],
            tracked_files=sorted(self._tracked_files),
            plan_state=plan_state,
        )

    @classmethod
    def resume(
        cls,
        workspace_root: Path,
        session_id: str,
        store_root: Optional[Path] = None,
        workspace_registry: WorkspaceRegistry | None = None,
    ) -> tuple["CheckpointManager", SessionState]:
        """Resume an interrupted or kill -9 terminated session from disk (forge --resume)."""
        manager = cls(
            workspace_root=workspace_root,
            session_id=session_id,
            store_root=store_root,
            workspace_registry=workspace_registry,
        )
        if not manager.session_file.exists():
            raise FileNotFoundError(f"Session '{session_id}' not found for resume.")

        data = json.loads(manager.session_file.read_text(encoding="utf-8"))
        manager._tracked_files = set(data.get("tracked_files", []))
        manager.current_turn = data["current_turn"]
        state = manager.rewind(manager.current_turn)
        return manager, state