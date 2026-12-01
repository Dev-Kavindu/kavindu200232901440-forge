import tempfile
import threading
import os
from pathlib import Path
from typing import Literal, Optional
from forge.workspace import WorkspaceExclusionPolicy


class ForgeMemoryManager:
    """Loads hierarchical FORGE.md files (global -> repo -> subdir) and handles /remember (FR-09)."""

    def __init__(
        self,
        repo_root: Path,
        global_dir: Optional[Path] = None,
        exclusion_policy: WorkspaceExclusionPolicy | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.global_dir = (global_dir or (Path.home() / ".forge")).resolve()
        self.exclusion_policy = exclusion_policy or WorkspaceExclusionPolicy((self.repo_root,))
        self._locks: dict[Path, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def _lock_for(self, path: Path) -> threading.Lock:
        resolved = path.resolve(strict=False)
        with self._locks_guard:
            return self._locks.setdefault(resolved, threading.Lock())

    def _atomic_write_text(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".forge_memory_", text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def load_hierarchy(self, target_dir: Optional[Path] = None) -> str:
        """Load and concatenate FORGE.md files from global -> repo -> subdirectories."""
        sections: list[str] = []

        # 1. Global FORGE.md
        global_file = self.global_dir / "FORGE.md"
        if global_file.is_file() and not self.exclusion_policy.is_reference_tree(global_file):
            sections.append(f"<!-- global: {global_file} -->\n{global_file.read_text(encoding='utf-8').strip()}")

        # 2. Repo root to target_dir hierarchy
        current = (target_dir or self.repo_root).resolve()
        try:
            rel_parts = current.relative_to(self.repo_root).parts
        except ValueError:
            rel_parts = ()

        walk_dir = self.repo_root
        candidates = [walk_dir]
        for part in rel_parts:
            walk_dir = walk_dir / part
            candidates.append(walk_dir)

        for folder in candidates:
            md_file = folder / "FORGE.md"
            if md_file.is_file() and not self.exclusion_policy.is_reference_tree(md_file):
                rel = str(md_file.relative_to(self.repo_root)).replace("\\", "/")
                sections.append(f"<!-- repo: {rel} -->\n{md_file.read_text(encoding='utf-8').strip()}")

        return "\n\n".join(sections)

    def remember(
        self,
        note: str,
        scope: Literal["global", "repo", "subdir"] = "repo",
        subdir: Optional[Path] = None,
    ) -> Path:
        """Append a memory entry to the chosen FORGE.md file (/remember)."""
        clean_note = note.strip()
        if not clean_note:
            raise ValueError("Memory note cannot be empty.")

        if scope == "global":
            target = self.global_dir / "FORGE.md"
        elif scope == "subdir" and subdir is not None:
            target = (self.repo_root / subdir).resolve(strict=False) / "FORGE.md"
            try:
                target.relative_to(self.repo_root)
            except ValueError:
                raise ValueError("Subdirectory memory path is outside the repository.")
        else:
            target = self.repo_root / "FORGE.md"

        if self.exclusion_policy.is_reference_tree(target):
            raise ValueError("Reference-tree paths are excluded from FORGE memory.")
        lock = self._lock_for(target)
        with lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            existing = target.read_text(encoding="utf-8") if target.exists() else "# FORGE Memory\n"
            if not existing.endswith("\n"):
                existing += "\n"
            self._atomic_write_text(target, f"{existing}- {clean_note}\n")
        return target