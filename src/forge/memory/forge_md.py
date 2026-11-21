from pathlib import Path
from typing import Literal, Optional


class ForgeMemoryManager:
    """Loads hierarchical FORGE.md files (global -> repo -> subdir) and handles /remember (FR-09)."""

    def __init__(self, repo_root: Path, global_dir: Optional[Path] = None) -> None:
        self.repo_root = repo_root.resolve()
        self.global_dir = (global_dir or (Path.home() / ".forge")).resolve()

    def load_hierarchy(self, target_dir: Optional[Path] = None) -> str:
        """Load and concatenate FORGE.md files from global -> repo -> subdirectories."""
        sections: list[str] = []

        # 1. Global FORGE.md
        global_file = self.global_dir / "FORGE.md"
        if global_file.is_file():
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
            if md_file.is_file():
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
            target = (self.repo_root / subdir).resolve() / "FORGE.md"
        else:
            target = self.repo_root / "FORGE.md"

        target.parent.mkdir(parents=True, exist_ok=True)
        existing = target.read_text(encoding="utf-8") if target.exists() else "# FORGE Memory\n"
        if not existing.endswith("\n"):
            existing += "\n"
        target.write_text(f"{existing}- {clean_note}\n", encoding="utf-8")
        return target