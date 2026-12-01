from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Iterator, Sequence


IGNORED_DIRECTORY_NAMES = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".nox", ".forge",
    ".cache", ".next", ".nuxt", "dist", "build", "htmlcov", "worktrees",
})
REFERENCE_TREE_PARTS = ("claude code", "src new")
PROJECT_MARKERS = (
    "pyproject.toml", "package.json", "Cargo.toml", "go.mod", "pom.xml",
    "build.gradle", "build.gradle.kts", "requirements.txt",
)


class RootKind(str, Enum):
    PRIMARY = "primary"
    ADDITIONAL_READ_ONLY = "additional_read_only"
    ADDITIONAL_WRITABLE = "additional_writable"


@dataclass(frozen=True)
class WorkspaceRoot:
    name: str
    path: Path
    kind: RootKind
    allowed_purpose: str = "project source"
    policy_scope: str = "workspace"
    git_root: Path | None = None
    cache_generation: int = 0

    @property
    def writable(self) -> bool:
        return self.kind in {RootKind.PRIMARY, RootKind.ADDITIONAL_WRITABLE}


@dataclass(frozen=True)
class ProjectDiscovery:
    root_name: str
    path: Path
    marker: str


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


class WorkspaceExclusionPolicy:
    """Canonical path policy shared by workspace discovery and file consumers."""

    def __init__(self, roots: Iterable[Path] = ()) -> None:
        self._reference_paths: set[Path] = set()
        self.add_roots(roots)

    def add_roots(self, roots: Iterable[Path]) -> None:
        for root in roots:
            resolved_root = root.expanduser().resolve(strict=False)
            for anchor in (resolved_root, *resolved_root.parents):
                lexical_reference = anchor.joinpath(*REFERENCE_TREE_PARTS)
                self._reference_paths.add(lexical_reference)
                self._reference_paths.add(lexical_reference.resolve(strict=False))

    def reference_paths_within(self, root: Path | str) -> tuple[Path, ...]:
        canonical_root = Path(root).expanduser().resolve(strict=False)
        paths = {
            path for path in self._reference_paths
            if path != canonical_root and _is_within(path, canonical_root)
        }
        return tuple(sorted(paths, key=lambda path: str(path).casefold()))

    def is_reference_tree(self, path: Path | str) -> bool:
        candidate = Path(path).expanduser().resolve(strict=False)
        lowered_parts = tuple(part.casefold() for part in candidate.parts)
        if any(
            lowered_parts[index:index + len(REFERENCE_TREE_PARTS)]
            == tuple(part.casefold() for part in REFERENCE_TREE_PARTS)
            for index in range(len(lowered_parts) - len(REFERENCE_TREE_PARTS) + 1)
        ):
            return True
        return any(_is_within(candidate, reference) for reference in self._reference_paths)

    def is_excluded(self, path: Path | str, *, root: Path | None = None) -> bool:
        candidate = Path(path).expanduser().resolve(strict=False)
        if self.is_reference_tree(candidate):
            return True
        parts = candidate.parts
        if root is not None:
            try:
                parts = candidate.relative_to(root.resolve(strict=False)).parts
            except ValueError:
                return True
        return any(part.casefold() in IGNORED_DIRECTORY_NAMES for part in parts)


class WorkspaceRegistry:
    """Explicit, canonical roots for workspace discovery and read/write policy."""

    def __init__(
        self,
        primary_root: Path | str,
        additional_roots: Sequence[Path | str | WorkspaceRoot] = (),
    ) -> None:
        self.generation = 0
        primary = Path(primary_root).expanduser().resolve(strict=False)
        self.roots: list[WorkspaceRoot] = []
        self.exclusions = WorkspaceExclusionPolicy((primary,))
        self._add_root(
            WorkspaceRoot("primary", primary, RootKind.PRIMARY, cache_generation=self.generation),
            primary=True,
        )
        for index, value in enumerate(additional_roots, start=1):
            root = value if isinstance(value, WorkspaceRoot) else WorkspaceRoot(
                f"additional-{index}",
                Path(value).expanduser().resolve(strict=False),
                RootKind.ADDITIONAL_READ_ONLY,
                cache_generation=self.generation,
            )
            if root.kind == RootKind.PRIMARY:
                raise ValueError("Only the primary workspace root may use RootKind.PRIMARY.")
            if root.name == "primary" or any(existing.name == root.name for existing in self.roots):
                raise ValueError(f"Workspace root name is already registered: {root.name}")
            self._add_root(root)

    @property
    def primary(self) -> WorkspaceRoot:
        return self.roots[0]

    def _add_root(self, root: WorkspaceRoot, *, primary: bool = False) -> None:
        canonical = root.path.expanduser().resolve(strict=False)
        if not canonical.is_absolute():
            raise ValueError("Workspace roots must resolve to absolute paths.")
        if self.exclusions.is_reference_tree(canonical) or (
            not primary and self.exclusions.is_excluded(canonical)
        ):
            raise ValueError(f"Workspace root is excluded: {canonical}")
        for existing in self.roots:
            if _is_within(canonical, existing.path) or _is_within(existing.path, canonical):
                raise ValueError(
                    f"Workspace roots must not overlap: {existing.path} and {canonical}"
                )
        self.generation += 1
        normalized = WorkspaceRoot(
            name=root.name,
            path=canonical,
            kind=root.kind,
            allowed_purpose=root.allowed_purpose,
            policy_scope=root.policy_scope,
            git_root=self._find_git_root(root.git_root or canonical),
            cache_generation=self.generation,
        )
        self.roots.append(normalized)
        self.exclusions.add_roots((canonical,))

    @staticmethod
    def _find_git_root(path: Path) -> Path | None:
        current = path if path.is_dir() else path.parent
        for candidate in (current, *current.parents):
            if (candidate / ".git").exists():
                return candidate.resolve(strict=False)
        return None

    def register_root(
        self,
        path: Path | str,
        *,
        name: str,
        kind: RootKind = RootKind.ADDITIONAL_READ_ONLY,
        allowed_purpose: str = "project source",
        policy_scope: str = "workspace",
    ) -> WorkspaceRoot:
        if kind == RootKind.PRIMARY:
            raise ValueError("Only the initial workspace root may use RootKind.PRIMARY.")
        if not name or name == "primary" or any(root.name == name for root in self.roots):
            raise ValueError(f"Workspace root name is invalid or already registered: {name}")
        root = WorkspaceRoot(
            name=name,
            path=Path(path).expanduser().resolve(strict=False),
            kind=kind,
            allowed_purpose=allowed_purpose,
            policy_scope=policy_scope,
        )
        self._add_root(root)
        return self.roots[-1]

    def root_for(self, path: Path | str) -> WorkspaceRoot:
        candidate = Path(path).expanduser().resolve(strict=False)
        matches = [root for root in self.roots if _is_within(candidate, root.path)]
        if not matches or self.exclusions.is_reference_tree(candidate):
            raise PermissionError(f"Path is outside approved workspace roots: {path}")
        return matches[0]

    def resolve_path(self, raw_path: Path | str, *, default_root: str = "primary") -> Path:
        text = os.fspath(raw_path)
        selected_root = next((root for root in self.roots if root.name == default_root), None)
        if selected_root is None:
            raise ValueError(f"Unknown workspace root: {default_root}")

        normalized = text.replace("\\", "/")
        if normalized.startswith("@"):
            root_name, separator, relative = normalized[1:].partition("/")
            selected_root = next((root for root in self.roots if root.name == root_name), None)
            if selected_root is None:
                raise PermissionError(f"Path is outside approved workspace roots: {text}")
            candidate = (
                (selected_root.path / relative).resolve(strict=False)
                if separator
                else selected_root.path
            )
        else:
            path = Path(text)
            candidate = path.resolve(strict=False) if path.is_absolute() else (
                selected_root.path / path
            ).resolve(strict=False)

        try:
            root = self.root_for(candidate)
            candidate.relative_to(root.path)
        except (PermissionError, ValueError):
            raise PermissionError(f"Path is outside approved workspace roots: {text}") from None
        return candidate

    def display_path(self, path: Path | str) -> str:
        candidate = Path(path).expanduser().resolve(strict=False)
        root = self.root_for(candidate)
        relative = candidate.relative_to(root.path).as_posix()
        return relative if root.kind == RootKind.PRIMARY else f"@{root.name}/{relative}"

    def is_excluded(self, path: Path | str) -> bool:
        try:
            root = self.root_for(path)
        except PermissionError:
            return True
        return self.exclusions.is_excluded(path, root=root.path)

    def iter_files(
        self,
        *,
        start_path: Path | str | None = None,
        max_entries: int = 50_000,
    ) -> Iterator[tuple[WorkspaceRoot, Path]]:
        roots = [self.root_for(start_path)] if start_path is not None else list(self.roots)
        for root in roots:
            scan_root = Path(start_path).resolve(strict=False) if start_path is not None else root.path
            if self.exclusions.is_excluded(scan_root, root=root.path):
                continue
            if scan_root.is_file():
                if not self.exclusions.is_excluded(scan_root):
                    yield root, scan_root
                continue
            entries_seen = 0
            for current, dirs, files in os.walk(scan_root, topdown=True, followlinks=False):
                current_path = Path(current)
                dirs[:] = sorted(
                    name for name in dirs
                    if not self.exclusions.is_excluded(current_path / name, root=root.path)
                    and not (current_path / name).is_symlink()
                )
                for name in sorted(files):
                    entries_seen += 1
                    if entries_seen > max_entries:
                        return
                    file_path = current_path / name
                    if (
                        file_path.is_file()
                        and not file_path.is_symlink()
                        and not self.exclusions.is_excluded(file_path, root=root.path)
                    ):
                        yield root, file_path

    def discover_projects(self, *, max_projects: int = 50) -> list[ProjectDiscovery]:
        projects: list[ProjectDiscovery] = []
        for root, path in self.iter_files(max_entries=100_000):
            if path.name not in PROJECT_MARKERS:
                continue
            projects.append(ProjectDiscovery(root.name, path.parent, path.name))
            if len(projects) >= max_projects:
                break
        projects.sort(key=lambda project: (project.root_name, str(project.path).casefold()))
        return projects
