import shutil
import subprocess
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class WorktreeInfo:
    agent_id: str
    branch_name: str
    path: Path


@dataclass
class MergeResult:
    ok: bool
    branch_name: str
    conflicts: list[str] = field(default_factory=list)
    message: str = ""


class GitWorktreeManager:
    """Manages isolated git worktrees for parallel Implementer subagents (FR-07)."""

    def __init__(self, repo_root: Path, worktrees_base: Optional[Path] = None) -> None:
        self.repo_root = repo_root.resolve()
        self.worktrees_base = (worktrees_base or (self.repo_root / ".forge" / "worktrees")).resolve()
        self._active: dict[str, WorktreeInfo] = {}
        self._merge_lock = threading.Lock()

    def _git(self, args: list[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def create_worktree(self, agent_id: str, base_ref: str = "HEAD") -> WorktreeInfo:
        """Create an isolated branch and git worktree for a subagent."""
        self.worktrees_base.mkdir(parents=True, exist_ok=True)
        suffix = uuid.uuid4().hex[:6]
        branch_name = f"forge/{agent_id}-{suffix}"
        wt_path = self.worktrees_base / f"{agent_id}-{suffix}"

        proc = self._git(["worktree", "add", "-b", branch_name, str(wt_path), base_ref])
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to create git worktree: {proc.stderr.strip()}")

        info = WorktreeInfo(agent_id=agent_id, branch_name=branch_name, path=wt_path)
        self._active[agent_id] = info
        return info

    def commit_worktree(self, info: WorktreeInfo, message: str) -> bool:
        """Stage and commit all changes inside a subagent's worktree. Returns False if nothing to commit."""
        status = self._git(["status", "--porcelain"], cwd=info.path)
        if not status.stdout.strip():
            return False

        add_proc = self._git(["add", "-A"], cwd=info.path)
        if add_proc.returncode != 0:
            raise RuntimeError(f"git add failed: {add_proc.stderr.strip()}")

        commit_proc = self._git(["commit", "-m", message], cwd=info.path)
        if commit_proc.returncode != 0:
            raise RuntimeError(f"git commit failed: {commit_proc.stderr.strip()}")
        return True

    def merge_worktree(self, info: WorktreeInfo) -> MergeResult:
        """Merge a subagent's branch into the main repository and detect semantic conflicts."""
        with self._merge_lock:
            proc = self._git(["merge", "--no-ff", "-m", f"Merge {info.branch_name}", info.branch_name])
            if proc.returncode == 0:
                return MergeResult(
                    ok=True,
                    branch_name=info.branch_name,
                    message=f"Merged {info.branch_name} cleanly.",
                )

            diff_proc = self._git(["diff", "--name-only", "--diff-filter=U"])
            conflicts = [line.strip() for line in diff_proc.stdout.splitlines() if line.strip()]
            self._git(["merge", "--abort"])
            return MergeResult(
                ok=False,
                branch_name=info.branch_name,
                conflicts=conflicts,
                message=f"Merge conflict in {info.branch_name}: {', '.join(conflicts)}",
            )

    def cleanup_worktree(self, info: WorktreeInfo, delete_branch: bool = True) -> None:
        """Remove a worktree directory and optionally delete its temporary branch."""
        self._git(["worktree", "remove", "--force", str(info.path)])
        if info.path.exists():
            shutil.rmtree(info.path, ignore_errors=True)
        if delete_branch:
            self._git(["branch", "-D", info.branch_name])
        self._active.pop(info.agent_id, None)