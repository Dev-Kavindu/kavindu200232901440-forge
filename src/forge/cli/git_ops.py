import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

FORBIDDEN_PUSH_FLAGS = {"--force", "-f", "--force-with-lease", "--force-if-includes"}


@dataclass
class GitActionResult:
    ok: bool
    message: str
    stdout: str = ""
    stderr: str = ""


class SafeGitIntegration:
    """Creates branches, commits with generated messages, and drafts PRs. Never force-pushes (FR-14)."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()

    def _git(self, args: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def create_branch(self, branch_name: str) -> GitActionResult:
        proc = self._git(["checkout", "-b", branch_name])
        if proc.returncode != 0:
            return GitActionResult(ok=False, message=f"Failed to create branch '{branch_name}'.", stderr=proc.stderr.strip())
        return GitActionResult(ok=True, message=f"Switched to new branch '{branch_name}'.", stdout=proc.stdout.strip())

    def commit_all(self, message: str) -> GitActionResult:
        add_proc = self._git(["add", "-A"])
        if add_proc.returncode != 0:
            return GitActionResult(ok=False, message="git add failed.", stderr=add_proc.stderr.strip())

        status = self._git(["status", "--porcelain"])
        if not status.stdout.strip():
            return GitActionResult(ok=False, message="Nothing to commit.")

        commit_proc = self._git(["commit", "-m", message])
        if commit_proc.returncode != 0:
            return GitActionResult(ok=False, message="git commit failed.", stderr=commit_proc.stderr.strip())
        return GitActionResult(ok=True, message=f"Committed changes: {message}", stdout=commit_proc.stdout.strip())

    def push_branch(self, remote: str, branch_name: str, extra_args: Optional[list[str]] = None) -> GitActionResult:
        """Push a branch safely. Explicitly refuses any force-push flags."""
        args = list(extra_args or [])
        for arg in args:
            if arg in FORBIDDEN_PUSH_FLAGS or arg.startswith("--force"):
                raise PermissionError(f"Force-push is strictly forbidden in FORGE: '{arg}'")

        proc = self._git(["push", "-u", remote, branch_name, *args])
        if proc.returncode != 0:
            return GitActionResult(ok=False, message="git push failed.", stderr=proc.stderr.strip())
        return GitActionResult(ok=True, message=f"Pushed '{branch_name}' to '{remote}'.", stdout=proc.stdout.strip())

    def build_draft_pr_command(self, title: str, body: str, base: str = "main") -> list[str]:
        """Build the GitHub CLI command to open a draft PR."""
        return ["gh", "pr", "create", "--draft", "--base", base, "--title", title, "--body", body]