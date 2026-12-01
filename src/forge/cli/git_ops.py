import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from forge.workspace import WorkspaceRegistry

FORBIDDEN_PUSH_FLAGS = {"--force", "-f", "--force-with-lease", "--force-if-includes"}


@dataclass
class GitActionResult:
    ok: bool
    message: str
    stdout: str = ""
    stderr: str = ""
    error_code: Optional[str] = None
    command: Optional[list[str]] = None


class SafeGitIntegration:
    """Creates branches, commits with generated messages, and drafts PRs. Never force-pushes (FR-14)."""

    def __init__(
        self,
        repo_root: Path,
        workspace_registry: WorkspaceRegistry | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.workspace_registry = workspace_registry or WorkspaceRegistry(self.repo_root)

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

    def generate_commit_message(self) -> str:
        """Generate a deterministic message from the current working-tree changes."""
        paths, error = self._changed_paths()
        if error or not paths:
            return "FORGE: update workspace"
        if len(paths) == 1:
            return f"FORGE: update {paths[0]}"
        return f"FORGE: update {len(paths)} files"

    def _git_path_list(self, args: list[str]) -> tuple[list[str], Optional[str]]:
        proc = self._git(args)
        if proc.returncode != 0:
            return [], proc.stderr.strip() or "Could not enumerate changed Git paths."
        return [path for path in proc.stdout.split("\x00") if path], None

    def _changed_paths(self) -> tuple[list[str], Optional[str]]:
        paths: set[str] = set()
        for args in (
            ["diff", "--no-renames", "--name-only", "-z"],
            ["diff", "--cached", "--no-renames", "--name-only", "-z"],
            ["ls-files", "--others", "--exclude-standard", "-z"],
        ):
            listed, error = self._git_path_list(args)
            if error is not None:
                return [], error
            paths.update(listed)
        safe: list[str] = []
        for relative in sorted(paths):
            candidate = self.repo_root / relative
            if self.workspace_registry.is_excluded(candidate):
                continue
            try:
                self.workspace_registry.resolve_path(candidate)
            except PermissionError:
                continue
            safe.append(relative)
        return safe, None

    def _staged_excluded_paths(self) -> tuple[list[str], Optional[str]]:
        staged, error = self._git_path_list([
            "diff", "--cached", "--no-renames", "--name-only", "-z"
        ])
        if error is not None:
            return [], error
        excluded = []
        for relative in staged:
            candidate = self.repo_root / relative
            if self.workspace_registry.is_excluded(candidate):
                excluded.append(relative)
                continue
            try:
                self.workspace_registry.resolve_path(candidate)
            except PermissionError:
                excluded.append(relative)
        return excluded, None

    def commit_all(self, message: Optional[str] = None) -> GitActionResult:
        excluded, list_error = self._staged_excluded_paths()
        if list_error is not None:
            return GitActionResult(ok=False, message="Could not verify staged paths.", stderr=list_error)
        if excluded:
            return GitActionResult(
                ok=False,
                message="Commit refused because excluded workspace paths are already staged.",
                stderr=", ".join(excluded),
                error_code="EXCLUDED_PATH_STAGED",
            )

        paths, list_error = self._changed_paths()
        if list_error is not None:
            return GitActionResult(ok=False, message="Could not enumerate commit candidates.", stderr=list_error)
        if not paths:
            return GitActionResult(ok=False, message="No commit-safe changes.")

        pathspecs = [f":(literal){path}" for path in paths]
        add_proc = self._git(["add", "-A", "--", *pathspecs])
        if add_proc.returncode != 0:
            return GitActionResult(ok=False, message="git add failed.", stderr=add_proc.stderr.strip())

        excluded, list_error = self._staged_excluded_paths()
        if list_error is not None:
            return GitActionResult(ok=False, message="Could not verify staged paths.", stderr=list_error)
        if excluded:
            return GitActionResult(
                ok=False,
                message="Commit refused because excluded workspace paths are staged.",
                stderr=", ".join(excluded),
                error_code="EXCLUDED_PATH_STAGED",
            )
        staged, list_error = self._git_path_list([
            "diff", "--cached", "--no-renames", "--name-only", "-z"
        ])
        if list_error is not None:
            return GitActionResult(ok=False, message="Could not verify staged paths.", stderr=list_error)
        if not staged:
            return GitActionResult(ok=False, message="Nothing to commit.")

        resolved_message = message.strip() if message and message.strip() else self.generate_commit_message()
        commit_proc = self._git(["commit", "-m", resolved_message])
        if commit_proc.returncode != 0:
            return GitActionResult(ok=False, message="git commit failed.", stderr=commit_proc.stderr.strip())
        return GitActionResult(ok=True, message=f"Committed changes: {resolved_message}", stdout=commit_proc.stdout.strip())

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

    @staticmethod
    def _validate_pr_fields(title: str, body: str, base: str, head: Optional[str]) -> None:
        if not isinstance(title, str) or not title.strip() or len(title) > 256 or "\x00" in title:
            raise ValueError("PR title must be non-empty, at most 256 characters, and contain no NUL bytes.")
        if not isinstance(body, str) or len(body) > 65_536 or "\x00" in body:
            raise ValueError("PR body must be at most 65,536 characters and contain no NUL bytes.")
        if (
            not isinstance(base, str)
            or not base.strip()
            or base.startswith("-")
            or len(base) > 255
            or "\x00" in base
        ):
            raise ValueError("PR base must be a non-empty branch name of at most 255 characters.")
        if head is not None and (
            not isinstance(head, str)
            or not head.strip()
            or head.startswith("-")
            or len(head) > 255
            or "\x00" in head
        ):
            raise ValueError("PR head must be a non-empty branch name of at most 255 characters.")

    def build_draft_pr_command(self, title: str, body: str, base: str = "main") -> list[str]:
        """Build the GitHub CLI command to open a draft PR without executing it."""
        self._validate_pr_fields(title, body, base, None)
        return ["gh", "pr", "create", "--draft", "--base", base, "--title", title, "--body", body]

    def build_pull_request_command(
        self,
        title: str,
        body: str,
        base: str = "main",
        head: Optional[str] = None,
        draft: bool = True,
    ) -> list[str]:
        """Build a shell-free gh command; the body is supplied separately on stdin."""
        self._validate_pr_fields(title, body, base, head)
        command = ["gh", "pr", "create", "--base", base, "--title", title, "--body-file", "-"]
        if head is not None:
            command.extend(["--head", head])
        if draft:
            command.append("--draft")
        return command

    def create_pull_request(
        self,
        title: str,
        body: str,
        base: str = "main",
        head: Optional[str] = None,
        draft: bool = True,
        dry_run: bool = True,
    ) -> GitActionResult:
        """Preview or create a PR without shell interpolation, force-pushing, or implicit approval."""
        try:
            command = self.build_pull_request_command(title, body, base, head, draft)
        except (TypeError, ValueError) as err:
            return GitActionResult(ok=False, message=str(err), error_code="INVALID_ARGUMENTS")
        if dry_run:
            return GitActionResult(
                ok=True,
                message="Dry run: review the gh command; no pull request was created.",
                command=command,
            )
        if shutil.which("gh") is None:
            return GitActionResult(
                ok=False,
                message="GitHub CLI 'gh' is not installed or not on PATH.",
                error_code="GH_NOT_INSTALLED",
                command=command,
            )
        try:
            proc = subprocess.run(
                command,
                cwd=str(self.repo_root),
                input=body,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                shell=False,
            )
        except FileNotFoundError:
            return GitActionResult(
                ok=False,
                message="GitHub CLI 'gh' is not installed or not on PATH.",
                error_code="GH_NOT_INSTALLED",
                command=command,
            )
        except subprocess.TimeoutExpired:
            return GitActionResult(
                ok=False,
                message="GitHub CLI timed out after 60 seconds; check gh and network status.",
                error_code="GH_TIMEOUT",
                command=command,
            )
        except OSError as err:
            return GitActionResult(
                ok=False,
                message=f"Could not execute GitHub CLI: {type(err).__name__}: {err}",
                error_code="GH_EXECUTION_FAILED",
                command=command,
            )
        if proc.returncode != 0:
            details = f"{proc.stdout}\n{proc.stderr}".lower()
            auth_markers = (
                "not logged", "auth login", "auth status", "authentication",
                "invalid token", "missing token", "http 401", "http 403",
            )
            auth_failure = any(marker in details for marker in auth_markers)
            return GitActionResult(
                ok=False,
                message=(
                    "GitHub CLI authentication is missing or invalid; run 'gh auth login'."
                    if auth_failure
                    else "GitHub CLI could not create the pull request."
                ),
                stdout=proc.stdout.strip(),
                stderr=proc.stderr.strip(),
                error_code="GH_AUTH_REQUIRED" if auth_failure else "GH_COMMAND_FAILED",
                command=command,
            )
        kind = "draft pull request" if draft else "pull request"
        return GitActionResult(
            ok=True,
            message=f"Created {kind} successfully.",
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
            command=command,
        )