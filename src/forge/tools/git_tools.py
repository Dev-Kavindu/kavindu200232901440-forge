from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from forge.cli.git_ops import GitActionResult, SafeGitIntegration

from .base import ToolResult


class GitBranchInput(BaseModel):
    branch_name: str = Field(..., min_length=1, description="New local branch name.")


class GitCommitInput(BaseModel):
    message: Optional[str] = Field(None, description="Commit message; generated when omitted.")
    generate_message: bool = Field(False, description="Generate a message from the working-tree changes.")


class GitDraftPRInput(BaseModel):
    title: str = Field(..., min_length=1)
    body: str = Field("", description="Pull-request description.")
    base: str = Field("main")


class GitCreatePRInput(GitDraftPRInput):
    title: str = Field(..., min_length=1, max_length=256)
    body: str = Field("", max_length=65_536, description="Pull-request description.")
    base: str = Field("main", min_length=1, max_length=255)
    head: Optional[str] = Field(None, min_length=1, max_length=255, description="Optional head branch.")
    draft: bool = Field(True, description="Open a draft pull request.")
    dry_run: bool = Field(True, description="Preview only; set false to invoke gh after approval.")


class GitToolSet:
    """Expose safe local Git helpers without permitting force-push operations."""

    def __init__(self, repo_root: Path | str, git_ops: Optional[SafeGitIntegration] = None) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.git = git_ops or SafeGitIntegration(self.repo_root)

    @staticmethod
    def _convert(result: GitActionResult, **extra) -> ToolResult:
        output = {"message": result.message, "stdout": result.stdout, "stderr": result.stderr, **extra}
        if result.command is not None:
            output["command"] = result.command
        next_actions = {
            "GH_NOT_INSTALLED": "Install GitHub CLI and ensure gh is on PATH, then retry.",
            "GH_AUTH_REQUIRED": "Run 'gh auth login' in a trusted terminal, then retry.",
            "GH_TIMEOUT": "Check gh and network connectivity before retrying.",
            "INVALID_ARGUMENTS": "Correct the pull-request fields and retry.",
        }
        return ToolResult(
            ok=result.ok,
            output=output,
            error_code=None if result.ok else (result.error_code or "GIT_OPERATION_FAILED"),
            error_message=None if result.ok else result.message,
            next_action=None if result.ok else next_actions.get(
                result.error_code, "Inspect Git stderr and correct the repository state."
            ),
        )

    def branch(self, params: GitBranchInput) -> ToolResult:
        if params.branch_name.startswith("-"):
            return ToolResult(
                ok=False,
                error_code="INVALID_ARGUMENTS",
                error_message="Branch names cannot begin with '-'.",
                next_action="Provide a valid branch name.",
            )
        return self._convert(self.git.create_branch(params.branch_name), branch_name=params.branch_name)

    def commit(self, params: GitCommitInput) -> ToolResult:
        message = None if params.generate_message else params.message
        return self._convert(self.git.commit_all(message))

    def draft_pr(self, params: GitDraftPRInput) -> ToolResult:
        try:
            command = self.git.build_draft_pr_command(params.title, params.body, params.base)
        except (TypeError, ValueError) as err:
            return ToolResult(
                ok=False,
                error_code="INVALID_ARGUMENTS",
                error_message=str(err),
                next_action="Correct the pull-request fields and retry.",
            )
        return ToolResult(ok=True, output={
            "command": command,
            "draft": True,
            "force_push": False,
            "message": "Review the command, then execute it explicitly if approved.",
        })

    def create_pr(self, params: GitCreatePRInput) -> ToolResult:
        result = self.git.create_pull_request(
            params.title,
            params.body,
            base=params.base,
            head=params.head,
            draft=params.draft,
            dry_run=params.dry_run,
        )
        return self._convert(
            result,
            draft=params.draft,
            dry_run=params.dry_run,
            force_push=False,
        )
