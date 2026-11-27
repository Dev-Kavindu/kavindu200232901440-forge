import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from forge.cli.git_ops import GitActionResult, SafeGitIntegration
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.runtime import ForgeRuntime
from forge.tools.git_tools import GitCreatePRInput, GitDraftPRInput, GitToolSet
from forge.tools.registry import ToolCallRequest, ToolRegistry


def test_pull_request_preview_is_offline_safe_and_shell_free(tmp_path: Path, monkeypatch):
    run = Mock(side_effect=AssertionError("dry run must not execute gh"))
    which = Mock(side_effect=AssertionError("dry run must not require gh"))
    monkeypatch.setattr("forge.cli.git_ops.subprocess.run", run)
    monkeypatch.setattr("forge.cli.git_ops.shutil.which", which)
    body = "Literal $(whoami) & text; not shell syntax"

    result = SafeGitIntegration(tmp_path).create_pull_request(
        "Safe title",
        body,
        base="main",
        head="forge/feature",
        draft=True,
    )

    assert result.ok is True
    assert result.command == [
        "gh", "pr", "create", "--base", "main", "--title", "Safe title",
        "--body-file", "-", "--head", "forge/feature", "--draft",
    ]
    assert body not in result.command
    run.assert_not_called()
    which.assert_not_called()


def test_pull_request_creation_invokes_gh_with_body_on_stdin(tmp_path: Path, monkeypatch):
    completed = subprocess.CompletedProcess(
        ["gh"], 0, stdout="https://example.invalid/pull/1\n", stderr=""
    )
    run = Mock(return_value=completed)
    monkeypatch.setattr("forge.cli.git_ops.shutil.which", Mock(return_value="gh"))
    monkeypatch.setattr("forge.cli.git_ops.subprocess.run", run)
    body = "PR body with 'quotes', $(literal), and & punctuation"

    result = SafeGitIntegration(tmp_path).create_pull_request(
        "Create feature", body, head="forge/feature", draft=False, dry_run=False
    )

    assert result.ok is True
    assert "draft pull request" not in result.message
    assert result.stdout == "https://example.invalid/pull/1"
    args, kwargs = run.call_args
    assert args[0] == result.command
    assert "--draft" not in args[0]
    assert kwargs["input"] == body
    assert kwargs["shell"] is False
    assert kwargs["timeout"] == 60
    assert kwargs["cwd"] == str(tmp_path.resolve())


def test_pull_request_reports_missing_gh_without_running_it(tmp_path: Path, monkeypatch):
    run = Mock()
    monkeypatch.setattr("forge.cli.git_ops.shutil.which", Mock(return_value=None))
    monkeypatch.setattr("forge.cli.git_ops.subprocess.run", run)

    result = SafeGitIntegration(tmp_path).create_pull_request("Title", "Body", dry_run=False)

    assert result.ok is False
    assert result.error_code == "GH_NOT_INSTALLED"
    assert "not installed" in result.message
    run.assert_not_called()


@pytest.mark.parametrize(
    ("stdout", "stderr"),
    [
        ("", "not logged into any GitHub hosts. Run gh auth login"),
        ("", "authentication failed"),
        ("HTTP 401 Unauthorized", ""),
        ("", "HTTP 403 Forbidden"),
    ],
)
def test_pull_request_reports_missing_or_invalid_auth(
    tmp_path: Path, monkeypatch, stdout: str, stderr: str
):
    monkeypatch.setattr("forge.cli.git_ops.shutil.which", Mock(return_value="gh"))
    monkeypatch.setattr(
        "forge.cli.git_ops.subprocess.run",
        Mock(return_value=subprocess.CompletedProcess(["gh"], 1, stdout=stdout, stderr=stderr)),
    )

    result = SafeGitIntegration(tmp_path).create_pull_request("Title", "Body", dry_run=False)

    assert result.ok is False
    assert result.error_code == "GH_AUTH_REQUIRED"
    assert "gh auth login" in result.message


def test_pull_request_reports_other_gh_failures(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("forge.cli.git_ops.shutil.which", Mock(return_value="gh"))
    monkeypatch.setattr(
        "forge.cli.git_ops.subprocess.run",
        Mock(return_value=subprocess.CompletedProcess(
            ["gh"], 1, stdout="", stderr="base branch does not exist"
        )),
    )

    result = SafeGitIntegration(tmp_path).create_pull_request("Title", "Body", dry_run=False)

    assert result.ok is False
    assert result.error_code == "GH_COMMAND_FAILED"
    assert result.stderr == "base branch does not exist"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (FileNotFoundError("gh disappeared"), "GH_NOT_INSTALLED"),
        (subprocess.TimeoutExpired("gh", 60), "GH_TIMEOUT"),
        (OSError("execution denied"), "GH_EXECUTION_FAILED"),
    ],
)
def test_pull_request_handles_transport_failures(
    tmp_path: Path, monkeypatch, error: Exception, code: str
):
    monkeypatch.setattr("forge.cli.git_ops.shutil.which", Mock(return_value="gh"))
    monkeypatch.setattr("forge.cli.git_ops.subprocess.run", Mock(side_effect=error))

    result = SafeGitIntegration(tmp_path).create_pull_request("Title", "Body", dry_run=False)

    assert result.ok is False
    assert result.error_code == code


@pytest.mark.parametrize(
    "fields",
    [
        {"base": "--help"},
        {"head": "--force"},
        {"title": "bad\x00title"},
        {"body": "bad\x00body"},
        {"title": ""},
    ],
)
def test_pull_request_rejects_unsafe_or_invalid_fields(tmp_path: Path, fields: dict):
    arguments = {"title": "Title", "body": "Body", **fields}

    result = SafeGitIntegration(tmp_path).create_pull_request(**arguments)

    assert result.ok is False
    assert result.error_code == "INVALID_ARGUMENTS"
    assert result.command is None


def test_git_create_pr_tool_preserves_draft_preview_and_structured_errors(
    tmp_path: Path, monkeypatch
):
    tools = GitToolSet(tmp_path)
    monkeypatch.setattr("forge.cli.git_ops.shutil.which", Mock(return_value=None))

    preview = tools.create_pr(GitCreatePRInput(title="Preview"))
    assert preview.ok is True
    assert preview.output["dry_run"] is True
    assert preview.output["force_push"] is False
    assert "--draft" in preview.output["command"]

    failed = tools.create_pr(GitCreatePRInput(title="Create", dry_run=False))
    assert failed.ok is False
    assert failed.error_code == "GH_NOT_INSTALLED"
    assert "Install GitHub CLI" in failed.next_action

    draft = tools.draft_pr(GitDraftPRInput(title="Existing draft", body="Body"))
    assert draft.ok is True
    assert draft.output["draft"] is True
    assert "--body" in draft.output["command"]


def test_git_create_pr_live_call_requires_registry_approval(tmp_path: Path, monkeypatch):
    policy = PermissionEngine(mode=PermissionMode.ASK, workspace_root=tmp_path, auto_load=False)
    registry = ToolRegistry(policy)
    tools = GitToolSet(tmp_path)
    create = Mock(return_value=GitActionResult(ok=True, message="Created", command=["gh"]))
    monkeypatch.setattr(tools.git, "create_pull_request", create)
    registry.register(
        "GitCreatePR", "Create PR", GitCreatePRInput, tools.create_pr, lambda params: params.title
    )
    request = ToolCallRequest(
        call_id="pr", tool_name="GitCreatePR", arguments={"title": "Title", "dry_run": False}
    )

    rejected = registry.execute_one(request, approval_callback=Mock(return_value=False))
    assert rejected.ok is False
    assert rejected.error_code == "USER_REJECTED"
    create.assert_not_called()

    approved = registry.execute_one(request, approval_callback=Mock(return_value=True))
    assert approved.ok is True
    create.assert_called_once()
    assert create.call_args.kwargs["dry_run"] is False


def test_runtime_registers_git_create_pr_with_preview_default(tmp_path: Path):
    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)

    assert "GitCreatePR" in runtime.registry._tools
    tool = runtime.registry._tools["GitCreatePR"]
    assert tool.input_model(title="Preview").dry_run is True
    assert tool.input_model(title="Preview").draft is True
