import io
import json
import subprocess
from pathlib import Path
import pytest
from forge.cli.git_ops import SafeGitIntegration
from forge.cli.headless import (
    ForgeExitCode,
    build_cli_parser,
    run_headless,
)
from forge.orchestrator.loop import AgenticLoop, LoopLimits, LoopRunResult, ModelTurnResponse
from forge.orchestrator.model_router import BudgetExceededError
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.runtime import ForgeRuntime
from forge.tools.git_tools import GitBranchInput, GitCommitInput, GitDraftPRInput
from forge.tools.registry import ToolCallRequest, ToolRegistry


def _init_repo(repo: Path) -> None:
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "forge@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "FORGE"], cwd=repo, check=True)
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def test_headless_stream_json_and_exit_code_success():
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    loop = AgenticLoop(
        model_fn=lambda msgs, schemas: ModelTurnResponse(
            content="PR looks clean.",
            input_tokens=20,
            output_tokens=10,
            cost_usd=0.001,
            provider="gemini",
            model="gemini-3.5-flash-lite",
        ),
        registry=registry,
        session_id="headless-test-session",
    )

    buf = io.StringIO()
    code = run_headless(loop, prompt="Review PR", output_format="stream-json", out_stream=buf)

    assert code == ForgeExitCode.SUCCESS
    events = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    assert events[0]["type"] == "session_start"
    assert events[0]["session_id"] == "headless-test-session"
    assert events[-1]["type"] == "result"
    assert events[-1]["session_id"] == "headless-test-session"
    assert events[-1]["final_message"] == "PR looks clean."
    assert events[-1]["exit_code"] == 0
    turn_end = next(event for event in events if event["type"] == "turn_end")
    assert turn_end["provider"] == "gemini"
    assert turn_end["model"] == "gemini-3.5-flash-lite"
    assert turn_end["input_tokens"] == 20
    assert turn_end["output_tokens"] == 10


def test_headless_stream_json_emits_turn_and_tool_progress_without_arguments():
    responses = iter(
        [
            ModelTurnResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="call-1",
                        tool_name="UnknownTool",
                        arguments={"private_input": "do not serialize"},
                    )
                ]
            ),
            ModelTurnResponse(content="Finished."),
        ]
    )
    loop = AgenticLoop(
        model_fn=lambda messages, schemas: next(responses),
        registry=ToolRegistry(PermissionEngine(mode=PermissionMode.ASK)),
        session_id="progress-test-session",
    )

    output = io.StringIO()
    exit_code = run_headless(
        loop,
        prompt="Run a tool",
        output_format="stream-json",
        out_stream=output,
    )
    events = [json.loads(line) for line in output.getvalue().splitlines()]

    assert exit_code == ForgeExitCode.SUCCESS
    assert [event["type"] for event in events] == [
        "session_start",
        "turn_start",
        "turn_end",
        "tool_start",
        "tool_end",
        "turn_start",
        "turn_end",
        "result",
    ]
    assert events[1]["turn"] == 1
    assert events[3]["tool_name"] == "UnknownTool"
    assert events[4]["error_code"] == "UNKNOWN_TOOL"
    assert all(
        event.get("session_id") == "progress-test-session"
        for event in events
        if event["type"] in {"turn_start", "turn_end", "tool_start", "tool_end"}
    )
    assert "private_input" not in output.getvalue()
    assert loop.progress_callback is None


def test_headless_stream_json_emits_error_and_limit_turn_events():
    cases = [
        (
            lambda messages, schemas: (_ for _ in ()).throw(ValueError("model failure")),
            LoopLimits(),
            ForgeExitCode.RUNTIME_ERROR,
            "error",
            "ValueError",
        ),
        (
            lambda messages, schemas: (_ for _ in ()).throw(BudgetExceededError("budget cap")),
            LoopLimits(),
            ForgeExitCode.BUDGET_OR_LIMIT_REACHED,
            "limit_reached",
            "BUDGET_EXCEEDED",
        ),
        (
            lambda messages, schemas: ModelTurnResponse(input_tokens=2, output_tokens=1),
            LoopLimits(max_tokens=1),
            ForgeExitCode.BUDGET_OR_LIMIT_REACHED,
            "limit_reached",
            "MAX_TOKENS_EXCEEDED",
        ),
    ]

    for model_fn, limits, expected_exit, expected_status, expected_reason in cases:
        loop = AgenticLoop(
            model_fn=model_fn,
            registry=ToolRegistry(PermissionEngine(mode=PermissionMode.ASK)),
            limits=limits,
        )
        output = io.StringIO()

        assert run_headless(
            loop,
            prompt="Exercise a terminal turn state",
            output_format="stream-json",
            out_stream=output,
        ) == expected_exit
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        turn_end = next(event for event in events if event["type"] == "turn_end")
        assert turn_end["status"] == expected_status
        assert turn_end.get("error_code", turn_end.get("stop_reason")) == expected_reason


def test_headless_text_output_does_not_include_json_progress_events():
    loop = AgenticLoop(
        model_fn=lambda messages, schemas: ModelTurnResponse(content="Readable final output."),
        registry=ToolRegistry(PermissionEngine(mode=PermissionMode.ASK)),
    )
    output = io.StringIO()

    assert run_headless(loop, prompt="Hello", output_format="text", out_stream=output) == ForgeExitCode.SUCCESS

    assert output.getvalue() == "Readable final output.\n"
    assert loop.progress_callback is None


def test_headless_exit_code_on_budget_limit():
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    loop = AgenticLoop(
        model_fn=lambda msgs, schemas: ModelTurnResponse(content="Expensive", cost_usd=1.0),
        registry=registry,
        limits=LoopLimits(max_cost_usd=0.50),
    )

    buf = io.StringIO()
    code = run_headless(loop, prompt="Run task", output_format="stream-json", out_stream=buf)
    assert code == ForgeExitCode.BUDGET_OR_LIMIT_REACHED


def test_cli_parser_parses_headless_flags():
    parser = build_cli_parser()
    args = parser.parse_args(["-p", "Fix tests", "--output-format", "stream-json"])
    assert args.prompt == "Fix tests"
    assert args.output_format == "stream-json"
    assert args.auto_verify is True
    assert parser.parse_args(["--no-auto-verify"]).auto_verify is False


def test_safe_git_creates_branch_commits_and_forbids_force_push(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    git_ops = SafeGitIntegration(repo)
    assert git_ops.create_branch("forge/fix-auth").ok is True

    (repo / "auth.py").write_text("JWT = True\n", encoding="utf-8")
    assert git_ops.commit_all("feat: enable JWT auth").ok is True

    # Force-push must always raise PermissionError
    with pytest.raises(PermissionError, match="Force-push is strictly forbidden"):
        git_ops.push_branch("origin", "forge/fix-auth", extra_args=["--force"])

    with pytest.raises(PermissionError, match="Force-push is strictly forbidden"):
        git_ops.push_branch("origin", "forge/fix-auth", extra_args=["-f"])

    pr_cmd = git_ops.build_draft_pr_command("Enable JWT", "Automated PR")
    assert "--draft" in pr_cmd


def test_safe_git_generates_commit_message(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "auth.py").write_text("TOKEN = True\n", encoding="utf-8")

    result = SafeGitIntegration(repo).commit_all()

    assert result.ok is True
    assert "auth.py" in result.message
    subject = subprocess.run(
        ["git", "log", "-1", "--pretty=%s"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert "auth.py" in subject


def test_safe_git_excludes_reference_candidates_and_rejects_staged_reference(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    reference = repo / "claude code" / "src new"
    reference.mkdir(parents=True)
    (reference / "reference.py").write_text("reference = True\n", encoding="utf-8")
    (repo / "safe.py").write_text("safe = True\n", encoding="utf-8")

    committed = SafeGitIntegration(repo).commit_all("safe change")
    assert committed.ok is True
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "claude code" in status
    assert "safe.py" not in status

    subprocess.run(
        ["git", "add", "--", "claude code/src new/reference.py"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / "next.py").write_text("next = True\n", encoding="utf-8")
    refused = SafeGitIntegration(repo).commit_all("must not include reference")

    assert refused.ok is False
    assert refused.error_code == "EXCLUDED_PATH_STAGED"
    assert "reference.py" in refused.stderr


def test_safe_git_rejects_staged_symlink_alias_to_reference(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    reference = repo / "claude code" / "src new"
    reference.mkdir(parents=True)
    alias = repo / "reference-alias"
    try:
        alias.symlink_to(reference, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation is not permitted on this platform.")
    subprocess.run(["git", "add", "--", "reference-alias"], cwd=repo, check=True, capture_output=True)

    result = SafeGitIntegration(repo).commit_all("must not include reference alias")

    assert result.ok is False
    assert result.error_code == "EXCLUDED_PATH_STAGED"


def test_runtime_registers_safe_git_tools(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    runtime = ForgeRuntime(workspace_root=repo, dry_run=True)

    assert {"GitBranch", "GitCommit", "GitDraftPR"}.issubset(runtime.registry._tools)
    assert runtime.git_tools.branch(GitBranchInput(branch_name="--help")).ok is False

    (repo / "feature.txt").write_text("feature\n", encoding="utf-8")
    commit = runtime.git_tools.commit(GitCommitInput(generate_message=True))
    assert commit.ok is True
    assert "feature.txt" in commit.output["message"]

    draft = runtime.git_tools.draft_pr(GitDraftPRInput(title="Feature"))
    assert draft.ok is True
    assert draft.output["force_push"] is False
    assert "--draft" in draft.output["command"]


def test_headless_maps_policy_hook_and_verification_failures():
    base = dict(
        final_message="blocked",
        turns_used=1,
        total_tokens=0,
        total_cost_usd=0.0,
    )
    for status in ("policy_blocked", "hook_blocked"):
        result = LoopRunResult(status=status, **base)
        assert run_headless(_ResultLoop(result), "Run") == ForgeExitCode.POLICY_BLOCKED
    failed = LoopRunResult(status="verification_failed", **base)
    assert run_headless(_ResultLoop(failed), "Run") != ForgeExitCode.SUCCESS


def test_headless_maps_raised_budget_and_policy_errors():
    class RaisingLoop:
        def __init__(self, error):
            self.error = error

        def run(self, **kwargs):
            raise self.error

    budget_stream = io.StringIO()
    assert run_headless(
        RaisingLoop(BudgetExceededError("cap")),
        "Run",
        output_format="stream-json",
        out_stream=budget_stream,
    ) == ForgeExitCode.BUDGET_OR_LIMIT_REACHED
    assert json.loads(budget_stream.getvalue().splitlines()[-1])["code"] == "BUDGET_OR_LIMIT_REACHED"

    policy_stream = io.StringIO()
    assert run_headless(
        RaisingLoop(PermissionError("denied")),
        "Run",
        output_format="stream-json",
        out_stream=policy_stream,
    ) == ForgeExitCode.POLICY_BLOCKED
    assert json.loads(policy_stream.getvalue().splitlines()[-1])["code"] == "POLICY_BLOCKED"


class _ResultLoop:
    def __init__(self, result: LoopRunResult) -> None:
        self.result = result

    def run(self, **kwargs) -> LoopRunResult:
        return self.result