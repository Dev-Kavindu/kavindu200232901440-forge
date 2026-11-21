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
from forge.orchestrator.loop import AgenticLoop, LoopLimits, ModelTurnResponse
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.tools.registry import ToolRegistry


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
        model_fn=lambda msgs, schemas: ModelTurnResponse(content="PR looks clean.", input_tokens=20, output_tokens=10, cost_usd=0.001),
        registry=registry,
    )

    buf = io.StringIO()
    code = run_headless(loop, prompt="Review PR", output_format="stream-json", out_stream=buf)

    assert code == ForgeExitCode.SUCCESS
    events = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    assert events[0]["type"] == "session_start"
    assert events[-1]["type"] == "result"
    assert events[-1]["final_message"] == "PR looks clean."
    assert events[-1]["exit_code"] == 0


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