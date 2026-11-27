import subprocess
import sys
from pathlib import Path

import pytest

from forge.orchestrator.loop import LoopLimits, ModelTurnResponse
from forge.orchestrator.model_router import ProviderConfig
from forge.orchestrator.verifier import SelfVerificationEngine, VerificationCommand
from forge.policy.permissions import PermissionMode
from forge.runtime import ForgeRuntime
from forge.tools.registry import ToolCallRequest


def test_verifier_handles_timeout_and_os_error(tmp_path: Path, monkeypatch) -> None:
    engine = SelfVerificationEngine(
        workspace_root=tmp_path,
        commands=[VerificationCommand(stage="test", command="fake_cmd")],
        timeout=1,
    )

    def fake_run_timeout(cmd, *args, **kwargs):
        if isinstance(cmd, str) and "fake_cmd" in cmd:
            raise subprocess.TimeoutExpired(cmd="fake_cmd", timeout=1, output="partial")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_timeout)
    report_timeout = engine.verify_once()
    assert report_timeout.passed is False
    assert report_timeout.outcomes[0].exit_code == 124
    assert "timed out" in report_timeout.outcomes[0].stderr

    def fake_run_os_err(cmd, *args, **kwargs):
        if isinstance(cmd, str) and "fake_cmd" in cmd:
            raise OSError("binary missing")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_os_err)
    report_os = engine.verify_once()
    assert report_os.passed is False
    assert report_os.outcomes[0].exit_code == 1
    assert "binary missing" in report_os.outcomes[0].stderr


def test_runtime_auto_verify_triggers_fix_loop_on_failure(tmp_path: Path) -> None:
    cmd = (
        f'"{sys.executable}" -c '
        '"import pathlib; txt = pathlib.Path(\'value.py\').read_text(encoding=\'utf-8\'); assert \'X = 2\' in txt"'
    )
    turn = {"n": 0}

    def adapter(messages, schemas):
        turn["n"] += 1
        if turn["n"] == 1:
            return ModelTurnResponse(
                content="Setting X=1",
                tool_calls=[
                    ToolCallRequest(
                        call_id="w1",
                        tool_name="Write",
                        arguments={"path": "value.py", "content": "X = 1\n"},
                    )
                ],
            )
        if turn["n"] == 2:
            return ModelTurnResponse(content="Done turn 1")
        if turn["n"] == 3:
            return ModelTurnResponse(
                content="Fixing X=2",
                tool_calls=[
                    ToolCallRequest(
                        call_id="w2",
                        tool_name="Write",
                        arguments={"path": "value.py", "content": "X = 2\n"},
                    )
                ],
            )
        return ModelTurnResponse(content="Fixed X=2")

    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        permission_mode=PermissionMode.ACCEPT_EDITS,
        providers={"mock": ProviderConfig(name="mock", model="mock-1", adapter=adapter)},
        auto_verify=True,
    )
    runtime.verifier.commands = [VerificationCommand(stage="test", command=cmd)]

    result = runtime.run("Ensure value.py has X=2", limits=LoopLimits(max_turns=5))
    assert result.status == "completed"
    assert runtime.last_verification_report is not None
    assert runtime.last_verification_report.passed is True
    assert runtime.last_verification_report.iterations == 2
    assert runtime.last_verification_report.format_evidence_report() in result.final_message
    assert "SELF-VERIFICATION REPORT: PASSED" in result.final_message


def test_runtime_auto_verify_failure_is_not_completed(tmp_path: Path) -> None:
    calls = {"n": 0}
    recovery_prompts: list[str] = []

    def adapter(messages, schemas):
        calls["n"] += 1
        latest_user = next(
            (str(message.get("content") or "") for message in reversed(messages) if message.get("role") == "user"),
            "",
        )
        if "Self-verification failed" in latest_user:
            recovery_prompts.append(latest_user)
        return ModelTurnResponse(content="No further changes.")

    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        providers={"mock": ProviderConfig(name="mock", model="mock-1", adapter=adapter)},
        auto_verify=True,
    )
    runtime.verifier.commands = [
        VerificationCommand(
            stage="test",
            command=f'"{sys.executable}" -c "raise AssertionError(\'broken verification\')"',
        )
    ]

    result = runtime.run("Complete the task", limits=LoopLimits(max_turns=3))

    assert calls["n"] == 3  # Initial run plus two fix attempts.
    assert len(recovery_prompts) == 2
    assert all("Read offset/limit" in prompt for prompt in recovery_prompts)
    assert all("do not re-read whole files or full artifacts" in prompt for prompt in recovery_prompts)
    assert result.status == "verification_failed"
    assert result.stop_reason == "VERIFICATION_FAILED"
    assert runtime.last_verification_report is not None
    assert runtime.last_verification_report.passed is False
    assert "SELF-VERIFICATION REPORT: FAILED" in result.final_message
    assert "broken verification" in result.final_message


def test_runtime_auto_verify_default_respects_explicit_disable(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    providers = {
        "mock": ProviderConfig(
            name="mock",
            model="mock-1",
            adapter=lambda messages, schemas: ModelTurnResponse(content="ok"),
        )
    }

    default_runtime = ForgeRuntime(workspace_root=tmp_path, providers=providers)
    disabled_runtime = ForgeRuntime(
        workspace_root=tmp_path,
        providers=providers,
        auto_verify=False,
    )
    dry_runtime = ForgeRuntime(workspace_root=tmp_path, providers=providers, dry_run=True)

    assert default_runtime.auto_verify is True
    assert disabled_runtime.auto_verify is False
    assert dry_runtime.auto_verify is False


@pytest.mark.parametrize(
    ("flag", "expected"),
    [("--auto-verify", True), ("--no-auto-verify", False)],
)
def test_main_forwards_auto_verify_and_uses_runtime_runner(monkeypatch, flag, expected):
    import forge.main as main_module

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    captured = {}
    seen = {}

    class FakeRuntime:
        auto_verify = expected

        def create_loop(self):
            return "raw-loop"

    def fake_run_headless(loop, **kwargs):
        seen["loop"] = loop
        return 0

    monkeypatch.setattr(
        main_module,
        "ForgeRuntime",
        lambda **kwargs: captured.update(kwargs) or FakeRuntime(),
    )
    monkeypatch.setattr(main_module, "run_headless", fake_run_headless)

    assert main_module.run(["-p", "Check", flag]) == 0
    assert captured["auto_verify"] is expected
    assert isinstance(seen["loop"], main_module._RuntimeRunAdapter) is expected