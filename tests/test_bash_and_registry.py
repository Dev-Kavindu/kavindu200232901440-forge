import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from forge.policy.permissions import Decision, PermissionEngine, PermissionMode, PermissionRuleSet
from forge.tools import bash_tool as bash_tool_module
from forge.tools.bash_tool import BashInput, BashJobStatusInput, PersistentBashTool
from forge.tools.file_tools import FileToolSet, ReadInput
from forge.tools.registry import ToolCallRequest, ToolRegistry


def test_persistent_bash_keeps_cwd_and_env(tmp_path: Path):
    sub = tmp_path / "nested"
    sub.mkdir()

    bash = PersistentBashTool(tmp_path)
    assert bash.run(BashInput(command="cd nested")).ok is True
    assert bash.cwd == sub.resolve()

    assert bash.run(BashInput(command="export FORGE_TEST_VAR=hello123")).ok is True
    assert bash.env["FORGE_TEST_VAR"] == "hello123"


def test_persistent_bash_timeout_and_background(tmp_path: Path):
    bash = PersistentBashTool(tmp_path)

    # Background job starts cleanly and can be terminated
    bg_res = bash.run(BashInput(command="python -c \"import time; time.sleep(5)\"", background=True))
    assert bg_res.ok is True
    assert bg_res.output["status"] == "running"
    bash.stop_all_jobs()

    # Timeout triggers a structured error and preserves diagnostic output.
    command = subprocess.list2cmdline([
        sys.executable,
        "-u",
        "-c",
        "import sys, time; print('install stdout', flush=True); "
        "print('network stderr', file=sys.stderr, flush=True); time.sleep(3)",
    ])
    to_res = bash.run(BashInput(command=command, timeout=1))
    assert to_res.ok is False
    assert to_res.error_code == "COMMAND_TIMEOUT"
    assert to_res.output["timeout_seconds"] == 1
    assert "install stdout" in to_res.output["stdout"]
    assert "network stderr" in to_res.output["stderr"]
    assert to_res.output["exit_code"] is not None


@pytest.mark.parametrize(
    "command",
    [
        "npm install",
        "npm ci",
        "npm run build",
        "npx vite build",
        "pnpm install",
        "yarn install",
        "pip install requests",
        "python -m pip install requests",
        "uv sync",
        "uv pip install requests",
        "uv run pytest -q",
        "pytest -q",
        "python -m pytest -q",
        "cargo build --release",
        "echo ready && npm install",
    ],
)
def test_long_running_commands_get_extended_default_timeout(command: str):
    assert PersistentBashTool._effective_timeout(command, 30) == 240


def test_long_running_command_preserves_larger_explicit_timeout():
    assert PersistentBashTool._effective_timeout("npm install", 300) == 300


@pytest.mark.parametrize("command", ["echo npm install", "npm test", "pip list", "uv lock", "cargo test"])
def test_other_commands_keep_requested_timeout(command: str):
    assert PersistentBashTool._effective_timeout(command, 30) == 30


def test_run_uses_effective_timeout_for_long_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bash = PersistentBashTool(tmp_path)

    class FakeProcess:
        returncode = 1

        def __init__(self) -> None:
            self.calls = 0

        def communicate(self, timeout):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("pytest -q", timeout)
            return "partial stdout", "partial stderr"

        def poll(self):
            return self.returncode

    process = FakeProcess()
    clock_values = iter([0.0, 0.0, 241.0])
    monkeypatch.setattr(bash.sandbox, "popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(bash, "_terminate_process_tree", lambda proc: None)
    monkeypatch.setattr(bash_tool_module, "time", SimpleNamespace(monotonic=lambda: next(clock_values)))

    result = bash.run(BashInput(command="pytest -q"))

    assert result.error_code == "COMMAND_TIMEOUT"
    assert result.output["timeout_seconds"] == 240
    assert result.output["stdout"] == "partial stdout"
    assert result.output["stderr"] == "partial stderr"


def test_timeout_result_retains_partial_output_when_collection_times_out(tmp_path: Path):
    class StubProcess:
        def communicate(self, timeout):
            raise subprocess.TimeoutExpired(
                "long-command",
                timeout,
                output=b"partial stdout",
                stderr=b"partial stderr",
            )

        def poll(self):
            return None

    result = PersistentBashTool(tmp_path)._timeout_result(StubProcess(), "long-command", 240)

    assert result.error_code == "COMMAND_TIMEOUT"
    assert result.output["stdout"] == "partial stdout"
    assert result.output["stderr"] == "partial stderr"


@pytest.mark.parametrize("taskkill_outcome", ["success", "failure", "error"])
def test_windows_termination_cleans_process_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    taskkill_outcome: str,
):
    bash = PersistentBashTool(tmp_path)

    class FakeProcess:
        pid = 4321
        returncode = None
        kill_calls = 0

        def poll(self):
            return self.returncode

        def kill(self):
            self.kill_calls += 1
            self.returncode = 1

    process = FakeProcess()
    taskkill_calls = []

    def fake_run(args, **kwargs):
        taskkill_calls.append((args, kwargs))
        if taskkill_outcome == "error":
            raise OSError("taskkill unavailable")
        if taskkill_outcome == "failure":
            return subprocess.CompletedProcess(args, 1)
        process.returncode = 1
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(bash_tool_module, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(
        bash_tool_module,
        "subprocess",
        SimpleNamespace(run=fake_run, TimeoutExpired=subprocess.TimeoutExpired),
    )

    bash._terminate_process_tree(process)

    assert taskkill_calls[0][0] == ["taskkill", "/PID", "4321", "/T", "/F"]
    assert taskkill_calls[0][1]["check"] is False
    assert process.kill_calls == (0 if taskkill_outcome == "success" else 1)


def test_background_job_status_polls_output_and_exit_code(tmp_path: Path):
    bash = PersistentBashTool(tmp_path)
    command = subprocess.list2cmdline([sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"])
    started = bash.run(BashInput(command=command, background=True))
    job_id = started.output["job_id"]

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = bash.job_status(BashJobStatusInput(job_id=job_id))
        if result.output["status"] != "running":
            break
        time.sleep(0.05)

    assert result.ok is True
    assert result.output["status"] == "failed"
    assert result.output["exit_code"] == 3
    assert "out" in result.output["stdout"]
    assert "err" in result.output["stderr"]


def test_background_job_status_can_stop_one_job(tmp_path: Path):
    bash = PersistentBashTool(tmp_path)
    command = subprocess.list2cmdline([sys.executable, "-c", "import time; print('ready', end='', flush=True); time.sleep(10)"])
    started = bash.run(BashInput(command=command, background=True))
    job_id = started.output["job_id"]

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        running = bash.job_status(BashJobStatusInput(job_id=job_id))
        if "ready" in running.output["stdout"]:
            break
        time.sleep(0.05)
    stopped = bash.job_status(BashJobStatusInput(job_id=job_id, action="stop"))

    assert "ready" in running.output["stdout"]
    assert stopped.ok is True
    assert stopped.output["status"] == "stopped"
    assert stopped.output["exit_code"] is not None


def test_background_job_status_unknown_job(tmp_path: Path):
    result = PersistentBashTool(tmp_path).job_status(BashJobStatusInput(job_id="missing"))

    assert result.ok is False
    assert result.error_code == "JOB_NOT_FOUND"


def test_runtime_registers_background_job_status(tmp_path: Path):
    from forge.runtime import ForgeRuntime

    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)

    assert "BashJobStatus" in {schema["name"] for schema in runtime.registry.schemas()}


def test_registry_parallel_dispatch_and_policy_block(tmp_path: Path):
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta", encoding="utf-8")

    file_tools = FileToolSet(tmp_path)
    bash_tool = PersistentBashTool(tmp_path)

    policy = PermissionEngine(
        mode=PermissionMode.ASK,
        project_rules=PermissionRuleSet(deny=["Bash(rm:*)"]),
    )
    registry = ToolRegistry(policy)
    registry.register("Read", "Read a file", ReadInput, file_tools.read, lambda p: p.path)
    registry.register("Bash", "Run shell command", BashInput, bash_tool.run, lambda p: p.command)

    results = registry.execute_parallel(
        [
            ToolCallRequest(call_id="c1", tool_name="Read", arguments={"path": "a.txt"}),
            ToolCallRequest(call_id="c2", tool_name="Read", arguments={"path": "b.txt"}),
            ToolCallRequest(call_id="c3", tool_name="Bash", arguments={"command": "rm -rf /"}),
        ]
    )

    assert results["c1"].ok is True
    assert results["c2"].ok is True
    assert results["c3"].ok is False
    assert results["c3"].error_code == "PERMISSION_DENIED"


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("command", [
    "npm install",
    "npm install --no-audit --no-fund",
    "npm ci",
    "npm install --offline",
    "npm install --prefer-offline --no-audit --no-fund",
    "npm update",
    "npx create-next-app@latest",
    "yarn",
    "yarn install",
    "pnpm",
    "pnpm install",
    "pip install requests",
    "uv sync",
    "uv add requests",
])
def test_registry_approval_enables_package_manager_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    background: bool,
    command: str,
):
    class SuccessfulProcess:
        pid = 4321
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout):
            return "installed", ""

        def poll(self):
            return self.returncode

    popen_calls: list[dict] = []

    def fake_process(*args, **kwargs):
        return SuccessfulProcess()

    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    sandbox_popen = bash.sandbox.popen

    def recording_popen(*args, **kwargs):
        popen_calls.append(kwargs)
        return sandbox_popen(*args, **kwargs)

    monkeypatch.setattr("forge.sandbox.container.subprocess.Popen", fake_process)
    monkeypatch.setattr(bash.sandbox, "popen", recording_popen)
    policy = PermissionEngine(mode=PermissionMode.ASK, workspace_root=tmp_path, auto_load=False)
    registry = ToolRegistry(policy)
    registry.register("Bash", "Run shell command", BashInput, bash.run, lambda p: p.command)
    approvals: list[tuple[str, str]] = []

    decision = policy.check("Bash", command)
    assert decision.decision == Decision.ASK
    result = registry.execute_parallel(
        [ToolCallRequest(call_id="install", tool_name="Bash", arguments={"command": command, "background": background})],
        approval_callback=lambda name, target, reason: approvals.append((name, target)) or True,
    )["install"]

    assert result.ok is True
    assert approvals == [("Bash", command)]
    assert popen_calls[0]["approved"] is True
    assert popen_calls[0]["env"].get("HTTP_PROXY") != "http://127.0.0.1:9"
    if background:
        bash.stop_all_jobs()


@pytest.mark.parametrize("command", ["npm install", "npm install --no-audit --no-fund"])
def test_registry_approved_npm_install_avoids_dynamic_egress_denial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
):
    class SuccessfulProcess:
        pid = 4321
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout):
            return "installed", ""

        def poll(self):
            return self.returncode

    popen_calls: list[dict] = []

    def fake_process(*args, **kwargs):
        return SuccessfulProcess()

    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    sandbox_popen = bash.sandbox.popen

    def recording_popen(*args, **kwargs):
        popen_calls.append(kwargs)
        return sandbox_popen(*args, **kwargs)

    monkeypatch.setattr("forge.sandbox.container.subprocess.Popen", fake_process)
    monkeypatch.setattr(bash.sandbox, "popen", recording_popen)
    policy = PermissionEngine(mode=PermissionMode.ASK, workspace_root=tmp_path, auto_load=False)
    registry = ToolRegistry(policy)
    registry.register("Bash", "Run shell command", BashInput, bash.run, lambda p: p.command)
    approval_reasons: list[str] = []

    result = registry.execute_one(
        ToolCallRequest(call_id="install", tool_name="Bash", arguments={"command": command}),
        approval_callback=lambda name, target, reason: approval_reasons.append(reason) or True,
    )

    assert result.ok is True, result.error_message
    assert "Network command has a dynamic or unknown destination and is denied by default." not in (
        result.error_message or ""
    )
    assert approval_reasons == [
        "Package-manager command requires approval before dynamic network access."
    ]
    assert popen_calls[0]["approved"] is True


@pytest.mark.skipif(os.name != "nt", reason="Exercises the local Windows cmd.exe package-manager shim.")
@pytest.mark.parametrize("command", ["npm install", "npm install --no-audit --no-fund"])
def test_local_windows_bash_executes_approved_package_manager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "npm-approved.txt"
    (bin_dir / "npm.cmd").write_text(
        f"@echo off\r\necho approved> \"{marker}\"\r\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    assert bash.sandbox.backend == "local"

    result = bash.run(BashInput(command=command), approved=True)

    assert result.ok is True, result.error_message
    assert marker.read_text(encoding="utf-8").strip() == "approved"


def test_direct_bash_package_manager_call_remains_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    popen = Mock(side_effect=AssertionError("process must not start"))
    monkeypatch.setattr(bash.sandbox, "popen", popen)

    result = bash.run(BashInput(command="npm install"))

    assert result.ok is False
    assert result.error_code == "DYNAMIC_EGRESS_DENIED"
    popen.assert_not_called()


def test_registry_rejected_package_manager_approval_does_not_spawn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    popen = Mock(side_effect=AssertionError("process must not start"))
    monkeypatch.setattr(bash.sandbox, "popen", popen)
    policy = PermissionEngine(mode=PermissionMode.ASK, workspace_root=tmp_path, auto_load=False)
    registry = ToolRegistry(policy)
    registry.register("Bash", "Run shell command", BashInput, bash.run, lambda p: p.command)

    result = registry.execute_one(
        ToolCallRequest(call_id="install", tool_name="Bash", arguments={"command": "npm install"}),
        approval_callback=lambda name, target, reason: False,
    )

    assert result.ok is False
    assert result.error_code == "USER_REJECTED"
    popen.assert_not_called()


def test_registry_deny_rule_wins_over_package_manager_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    popen = Mock(side_effect=AssertionError("process must not start"))
    monkeypatch.setattr(bash.sandbox, "popen", popen)
    policy = PermissionEngine(
        mode=PermissionMode.ASK,
        project_rules=PermissionRuleSet(deny=["Bash(npm install:*)"]),
        workspace_root=tmp_path,
        auto_load=False,
    )
    registry = ToolRegistry(policy)
    registry.register("Bash", "Run shell command", BashInput, bash.run, lambda p: p.command)

    result = registry.execute_one(
        ToolCallRequest(call_id="install", tool_name="Bash", arguments={"command": "npm install"}),
        approval_callback=lambda name, target, reason: True,
    )

    assert result.ok is False
    assert result.error_code == "PERMISSION_DENIED"
    popen.assert_not_called()


@pytest.mark.parametrize("command", [
    'curl "$DESTINATION"',
    'wget "$DESTINATION"',
    'Invoke-WebRequest "$DESTINATION"',
    'Invoke-RestMethod "$DESTINATION"',
])
def test_registry_approval_does_not_bypass_unrelated_dynamic_egress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
):
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    popen = Mock(side_effect=AssertionError("process must not start"))
    monkeypatch.setattr(bash.sandbox, "popen", popen)
    policy = PermissionEngine(mode=PermissionMode.ASK, workspace_root=tmp_path, auto_load=False)
    registry = ToolRegistry(policy)
    registry.register("Bash", "Run shell command", BashInput, bash.run, lambda p: p.command)

    result = registry.execute_one(
        ToolCallRequest(call_id="network", tool_name="Bash", arguments={"command": command}),
        approval_callback=lambda name, target, reason: True,
    )

    assert result.ok is False
    assert result.error_code == "DYNAMIC_EGRESS_DENIED"
    popen.assert_not_called()


def test_registry_wraps_unexpected_handler_exception(tmp_path: Path):
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))

    def broken_handler(params):
        raise RuntimeError("unexpected failure")

    registry.register("Read", "read", ReadInput, broken_handler, lambda p: p.path)
    results = registry.execute_parallel([
        ToolCallRequest(call_id="broken", tool_name="Read", arguments={"path": "a.txt"}),
        ToolCallRequest(call_id="other", tool_name="Read", arguments={"path": "b.txt"}),
    ])

    assert results["broken"].ok is False
    assert results["broken"].error_code == "TOOL_EXECUTION_ERROR"
    assert "unexpected failure" in results["broken"].error_message
    assert results["other"].error_code == "TOOL_EXECUTION_ERROR"


def test_registry_wraps_target_extractor_exception(tmp_path: Path):
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))

    def broken_target(params):
        raise ValueError("bad target")

    registry.register("Read", "read", ReadInput, lambda params: None, broken_target)
    result = registry.execute_one(ToolCallRequest(call_id="broken", tool_name="Read", arguments={"path": "a.txt"}))

    assert result.ok is False
    assert result.error_code == "TOOL_EXECUTION_ERROR"


def test_registry_respects_cancel_event(tmp_path: Path):
    file_tools = FileToolSet(tmp_path)
    policy = PermissionEngine(mode=PermissionMode.ASK)
    registry = ToolRegistry(policy)
    registry.register("Read", "Read a file", ReadInput, file_tools.read, lambda p: p.path)

    cancel = threading.Event()
    cancel.set()

    res = registry.execute_one(
        ToolCallRequest(call_id="c1", tool_name="Read", arguments={"path": "a.txt"}),
        cancel_event=cancel,
    )
    assert res.ok is False
    assert res.error_code == "CANCELLED"


def test_loop_cancellation_terminates_foreground_process_tree(tmp_path: Path):
    from forge.orchestrator.loop import AgenticLoop, ModelTurnResponse

    stable = tmp_path / "stable.txt"
    stable.write_text("unchanged\n", encoding="utf-8")
    child_ready = tmp_path / "child.ready"
    late_write = tmp_path / "orphan-write.txt"
    child_script = tmp_path / "child.py"
    child_script.write_text(
        "import pathlib, time\n"
        f"pathlib.Path({str(child_ready)!r}).write_text('ready')\n"
        "time.sleep(2)\n"
        f"pathlib.Path({str(late_write)!r}).write_text('orphan')\n",
        encoding="utf-8",
    )
    parent_script = tmp_path / "parent.py"
    parent_script.write_text(
        "import subprocess, time\n"
        f"subprocess.Popen([{sys.executable!r}, {str(child_script)!r}])\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    command = subprocess.list2cmdline([sys.executable, str(parent_script)])
    policy = PermissionEngine(
        mode=PermissionMode.ASK,
        project_rules=PermissionRuleSet(allow=["Bash"]),
        workspace_root=tmp_path,
        auto_load=False,
    )
    bash = PersistentBashTool(tmp_path)
    registry = ToolRegistry(policy)
    registry.register("Bash", "run", BashInput, bash.run, lambda p: p.command)
    model_calls = {"count": 0}

    def model(messages, schemas):
        model_calls["count"] += 1
        if model_calls["count"] == 1:
            return ModelTurnResponse(tool_calls=[
                ToolCallRequest(call_id="long", tool_name="Bash", arguments={"command": command, "timeout": 30})
            ])
        return ModelTurnResponse(content="should not resume after cancellation")

    cancel = threading.Event()
    loop = AgenticLoop(model_fn=model, registry=registry, bash_tool=bash)
    outcome: list[object] = []

    def run_loop():
        outcome.append(loop.run("run a long process", cancel_event=cancel))

    worker = threading.Thread(target=run_loop, daemon=True)
    worker.start()
    deadline = time.monotonic() + 5
    while not child_ready.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert child_ready.exists(), "foreground child process did not start"

    cancel.set()
    worker.join(timeout=10)
    assert not worker.is_alive()
    result = outcome[0]
    assert result.status == "interrupted"
    assert result.stop_reason == "USER_INTERRUPT"
    assert model_calls["count"] == 1
    tool_message = next(message for message in result.messages if message.get("role") == "tool")
    assert '"error_code":"CANCELLED"' in tool_message["content"]
    assert stable.read_text(encoding="utf-8") == "unchanged\n"
    time.sleep(2.2)
    assert not late_write.exists(), "a child process survived foreground cancellation"