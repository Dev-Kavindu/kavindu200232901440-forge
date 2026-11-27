import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from rich.console import Console

from forge.cli.tui import ForgeInteractiveTUI
from forge.orchestrator.loop import AgenticLoop, LoopRunResult, ModelTurnResponse
from forge.policy.permissions import PermissionEngine, PermissionMode, PermissionRuleSet
from forge.runtime import ForgeRuntime
from forge.tools.bash_tool import BashInput, PersistentBashTool
from forge.tools.registry import ToolCallRequest, ToolRegistry


def _tui(tmp_path):
    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)
    output = StringIO()
    console = Console(file=output, force_terminal=False, color_system=None, width=100)
    return ForgeInteractiveTUI(runtime, console=console, dry_run=True)


class _KeyReader:
    def __init__(self, key="\x1b", trigger=None, error=None):
        self.key = key
        self.trigger = trigger or threading.Event()
        self.error = error
        self.closed = False

    def read_key(self, stop):
        if self.error is not None:
            raise self.error
        while not self.trigger.is_set() and not stop.is_set():
            stop.wait(0.02)
        return self.key if self.trigger.is_set() else None

    def close(self):
        self.closed = True


def test_request_interrupt_sets_flag_and_cleans_up_once(tmp_path):
    tui = _tui(tmp_path)
    cleanup = Mock()
    tui.runtime.bash.stop_all_jobs = cleanup
    tui._active_loop = SimpleNamespace(_cleanup_on_interrupt=cleanup)

    tui.request_interrupt()
    tui.request_interrupt()

    assert tui.cancel_event.is_set()
    cleanup.assert_called_once_with()


def test_run_loop_clears_stale_cancellation_and_restores_sigint(tmp_path):
    tui = _tui(tmp_path)
    tui.cancel_event.set()
    observed = []

    class Loop:
        def run(self, user_goal, initial_messages=None, cancel_event=None):
            observed.append(cancel_event.is_set())
            return LoopRunResult(
                status="completed",
                final_message="done",
                turns_used=1,
                total_tokens=0,
                total_cost_usd=0,
            )

    tui.runtime.create_loop = lambda: Loop()
    previous = sys.modules.get("signal")

    result = tui.run_loop("work")

    assert result.status == "completed"
    assert observed == [False]
    assert tui._active_loop is None
    assert tui._interrupt_thread is None
    assert previous is not None


@pytest.mark.parametrize("key", ["\x1b", "\x03"])
def test_tui_interrupt_terminates_real_foreground_process_tree(tmp_path, key):
    tui = _tui(tmp_path)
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
    registry = ToolRegistry(policy)
    registry.register("Bash", "run", BashInput, tui.runtime.bash.run, lambda params: params.command)
    model_calls = {"count": 0}

    def model(messages, schemas):
        model_calls["count"] += 1
        if model_calls["count"] == 1:
            return ModelTurnResponse(tool_calls=[ToolCallRequest(
                call_id="long",
                tool_name="Bash",
                arguments={"command": command, "timeout": 30},
            )])
        return ModelTurnResponse(content="must not resume")

    loop = AgenticLoop(model_fn=model, registry=registry, bash_tool=tui.runtime.bash)
    tui.runtime.create_loop = lambda: loop
    trigger = threading.Event()
    reader = _KeyReader(key=key, trigger=trigger)
    tui._interrupt_reader_factory = lambda: reader
    outcome = []
    worker = threading.Thread(target=lambda: outcome.append(tui.run_loop("run long command")))
    worker.start()
    deadline = time.monotonic() + 5
    while not child_ready.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert child_ready.exists()
    trigger.set()
    worker.join(10)

    assert not worker.is_alive()
    assert outcome[0].status == "interrupted"
    assert outcome[0].stop_reason == "USER_INTERRUPT"
    assert model_calls["count"] == 1
    assert reader.closed is True
    time.sleep(2.2)
    assert not late_write.exists()


def test_interrupt_listener_failure_is_fail_safe(tmp_path):
    tui = _tui(tmp_path)
    tui._interrupt_reader_factory = lambda: (_ for _ in ()).throw(RuntimeError("no terminal"))

    class Loop:
        approval_callback = None

        def run(self, user_goal, initial_messages=None, cancel_event=None):
            return LoopRunResult(
                status="completed",
                final_message="done",
                turns_used=1,
                total_tokens=0,
                total_cost_usd=0,
            )

    tui.runtime.create_loop = lambda: Loop()
    assert tui.run_loop("work").status == "completed"


def test_interrupt_reader_error_does_not_cancel_clean_run(tmp_path):
    tui = _tui(tmp_path)
    reader = _KeyReader(error=RuntimeError("reader failed"))
    tui._interrupt_reader_factory = lambda: reader

    class Loop:
        approval_callback = None

        def run(self, user_goal, initial_messages=None, cancel_event=None):
            time.sleep(0.05)
            return LoopRunResult(
                status="completed",
                final_message="done",
                turns_used=1,
                total_tokens=0,
                total_cost_usd=0,
            )

    tui.runtime.create_loop = lambda: Loop()
    assert tui.run_loop("work").status == "completed"
    assert not tui.cancel_event.is_set()
    assert reader.closed is True


def test_sigint_handler_uses_same_cancellation_path(tmp_path):
    tui = _tui(tmp_path)
    cleanup = []
    cleaned = threading.Event()

    def on_cleanup():
        cleanup.append(True)
        cleaned.set()

    tui._active_loop = SimpleNamespace(_cleanup_on_interrupt=on_cleanup)

    tui._handle_sigint(2, None)

    assert tui.cancel_event.is_set()
    assert cleaned.wait(1)
    assert cleanup == [True]


def test_sigint_cleanup_waits_for_bash_lock_instead_of_deadlocking(tmp_path):
    tui = _tui(tmp_path)
    bash_lock = threading.Lock()
    cleanup_started = threading.Event()
    cleanup_finished = threading.Event()

    class Loop:
        def _cleanup_on_interrupt(self):
            cleanup_started.set()
            with bash_lock:
                cleanup_finished.set()

    tui._active_loop = Loop()
    bash_lock.acquire()
    try:
        tui._handle_sigint(2, None)
        assert cleanup_started.wait(1)
        assert not cleanup_finished.is_set()
    finally:
        bash_lock.release()

    assert cleanup_finished.wait(1)
    tui._interrupt_cleanup_thread.join(timeout=1)


def test_real_main_thread_sigint_terminates_foreground_process_tree(tmp_path):
    script = textwrap.dedent(r'''
        import pathlib
        import signal
        import subprocess
        import sys
        import threading
        import time

        from forge.cli.tui import ForgeInteractiveTUI
        from forge.orchestrator.loop import AgenticLoop, ModelTurnResponse
        from forge.policy.permissions import PermissionEngine, PermissionMode, PermissionRuleSet
        from forge.runtime import ForgeRuntime
        from forge.tools.bash_tool import BashInput
        from forge.tools.registry import ToolCallRequest, ToolRegistry

        workspace = pathlib.Path(sys.argv[1])
        child_ready = workspace / "child.ready"
        late_write = workspace / "orphan-write.txt"
        child_script = workspace / "child.py"
        child_script.write_text(
            "import pathlib, time\n"
            f"pathlib.Path({str(child_ready)!r}).write_text('ready')\n"
            "time.sleep(1.5)\n"
            f"pathlib.Path({str(late_write)!r}).write_text('orphan')\n",
            encoding="utf-8",
        )
        parent_script = workspace / "parent.py"
        parent_script.write_text(
            "import subprocess, time\n"
            f"subprocess.Popen([{sys.executable!r}, {str(child_script)!r}], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        command = subprocess.list2cmdline([sys.executable, str(parent_script)])
        runtime = ForgeRuntime(workspace_root=workspace, dry_run=True)
        tui = ForgeInteractiveTUI(runtime, dry_run=True)
        policy = PermissionEngine(
            mode=PermissionMode.ASK,
            project_rules=PermissionRuleSet(allow=["Bash"]),
            workspace_root=workspace,
            auto_load=False,
        )
        registry = ToolRegistry(policy)
        registry.register("Bash", "run", BashInput, runtime.bash.run, lambda params: params.command)
        calls = {"count": 0}

        def model(messages, schemas):
            calls["count"] += 1
            if calls["count"] == 1:
                return ModelTurnResponse(tool_calls=[ToolCallRequest(
                    call_id="long",
                    tool_name="Bash",
                    arguments={"command": command, "timeout": 30},
                )])
            return ModelTurnResponse(content="must not resume")

        loop = AgenticLoop(model_fn=model, registry=registry, bash_tool=runtime.bash)
        runtime.create_loop = lambda: loop

        def interrupt():
            deadline = time.monotonic() + 5
            while not child_ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            signal.raise_signal(signal.SIGINT)

        threading.Thread(target=interrupt, daemon=True).start()
        try:
            result = tui.run_loop("run long command")
        finally:
            runtime.bash.stop_all_jobs()
        assert result.status == "interrupted"
        assert result.stop_reason == "USER_INTERRUPT"
        assert calls["count"] == 1
        assert child_ready.exists()
        time.sleep(1.8)
        assert not late_write.exists()
        print("SIGINT_INTERRUPT_OK")
    ''')
    forge_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["FORGE_SANDBOX_BACKEND"] = "local"
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(forge_root / "src"), env.get("PYTHONPATH")])
    )
    popen_kwargs = {
        "cwd": str(forge_root),
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
    process = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], **popen_kwargs)
    try:
        stdout, stderr = process.communicate(timeout=20)
    except subprocess.TimeoutExpired as error:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
                check=False,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate(timeout=5)
        pytest.fail(
            "main-thread SIGINT regression timed out\n"
            f"stdout:\n{stdout or error.output}\nstderr:\n{stderr or error.stderr}"
        )

    assert process.returncode == 0, stdout + stderr
    assert "SIGINT_INTERRUPT_OK" in stdout
