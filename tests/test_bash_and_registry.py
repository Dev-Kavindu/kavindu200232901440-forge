import threading
from pathlib import Path
from forge.policy.permissions import PermissionEngine, PermissionMode, PermissionRuleSet
from forge.tools.bash_tool import BashInput, PersistentBashTool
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

    # Timeout triggers structured error
    to_res = bash.run(BashInput(command="python -c \"import time; time.sleep(3)\"", timeout=1))
    assert to_res.ok is False
    assert to_res.error_code == "COMMAND_TIMEOUT"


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