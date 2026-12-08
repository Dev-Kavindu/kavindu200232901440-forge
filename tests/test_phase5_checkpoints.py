import base64
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from forge.orchestrator.loop import AgenticLoop, ModelTurnResponse
from forge.policy.permissions import PermissionEngine, PermissionMode, PermissionRuleSet
from forge.runtime import ForgeRuntime
from forge.state.checkpoints import CheckpointManager
from forge.tools.bash_tool import BashInput, BashJobStatusInput, PersistentBashTool
from forge.tools.registry import ToolCallRequest, ToolRegistry


def _python_command(source: str) -> str:
    encoded = base64.b64encode(source.encode("utf-8")).decode("ascii")
    bootstrap = f"import base64; exec(base64.b64decode('{encoded}').decode('utf-8'))"
    return subprocess.list2cmdline([sys.executable, "-c", bootstrap])


def _mutation_source(workspace: Path) -> str:
    return (
        "from pathlib import Path\n"
        "import os, sys\n"
        f"root = Path({str(workspace)!r})\n"
        "modified = root / 'modified.txt'\n"
        "previous = modified.stat()\n"
        "modified.write_text('two', encoding='utf-8')\n"
        "os.utime(modified, ns=(previous.st_atime_ns, previous.st_mtime_ns))\n"
        "(root / 'deleted.txt').unlink()\n"
        "(root / 'created.txt').write_text('created', encoding='utf-8')\n"
        "for directory in ('.venv', '.git', 'node_modules', '__pycache__'):\n"
        "    target = root / directory / 'ignored.txt'\n"
        "    target.parent.mkdir(parents=True, exist_ok=True)\n"
        "    target.write_text('ignored', encoding='utf-8')\n"
        "(root / '.env.local').write_text('PLACEHOLDER=not-a-real-secret', encoding='utf-8')\n"
        "(root / 'private.pem').write_text('not a real private key', encoding='utf-8')\n"
        "(root / 'large.bin').write_bytes(b'x' * 1_048_577)\n"
    )


def test_confined_bash_tracks_safe_created_modified_and_deleted_files(tmp_path: Path):
    (tmp_path / "modified.txt").write_text("one", encoding="utf-8")
    (tmp_path / "deleted.txt").write_text("delete me", encoding="utf-8")
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)

    result = bash.run(BashInput(command=_python_command(_mutation_source(tmp_path))))

    assert result.ok is True
    assert bash.take_workspace_changes() == ["created.txt", "deleted.txt", "modified.txt"]
    assert bash.take_workspace_changes() == []


def test_failed_bash_command_still_tracks_partial_side_effects(tmp_path: Path):
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    source = (
        "from pathlib import Path\n"
        "import sys\n"
        f"Path({str(tmp_path / 'partial.txt')!r}).write_text('partial', encoding='utf-8')\n"
        "sys.exit(7)\n"
    )

    result = bash.run(BashInput(command=_python_command(source)))

    assert result.ok is False
    assert result.error_code == "NON_ZERO_EXIT"
    assert bash.take_workspace_changes() == ["partial.txt"]


def test_unconfined_bash_does_not_scan_workspace(tmp_path: Path):
    bash = PersistentBashTool(tmp_path, confine_to_workspace=False)
    source = f"from pathlib import Path; Path({str(tmp_path / 'untracked.txt')!r}).write_text('x')"

    assert bash.run(BashInput(command=_python_command(source))).ok is True
    assert bash.take_workspace_changes() == []


def test_file_growing_beyond_scan_limit_is_not_checkpointed(tmp_path: Path):
    growing = tmp_path / "growing.bin"
    growing.write_bytes(b"small")
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    source = f"from pathlib import Path; Path({str(growing)!r}).write_bytes(b'x' * 1_048_577)"

    assert bash.run(BashInput(command=_python_command(source))).ok is True
    assert bash.take_workspace_changes() == []


def test_incomplete_bounded_scan_does_not_report_false_deletions(tmp_path: Path, monkeypatch):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    monkeypatch.setattr("forge.state.checkpoints._WORKSPACE_MAX_FILES", 2)
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    source = (
        "from pathlib import Path\n"
        f"root = Path({str(tmp_path)!r})\n"
        "(root / 'a.txt').write_text('changed', encoding='utf-8')\n"
        "(root / 'c.txt').write_text('new', encoding='utf-8')\n"
    )

    assert bash.run(BashInput(command=_python_command(source))).ok is True
    assert bash.take_workspace_changes() == []


def test_workspace_scan_skips_symlink_escapes(tmp_path: Path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    try:
        (workspace / "outside-link.txt").symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation is not permitted on this platform.")
    bash = PersistentBashTool(workspace, confine_to_workspace=True)
    source = f"from pathlib import Path; Path({str(workspace / 'safe.txt')!r}).write_text('safe')"

    assert bash.run(BashInput(command=_python_command(source))).ok is True
    assert bash.take_workspace_changes() == ["safe.txt"]
    assert outside.read_text(encoding="utf-8") == "outside"


def test_background_bash_changes_are_collected_when_job_completes(tmp_path: Path):
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    source = f"from pathlib import Path; Path({str(tmp_path / 'background.txt')!r}).write_text('done')"
    started = bash.run(BashInput(command=_python_command(source), background=True))
    assert started.ok is True
    job_id = started.output["job_id"]

    deadline = time.monotonic() + 5
    try:
        while time.monotonic() < deadline:
            status = bash.job_status(BashJobStatusInput(job_id=job_id))
            if status.output["status"] != "running":
                break
            time.sleep(0.02)
        assert status.output["status"] == "completed"
        assert bash.take_workspace_changes() == ["background.txt"]
    finally:
        bash.stop_all_jobs()


def test_loop_checkpoints_bash_mutations_for_rewind_and_resume(tmp_path: Path):
    modified = tmp_path / "modified.txt"
    deleted = tmp_path / "deleted.txt"
    created = tmp_path / "created.txt"
    modified.write_text("one", encoding="utf-8")
    deleted.write_text("delete me", encoding="utf-8")
    manager = CheckpointManager(tmp_path, session_id="bash-checkpoints")
    initial_messages = [{"role": "user", "content": "Start"}]
    manager.save_checkpoint(1, initial_messages, ["modified.txt", "deleted.txt"])

    policy = PermissionEngine(
        mode=PermissionMode.ACCEPT_EDITS,
        project_rules=PermissionRuleSet(allow=["Bash"]),
        workspace_root=tmp_path,
        auto_load=False,
    )
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True)
    registry = ToolRegistry(policy)
    registry.register("Bash", "run", BashInput, bash.run, lambda params: params.command)
    calls = {"count": 0}

    def model(messages, schemas):
        calls["count"] += 1
        if calls["count"] == 1:
            return ModelTurnResponse(tool_calls=[ToolCallRequest(
                call_id="mutate",
                tool_name="Bash",
                arguments={"command": _python_command(_mutation_source(tmp_path))},
            )])
        return ModelTurnResponse(content="Done")

    def checkpoint(messages, touched_files):
        manager.save_checkpoint(manager.current_turn + 1, messages, touched_files)

    result = AgenticLoop(
        model_fn=model,
        registry=registry,
        bash_tool=bash,
        checkpoint_callback=checkpoint,
    ).run("Mutate files through Bash")

    assert result.status == "completed"
    assert result.touched_files == ["created.txt", "deleted.txt", "modified.txt"]
    turn_two = json.loads((manager.turns_dir / "turn_2.json").read_text(encoding="utf-8"))
    assert set(turn_two["files"]) == {"created.txt", "deleted.txt", "modified.txt"}
    assert turn_two["files"]["deleted.txt"] is None

    manager.rewind(2)
    assert modified.read_text(encoding="utf-8") == "two"
    assert created.read_text(encoding="utf-8") == "created"
    assert not deleted.exists()

    manager.rewind(1)
    assert modified.read_text(encoding="utf-8") == "one"
    assert deleted.read_text(encoding="utf-8") == "delete me"
    assert not created.exists()
    assert manager.available_turns() == [1]

    modified.write_text("continued", encoding="utf-8")
    continued = tmp_path / "continued.txt"
    continued.write_text("new branch", encoding="utf-8")
    continuation_messages = [{"role": "assistant", "content": "Continued from turn 1"}]
    manager.save_checkpoint(
        manager.current_turn + 1,
        continuation_messages,
        ["modified.txt", "deleted.txt", "continued.txt"],
    )

    assert manager.available_turns() == [1, 2]
    resumed, state = CheckpointManager.resume(tmp_path, session_id="bash-checkpoints")
    assert state.current_turn == 2
    assert state.messages == continuation_messages
    assert state.tracked_files == ["continued.txt", "deleted.txt", "modified.txt"]
    assert modified.read_text(encoding="utf-8") == "continued"
    assert continued.read_text(encoding="utf-8") == "new branch"
    assert deleted.read_text(encoding="utf-8") == "delete me"
    assert not created.exists()
    assert resumed.current_turn == 2


def test_runtime_checkpoint_drains_direct_bash_mutations(tmp_path: Path):
    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)
    source = f"from pathlib import Path; Path({str(tmp_path / 'direct.txt')!r}).write_text('direct')"
    assert runtime.bash.run(BashInput(command=_python_command(source))).ok is True
    touched_files: list[str] = []

    runtime._save_loop_checkpoint([{"role": "user", "content": "Bash"}], touched_files)

    assert touched_files == ["direct.txt"]
    session = json.loads(runtime.checkpoints.session_file.read_text(encoding="utf-8"))
    assert session["tracked_files"] == ["direct.txt"]


def test_checkpoint_refuses_tracked_path_replaced_by_outside_symlink(tmp_path: Path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "app.py"
    target.write_text("safe", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("outside", encoding="utf-8")
    manager = CheckpointManager(workspace, session_id="symlink-check")
    manager.save_checkpoint(1, [], ["app.py"])
    target.unlink()
    try:
        target.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation is not permitted on this platform.")

    with pytest.raises(PermissionError, match="outside workspace"):
        manager.save_checkpoint(2, [], [])
    assert outside.read_text(encoding="utf-8") == "outside"
