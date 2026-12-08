from pathlib import Path
import pytest
from forge.state.checkpoints import CheckpointManager, snapshot_workspace


def test_checkpoint_and_rewind_restores_files_and_conversation(tmp_path: Path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    store = tmp_path / "sessions"

    file_a = workspace / "app.py"
    file_a.write_text("version = 1\n", encoding="utf-8")

    mgr = CheckpointManager(workspace, session_id="sess_01", store_root=store)

    # Turn 1: app.py is at version 1
    msgs_t1 = [{"role": "user", "content": "Start"}]
    mgr.save_checkpoint(turn=1, messages=msgs_t1, touched_files=["app.py"])

    # Turn 2: app.py modified to version 2, new file extra.py created
    file_a.write_text("version = 2\n", encoding="utf-8")
    file_b = workspace / "extra.py"
    file_b.write_text("extra = True\n", encoding="utf-8")
    msgs_t2 = [*msgs_t1, {"role": "assistant", "content": "Updated app.py and added extra.py"}]
    mgr.save_checkpoint(turn=2, messages=msgs_t2, touched_files=["app.py", "extra.py"])

    # Rewind to Turn 1
    restored = mgr.rewind(target_turn=1)

    assert restored.current_turn == 1
    assert restored.messages == msgs_t1
    assert file_a.read_text(encoding="utf-8") == "version = 1\n"
    assert not file_b.exists()
    assert mgr.available_turns() == [1]


def test_rewind_prunes_future_checkpoints_and_allows_continuation(tmp_path: Path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    manager = CheckpointManager(workspace, session_id="branch-session")
    app = workspace / "app.py"

    messages = [{"role": "user", "content": "Start"}]
    app.write_text("version = 1\n", encoding="utf-8")
    manager.save_checkpoint(1, messages, ["app.py"])

    app.write_text("version = 2\n", encoding="utf-8")
    (workspace / "old-branch.py").write_text("old branch\n", encoding="utf-8")
    manager.save_checkpoint(2, [*messages, {"role": "assistant", "content": "Old turn 2"}],
                            ["app.py", "old-branch.py"])

    app.write_text("version = 3\n", encoding="utf-8")
    manager.save_checkpoint(3, [*messages, {"role": "assistant", "content": "Old turn 3"}],
                            ["app.py"])

    restored = manager.rewind(1)

    assert restored.current_turn == 1
    assert restored.messages == messages
    assert app.read_text(encoding="utf-8") == "version = 1\n"
    assert not (workspace / "old-branch.py").exists()
    assert manager.available_turns() == [1]

    app.write_text("continued branch\n", encoding="utf-8")
    branch_messages = [*messages, {"role": "assistant", "content": "New turn 2"}]
    manager.save_checkpoint(manager.current_turn + 1, branch_messages, ["app.py"])

    assert manager.available_turns() == [1, 2]
    assert not (manager.turns_dir / "turn_3.json").exists()
    resumed, state = CheckpointManager.resume(workspace, "branch-session")
    assert state.current_turn == 2
    assert state.messages == branch_messages
    assert (workspace / "app.py").read_text(encoding="utf-8") == "continued branch\n"
    assert resumed.available_turns() == [1, 2]


def test_crash_safe_resume_after_simulated_kill(tmp_path: Path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    store = tmp_path / "sessions"

    (workspace / "main.py").write_text("print('ok')\n", encoding="utf-8")

    mgr = CheckpointManager(workspace, session_id="sess_crash", store_root=store)
    msgs = [
        {"role": "user", "content": "Fix bug"},
        {"role": "assistant", "content": "Fixed main.py"},
    ]
    mgr.save_checkpoint(turn=3, messages=msgs, touched_files=["main.py"])

    # Simulate kill -9 by dropping the manager and leaving an uncheckpointed edit behind.
    del mgr
    (workspace / "main.py").write_text("print('uncheckpointed')\n", encoding="utf-8")

    resumed_mgr, state = CheckpointManager.resume(workspace, session_id="sess_crash", store_root=store)
    assert state.session_id == "sess_crash"
    assert state.current_turn == 3
    assert state.messages == msgs
    assert "main.py" in state.tracked_files
    assert (workspace / "main.py").read_text(encoding="utf-8") == "print('ok')\n"


@pytest.mark.parametrize(
    "session_id",
    ["", ".", "..", "../escape", "..\\escape", "/absolute", "C:\\escape"],
)
def test_checkpoint_rejects_unsafe_session_ids(tmp_path: Path, session_id: str) -> None:
    with pytest.raises(ValueError, match="Session ID"):
        CheckpointManager(tmp_path, session_id=session_id)


def test_checkpoint_rejects_path_outside_workspace(tmp_path: Path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    manager = CheckpointManager(workspace, session_id="unsafe")

    with pytest.raises(PermissionError, match="outside workspace"):
        manager.save_checkpoint(
            turn=1,
            messages=[{"role": "user", "content": "unsafe"}],
            touched_files=["../outside.py"],
        )


def test_checkpoint_snapshot_and_tracking_exclude_reference_tree(tmp_path: Path):
    workspace = tmp_path / "repo"
    reference = workspace / "claude code" / "src new"
    reference.mkdir(parents=True)
    (workspace / "allowed.py").write_text("safe = True\n", encoding="utf-8")
    (reference / "reference.py").write_text("reference = True\n", encoding="utf-8")
    alias = workspace / "reference-alias"
    try:
        alias.symlink_to(reference, target_is_directory=True)
    except OSError:
        alias = None

    snapshot = snapshot_workspace(workspace)
    assert snapshot is not None
    assert "allowed.py" in snapshot
    assert not any("src new" in path.casefold() for path in snapshot)
    assert "reference-alias" not in snapshot

    manager = CheckpointManager(workspace, session_id="reference-exclusion")
    with pytest.raises(PermissionError, match="outside workspace"):
        manager.save_checkpoint(1, [], ["claude code/src new/reference.py"])