import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from forge.orchestrator.loop import ModelTurnResponse
from forge.orchestrator.subagents import (
    SubagentScheduler,
    SubagentSpec,
    SubagentTask,
    ensure_default_subagents,
    load_subagents,
)
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.sandbox.worktrees import GitWorktreeManager, MergeResult, WorktreeInfo, _UnsafeMergeConflict
from forge.tools.registry import ToolRegistry


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _init_repo(repo: Path, files: dict[str, bytes] | None = None) -> None:
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "forge@example.com")
    _git(repo, "config", "user.name", "FORGE Test")
    for name, content in (files or {"shared.txt": b"base\n"}).items():
        (repo / name).write_bytes(content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "Initial commit")


def _commit(manager: GitWorktreeManager, info: WorktreeInfo, message: str) -> None:
    assert manager.commit_worktree(info, message) is True


def test_adjacent_nonoverlapping_conflict_is_resolved_deterministically(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo, {"shared.txt": b"start\nmiddle\nend\n"})
    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "worktrees")
    ours = manager.create_worktree("ours")
    theirs = manager.create_worktree("theirs")
    (ours.path / "shared.txt").write_text("start\nours\nend\n", encoding="utf-8")
    (theirs.path / "shared.txt").write_text("start\nmiddle\ntheirs\n", encoding="utf-8")
    _commit(manager, ours, "Change middle")
    _commit(manager, theirs, "Change end")

    try:
        assert manager.merge_worktree(ours).ok is True
        result = manager.merge_worktree(theirs)

        assert result.ok is True
        assert result.conflicts == []
        assert "trivial conflict" in result.message
        assert "non-overlapping" in result.details
        assert (repo / "shared.txt").read_text(encoding="utf-8") == "start\nours\ntheirs\n"
        assert _git(repo, "status", "--porcelain").stdout == ""
        assert len(_git(repo, "rev-list", "--parents", "-n", "1", "HEAD").stdout.split()) == 3
    finally:
        manager.cleanup_worktree(ours)
        manager.cleanup_worktree(theirs)


def test_genuine_overlapping_conflict_aborts_and_preserves_state(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "worktrees")
    ours = manager.create_worktree("ours")
    theirs = manager.create_worktree("theirs")
    (ours.path / "shared.txt").write_text("ours\n", encoding="utf-8")
    (theirs.path / "shared.txt").write_text("theirs\n", encoding="utf-8")
    _commit(manager, ours, "Ours")
    _commit(manager, theirs, "Theirs")

    try:
        assert manager.merge_worktree(ours).ok is True
        head_before = _git(repo, "rev-parse", "HEAD").stdout.strip()
        result = manager.merge_worktree(theirs)

        assert result.ok is False
        assert result.conflicts == ["shared.txt"]
        assert "overlapping" in result.details
        assert (repo / "shared.txt").read_text(encoding="utf-8") == "ours\n"
        assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head_before
        assert _git(repo, "status", "--porcelain").stdout == ""
        assert subprocess.run(
            ["git", "rev-parse", "--verify", "MERGE_HEAD"], cwd=repo, capture_output=True
        ).returncode != 0
        assert theirs.path.is_dir()
        assert (theirs.path / "shared.txt").read_text(encoding="utf-8") == "theirs\n"
        assert manager._active[theirs.task_id] == theirs
    finally:
        manager.cleanup_worktree(ours)
        manager.cleanup_worktree(theirs)


def test_one_ambiguous_file_prevents_partial_resolution_of_safe_file(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo, {
        "safe.txt": b"start\nmiddle\nend\n",
        "ambiguous.txt": b"base\n",
    })
    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "worktrees")
    ours = manager.create_worktree("ours")
    theirs = manager.create_worktree("theirs")
    (ours.path / "safe.txt").write_text("start\nours\nend\n", encoding="utf-8")
    (ours.path / "ambiguous.txt").write_text("ours\n", encoding="utf-8")
    (theirs.path / "safe.txt").write_text("start\nmiddle\ntheirs\n", encoding="utf-8")
    (theirs.path / "ambiguous.txt").write_text("theirs\n", encoding="utf-8")
    _commit(manager, ours, "Ours")
    _commit(manager, theirs, "Theirs")

    try:
        assert manager.merge_worktree(ours).ok is True
        result = manager.merge_worktree(theirs)

        assert result.ok is False
        assert set(result.conflicts) == {"ambiguous.txt", "safe.txt"}
        assert "ambiguous.txt" in result.details
        assert (repo / "safe.txt").read_text(encoding="utf-8") == "start\nours\nend\n"
        assert (repo / "ambiguous.txt").read_text(encoding="utf-8") == "ours\n"
        assert _git(repo, "status", "--porcelain").stdout == ""
    finally:
        manager.cleanup_worktree(ours)
        manager.cleanup_worktree(theirs)


def test_binary_conflict_is_not_auto_resolved(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo, {"binary.dat": b"base\x00value\n"})
    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "worktrees")
    ours = manager.create_worktree("ours")
    theirs = manager.create_worktree("theirs")
    (ours.path / "binary.dat").write_bytes(b"ours\x00value\n")
    (theirs.path / "binary.dat").write_bytes(b"theirs\x00value\n")
    _commit(manager, ours, "Ours")
    _commit(manager, theirs, "Theirs")

    try:
        assert manager.merge_worktree(ours).ok is True
        result = manager.merge_worktree(theirs)

        assert result.ok is False
        assert result.conflicts == ["binary.dat"]
        assert "binary conflict" in result.details
        assert (repo / "binary.dat").read_bytes() == b"ours\x00value\n"
        assert _git(repo, "status", "--porcelain").stdout == ""
    finally:
        manager.cleanup_worktree(ours)
        manager.cleanup_worktree(theirs)


def test_add_delete_conflict_is_not_auto_resolved(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "worktrees")
    ours = manager.create_worktree("ours")
    theirs = manager.create_worktree("theirs")
    (ours.path / "shared.txt").unlink()
    (theirs.path / "shared.txt").write_text("theirs\n", encoding="utf-8")
    _commit(manager, ours, "Delete")
    _commit(manager, theirs, "Modify")

    try:
        assert manager.merge_worktree(ours).ok is True
        result = manager.merge_worktree(theirs)

        assert result.ok is False
        assert result.conflicts == ["shared.txt"]
        assert "add/delete" in result.details
        assert not (repo / "shared.txt").exists()
        assert _git(repo, "status", "--porcelain").stdout == ""
    finally:
        manager.cleanup_worktree(ours)
        manager.cleanup_worktree(theirs)


def test_resolution_commit_failure_aborts_and_restores_workspace(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    _init_repo(repo, {"shared.txt": b"start\nmiddle\nend\n"})
    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "worktrees")
    ours = manager.create_worktree("ours")
    theirs = manager.create_worktree("theirs")
    (ours.path / "shared.txt").write_text("start\nours\nend\n", encoding="utf-8")
    (theirs.path / "shared.txt").write_text("start\nmiddle\ntheirs\n", encoding="utf-8")
    _commit(manager, ours, "Ours")
    _commit(manager, theirs, "Theirs")
    original_git = manager._git

    def fail_resolution_commit(args, cwd=None):
        if args == ["commit", "--no-edit"]:
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="commit hook failed")
        return original_git(args, cwd=cwd)

    monkeypatch.setattr(manager, "_git", fail_resolution_commit)
    try:
        assert manager.merge_worktree(ours).ok is True
        head_before = _git(repo, "rev-parse", "HEAD").stdout.strip()
        result = manager.merge_worktree(theirs)

        assert result.ok is False
        assert "could not commit" in result.details
        assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head_before
        assert (repo / "shared.txt").read_text(encoding="utf-8") == "start\nours\nend\n"
        assert _git(repo, "status", "--porcelain").stdout == ""
    finally:
        manager.cleanup_worktree(ours)
        manager.cleanup_worktree(theirs)


def test_pre_existing_user_merge_is_never_resolved_or_aborted(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "worktrees")
    worktree = manager.create_worktree("waiting")
    main_branch = _git(repo, "branch", "--show-current").stdout.strip()
    _git(repo, "checkout", "-b", "user-change")
    (repo / "shared.txt").write_text("user branch\n", encoding="utf-8")
    _git(repo, "commit", "-am", "User branch change")
    _git(repo, "checkout", main_branch)
    (repo / "shared.txt").write_text("main branch\n", encoding="utf-8")
    _git(repo, "commit", "-am", "Main branch change")
    user_merge = subprocess.run(
        ["git", "merge", "--no-ff", "-m", "User merge", "user-change"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert user_merge.returncode != 0

    try:
        head_before = _git(repo, "rev-parse", "HEAD").stdout.strip()
        merge_head_before = _git(repo, "rev-parse", "MERGE_HEAD").stdout.strip()
        markers_before = (repo / "shared.txt").read_bytes()

        result = manager.merge_worktree(worktree)

        assert result.ok is False
        assert result.conflicts == ["shared.txt"]
        assert "already has an unresolved merge" in result.message
        assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head_before
        assert _git(repo, "rev-parse", "MERGE_HEAD").stdout.strip() == merge_head_before
        assert (repo / "shared.txt").read_bytes() == markers_before
        assert worktree.path.is_dir()
    finally:
        subprocess.run(["git", "merge", "--abort"], cwd=repo, capture_output=True)
        manager.cleanup_worktree(worktree)


def test_non_conflict_merge_failure_does_not_claim_or_abort_a_merge(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "worktrees")
    head_before = _git(repo, "rev-parse", "HEAD").stdout.strip()

    result = manager.merge_worktree(WorktreeInfo(
        "missing", "forge/does-not-exist", tmp_path / "missing"
    ))

    assert result.ok is False
    assert result.conflicts == []
    assert "no conflict files" in result.message
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head_before
    assert _git(repo, "status", "--porcelain").stdout == ""
    assert subprocess.run(
        ["git", "rev-parse", "--verify", "MERGE_HEAD"], cwd=repo, capture_output=True
    ).returncode != 0


def test_malformed_markers_and_overlapping_hunks_fail_closed():
    malformed = b"<<<<<<< HEAD\nours\n||||||| base\nbase\n=======\ntheirs\n"
    with pytest.raises(_UnsafeMergeConflict, match="incomplete"):
        GitWorktreeManager._resolve_markers(malformed, b"ours\n", b"base\n", b"theirs\n")

    merged = (
        b"<<<<<<< HEAD\nours\n||||||| base\nbase\n"
        b"=======\ntheirs\n>>>>>>> branch\n"
    )
    with pytest.raises(_UnsafeMergeConflict, match="overlapping"):
        GitWorktreeManager._resolve_markers(merged, b"ours\n", b"base\n", b"theirs\n")


def test_subagent_conflict_stops_jobs_but_preserves_worktree(tmp_path: Path, monkeypatch):
    ensure_default_subagents(tmp_path / ".forge" / "agents")
    specs = load_subagents(tmp_path / ".forge" / "agents")
    info = WorktreeInfo("task", "forge/preserved", tmp_path / "worktree", task_id="task")

    class Manager:
        def create_worktree(self, agent_id, base_ref="HEAD"):
            return info

        def commit_worktree(self, info, message):
            return True

        def merge_worktree(self, info):
            return MergeResult(
                ok=False,
                branch_name=info.branch_name,
                conflicts=["shared.txt"],
                message="Semantic conflict",
                details="both sides changed overlapping content differently",
            )

        def cleanup_worktree(self, info, delete_branch=True):
            raise AssertionError("conflicted worktree must be preserved")

    bash = Mock()
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    monkeypatch.setattr(
        SubagentScheduler,
        "_build_worktree_registry",
        lambda self, spec, worktree_path, template: (registry, bash),
    )
    scheduler = SubagentScheduler(
        specs,
        lambda model: lambda messages, schemas: ModelTurnResponse(content="done"),
        lambda spec: registry,
        worktree_manager=Manager(),
    )

    result = scheduler.run_one(SubagentTask(agent_name="implementer", goal="Change shared file"))

    assert result.status == "conflict"
    assert result.escalation_required is True
    assert result.worktree_path == info.path
    bash.stop_all_jobs.assert_called_once_with()
