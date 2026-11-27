import subprocess
import threading
import time
from pathlib import Path
from forge.sandbox.worktrees import GitWorktreeManager, WorktreeInfo


def _init_temp_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "forge@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "FORGE Test"], cwd=repo_dir, check=True)
    (repo_dir / "shared.txt").write_text("base line\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=repo_dir, check=True, capture_output=True)


def test_parallel_worktrees_auto_merge_cleanly(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_temp_repo(repo)

    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "wts")
    wt1 = manager.create_worktree("impl_a")
    wt2 = manager.create_worktree("impl_b")

    # Two subagents edit different files in parallel
    (wt1.path / "module_a.py").write_text("A = 1\n", encoding="utf-8")
    (wt2.path / "module_b.py").write_text("B = 2\n", encoding="utf-8")

    assert manager.commit_worktree(wt1, "Add module_a") is True
    assert manager.commit_worktree(wt2, "Add module_b") is True

    res1 = manager.merge_worktree(wt1)
    res2 = manager.merge_worktree(wt2)

    assert res1.ok is True
    assert res2.ok is True
    assert (repo / "module_a.py").exists()
    assert (repo / "module_b.py").exists()

    manager.cleanup_worktree(wt1)
    manager.cleanup_worktree(wt2)
    assert not wt1.path.exists()
    assert not wt2.path.exists()


def test_parallel_worktrees_detect_merge_conflict(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_temp_repo(repo)

    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "wts")
    wt1 = manager.create_worktree("impl_1")
    wt2 = manager.create_worktree("impl_2")

    # Both subagents modify the same line in shared.txt
    (wt1.path / "shared.txt").write_text("change from agent 1\n", encoding="utf-8")
    (wt2.path / "shared.txt").write_text("change from agent 2\n", encoding="utf-8")

    manager.commit_worktree(wt1, "Agent 1 edit")
    manager.commit_worktree(wt2, "Agent 2 edit")

    assert manager.merge_worktree(wt1).ok is True
    conflict_res = manager.merge_worktree(wt2)

    assert conflict_res.ok is False
    assert "shared.txt" in conflict_res.conflicts

    manager.cleanup_worktree(wt1)
    manager.cleanup_worktree(wt2)


def test_merge_conflict_preserves_branch_and_worktree(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_temp_repo(repo)
    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "wts")
    first = manager.create_worktree("run-first")
    second = manager.create_worktree("run-second")

    (first.path / "shared.txt").write_text("first change\n", encoding="utf-8")
    (second.path / "shared.txt").write_text("second change\n", encoding="utf-8")
    assert manager.commit_worktree(first, "First change")
    assert manager.commit_worktree(second, "Second change")
    assert manager.merge_worktree(first).ok is True

    conflict = manager.merge_worktree(second)

    assert conflict.ok is False
    assert conflict.conflicts == ["shared.txt"]
    assert conflict.details
    assert (repo / "shared.txt").read_text(encoding="utf-8") == "first change\n"
    assert second.path.is_dir()
    assert (second.path / "shared.txt").read_text(encoding="utf-8") == "second change\n"
    assert manager._active[second.task_id] == second
    branch = subprocess.run(
        ["git", "branch", "--list", second.branch_name],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    assert second.branch_name in branch.stdout

    manager.cleanup_worktree(first)
    manager.cleanup_worktree(second)


def test_merge_operations_are_serialized(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_temp_repo(repo)
    manager = GitWorktreeManager(repo)
    active = {"count": 0, "maximum": 0}
    original_git = manager._git

    def serialized_git(args, cwd=None):
        if args and args[0] == "merge":
            active["count"] += 1
            active["maximum"] = max(active["maximum"], active["count"])
            time.sleep(0.02)
            active["count"] -= 1
            class Result:
                returncode = 0
                stdout = ""
                stderr = ""
            return Result()
        return original_git(args, cwd)

    manager._git = serialized_git
    info1 = WorktreeInfo("one", "forge/one", tmp_path / "one")
    info2 = WorktreeInfo("two", "forge/two", tmp_path / "two")
    threads = [
        threading.Thread(target=lambda i=info1: manager.merge_worktree(i)),
        threading.Thread(target=lambda i=info2: manager.merge_worktree(i)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert active["maximum"] == 1