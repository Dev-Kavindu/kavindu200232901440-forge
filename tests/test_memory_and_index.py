import json
import time
import threading
import pytest
from pathlib import Path
from forge.memory.code_index import CodeIndex, SymbolSearchInput
from forge.memory.forge_md import ForgeMemoryManager
from forge.policy.permissions import PermissionMode
from forge.runtime import ForgeRuntime
from forge.tools.file_tools import EditInput, FileToolSet, MultiEditInput, ReadInput, WriteInput
from forge.tools.notebook_tools import NotebookEditInput, NotebookToolSet
from forge.tools.registry import ToolCallRequest
from forge.workspace import RootKind, WorkspaceRegistry, WorkspaceRoot


def test_forge_md_hierarchy_and_remember(tmp_path: Path):
    global_dir = tmp_path / "global_forge"
    repo_dir = tmp_path / "repo"
    sub_dir = repo_dir / "services" / "auth"
    sub_dir.mkdir(parents=True)

    mgr = ForgeMemoryManager(repo_root=repo_dir, global_dir=global_dir)
    mgr.remember("Always use Python 3.12+", scope="global")
    mgr.remember("Run pytest before committing", scope="repo")
    mgr.remember("Use RS256 for JWT signing", scope="subdir", subdir=Path("services/auth"))

    loaded = mgr.load_hierarchy(target_dir=sub_dir)
    assert "Always use Python 3.12+" in loaded
    assert "Run pytest before committing" in loaded
    assert "Use RS256 for JWT signing" in loaded
    assert loaded.index("Always use Python 3.12+") < loaded.index("Run pytest before committing")
    assert loaded.index("Run pytest before committing") < loaded.index("Use RS256 for JWT signing")


def test_code_index_definitions_references_and_incremental_update(tmp_path: Path):
    (tmp_path / "auth.py").write_text(
        "class AuthService:\n    def verify_token(self, token):\n        return True\n",
        encoding="utf-8",
    )
    (tmp_path / "api.py").write_text(
        "from auth import AuthService\n\ndef handle():\n    return AuthService().verify_token('abc')\n",
        encoding="utf-8",
    )

    idx = CodeIndex(tmp_path)
    assert idx.index_workspace() == 2

    start = time.perf_counter()
    defs = idx.find_definition("AuthService")
    refs = idx.find_references("AuthService")
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert elapsed_ms < 300.0
    assert len(defs) == 1
    assert defs[0].file == "auth.py"
    assert defs[0].kind == "class"
    assert any(r.file == "api.py" for r in refs)

    # Incremental update: unchanged file returns False
    assert idx.update_file("auth.py") is False

    # Modify auth.py -> re-indexes cleanly
    (tmp_path / "auth.py").write_text("def verify_jwt(token):\n    return True\n", encoding="utf-8")
    assert idx.update_file("auth.py") is True
    assert idx.find_definition("AuthService") == []
    assert len(idx.find_definition("verify_jwt")) == 1

    # Semantic search
    results = idx.semantic_search("verify jwt token")
    assert len(results) >= 1
    assert results[0][0] == "auth.py"


def test_memory_subdir_escape_is_blocked(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    manager = ForgeMemoryManager(repo_root=repo)

    with pytest.raises(ValueError, match="outside the repository"):
        manager.remember("Do not escape", scope="subdir", subdir=Path("../outside"))


def test_concurrent_memory_updates_are_all_persisted(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    manager = ForgeMemoryManager(repo_root=repo)
    threads = [
        threading.Thread(target=manager.remember, args=(f"note-{index}",))
        for index in range(5)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    content = (repo / "FORGE.md").read_text(encoding="utf-8")
    assert all(f"note-{index}" in content for index in range(5))


def test_code_index_supports_generic_source_languages(tmp_path: Path):
    (tmp_path / "main.ts").write_text("export function fetchUser() { return 1 }\n", encoding="utf-8")
    (tmp_path / "main.go").write_text("func loadUser() {}\n", encoding="utf-8")

    index = CodeIndex(tmp_path)
    assert index.index_workspace() == 2
    assert len(index.find_definition("fetchUser")) == 1
    assert len(index.find_definition("loadUser")) == 1


def test_code_index_rejects_paths_outside_workspace(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("def outside():\n    pass\n", encoding="utf-8")
    index = CodeIndex(workspace)

    with pytest.raises(PermissionError, match="outside workspace"):
        index.update_file("../outside.py")


def test_search_initializes_index_once_without_full_rescan(tmp_path: Path, monkeypatch):
    for number in range(25):
        (tmp_path / f"module_{number}.py").write_text(
            f"def helper_{number}():\n    return {number}\n", encoding="utf-8"
        )
    index = CodeIndex(tmp_path)
    original_index_workspace = index.index_workspace
    calls: list[int] = []

    def counted_index_workspace():
        calls.append(1)
        return original_index_workspace()

    monkeypatch.setattr(index, "index_workspace", counted_index_workspace)
    first = index.search_tool(SymbolSearchInput(query="helper_1"))
    assert first.ok is True
    assert first.output["count"] == 1
    assert calls == [1]

    def unexpected_rescan():
        raise AssertionError("search_tool must not rescan the workspace")

    monkeypatch.setattr(index, "index_workspace", unexpected_rescan)
    start = time.perf_counter()
    for _ in range(500):
        assert index.search_tool(SymbolSearchInput(query="missing_symbol")).ok is True
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert calls == [1]
    assert elapsed_ms < 300.0


def test_file_tool_mutations_incrementally_update_index(tmp_path: Path):
    index = CodeIndex(tmp_path)
    files = FileToolSet(tmp_path, on_change=index.update_file)
    assert index.index_workspace() == 0

    written = files.write(WriteInput(path="module.py", content="def old_name():\n    return 1\n"))
    assert written.ok is True
    assert [item.name for item in index.find_definition("old_name")] == ["old_name"]

    assert files.read(ReadInput(path="module.py")).ok is True
    edited = files.edit(EditInput(
        path="module.py",
        old_string="old_name",
        new_string="new_name",
    ))
    assert edited.ok is True
    assert index.find_definition("old_name") == []
    assert [item.name for item in index.find_definition("new_name")] == ["new_name"]

    assert files.read(ReadInput(path="module.py")).ok is True
    multi_edited = files.multi_edit(MultiEditInput(
        path="module.py",
        edits=[
            {"old_string": "new_name", "new_string": "final_name"},
            {"old_string": "return 1", "new_string": "return 2"},
        ],
    ))
    assert multi_edited.ok is True
    assert index.find_definition("new_name") == []
    assert [item.name for item in index.find_definition("final_name")] == ["final_name"]


def test_notebook_edit_incrementally_updates_semantic_index(tmp_path: Path):
    notebook_path = tmp_path / "analysis.ipynb"
    notebook_path.write_text(json.dumps({
        "cells": [{
            "cell_type": "code",
            "source": "old_notebook_token",
            "execution_count": None,
            "outputs": [],
        }]
    }), encoding="utf-8")
    index = CodeIndex(tmp_path)
    files = FileToolSet(tmp_path)
    notebooks = NotebookToolSet(tmp_path, tracker=files.tracker, on_change=index.update_file)
    assert index.index_workspace() == 1
    assert files.read(ReadInput(path="analysis.ipynb")).ok is True

    edited = notebooks.edit(NotebookEditInput(
        path="analysis.ipynb",
        operation="replace",
        cell_index=0,
        source="new_notebook_token",
    ))
    assert edited.ok is True
    assert index.semantic_search("new_notebook_token")[0][0] == "analysis.ipynb"
    assert index.semantic_search("old_notebook_token") == []


def test_explicit_reindex_prunes_deleted_files(tmp_path: Path):
    (tmp_path / "removed.py").write_text("def removed_symbol():\n    pass\n", encoding="utf-8")
    (tmp_path / "kept.py").write_text("def kept_symbol():\n    pass\n", encoding="utf-8")
    index = CodeIndex(tmp_path)
    assert index.index_workspace() == 2

    (tmp_path / "removed.py").unlink()
    assert index.index_workspace() == 1
    assert index.find_definition("removed_symbol") == []
    assert [item.name for item in index.find_definition("kept_symbol")] == ["kept_symbol"]
    assert "removed.py" not in index._file_hashes


def test_runtime_write_updates_existing_index_without_rescan(tmp_path: Path):
    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        permission_mode=PermissionMode.ACCEPT_EDITS,
        dry_run=True,
    )
    assert runtime.code_index.index_workspace() == 0
    result = runtime.registry.execute_parallel([
        ToolCallRequest(
            call_id="write-1",
            tool_name="Write",
            arguments={"path": "created.py", "content": "def created_symbol():\n    pass\n"},
        )
    ])["write-1"]

    assert result.ok is True
    assert [item.name for item in runtime.code_index.find_definition("created_symbol")] == [
        "created_symbol"
    ]


def test_code_index_and_file_reads_isolate_reference_and_read_only_roots(tmp_path: Path):
    workspace = tmp_path / "workspace"
    shared = tmp_path / "shared"
    reference = workspace / "claude code" / "src new"
    reference.mkdir(parents=True)
    shared.mkdir()
    (workspace / "allowed.py").write_text("def allowed_symbol():\n    pass\n", encoding="utf-8")
    (reference / "reference.py").write_text(
        "def reference_only_symbol():\n    pass\n", encoding="utf-8"
    )
    (shared / "shared.py").write_text("def shared_symbol():\n    pass\n", encoding="utf-8")
    registry = WorkspaceRegistry(workspace, additional_roots=[shared])

    index = CodeIndex(workspace, workspace_registry=registry)
    assert index.index_workspace() == 2
    assert len(index.find_definition("allowed_symbol")) == 1
    assert len(index.find_definition("shared_symbol")) == 1
    assert index.find_definition("reference_only_symbol") == []

    files = FileToolSet(workspace, workspace_registry=registry)
    assert files.read(ReadInput(path="@additional-1/shared.py")).ok is True
    rejected = files.write(WriteInput(path="@additional-1/new.py", content="write = True\n"))
    assert rejected.ok is False
    assert rejected.error_code == "READ_ONLY_WORKSPACE_ROOT"
    assert not (shared / "new.py").exists()


def test_explicitly_writable_additional_root_allows_file_tool_writes(tmp_path: Path):
    workspace = tmp_path / "workspace"
    shared = tmp_path / "shared"
    workspace.mkdir()
    shared.mkdir()
    root = WorkspaceRoot("shared", shared, RootKind.ADDITIONAL_WRITABLE)
    registry = WorkspaceRegistry(workspace, additional_roots=[root])
    files = FileToolSet(workspace, workspace_registry=registry)

    result = files.write(WriteInput(path="@shared/new.py", content="def new_symbol():\n    pass\n"))

    assert result.ok is True
    assert (shared / "new.py").is_file()