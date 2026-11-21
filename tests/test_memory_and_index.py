import time
import threading
import pytest
from pathlib import Path
from forge.memory.code_index import CodeIndex
from forge.memory.forge_md import ForgeMemoryManager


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