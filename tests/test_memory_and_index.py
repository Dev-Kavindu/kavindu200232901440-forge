import time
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