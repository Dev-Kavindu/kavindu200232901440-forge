from pathlib import Path
from forge.tools.search_tools import (
    GlobInput,
    GrepInput,
    SearchAndTodoToolSet,
    TodoItem,
    TodoWriteInput,
)
from forge.context.todo_context import TodoContextSync
from forge.workspace import WorkspaceRegistry
from forge.workspace import WorkspaceRegistry


def test_glob_finds_nested_files_and_ignores_venv(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.py").write_text("x = 1\n", encoding="utf-8")

    tools = SearchAndTodoToolSet(tmp_path)
    res = tools.glob(GlobInput(pattern="**/*.py"))

    assert res.ok is True
    assert res.output["files"] == ["src/app.py"]


def test_grep_matches_pattern(tmp_path: Path):
    (tmp_path / "auth.py").write_text("def login():\n    return True\n", encoding="utf-8")
    (tmp_path / "utils.py").write_text("def helper():\n    return 42\n", encoding="utf-8")

    tools = SearchAndTodoToolSet(tmp_path)
    res = tools.grep(GrepInput(pattern=r"def\s+login"))

    assert res.ok is True
    assert res.output["count"] == 1
    assert "auth.py" in res.output["matches"][0]


def test_grep_returns_structured_error_on_invalid_regex(tmp_path: Path):
    tools = SearchAndTodoToolSet(tmp_path)
    res = tools.grep(GrepInput(pattern="[unclosed"))

    assert res.ok is False
    assert res.error_code == "INVALID_REGEX"
    assert res.next_action is not None


def test_todo_write_tracks_items(tmp_path: Path):
    tools = SearchAndTodoToolSet(tmp_path)
    res = tools.todo_write(
        TodoWriteInput(
            todos=[
                TodoItem(id="1", content="Explore codebase", status="completed"),
                TodoItem(id="2", content="Implement JWT auth", status="in_progress"),
            ]
        )
    )

    assert res.ok is True
    assert res.output["count"] == 2
    assert len(tools.get_todos()) == 2


def test_todo_store_persists_and_preserves_created_at(tmp_path: Path):
    tools = SearchAndTodoToolSet(tmp_path)
    tools.todo_write(TodoWriteInput(todos=[TodoItem(id="1", content="Build", status="pending")]))
    first = tools.get_todos()[0]

    tools.todo_write(TodoWriteInput(todos=[TodoItem(id="1", content="Build", status="completed")]))
    second = tools.get_todos()[0]
    assert second.created_at == first.created_at
    assert second.updated_at >= first.updated_at

    reloaded = SearchAndTodoToolSet(tmp_path)
    assert reloaded.get_todos()[0].status == "completed"


def test_todo_write_syncs_managed_todo_markdown_and_preserves_notes(tmp_path: Path):
    todo_file = tmp_path / "TODO.md"
    todo_file.write_text("# Project notes\nKeep the release checklist intact.\n", encoding="utf-8")
    sync = TodoContextSync(WorkspaceRegistry(tmp_path))
    tools = SearchAndTodoToolSet(tmp_path, todo_context_sync=sync.sync)

    tools.todo_write(
        TodoWriteInput(
            todos=[
                TodoItem(id="check-api", content="Check API contracts", status="in_progress"),
                TodoItem(id="run-tests", content="Run tests", status="completed"),
            ]
        )
    )

    rendered = todo_file.read_text(encoding="utf-8")
    assert "# Project notes" in rendered
    assert "Keep the release checklist intact." in rendered
    assert "- [ ] Check API contracts `check-api` (in_progress)" in rendered
    assert "- [x] Run tests `run-tests` (completed)" in rendered

    tools.todo_write(TodoWriteInput(todos=[]))
    cleared = todo_file.read_text(encoding="utf-8")
    assert "Keep the release checklist intact." in cleared
    assert "forge:todos:start" not in cleared


def test_search_tools_reject_paths_outside_workspace(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("secret = True\n", encoding="utf-8")
    tools = SearchAndTodoToolSet(workspace)

    for path in ("../outside.py", str(outside)):
        glob_result = tools.glob(GlobInput(pattern="*.py", path=path))
        grep_result = tools.grep(GrepInput(pattern="secret", path=path))
        assert glob_result.ok is False
        assert glob_result.error_code == "PATH_OUTSIDE_WORKSPACE"
        assert grep_result.ok is False
        assert grep_result.error_code == "PATH_OUTSIDE_WORKSPACE"


def test_glob_and_grep_exclude_reference_tree_and_symlink_alias(tmp_path: Path):
    workspace = tmp_path / "workspace"
    reference = workspace / "claude code" / "src new"
    reference.mkdir(parents=True)
    (workspace / "allowed.py").write_text("allowed_marker = True\n", encoding="utf-8")
    (reference / "reference.py").write_text("reference_marker = True\n", encoding="utf-8")
    alias = workspace / "reference-alias"
    try:
        alias.symlink_to(reference, target_is_directory=True)
    except OSError:
        alias = None

    tools = SearchAndTodoToolSet(workspace)
    glob_result = tools.glob(GlobInput(pattern="**/*.py"))
    grep_result = tools.grep(GrepInput(pattern="reference_marker|allowed_marker"))

    assert glob_result.ok is True
    assert glob_result.output["files"] == ["allowed.py"]
    assert grep_result.ok is True
    assert grep_result.output["count"] == 1
    assert "allowed_marker" in grep_result.output["matches"][0]
    if alias is not None:
        alias_result = tools.glob(GlobInput(pattern="*.py", path="reference-alias"))
        assert alias_result.ok is False
        assert alias_result.error_code == "PATH_OUTSIDE_WORKSPACE"


def test_search_can_read_explicit_additional_root(tmp_path: Path):
    workspace = tmp_path / "workspace"
    shared = tmp_path / "shared"
    workspace.mkdir()
    shared.mkdir()
    (shared / "shared.py").write_text("shared_marker = True\n", encoding="utf-8")
    registry = WorkspaceRegistry(workspace, additional_roots=[shared])
    tools = SearchAndTodoToolSet(workspace, workspace_registry=registry)

    result = tools.glob(GlobInput(pattern="*.py"))
    grep_result = tools.grep(GrepInput(pattern="shared_marker"))

    assert result.ok is True
    assert result.output["files"] == ["@additional-1/shared.py"]
    assert grep_result.ok is True
    assert grep_result.output["count"] == 1
    assert "shared_marker" in grep_result.output["matches"][0]