import json
from pathlib import Path

import pytest

from forge.runtime import ForgeRuntime
from forge.tools.file_tools import FileToolSet, ReadInput
from forge.tools.notebook_tools import NotebookEditInput, NotebookExecuteInput, NotebookToolSet


def _write_notebook(path: Path, cells: list[dict]) -> None:
    path.write_text(json.dumps({
        "cells": cells,
        "metadata": {"kernelspec": {"name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }), encoding="utf-8")


def _notebook(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_notebook_edit_replace_insert_delete_with_shared_tracker(tmp_path: Path):
    path = tmp_path / "sample.ipynb"
    _write_notebook(path, [{
        "cell_type": "code",
        "source": ["print('old')\n"],
        "metadata": {},
        "execution_count": 1,
        "outputs": [{"output_type": "stream", "name": "stdout", "text": "old\n"}],
    }])
    file_tools = FileToolSet(tmp_path)
    tools = NotebookToolSet(tmp_path, tracker=file_tools.tracker)
    assert file_tools.read(ReadInput(path="sample.ipynb")).ok is True

    replaced = tools.edit(NotebookEditInput(path="sample.ipynb", cell_index=0, source="print('new')"))
    inserted = tools.edit(NotebookEditInput(
        path="sample.ipynb",
        operation="insert",
        cell_index=1,
        cell_type="markdown",
        source="# Notes",
    ))
    deleted = tools.edit(NotebookEditInput(path="sample.ipynb", operation="delete", cell_index=1))

    assert replaced.ok is True
    assert inserted.ok is True
    assert deleted.ok is True
    notebook = _notebook(path)
    assert len(notebook["cells"]) == 1
    assert notebook["cells"][0]["source"] == "print('new')"
    assert notebook["cells"][0]["outputs"] == []
    assert notebook["cells"][0]["execution_count"] is None
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"


def test_notebook_tool_rejects_reference_tree_path(tmp_path: Path):
    reference = tmp_path / "claude code" / "src new"
    reference.mkdir(parents=True)
    _write_notebook(reference / "reference.ipynb", [])
    tools = NotebookToolSet(tmp_path)

    with pytest.raises(PermissionError, match="outside approved"):
        tools._resolve_path("claude code/src new/reference.ipynb")


def test_notebook_edit_requires_read_and_detects_stale_write(tmp_path: Path):
    path = tmp_path / "sample.ipynb"
    _write_notebook(path, [{"cell_type": "markdown", "source": "original", "metadata": {}}])
    file_tools = FileToolSet(tmp_path)
    tools = NotebookToolSet(tmp_path, tracker=file_tools.tracker)
    params = NotebookEditInput(path="sample.ipynb", cell_index=0, cell_type="markdown", source="changed")

    unread = tools.edit(params)
    assert unread.ok is False
    assert unread.error_code == "UNREAD_FILE"

    assert file_tools.read(ReadInput(path="sample.ipynb")).ok is True
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    stale = tools.edit(params)
    assert stale.ok is False
    assert stale.error_code == "STALE_FILE"


def test_notebook_edit_rejects_escape_wrong_type_and_invalid_index_atomically(tmp_path: Path):
    path = tmp_path / "sample.ipynb"
    _write_notebook(path, [{"cell_type": "markdown", "source": "original", "metadata": {}}])
    original = path.read_bytes()
    file_tools = FileToolSet(tmp_path)
    tools = NotebookToolSet(tmp_path, tracker=file_tools.tracker)
    assert file_tools.read(ReadInput(path="sample.ipynb")).ok is True

    escaped = tools.edit(NotebookEditInput(path="../escape.ipynb", cell_index=0))
    wrong_type = tools.edit(NotebookEditInput(path="sample.txt", cell_index=0))
    invalid_index = tools.edit(NotebookEditInput(path="sample.ipynb", operation="delete", cell_index=9))

    assert escaped.error_code == "PATH_OUTSIDE_WORKSPACE"
    assert wrong_type.error_code == "INVALID_NOTEBOOK"
    assert invalid_index.error_code == "INVALID_CELL_INDEX"
    assert path.read_bytes() == original


def test_notebook_edit_rejects_invalid_json(tmp_path: Path):
    path = tmp_path / "broken.ipynb"
    path.write_text("{not json", encoding="utf-8")
    file_tools = FileToolSet(tmp_path)
    tools = NotebookToolSet(tmp_path, tracker=file_tools.tracker)
    assert file_tools.read(ReadInput(path="broken.ipynb")).error_code == "INVALID_NOTEBOOK"

    result = tools.edit(NotebookEditInput(path="broken.ipynb", cell_index=0))

    assert result.ok is False
    assert result.error_code == "INVALID_NOTEBOOK"


def test_notebook_execute_returns_cell_outputs_and_workspace_cwd(tmp_path: Path):
    path = tmp_path / "sample.ipynb"
    _write_notebook(path, [
        {"cell_type": "markdown", "source": "ignored", "metadata": {}},
        {"cell_type": "code", "source": "from pathlib import Path\nprint(Path.cwd())\nprint('hello')", "metadata": {}},
    ])

    result = NotebookToolSet(tmp_path).execute(NotebookExecuteInput(path="sample.ipynb", timeout=10))

    assert result.ok is True
    assert result.output["status"] == "completed"
    assert result.output["total_code_cells"] == 1
    assert result.output["executed_code_cells"] == 1
    cell = result.output["cells"][0]
    assert str(tmp_path.resolve()) in cell["stdout"]
    assert "hello" in cell["stdout"]
    assert cell["status"] == "completed"


def test_notebook_execute_reports_errors_and_honors_stop_on_error(tmp_path: Path):
    path = tmp_path / "sample.ipynb"
    _write_notebook(path, [
        {"cell_type": "code", "source": "raise ValueError('boom')", "metadata": {}},
        {"cell_type": "code", "source": "print('after')", "metadata": {}},
    ])
    tools = NotebookToolSet(tmp_path)

    stopped = tools.execute(NotebookExecuteInput(path="sample.ipynb", timeout=10))
    continued = tools.execute(NotebookExecuteInput(path="sample.ipynb", timeout=10, stop_on_error=False))

    assert stopped.ok is False
    assert stopped.error_code == "NOTEBOOK_CELL_ERROR"
    assert stopped.output["executed_code_cells"] == 1
    assert stopped.output["cells"][0]["error"]["type"] == "ValueError"
    assert continued.output["executed_code_cells"] == 2
    assert "after" in continued.output["cells"][1]["stdout"]


def test_notebook_execute_timeout_is_structured(tmp_path: Path):
    path = tmp_path / "slow.ipynb"
    _write_notebook(path, [{"cell_type": "code", "source": "import time\ntime.sleep(5)", "metadata": {}}])

    result = NotebookToolSet(tmp_path).execute(NotebookExecuteInput(path="slow.ipynb", timeout=1))

    assert result.ok is False
    assert result.error_code == "NOTEBOOK_EXECUTION_TIMEOUT"


def test_runtime_registers_notebook_tools(tmp_path: Path):
    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)

    names = {schema["name"] for schema in runtime.registry.schemas()}

    assert {"Read", "NotebookEdit", "NotebookExecute"}.issubset(names)
    assert runtime.notebook_tools.tracker is runtime.file_tools.tracker
