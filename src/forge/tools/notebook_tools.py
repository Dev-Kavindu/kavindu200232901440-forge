import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

from forge.sandbox.container import EgressDenied, ExecutionSandbox, SandboxConfig
from forge.sandbox.e2b import E2BBackendError
from forge.workspace import RootKind, WorkspaceRegistry

from .base import StaleWriteTracker, ToolResult, atomic_write_text


class NotebookEditInput(BaseModel):
    path: str = Field(..., min_length=1, description="Path to a .ipynb notebook.")
    operation: Literal["replace", "insert", "delete"] = Field("replace", description="Cell operation to apply.")
    cell_index: int = Field(..., ge=0, description="Zero-based target cell index.")
    cell_type: Literal["code", "markdown"] = Field("code", description="Cell type for insert or replace.")
    source: str = Field("", description="Cell source for insert or replace.")


class NotebookExecuteInput(BaseModel):
    path: str = Field(..., min_length=1, description="Path to a .ipynb notebook.")
    timeout: int = Field(120, ge=1, le=300, description="Execution timeout in seconds.")
    stop_on_error: bool = Field(True, description="Stop after the first code-cell error.")


_NOTEBOOK_RUNNER = r'''
import contextlib
import io
import json
import sys
import traceback

notebook_path, stop_on_error = sys.argv[1], sys.argv[2] == "1"
with open(notebook_path, "r", encoding="utf-8") as handle:
    notebook = json.load(handle)
namespace = {"__name__": "__main__"}
results = []
status = "completed"
for index, cell in enumerate(notebook.get("cells", [])):
    if cell.get("cell_type") != "code":
        continue
    source = cell.get("source", "")
    if isinstance(source, list):
        source = "".join(source)
    stdout = io.StringIO()
    stderr = io.StringIO()
    error = None
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(compile(source, "<notebook cell %d>" % index, "exec"), namespace)
    except BaseException as exc:
        status = "error"
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc()[-8000:],
        }
    results.append({
        "cell_index": index,
        "execution_count": len(results) + 1,
        "status": "error" if error else "completed",
        "stdout": stdout.getvalue(),
        "stderr": stderr.getvalue(),
        "error": error,
    })
    if error and stop_on_error:
        break
print("FORGE_NOTEBOOK_RESULT:" + json.dumps({"status": status, "cells": results}))
'''

_RESULT_PREFIX = "FORGE_NOTEBOOK_RESULT:"


class NotebookToolSet:
    """Atomic notebook editing and isolated subprocess execution."""

    def __init__(
        self,
        workspace_root: Path,
        tracker: Optional[StaleWriteTracker] = None,
        on_change: Optional[Callable[[str], None]] = None,
        sandbox: Optional[ExecutionSandbox] = None,
        workspace_registry: Optional[WorkspaceRegistry] = None,
    ) -> None:
        self.workspace_registry = workspace_registry or WorkspaceRegistry(workspace_root)
        self.workspace_root = self.workspace_registry.primary.path
        self.tracker = tracker or StaleWriteTracker()
        self.on_change = on_change
        self.sandbox = sandbox or ExecutionSandbox(SandboxConfig(self.workspace_root))

    def _resolve_path(self, raw_path: str) -> Path:
        if os.name != "nt" and (PureWindowsPath(raw_path).drive or raw_path.startswith("\\")):
            raise PermissionError(f"Path is outside workspace: {raw_path}")
        resolved = self.workspace_registry.resolve_path(raw_path)
        if self.workspace_registry.root_for(resolved).kind != RootKind.PRIMARY:
            raise PermissionError(f"Notebook path is outside the primary workspace: {raw_path}")
        return resolved

    @staticmethod
    def _error(code: str, message: str, next_action: str) -> ToolResult:
        return ToolResult(ok=False, error_code=code, error_message=message, next_action=next_action)

    def _outside_workspace_result(self, raw_path: str) -> ToolResult:
        return self._error(
            "PATH_OUTSIDE_WORKSPACE",
            f"Refused path outside workspace: {raw_path}",
            "Use a notebook contained within the primary workspace root.",
        )

    def _validate_notebook_path(self, path: Path, raw_path: str) -> Optional[ToolResult]:
        if path.suffix.lower() != ".ipynb":
            return self._error("INVALID_NOTEBOOK", f"'{raw_path}' is not a .ipynb file.", "Provide a Jupyter notebook path.")
        if not path.is_file():
            return self._error("FILE_NOT_FOUND", f"Notebook not found: {raw_path}", "Use Glob to locate the notebook.")
        return None

    @staticmethod
    def _load_notebook(path: Path) -> dict[str, Any]:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
            raise ValueError("Notebook must contain a cells array.")
        if not all(isinstance(cell, dict) for cell in notebook["cells"]):
            raise ValueError("Every notebook cell must be an object.")
        return notebook

    @staticmethod
    def _cell_text(cell: dict[str, Any]) -> str:
        source = cell.get("source", "")
        return "".join(str(part) for part in source) if isinstance(source, list) else str(source)

    def edit(self, params: NotebookEditInput) -> ToolResult:
        try:
            path = self._resolve_path(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        except OSError as err:
            return self._error("FILE_READ_ERROR", f"Could not resolve notebook: {err}", "Check the path and retry.")

        path_error = self._validate_notebook_path(path, params.path)
        if path_error is not None:
            return path_error
        stale_error = self.tracker.verify_fresh(path)
        if stale_error is not None:
            return stale_error
        try:
            notebook = self._load_notebook(path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as err:
            return self._error("INVALID_NOTEBOOK", f"Could not parse notebook '{params.path}': {err}", "Fix the notebook JSON and retry.")

        cells = notebook["cells"]
        index = params.cell_index
        if params.operation == "insert":
            if index > len(cells):
                return self._error(
                    "INVALID_CELL_INDEX",
                    f"Insert index {index} is outside 0..{len(cells)}.",
                    "Choose an insertion index within the notebook cell range.",
                )
            cells.insert(index, {
                "cell_type": params.cell_type,
                "id": uuid.uuid4().hex[:8],
                "metadata": {},
                "source": params.source,
            })
            if params.cell_type == "code":
                cells[index].update({"execution_count": None, "outputs": []})
        else:
            if index >= len(cells):
                return self._error(
                    "INVALID_CELL_INDEX",
                    f"Cell index {index} is outside 0..{max(0, len(cells) - 1)}.",
                    "Read the notebook and choose an existing cell index.",
                )
            if params.operation == "delete":
                del cells[index]
            else:
                cell = cells[index]
                source_changed = self._cell_text(cell) != params.source
                cell["cell_type"] = params.cell_type
                cell["source"] = params.source
                if params.cell_type == "code":
                    cell["outputs"] = []
                    if source_changed:
                        cell["execution_count"] = None
                else:
                    cell.pop("outputs", None)
                    cell.pop("execution_count", None)

        try:
            atomic_write_text(path, json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
            self.tracker.record_read(path)
            if self.on_change is not None:
                self.on_change(path.relative_to(self.workspace_root).as_posix())
        except OSError as err:
            return self._error("NOTEBOOK_WRITE_ERROR", f"Could not write notebook: {err}", "Check permissions and retry.")
        return ToolResult(ok=True, output={
            "path": params.path,
            "operation": params.operation,
            "cell_index": index,
            "cell_count": len(cells),
        })

    @staticmethod
    def _popen_kwargs() -> dict[str, Any]:
        if os.name == "nt":
            return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        return {"start_new_session": True}

    @staticmethod
    def _terminate_process_tree(process: subprocess.Popen) -> None:
        if process.poll() is not None:
            return
        if getattr(process, "remote_process", False):
            process.kill()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
            )
        else:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                process.terminate()

    def execute(self, params: NotebookExecuteInput) -> ToolResult:
        try:
            path = self._resolve_path(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        except OSError as err:
            return self._error("FILE_READ_ERROR", f"Could not resolve notebook: {err}", "Check the path and retry.")
        path_error = self._validate_notebook_path(path, params.path)
        if path_error is not None:
            return path_error
        try:
            notebook = self._load_notebook(path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as err:
            return self._error("INVALID_NOTEBOOK", f"Could not parse notebook '{params.path}': {err}", "Fix the notebook JSON and retry.")

        code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
        self.sandbox.egress.reset_validated_targets()
        try:
            for cell in code_cells:
                self.sandbox.validate_source(self._cell_text(cell))
        except EgressDenied as err:
            return self._error(
                err.code,
                f"Notebook egress policy denied execution: {err}",
                "Remove network access or use an allowlisted public destination.",
            )

        python_executable = "python" if self.sandbox.is_container else sys.executable
        notebook_argument = (
            path.relative_to(self.workspace_root).as_posix()
            if self.sandbox.is_container
            else str(path)
        )
        e2b_options = {"validate": False, "reset_targets": False} if self.sandbox.backend == "e2b" else {}
        try:
            process = self.sandbox.popen(
                [python_executable, "-c", _NOTEBOOK_RUNNER, notebook_argument, "1" if params.stop_on_error else "0"],
                cwd=self.workspace_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                **e2b_options,
            )
        except (OSError, E2BBackendError) as err:
            return self._error("NOTEBOOK_EXECUTION_ERROR", f"Could not start notebook process: {err}", "Check the Python runtime and retry.")

        try:
            stdout, stderr = process.communicate(timeout=params.timeout)
        except subprocess.TimeoutExpired:
            self._terminate_process_tree(process)
            process.communicate()
            return self._error(
                "NOTEBOOK_EXECUTION_TIMEOUT",
                f"Notebook execution timed out after {params.timeout}s.",
                "Reduce the workload or increase the timeout within the allowed range.",
            )

        marker_index = stdout.rfind(_RESULT_PREFIX)
        if process.returncode != 0 or marker_index < 0:
            return self._error(
                "NOTEBOOK_EXECUTION_ERROR",
                f"Notebook process failed: {stderr.strip() or stdout.strip() or f'exit code {process.returncode}'}",
                "Inspect the notebook and runner error, then retry.",
            )
        try:
            payload = json.loads(stdout[marker_index + len(_RESULT_PREFIX):].strip())
        except json.JSONDecodeError as err:
            return self._error("NOTEBOOK_EXECUTION_ERROR", f"Invalid notebook runner output: {err}", "Retry execution.")

        cells = payload.get("cells", [])
        status = payload.get("status", "completed")
        output = {
            "path": params.path,
            "status": status,
            "total_code_cells": len(code_cells),
            "executed_code_cells": len(cells),
            "cells": cells,
        }
        if status != "completed":
            failed = next((cell for cell in cells if cell.get("status") == "error"), {})
            message = failed.get("error", {}).get("message", "A notebook cell failed.")
            return ToolResult(
                ok=False,
                output=output,
                error_code="NOTEBOOK_CELL_ERROR",
                error_message=f"Notebook cell {failed.get('cell_index', '?')} failed: {message}",
                next_action="Inspect the cell error and outputs, fix the notebook, and retry.",
            )
        return ToolResult(ok=True, output=output)
