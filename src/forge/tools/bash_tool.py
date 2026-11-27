import codecs
import os
import re
import subprocess
import signal
import threading
import time
import uuid
from pathlib import Path
from typing import Literal, Optional
from pydantic import BaseModel, Field
from forge.policy.shell_ast import detect_shell, extract_shell_commands
from forge.sandbox.container import EgressDenied, ExecutionSandbox, SandboxConfig
from forge.sandbox.e2b import E2BBackendError
from forge.state.checkpoints import snapshot_workspace
from .base import ToolResult


LONG_RUNNING_COMMAND_TIMEOUT_SEC = 240
BASH_PACKAGE_MANAGER_GUIDANCE = (
    "Never chain package-manager commands (`npm install`, `npm ci`, `yarn`, `pnpm`, "
    "`pip install`, `uv sync`) with `&&`, `;`, or `|`—always run them as standalone single commands."
)


class BashInput(BaseModel):
    command: str = Field(
        ...,
        min_length=1,
        description=f"Shell command to execute. {BASH_PACKAGE_MANAGER_GUIDANCE}",
    )
    timeout: int = Field(30, ge=1, le=300, description="Timeout in seconds.")
    background: bool = Field(False, description="Run command in background and return a job_id.")


class BashJobStatusInput(BaseModel):
    job_id: str = Field(..., min_length=1, description="Background job identifier returned by Bash.")
    action: Literal["status", "stop"] = Field("status", description="Poll output/status or stop the job.")
    max_output_chars: int = Field(20_000, ge=1, le=200_000, description="Maximum characters returned per output stream.")


class BackgroundJob:
    def __init__(
        self,
        job_id: str,
        command: str,
        process: subprocess.Popen,
        workspace_before: Optional[dict[str, Optional[str]]] = None,
    ) -> None:
        self.job_id = job_id
        self.command = command
        self.process = process
        self.workspace_before = workspace_before
        self.stdout_chunks: list[str] = []
        self.stderr_chunks: list[str] = []
        self.stopped = False
        self._output_lock = threading.Lock()
        self._readers = [
            threading.Thread(target=self._read_stream, args=(process.stdout, self.stdout_chunks), daemon=True),
            threading.Thread(target=self._read_stream, args=(process.stderr, self.stderr_chunks), daemon=True),
        ]
        for reader in self._readers:
            reader.start()

    def _read_stream(self, stream, chunks: list[str]) -> None:
        if stream is None:
            return
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            while True:
                data = stream.read(4096)
                if not data:
                    break
                text = decoder.decode(data) if isinstance(data, bytes) else str(data)
                if text:
                    with self._output_lock:
                        chunks.append(text)
            tail = decoder.decode(b"", final=True)
            if tail:
                with self._output_lock:
                    chunks.append(tail)
        finally:
            stream.close()

    def output(self, max_chars: int) -> tuple[str, str, bool, bool]:
        with self._output_lock:
            stdout = "".join(self.stdout_chunks)
            stderr = "".join(self.stderr_chunks)
        return (
            stdout[-max_chars:],
            stderr[-max_chars:],
            len(stdout) > max_chars,
            len(stderr) > max_chars,
        )


class PersistentBashTool:
    """Persistent shell session that preserves cwd and env, with timeouts and background jobs (FR-02)."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        confine_to_workspace: bool = False,
        sandbox: Optional[ExecutionSandbox] = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.confine_to_workspace = confine_to_workspace
        self.sandbox = sandbox or ExecutionSandbox(
            SandboxConfig(self.workspace_root, confine_workspace=confine_to_workspace)
        )
        self.cwd = self.workspace_root
        self.env = os.environ.copy()
        self._jobs: dict[str, BackgroundJob] = {}
        self._active_processes: set[subprocess.Popen] = set()
        self._active_lock = threading.Lock()
        self._lock = threading.Lock()
        self._workspace_changes: set[str] = set()
        self._workspace_changes_lock = threading.Lock()

    def _apply_state_commands(self, command: str) -> Optional[ToolResult]:
        """Handle standalone `cd` and `export KEY=VAL` so state persists across OSes."""
        stripped = command.strip()

        # Handle simple `cd <dir>`
        if stripped == "cd" or stripped.startswith("cd "):
            target = stripped[2:].strip().strip("'\"")
            if not target:
                new_dir = Path.home()
            else:
                candidate = Path(target)
                new_dir = candidate.resolve() if candidate.is_absolute() else (self.cwd / candidate).resolve()

            if self.confine_to_workspace:
                try:
                    new_dir.relative_to(self.workspace_root)
                except ValueError:
                    return ToolResult(
                        ok=False,
                        error_code="PATH_OUTSIDE_WORKSPACE",
                        error_message=f"Directory is outside workspace: {target}",
                        next_action="Stay within the assigned workspace directory.",
                    )

            if not new_dir.is_dir():
                return ToolResult(
                    ok=False,
                    error_code="DIR_NOT_FOUND",
                    error_message=f"Directory does not exist: {target}",
                    next_action="Check the directory path with Glob or Bash('ls').",
                )
            self.cwd = new_dir
            return ToolResult(ok=True, output={"cwd": str(self.cwd), "stdout": "", "stderr": "", "exit_code": 0})

        # Handle simple `export KEY=VALUE`
        export_match = re.match(r"^export\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", stripped)
        if export_match:
            key = export_match.group(1)
            val = export_match.group(2).strip().strip("'\"")
            self.env[key] = val
            return ToolResult(ok=True, output={"cwd": str(self.cwd), "env_set": key, "exit_code": 0})

        if os.name == "nt":
            set_match = re.match(r"^set\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", stripped, re.I)
            if set_match:
                key = set_match.group(1)
                val = set_match.group(2).strip().strip("'\"")
                self.env[key] = val
                return ToolResult(ok=True, output={"cwd": str(self.cwd), "env_set": key, "exit_code": 0})

        return None

    @staticmethod
    def _is_long_running_command(command: str) -> bool:
        """Identify package, build, and test commands that need a larger timeout."""
        def tool_name(value: str) -> str:
            name = value.replace("\\", "/").rsplit("/", 1)[-1].lower()
            for suffix in (".exe", ".cmd", ".bat"):
                if name.endswith(suffix):
                    return name[: -len(suffix)]
            return name

        for parsed in extract_shell_commands(command, detect_shell()):
            words = [parsed.executable, *parsed.args]
            tool = tool_name(words[0])
            if tool in {"python", "python3", "py"} and len(words) >= 3 and words[1].lower() == "-m":
                words = words[2:]
                tool = tool_name(words[0])
            elif tool == "uv" and len(words) >= 3 and words[1].lower() == "run":
                words = words[2:]
                tool = tool_name(words[0])

            args = [arg.lower() for arg in words[1:]]
            if tool in {"npx", "pnpm", "yarn"} and args:
                return True
            if tool == "npm" and args and (args[0] in {"install", "ci"} or args[:2] == ["run", "build"]):
                return True
            if tool in {"pip", "pip3"} and args and args[0] == "install":
                return True
            if tool == "uv" and args and args[0] in {"sync", "pip"}:
                return True
            if tool in {"pytest", "py.test"}:
                return True
            if tool == "cargo" and args and args[0] == "build":
                return True
        return False

    @classmethod
    def _effective_timeout(cls, command: str, requested_timeout: int) -> int:
        if cls._is_long_running_command(command):
            return max(LONG_RUNNING_COMMAND_TIMEOUT_SEC, requested_timeout)
        return requested_timeout

    @staticmethod
    def _output_text(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    def _timeout_result(self, proc: subprocess.Popen, command: str, timeout: int) -> ToolResult:
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired as error:
            stdout, stderr = error.output, error.stderr
        return ToolResult(
            ok=False,
            error_code="COMMAND_TIMEOUT",
            error_message=f"Command timed out after {timeout}s: {command}",
            next_action="Inspect the captured stdout/stderr, increase timeout, or run with background=True.",
            output={
                "cwd": str(self.cwd),
                "exit_code": proc.poll(),
                "timeout_seconds": timeout,
                "stdout": self._output_text(stdout),
                "stderr": self._output_text(stderr),
            },
        )

    def _terminate_process_tree(self, proc: subprocess.Popen) -> None:
        """Terminate the whole process group, escalating to SIGKILL after a grace period."""
        if getattr(proc, "remote_process", False):
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            return
        if os.name == "nt":
            if proc.poll() is None:
                try:
                    result = subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        capture_output=True,
                        text=True,
                        timeout=5,
                        check=False,
                    )
                    if result.returncode != 0 and proc.poll() is None:
                        proc.kill()
                except (OSError, subprocess.TimeoutExpired):
                    if proc.poll() is None:
                        proc.kill()
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                if proc.poll() is None:
                    proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                if proc.poll() is None:
                    proc.kill()
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass

    def _workspace_snapshot(self) -> Optional[dict[str, Optional[str]]]:
        if not self.confine_to_workspace:
            return None
        return snapshot_workspace(self.workspace_root)

    def _record_workspace_changes(self, before: Optional[dict[str, Optional[str]]]) -> None:
        if before is None:
            return
        after = self._workspace_snapshot()
        if after is None:
            return
        changed: list[str] = []
        for rel in sorted(before.keys() | after.keys()):
            if rel not in after:
                if before.get(rel) is not None:
                    changed.append(rel)
            elif after[rel] is not None and before.get(rel) != after[rel]:
                changed.append(rel)
        if changed:
            with self._workspace_changes_lock:
                self._workspace_changes.update(changed)

    def take_workspace_changes(self) -> list[str]:
        """Drain bounded workspace mutations for the next checkpoint."""
        with self._lock:
            for job in self._jobs.values():
                if job.workspace_before is not None and job.process.poll() is not None:
                    self._record_workspace_changes(job.workspace_before)
                    job.workspace_before = None
        with self._workspace_changes_lock:
            changed = sorted(self._workspace_changes)
            self._workspace_changes.clear()
        return changed

    @staticmethod
    def _cancelled_result(command: str) -> ToolResult:
        return ToolResult(
            ok=False,
            error_code="CANCELLED",
            error_message=f"Command was cancelled and its process group was terminated: {command}",
            next_action="Wait for new instructions from the user.",
        )

    def run(
        self,
        params: BashInput,
        cancel_event: Optional[threading.Event] = None,
        *,
        approved: bool = False,
    ) -> ToolResult:
        if cancel_event and cancel_event.is_set():
            return self._cancelled_result(params.command)
        with self._lock:
            if self.confine_to_workspace:
                try:
                    self.cwd.resolve().relative_to(self.workspace_root)
                except ValueError:
                    return ToolResult(
                        ok=False,
                        error_code="PATH_OUTSIDE_WORKSPACE",
                        error_message=f"Shell directory is outside workspace: {self.cwd}",
                        next_action="Reset the shell to the assigned workspace directory.",
                    )
            state_res = self._apply_state_commands(params.command)
            if state_res is not None:
                return state_res
            try:
                self.sandbox.validate_command(params.command, cwd=self.cwd, approved=approved)
            except EgressDenied as err:
                return ToolResult(
                    ok=False,
                    error_code=err.code,
                    error_message=str(err),
                    next_action="Use an allowlisted public destination or choose an offline command.",
                )
            except E2BBackendError as err:
                return ToolResult(
                    ok=False,
                    error_code=err.code,
                    error_message=self.sandbox._sanitize_error(str(err)),
                    next_action="Configure E2B credentials/SDK or select an explicit fallback backend.",
                )

            if params.background:
                job_id = f"job_{uuid.uuid4().hex[:8]}"
                workspace_before = self._workspace_snapshot()
                try:
                    proc = self.sandbox.popen(
                        params.command,
                        shell=True,
                        cwd=self.cwd,
                        env=self.env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        bufsize=0,
                        approved=approved,
                    )
                except E2BBackendError as err:
                    return ToolResult(
                        ok=False,
                        error_code=err.code,
                        error_message=self.sandbox._sanitize_error(str(err)),
                        next_action="Configure E2B credentials/SDK or select an explicit fallback backend.",
                    )
                self._jobs[job_id] = BackgroundJob(
                    job_id=job_id,
                    command=params.command,
                    process=proc,
                    workspace_before=workspace_before,
                )
                if len(self._jobs) > 128:
                    completed = next((key for key, job in self._jobs.items() if key != job_id and job.process.poll() is not None), None)
                    if completed is not None:
                        completed_job = self._jobs.pop(completed)
                        self._record_workspace_changes(completed_job.workspace_before)
                        completed_job.workspace_before = None
                return ToolResult(
                    ok=True,
                    output={"job_id": job_id, "pid": proc.pid, "status": "running", "cwd": str(self.cwd)},
                )

            timeout = self._effective_timeout(params.command, params.timeout)
            proc: Optional[subprocess.Popen] = None
            workspace_before = self._workspace_snapshot()
            try:
                proc = self.sandbox.popen(
                    params.command,
                    shell=True,
                    cwd=self.cwd,
                    env=self.env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    approved=approved,
                )
                with self._active_lock:
                    self._active_processes.add(proc)
                deadline = time.monotonic() + timeout
                while True:
                    remaining = max(0.001, deadline - time.monotonic())
                    try:
                        stdout, stderr = proc.communicate(timeout=min(0.1, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        if cancel_event and cancel_event.is_set():
                            self._terminate_process_tree(proc)
                            try:
                                proc.communicate(timeout=5)
                            except subprocess.TimeoutExpired:
                                pass
                            return self._cancelled_result(params.command)
                        if time.monotonic() >= deadline:
                            self._terminate_process_tree(proc)
                            return self._timeout_result(proc, params.command, timeout)
                if cancel_event and cancel_event.is_set():
                    return self._cancelled_result(params.command)
                return ToolResult(
                    ok=proc.returncode == 0,
                    output={
                        "cwd": str(self.cwd),
                        "exit_code": proc.returncode,
                        "stdout": stdout,
                        "stderr": stderr,
                    },
                    error_code=None if proc.returncode == 0 else "NON_ZERO_EXIT",
                    error_message=None if proc.returncode == 0 else f"Command exited with code {proc.returncode}.",
                    next_action=None if proc.returncode == 0 else (
                        "Diagnose build/type errors from stdout/stderr, use Read offset/limit for the referenced lines, "
                        "apply targeted Edit changes, and rerun the command."
                    ),
                )
            except E2BBackendError as err:
                return ToolResult(
                    ok=False,
                    error_code=err.code,
                    error_message=self.sandbox._sanitize_error(str(err)),
                    next_action="Configure E2B credentials/SDK or select an explicit fallback backend.",
                )
            finally:
                self._record_workspace_changes(workspace_before)
                if proc is not None:
                    with self._active_lock:
                        self._active_processes.discard(proc)

    def job_status(self, params: BashJobStatusInput) -> ToolResult:
        with self._lock:
            job = self._jobs.get(params.job_id)
            if job is None:
                return ToolResult(
                    ok=False,
                    error_code="JOB_NOT_FOUND",
                    error_message=f"Background job '{params.job_id}' was not found.",
                    next_action="Use the job_id returned by a Bash(background=true) call.",
                )
            if params.action == "stop":
                if job.process.poll() is None:
                    self._terminate_process_tree(job.process)
                    job.stopped = True
                try:
                    job.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            return_code = job.process.poll()
            if return_code is not None:
                self._record_workspace_changes(job.workspace_before)
                job.workspace_before = None
                for reader in job._readers:
                    reader.join(timeout=0.2)
            stdout, stderr, stdout_truncated, stderr_truncated = job.output(params.max_output_chars)
            if job.stopped:
                status = "stopped"
            elif return_code is None:
                status = "running"
            else:
                status = "completed" if return_code == 0 else "failed"
            return ToolResult(
                ok=True,
                output={
                    "job_id": job.job_id,
                    "pid": job.process.pid,
                    "command": job.command,
                    "status": status,
                    "exit_code": return_code,
                    "stdout": stdout,
                    "stderr": stderr,
                    "stdout_truncated": stdout_truncated,
                    "stderr_truncated": stderr_truncated,
                },
            )

    def stop_all_jobs(self) -> None:
        """Terminate active foreground commands and all background jobs cleanly."""
        with self._active_lock:
            active = list(self._active_processes)
        for proc in active:
            self._terminate_process_tree(proc)
        with self._lock:
            for job in self._jobs.values():
                if job.process.poll() is None:
                    self._terminate_process_tree(job.process)
                    job.stopped = True
                self._record_workspace_changes(job.workspace_before)
                job.workspace_before = None
            self._jobs.clear()