import os
import re
import subprocess
import signal
import threading
import uuid
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
from .base import ToolResult


class BashInput(BaseModel):
    command: str = Field(..., min_length=1, description="Shell command to execute.")
    timeout: int = Field(30, ge=1, le=300, description="Timeout in seconds.")
    background: bool = Field(False, description="Run command in background and return a job_id.")


class BackgroundJob:
    def __init__(self, job_id: str, command: str, process: subprocess.Popen) -> None:
        self.job_id = job_id
        self.command = command
        self.process = process


class PersistentBashTool:
    """Persistent shell session that preserves cwd and env, with timeouts and background jobs (FR-02)."""

    def __init__(self, workspace_root: Path) -> None:
        self.cwd = workspace_root.resolve()
        self.env = os.environ.copy()
        self._jobs: dict[str, BackgroundJob] = {}
        self._lock = threading.Lock()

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

    def _popen_kwargs(self) -> dict:
        if os.name == "nt":
            return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        return {"start_new_session": True}

    def _terminate_process_tree(self, proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=5,
            )
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                proc.terminate()

    def run(self, params: BashInput) -> ToolResult:
        with self._lock:
            state_res = self._apply_state_commands(params.command)
            if state_res is not None:
                return state_res

            if params.background:
                job_id = f"job_{uuid.uuid4().hex[:8]}"
                proc = subprocess.Popen(
                    params.command,
                    shell=True,
                    cwd=str(self.cwd),
                    env=self.env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **self._popen_kwargs(),
                )
                self._jobs[job_id] = BackgroundJob(job_id=job_id, command=params.command, process=proc)
                return ToolResult(
                    ok=True,
                    output={"job_id": job_id, "pid": proc.pid, "status": "running", "cwd": str(self.cwd)},
                )

            try:
                proc = subprocess.Popen(
                    params.command,
                    shell=True,
                    cwd=str(self.cwd),
                    env=self.env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **self._popen_kwargs(),
                )
                stdout, stderr = proc.communicate(timeout=params.timeout)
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
                    next_action=None if proc.returncode == 0 else "Inspect stderr/stdout and fix the command or code.",
                )
            except subprocess.TimeoutExpired as e:
                if "proc" in locals():
                    self._terminate_process_tree(proc)
                return ToolResult(
                    ok=False,
                    error_code="COMMAND_TIMEOUT",
                    error_message=f"Command timed out after {params.timeout}s: {params.command}",
                    next_action="Increase timeout, run with background=True, or optimize the command.",
                )

    def stop_all_jobs(self) -> None:
        """Terminate all running background jobs cleanly (used on Esc interrupt / shutdown)."""
        with self._lock:
            for job in self._jobs.values():
                if job.process.poll() is None:
                    self._terminate_process_tree(job.process)
            self._jobs.clear()