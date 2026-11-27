import json
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from forge.sandbox.container import EgressDenied, ExecutionSandbox, SandboxConfig


class HookEvent(str, Enum):
    SESSION_START = "SessionStart"
    USER_PROMPT_SUBMIT = "UserPromptSubmit"
    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    STOP = "Stop"
    SUBAGENT_STOP = "SubagentStop"


@dataclass
class HookResult:
    blocked: bool
    exit_code: int
    stdout: str = ""
    feedback: str = ""


class HookRunner:
    """Executes user-configured lifecycle hooks with JSON on stdin (FR-11)."""

    def __init__(
        self,
        hooks: Optional[dict[HookEvent, list[str]]] = None,
        timeout: int = 15,
        cwd: Optional[Path | str] = None,
        sandbox: Optional[ExecutionSandbox] = None,
    ) -> None:
        self.hooks: dict[HookEvent, list[str]] = hooks or {}
        self.timeout = timeout
        self.cwd = Path(cwd).resolve() if cwd is not None else None
        self.sandbox = sandbox or ExecutionSandbox(SandboxConfig(self.cwd or Path.cwd()))

    def register(self, event: HookEvent, command: str) -> None:
        self.hooks.setdefault(event, []).append(command)

    def trigger(self, event: HookEvent, payload: dict[str, Any]) -> HookResult:
        """
        Run all hooks registered for `event`.
        Exit code 2 immediately blocks the action and returns stderr as model feedback.
        """
        commands = self.hooks.get(event, [])
        if not commands:
            return HookResult(blocked=False, exit_code=0)

        stdin_json = json.dumps({"event": event.value, "payload": payload}, ensure_ascii=False)
        outputs: list[str] = []

        for cmd in commands:
            try:
                self.sandbox.validate_command(cmd, cwd=self.cwd)
                proc = subprocess.run(
                    cmd,
                    input=stdin_json,
                    shell=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
                    cwd=str(self.cwd) if self.cwd is not None else None,
                )
            except EgressDenied as err:
                return HookResult(
                    blocked=True,
                    exit_code=1,
                    feedback=f"{err.code}: {err}",
                )
            except OSError as err:
                return HookResult(
                    blocked=True,
                    exit_code=1,
                    feedback=f"Could not execute {event.value} hook: {err}",
                )
            except subprocess.TimeoutExpired:
                return HookResult(
                    blocked=True,
                    exit_code=1,
                    feedback=f"{event.value} hook timed out after {self.timeout}s.",
                )
            if proc.returncode == 2:
                return HookResult(
                    blocked=True,
                    exit_code=2,
                    stdout=proc.stdout.strip(),
                    feedback=proc.stderr.strip() or f"Action blocked by {event.value} hook.",
                )
            if proc.stdout.strip():
                outputs.append(proc.stdout.strip())

        return HookResult(blocked=False, exit_code=0, stdout="\n".join(outputs))


def load_hook_runner(workspace_root: Path | str, timeout: int = 15) -> HookRunner:
    """Load project hooks, preferring .forge/hooks.json over settings.json."""
    workspace = Path(workspace_root).resolve()
    hooks_path = workspace / ".forge" / "hooks.json"
    settings_path = workspace / ".forge" / "settings.json"
    if hooks_path.is_file():
        source = hooks_path
    elif settings_path.is_file():
        source = settings_path
    else:
        return HookRunner(timeout=timeout, cwd=workspace)

    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise ValueError(f"Could not load hooks from '{source}': {err}") from err
    if not isinstance(payload, dict):
        raise ValueError(f"Hook configuration '{source}' must be a JSON object.")

    raw_hooks = payload.get("hooks", payload)
    if not isinstance(raw_hooks, dict):
        raise ValueError(f"The 'hooks' section in '{source}' must be a JSON object.")

    runner = HookRunner(timeout=timeout, cwd=workspace)
    for event in HookEvent:
        if event.value not in raw_hooks:
            continue
        commands = raw_hooks[event.value]
        if isinstance(commands, str):
            commands = [commands]
        if not isinstance(commands, list) or any(
            not isinstance(command, str) or not command.strip()
            for command in commands
        ):
            raise ValueError(
                f"Hooks for {event.value} in '{source}' must be a command or list of commands."
            )
        for command in commands:
            runner.register(event, command.strip())
    return runner