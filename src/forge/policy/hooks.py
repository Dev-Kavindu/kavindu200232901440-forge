import json
import subprocess
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional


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

    def __init__(self, hooks: Optional[dict[HookEvent, list[str]]] = None, timeout: int = 15) -> None:
        self.hooks: dict[HookEvent, list[str]] = hooks or {}
        self.timeout = timeout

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
                proc = subprocess.run(
                    cmd,
                    input=stdin_json,
                    shell=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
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