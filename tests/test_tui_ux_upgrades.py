import io
import json
from pathlib import Path

from rich.console import Console

from forge.cli.tui import ForgeInteractiveTUI
from forge.orchestrator.loop import LoopRunResult
from forge.policy.permissions import PermissionMode
from forge.runtime import ForgeRuntime


class _StubPrompt:
    def __init__(self, answers: list[str]) -> None:
        self._answers = list(answers)

    def prompt(self, message: str = "") -> str:
        if not self._answers:
            raise EOFError
        return self._answers.pop(0)


def test_tui_renders_diff_preview_and_telemetry_footer(tmp_path: Path) -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)
    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)
    tui = ForgeInteractiveTUI(runtime=runtime, console=console, dry_run=True)

    result = LoopRunResult(
        status="completed",
        final_message="Updated greeting.",
        turns_used=2,
        total_tokens=1250,
        total_cost_usd=0.0042,
        touched_files=["app.py", "utils.py", "a.py", "b.py"],
        messages=[
            {"role": "user", "content": "Update greeting"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "Edit",
                        "arguments": {
                            "path": "app.py",
                            "old_text": "print('old')\n",
                            "new_text": "print('new')\n",
                        },
                    },
                    {
                        "id": "c2",
                        "name": "SymbolSearch",
                        "arguments": {"query": "greet", "mode": "definition"},
                    },
                ],
            },
            {
                "role": "tool",
                "name": "Edit",
                "content": json.dumps({"ok": True, "output": {"bytes_written": 14, "path": "app.py"}}),
            },
            {
                "role": "tool",
                "name": "Read",
                "content": json.dumps({"ok": True, "output": {"unchanged": True}}),
            },
            {
                "role": "tool",
                "name": "Bash",
                "content": "... [OUTPUT TRUNCATED: 9000 chars total. Full copy saved as artifact_id='abc123'] ...",
            },
        ],
    )

    tui.render_result(result)
    out = buf.getvalue()

    assert "Diff: app.py" in out
    assert "-print('old')" in out
    assert "+print('new')" in out
    assert "SymbolSearch(definition: greet)" in out
    assert "cached (unchanged)" in out
    assert "large output offloaded to artifact store" in out
    assert "2 turns" in out
    assert "1,250 tokens" in out
    assert "$0.0042" in out
    assert "modified: app.py, utils.py, a.py (+1)" in out


def test_tui_approval_callback_shows_reason_panel(tmp_path: Path) -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)
    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        permission_mode=PermissionMode.ACCEPT_EDITS,
        dry_run=True,
    )
    tui = ForgeInteractiveTUI(
        runtime=runtime,
        console=console,
        prompt_session=_StubPrompt(["y"]),
        dry_run=True,
    )

    approved = tui.approval_callback("Write", ".env", "Sensitive file '.env' requires explicit approval.")
    assert approved is True
    out = buf.getvalue()
    assert "Approval Required" in out
    assert "Sensitive file" in out