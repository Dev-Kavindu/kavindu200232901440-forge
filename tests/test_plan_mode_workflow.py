import json
from io import StringIO
from pathlib import Path

from rich.console import Console

from forge.cli.tui import ForgeInteractiveTUI
from forge.orchestrator.loop import ModelTurnResponse
from forge.orchestrator.model_router import ProviderConfig
from forge.policy.permissions import Decision, PermissionMode
from forge.runtime import ForgeRuntime
from forge.tools.registry import ToolCallRequest


class StubPromptSession:
    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)

    def prompt(self, message: str = "") -> str:
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


def plan_payload(step: str = "Inspect the authentication flow") -> dict:
    return {
        "goal": "Improve authentication",
        "summary": "Make focused authentication improvements",
        "steps": [
            {"id": "1", "description": step},
            {"id": "2", "description": "Run the authentication tests"},
        ],
    }


def make_plan_tui(
    tmp_path: Path,
    answers: list[str],
    adapter,
    permission_mode: PermissionMode = PermissionMode.ASK,
):
    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        permission_mode=permission_mode,
        providers={"mock": ProviderConfig(name="mock", model="offline", adapter=adapter)},
        dry_run=False,
    )
    output = StringIO()
    console = Console(file=output, force_terminal=False, color_system=None, width=100)
    tui = ForgeInteractiveTUI(
        runtime=runtime,
        console=console,
        prompt_session=StubPromptSession(answers),
    )
    return tui, output


def test_tui_plan_approve_creates_and_displays_live_todos(tmp_path: Path) -> None:
    payload = plan_payload()

    def adapter(messages, schemas):
        return ModelTurnResponse(content=json.dumps(payload))

    tui, output = make_plan_tui(tmp_path, ["/plan", "Improve authentication", "approve", "/exit"], adapter)

    assert tui.run() == 0

    assert tui.plan_mode is False
    assert tui.runtime.permissions.mode == PermissionMode.ASK
    assert tui.runtime.permissions.check("Edit", "auth.py").decision == Decision.ASK
    assert tui.runtime.plan_controller.active_plan is not None
    assert tui.runtime.plan_controller.active_plan.goal == payload["goal"]
    todos = tui.runtime.search_tools.get_todos()
    assert [todo.id for todo in todos] == ["1", "2"]
    assert [todo.content for todo in todos] == [step["description"] for step in payload["steps"]]
    assert all(todo.status == "pending" for todo in todos)
    assert (tmp_path / ".forge" / "todos.json").is_file()
    assert "Live Plan Todos" in output.getvalue()
    assert "Inspect the authentication flow" in output.getvalue()
    assert "Plan approved" in output.getvalue()


def test_tui_plan_edit_uses_edited_steps_and_restores_execution_mode(tmp_path: Path) -> None:
    original = plan_payload()
    edited = plan_payload("Review token validation")
    edited["summary"] = "Edited authentication plan"

    def adapter(messages, schemas):
        return ModelTurnResponse(content=json.dumps(original))

    tui, output = make_plan_tui(
        tmp_path,
        ["/plan", "Improve authentication", "edit", json.dumps(edited), "/exit"],
        adapter,
        permission_mode=PermissionMode.ACCEPT_EDITS,
    )

    assert tui.run() == 0

    assert tui.plan_mode is False
    assert tui.runtime.permissions.mode == PermissionMode.ACCEPT_EDITS
    assert tui.runtime.permissions.check("Edit", "auth.py").decision == Decision.ALLOW
    assert tui.runtime.plan_controller.active_plan is not None
    assert tui.runtime.plan_controller.active_plan.summary == "Edited authentication plan"
    todos = tui.runtime.search_tools.get_todos()
    assert todos[0].content == "Review token validation"
    assert "Plan edited" in output.getvalue()
    assert "Review token validation" in output.getvalue()


def test_tui_plan_reject_blocks_writes_and_todos_during_exploration(tmp_path: Path) -> None:
    payload = plan_payload()
    turn = {"count": 0}

    def adapter(messages, schemas):
        turn["count"] += 1
        if turn["count"] == 1:
            return ModelTurnResponse(
                content="Attempting changes before approval",
                tool_calls=[
                    ToolCallRequest(
                        call_id="blocked-write",
                        tool_name="Write",
                        arguments={"path": "should-not-exist.txt", "content": "blocked\n"},
                    ),
                    ToolCallRequest(
                        call_id="blocked-todo",
                        tool_name="TodoWrite",
                        arguments={
                            "todos": [
                                {"id": "blocked", "content": "Must not persist", "status": "pending"}
                            ]
                        },
                    ),
                ],
            )
        return ModelTurnResponse(content=json.dumps(payload))

    tui, output = make_plan_tui(tmp_path, ["/plan", "Improve authentication", "reject", "/exit"], adapter)

    assert tui.run() == 0

    assert turn["count"] == 2
    assert tui.plan_mode is True
    assert tui.runtime.permissions.mode == PermissionMode.PLAN
    assert tui.runtime.approval_callback is None
    assert tui.runtime.plan_controller.active_plan is None
    assert tui.runtime.search_tools.get_todos() == []
    assert not (tmp_path / "should-not-exist.txt").exists()
    assert not (tmp_path / ".forge" / "todos.json").exists()
    tool_messages = [message for message in tui.messages if message.get("role") == "tool"]
    assert len(tool_messages) == 2
    assert all("PERMISSION_DENIED" in message["content"] for message in tool_messages)
    assert "Plan rejected" in output.getvalue()


def test_tui_invalid_plan_response_keeps_session_read_only(tmp_path: Path) -> None:
    def adapter(messages, schemas):
        return ModelTurnResponse(content="I need more information before proposing a plan.")

    tui, output = make_plan_tui(tmp_path, ["/plan", "Explore authentication", "/exit"], adapter)

    assert tui.run() == 0

    assert tui.plan_mode is True
    assert tui.runtime.permissions.mode == PermissionMode.PLAN
    assert tui.runtime.search_tools.get_todos() == []
    assert "Plan Not Captured" in output.getvalue()


def test_runtime_parses_fenced_execution_plan() -> None:
    payload = plan_payload()
    content = "Proposed plan:\n```json\n" + json.dumps(payload) + "\n```"

    plan = ForgeRuntime.parse_execution_plan(content)

    assert plan.goal == payload["goal"]
    assert [step.id for step in plan.steps] == ["1", "2"]
