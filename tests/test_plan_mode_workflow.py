import json
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from forge.cli.tui import ForgeInteractiveTUI
from forge.orchestrator.loop import LoopRunResult, ModelTurnResponse
from forge.orchestrator.model_router import ProviderConfig
from forge.orchestrator.plan_mode import PlanAction, PlanReviewResult
from forge.policy.permissions import Decision, PermissionMode
from forge.runtime import ForgeRuntime
from forge.tools.search_tools import TodoItem, TodoWriteInput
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


def test_rewind_restores_approved_plan_and_phase_todos(tmp_path: Path) -> None:
    tui, _ = make_plan_tui(tmp_path, [], lambda messages, schemas: ModelTurnResponse(content=""))
    runtime = tui.runtime
    plan = runtime.parse_execution_plan(json.dumps({
        "goal": "Improve authentication",
        "summary": "Inspect the login flow",
        "phases": [{
            "id": "1",
            "number": 1,
            "title": "Inspect",
            "steps": [{"id": "review", "description": "Review the login flow"}],
        }],
    }))
    turn_one_messages = [{"role": "user", "content": "Approve the plan"}]
    runtime.checkpoints.save_checkpoint(
        1,
        turn_one_messages,
        [],
        plan_state=runtime.plan_controller.checkpoint_state(),
    )
    runtime.submit_plan(
        plan,
        lambda _: PlanReviewResult(action=PlanAction.APPROVE),
    )

    runtime.plan_controller.set_phase_status("1", "completed")
    turn_two_messages = [*turn_one_messages, {"role": "assistant", "content": "Phase done"}]
    runtime._save_loop_checkpoint(turn_two_messages, [])

    tui.handle_slash_command("/rewind 1")

    assert runtime.checkpoints.current_turn == 1
    assert tui.messages == turn_one_messages
    assert runtime.plan_controller.active_plan is not None
    assert runtime.plan_controller.phase_status("1") == "pending"
    assert [todo.status for todo in runtime.search_tools.get_todos()] == ["pending"]
    saved_plan_state = json.loads(
        (runtime.checkpoints.session_dir / "plan.json").read_text(encoding="utf-8")
    )
    assert saved_plan_state["phase_statuses"] == {"1": "pending"}
    assert runtime.checkpoints.available_turns() == [1]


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


def test_runtime_parses_phased_json_with_number_ids_and_string_steps() -> None:
    content = json.dumps({
        "goal": "Improve authentication",
        "summary": "Inspect, implement, then verify",
        "phases": [
            {
                "number": 1,
                "title": "Inspect",
                "steps": ["Review the login flow", {"description": "Locate existing tests"}],
            },
            {
                "id": "2",
                "title": "Verify",
                "steps": [{"id": "tests", "task": "Run the authentication tests"}],
            },
        ],
    })

    plan = ForgeRuntime.parse_execution_plan(content)

    assert [phase.id for phase in plan.phases] == ["1", "2"]
    assert [phase.number for phase in plan.phases] == [1, 2]
    assert [phase.title for phase in plan.phases] == ["Inspect", "Verify"]
    assert [step.description for step in plan.phases[0].steps] == [
        "Review the login flow",
        "Locate existing tests",
    ]
    assert [step.id for step in plan.steps] == ["1.1", "1.2", "2.tests"]


def test_runtime_parses_markdown_phases_and_relaxed_json() -> None:
    markdown_plan = ForgeRuntime.parse_execution_plan(
        "```markdown\n"
        "Goal: Improve authentication\n"
        "Summary: Inspect, implement, and verify\n\n"
        "## Phase 1: Inspect\n"
        "- Review the login flow\n"
        "1. Locate tests\n\n"
        "2. **Phase 2 - Implement**\n"
        "* Prepare the implementation\n\n"
        "Phase 3: Verify\n"
        "* Run the authentication tests\n"
        "```"
    )
    relaxed_json = ForgeRuntime.parse_execution_plan(
        'Proposed plan:\n{"goal":"Improve auth","summary":"Verify",'
        '"phases":[{"number":1,"title":"Verify","steps":["Run tests",]},],}\n'
    )

    assert markdown_plan.goal == "Improve authentication"
    assert [phase.title for phase in markdown_plan.phases] == [
        "Inspect",
        "Implement",
        "Verify",
    ]
    assert [step.description for step in markdown_plan.phases[0].steps] == [
        "Review the login flow",
        "Locate tests",
    ]
    assert relaxed_json.phases[0].steps[0].description == "Run tests"


def test_runtime_splits_phase_labeled_json_steps_and_phase_entries() -> None:
    flat_steps = ForgeRuntime.parse_execution_plan(json.dumps({
        "goal": "Improve authentication",
        "summary": "Inspect, implement, verify",
        "steps": [
            {"id": "heading-1", "description": "Phase 1: Inspect"},
            {"id": "inspect", "description": "Review the login flow"},
            {"id": "heading-2", "description": "Phase 2: Implement"},
            {"id": "implement", "description": "Update token validation"},
            {"id": "heading-3", "description": "Phase 3: Verify"},
            {"id": "verify", "description": "Run the authentication tests"},
        ],
    }))
    collapsed_phases = ForgeRuntime.parse_execution_plan(json.dumps({
        "goal": "Improve authentication",
        "summary": "Inspect, implement, verify",
        "phases": [{
            "id": "1",
            "title": "Plan",
            "steps": [
                {
                    "id": "phase-1",
                    "title": "Inspect",
                    "description": "Review the login flow",
                },
                {
                    "id": "phase-2",
                    "title": "Implement",
                    "description": "Update token validation",
                },
                {
                    "id": "phase-3",
                    "title": "Verify",
                    "description": "Run the authentication tests",
                },
            ],
        }],
    }))

    for plan in (flat_steps, collapsed_phases):
        assert [phase.id for phase in plan.phases] == ["1", "2", "3"]
        assert [phase.title for phase in plan.phases] == ["Inspect", "Implement", "Verify"]
        assert [phase.steps[0].description for phase in plan.phases] == [
            "Review the login flow",
            "Update token validation",
            "Run the authentication tests",
        ]


def test_tui_executes_phases_in_order_and_persists_completion(tmp_path: Path) -> None:
    payload = {
        "goal": "Improve authentication",
        "summary": "Inspect and verify the authentication flow",
        "phases": [
            {"number": 1, "title": "Inspect", "steps": ["Review the login flow"]},
            {"number": 2, "title": "Verify", "steps": ["Run the authentication tests"]},
        ],
    }
    prompts: list[str] = []
    model_calls = 0

    def adapter(messages, schemas):
        nonlocal model_calls
        model_calls += 1
        if model_calls == 1:
            return ModelTurnResponse(content=json.dumps(payload))
        current_prompt = next(
            str(message.get("content") or "")
            for message in reversed(messages)
            if message.get("role") == "user"
        )
        if current_prompt not in prompts:
            prompts.append(current_prompt)
        if messages[-1].get("role") == "tool":
            return ModelTurnResponse(content="Implemented the requested phase.")
        phase_number = 1 if "Execute only Phase 1" in current_prompt else 2
        return ModelTurnResponse(
            tool_calls=[
                ToolCallRequest(
                    call_id=f"write-phase-{phase_number}",
                    tool_name="Write",
                    arguments={
                        "path": f"phase-{phase_number}.txt",
                        "content": f"Phase {phase_number} implementation\n",
                    },
                )
            ]
        )

    tui, output = make_plan_tui(
        tmp_path,
        [
            "/plan",
            "Improve authentication",
            "approve",
            "Execute Phase 1",
            "/phase 2",
            "/phase",
            "/exit",
        ],
        adapter,
        permission_mode=PermissionMode.ACCEPT_EDITS,
    )

    assert tui.run() == 0

    controller = tui.runtime.plan_controller
    assert controller.active_plan is not None
    assert controller.phase_statuses == {"1": "completed", "2": "completed"}
    assert "Phase 1: Inspect" in prompts[0]
    assert "Review the login flow" in prompts[0]
    assert "Do not produce another plan" in prompts[0]
    assert "Phase 2: Verify" in prompts[1]
    assert "Run the authentication tests" in prompts[1]
    assert (tmp_path / "phase-1.txt").read_text(encoding="utf-8") == "Phase 1 implementation\n"
    assert (tmp_path / "phase-2.txt").read_text(encoding="utf-8") == "Phase 2 implementation\n"
    assert all(todo.status == "completed" for todo in tui.runtime.search_tools.get_todos())
    assert "Plan Phase Status" in output.getvalue()
    assert "Inspect" in output.getvalue()
    assert "Verify" in output.getvalue()
    assert output.getvalue().count("completed") >= 2

    state_path = controller.state_path
    assert state_path is not None and state_path.is_file()
    controller.set_state_path(state_path)
    assert controller.active_plan is not None
    assert controller.phase_statuses == {"1": "completed", "2": "completed"}


@pytest.mark.parametrize("status", ["interrupted", "runtime_error", "limit_reached"])
def test_incomplete_phase_remains_in_progress_and_resumable(tmp_path: Path, status: str):
    tui, output = make_plan_tui(tmp_path, ["/exit"], lambda messages, schemas: ModelTurnResponse())
    plan = tui.runtime.parse_execution_plan(json.dumps({
        "goal": "Update authentication",
        "summary": "Implement the authentication update",
        "phases": [
            {"number": 1, "title": "Implement", "steps": ["Update token validation"]},
        ],
    }))
    tui.runtime.submit_plan(
        plan,
        lambda _: PlanReviewResult(action=PlanAction.APPROVE),
    )

    class InterruptedLoop:
        approval_callback = None

        def run(self, user_goal, initial_messages=None, cancel_event=None):
            return LoopRunResult(
                status=status,
                final_message="Execution did not complete.",
                turns_used=1,
                total_tokens=10,
                total_cost_usd=0.0,
                stop_reason=status.upper(),
                messages=[{"role": "user", "content": user_goal}],
            )

    tui.runtime.create_loop = lambda: InterruptedLoop()
    phase_prompt = tui.prepare_phase_execution("1")
    assert phase_prompt is not None
    result = tui.run_loop(phase_prompt)
    tui.finish_phase_execution(result.status)

    assert tui.runtime.plan_controller.phase_status("1") == "in_progress"
    saved = json.loads(tui.runtime.checkpoints.session_file.read_text(encoding="utf-8"))
    assert saved["plan_state"]["phase_statuses"]["1"] == "in_progress"
    assert saved["messages"][-1]["content"] == phase_prompt
    assert f"forge --resume {tui.runtime.session_id}" in output.getvalue()
    assert "run `/phase 1`" in output.getvalue()


def test_rejected_plan_clears_stale_todos(tmp_path: Path):
    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)
    runtime.search_tools.todo_write(
        TodoWriteInput(todos=[TodoItem(id="old", content="Old plan task")])
    )
    proposed = runtime.parse_execution_plan(json.dumps(plan_payload()))

    runtime.submit_plan(
        proposed,
        lambda _: PlanReviewResult(action=PlanAction.REJECT),
    )

    assert runtime.plan_controller.active_plan is None
    assert runtime.search_tools.get_todos() == []
    todo_file = tmp_path / "TODO.md"
    assert "forge:todos:start" not in todo_file.read_text(encoding="utf-8")
