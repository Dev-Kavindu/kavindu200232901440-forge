import threading
from pathlib import Path
from forge.orchestrator.loop import AgenticLoop, LoopLimits, ModelTurnResponse
from forge.orchestrator.plan_mode import (
    ExecutionPlan,
    PlanAction,
    PlanModeController,
    PlanReviewResult,
    PlanStep,
)
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.tools.file_tools import FileToolSet, ReadInput
from forge.tools.registry import ToolCallRequest, ToolRegistry
from forge.tools.search_tools import SearchAndTodoToolSet


def test_agentic_loop_parallel_tools_and_completion(tmp_path: Path):
    (tmp_path / "f1.txt").write_text("one", encoding="utf-8")
    (tmp_path / "f2.txt").write_text("two", encoding="utf-8")

    file_tools = FileToolSet(tmp_path)
    policy = PermissionEngine(mode=PermissionMode.ASK)
    registry = ToolRegistry(policy)
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)

    turn_counter = {"n": 0}

    def fake_model(messages, schemas):
        turn_counter["n"] += 1
        if turn_counter["n"] == 1:
            return ModelTurnResponse(
                content="Reading both files in parallel.",
                tool_calls=[
                    ToolCallRequest(call_id="t1", tool_name="Read", arguments={"path": "f1.txt"}),
                    ToolCallRequest(call_id="t2", tool_name="Read", arguments={"path": "f2.txt"}),
                ],
                input_tokens=100,
                output_tokens=50,
                cost_usd=0.01,
            )
        return ModelTurnResponse(
            content="Both files read successfully.",
            input_tokens=150,
            output_tokens=40,
            cost_usd=0.01,
        )

    loop = AgenticLoop(model_fn=fake_model, registry=registry)
    result = loop.run("Read f1.txt and f2.txt")

    assert result.status == "completed"
    assert result.turns_used == 2
    assert result.total_tokens == 340
    assert result.final_message == "Both files read successfully."


def test_agentic_loop_enforces_cost_budget(tmp_path: Path):
    policy = PermissionEngine(mode=PermissionMode.ASK)
    registry = ToolRegistry(policy)

    def expensive_model(messages, schemas):
        return ModelTurnResponse(content="Expensive", input_tokens=50, output_tokens=50, cost_usd=0.75)

    loop = AgenticLoop(
        model_fn=expensive_model,
        registry=registry,
        limits=LoopLimits(max_turns=5, max_cost_usd=0.50),
    )
    result = loop.run("Do something")

    assert result.status == "limit_reached"
    assert result.stop_reason == "MAX_COST_EXCEEDED"


def test_agentic_loop_handles_esc_interrupt(tmp_path: Path):
    policy = PermissionEngine(mode=PermissionMode.ASK)
    registry = ToolRegistry(policy)
    cancel = threading.Event()
    cancel.set()

    def unused_model(messages, schemas):
        raise AssertionError("Model should not be called when already cancelled")

    loop = AgenticLoop(model_fn=unused_model, registry=registry)
    result = loop.run("Start task", cancel_event=cancel)

    assert result.status == "interrupted"
    assert result.stop_reason == "USER_INTERRUPT"


def test_plan_mode_approve_and_reject(tmp_path: Path):
    policy = PermissionEngine(mode=PermissionMode.ASK)
    todo_tools = SearchAndTodoToolSet(tmp_path)
    controller = PlanModeController(policy, todo_tools, execution_mode=PermissionMode.ACCEPT_EDITS)

    controller.enter_plan_mode()
    assert policy.mode == PermissionMode.PLAN

    plan = ExecutionPlan(
        goal="Migrate auth to JWT",
        summary="Replace session cookies with JWT tokens",
        steps=[
            PlanStep(id="1", description="Add JWT dependency"),
            PlanStep(id="2", description="Update login endpoint"),
        ],
    )

    # First test rejection keeps policy in PLAN mode
    rej = controller.submit_plan(plan, lambda p: PlanReviewResult(action=PlanAction.REJECT, reason="Not ready"))
    assert rej.action == PlanAction.REJECT
    assert policy.mode == PermissionMode.PLAN
    assert len(todo_tools.get_todos()) == 0

    # Approval converts plan to live todos and unlocks execution mode
    app = controller.submit_plan(plan, lambda p: PlanReviewResult(action=PlanAction.APPROVE))
    assert app.action == PlanAction.APPROVE
    assert policy.mode == PermissionMode.ACCEPT_EDITS
    assert len(todo_tools.get_todos()) == 2


def test_agentic_loop_normalizes_model_exception():
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))

    def broken_model(messages, schemas):
        raise RuntimeError("provider unavailable")

    loop = AgenticLoop(model_fn=broken_model, registry=registry)
    result = loop.run("Run provider")

    assert result.status == "runtime_error"
    assert result.stop_reason == "RUNTIME_ERROR"
    assert "provider unavailable" in result.final_message