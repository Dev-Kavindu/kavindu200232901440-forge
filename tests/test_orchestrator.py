import threading
from pathlib import Path

import pytest
from forge.context.engine import ArtifactToolSet, ReadArtifactInput, ToolOutputStore
from forge.orchestrator.loop import AgenticLoop, LoopLimits, ModelTurnResponse
from forge.tools.base import ToolResult
from forge.tools.bash_tool import BashInput
from forge.orchestrator.plan_mode import (
    ExecutionPlan,
    PlanAction,
    PlanModeController,
    PlanReviewResult,
    PlanStep,
)
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.tools.file_tools import EditInput, FileToolSet, ReadInput, WriteInput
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

    loop = AgenticLoop(
        model_fn=unused_model,
        registry=registry,
        session_id="interrupt-session",
    )
    result = loop.run("Start task", cancel_event=cancel)

    assert result.status == "interrupted"
    assert result.stop_reason == "USER_INTERRUPT"
    assert "forge --resume interrupt-session" in result.final_message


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


def test_agentic_loop_stops_repeated_identical_reads(tmp_path: Path):
    target = tmp_path / "large.tsx"
    target.write_text("\n".join(f"const line{i} = {i};" for i in range(200)), encoding="utf-8")

    file_tools = FileToolSet(tmp_path)
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS))
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)
    calls = {"n": 0}

    def fake_model(messages, schemas):
        calls["n"] += 1
        return ModelTurnResponse(
            content="Reading the same file again.",
            tool_calls=[
                ToolCallRequest(
                    call_id=f"read-{calls['n']}",
                    tool_name="Read",
                    arguments={
                        "path": "large.tsx",
                        "force_refresh": calls["n"] % 2 == 0,
                    },
                )
            ],
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.001,
        )

    loop = AgenticLoop(
        model_fn=fake_model,
        registry=registry,
        limits=LoopLimits(max_turns=10, max_repeated_reads=3),
    )
    result = loop.run("Inspect the large file")

    assert calls["n"] == 3
    assert result.status == "limit_reached"
    assert result.stop_reason == "NO_PROGRESS"
    assert "repeated reads" in result.final_message
    assert "large.tsx" in result.final_message
    assert "MAX_TOKENS_EXCEEDED" not in result.final_message


def test_agentic_loop_stops_near_identical_reads_across_noop_bash(tmp_path: Path):
    target = tmp_path / "sample.txt"
    target.write_text("\n".join(f"line {index}" for index in range(1, 101)), encoding="utf-8")

    file_tools = FileToolSet(tmp_path)
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)
    registry.register(
        "Bash",
        "Run command",
        BashInput,
        lambda params: ToolResult(ok=True, output={"exit_code": 0}),
        lambda p: p.command,
    )
    read_calls = [
        ToolCallRequest(
            call_id="read-1",
            tool_name="Read",
            arguments={"path": "sample.txt", "start_line": 1, "end_line": 20},
        ),
        ToolCallRequest(
            call_id="read-2",
            tool_name="Read",
            arguments={"path": "./sample.txt", "offset": 1, "limit": 20},
        ),
        ToolCallRequest(
            call_id="read-3",
            tool_name="Read",
            arguments={"path": "sample.txt", "start_line": 1, "end_line": 19},
        ),
    ]
    responses = [
        [read_calls[0]],
        [
            ToolCallRequest(
                call_id="bash-1",
                tool_name="Bash",
                arguments={"command": "echo inspected"},
            ),
            read_calls[1],
        ],
        [read_calls[2]],
    ]
    calls = {"count": 0}
    guidance_seen: list[bool] = []

    def fake_model(messages, schemas):
        calls["count"] += 1
        guidance_seen.append(any(
            message.get("role") == "system"
            and "FORGE loop guidance" in str(message.get("content", ""))
            for message in messages
        ))
        return ModelTurnResponse(
            content="Inspecting the file again.",
            tool_calls=responses[calls["count"] - 1],
            input_tokens=1_000,
            output_tokens=100,
        )

    loop = AgenticLoop(
        model_fn=fake_model,
        registry=registry,
        limits=LoopLimits(
            max_turns=10,
            max_tokens=5_000,
            max_repeated_reads=3,
            read_nudge_threshold=2,
            max_no_progress_turns=10,
        ),
        approval_callback=lambda *args: True,
    )
    result = loop.run("Inspect and edit the file")

    assert calls["count"] == 3
    assert guidance_seen == [False, False, True]
    assert result.status == "limit_reached"
    assert result.stop_reason == "NO_PROGRESS"
    assert "overlapping" in result.final_message
    assert result.total_tokens < 5_000
    assert "MAX_TOKENS_EXCEEDED" not in result.final_message


def test_agentic_loop_allows_distinct_file_read_ranges(tmp_path: Path):
    (tmp_path / "sample.txt").write_text(
        "\n".join(f"line {index}" for index in range(1, 101)),
        encoding="utf-8",
    )
    file_tools = FileToolSet(tmp_path)
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS))
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)
    responses = [
        ModelTurnResponse(
            tool_calls=[ToolCallRequest(
                call_id="read-first",
                tool_name="Read",
                arguments={"path": "sample.txt", "start_line": 1, "end_line": 20},
            )],
        ),
        ModelTurnResponse(
            tool_calls=[ToolCallRequest(
                call_id="read-next",
                tool_name="Read",
                arguments={"path": "sample.txt", "start_line": 21, "end_line": 40},
            )],
        ),
        ModelTurnResponse(content="Done."),
    ]
    result = AgenticLoop(
        model_fn=lambda messages, schemas: responses.pop(0),
        registry=registry,
        limits=LoopLimits(max_turns=5, max_repeated_reads=2),
    ).run("Inspect separate sections")

    assert result.status == "completed"
    assert result.turns_used == 3


def test_agentic_loop_groups_near_identical_artifact_reads_across_tools(tmp_path: Path):
    store = ToolOutputStore(store_dir=tmp_path / "artifacts", max_chars=80)
    _, artifact_id = store.process_output("\n".join(f"line {index}" for index in range(1, 101)))
    assert artifact_id is not None
    artifact_tools = ArtifactToolSet(store)
    file_tools = FileToolSet(tmp_path, artifact_reader=artifact_tools.read)
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS))
    registry.register(
        "ReadArtifact",
        "Read artifact",
        ReadArtifactInput,
        artifact_tools.read,
        lambda params: params.artifact_id,
    )
    registry.register(
        "Read",
        "Read file or artifact",
        ReadInput,
        file_tools.read,
        lambda params: params.path or params.artifact_id or "",
    )
    responses = [
        [ToolCallRequest(
            call_id="artifact-1",
            tool_name="ReadArtifact",
            arguments={"artifact_id": artifact_id, "start_line": 1, "end_line": 20},
        )],
        [ToolCallRequest(
            call_id="artifact-2",
            tool_name="Read",
            arguments={"artifact_id": f"{artifact_id}.txt", "offset": 1, "limit": 20},
        )],
        [ToolCallRequest(
            call_id="artifact-3",
            tool_name="ReadArtifact",
            arguments={"artifact_id": artifact_id, "start_line": 1, "end_line": 19},
        )],
    ]
    calls = {"count": 0}

    def fake_model(messages, schemas):
        calls["count"] += 1
        return ModelTurnResponse(tool_calls=responses[calls["count"] - 1])

    result = AgenticLoop(
        model_fn=fake_model,
        registry=registry,
        limits=LoopLimits(max_turns=5, max_repeated_reads=3, read_nudge_threshold=2),
    ).run("Inspect the artifact")

    assert calls["count"] == 3
    assert result.stop_reason == "NO_PROGRESS"
    assert artifact_id in result.final_message


def test_agentic_loop_nudges_repeated_reads_before_stopping(tmp_path: Path):
    target = tmp_path / "sample.txt"
    target.write_text("one\ntwo\nthree\n", encoding="utf-8")

    file_tools = FileToolSet(tmp_path)
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS))
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)
    calls = {"n": 0}
    guidance_seen: list[bool] = []

    def fake_model(messages, schemas):
        calls["n"] += 1
        guidance_seen.append(any(
            message.get("role") == "system"
            and "FORGE loop guidance" in str(message.get("content", ""))
            for message in messages
        ))
        return ModelTurnResponse(
            content="Reading the same file again.",
            tool_calls=[
                ToolCallRequest(
                    call_id=f"read-{calls['n']}",
                    tool_name="Read",
                    arguments={"path": "sample.txt"},
                )
            ],
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.001,
        )

    loop = AgenticLoop(
        model_fn=fake_model,
        registry=registry,
        limits=LoopLimits(max_turns=6, max_repeated_reads=3, read_nudge_threshold=2),
    )
    result = loop.run("Inspect the file")

    assert calls["n"] == 3
    assert guidance_seen == [False, False, True]
    assert result.status == "limit_reached"
    assert result.stop_reason == "NO_PROGRESS"
    guidance_messages = [
        message for message in result.messages
        if message.get("role") == "system"
        and "FORGE loop guidance" in str(message.get("content", ""))
    ]
    assert len(guidance_messages) == 1
    assert "targeted Edit/Write" in guidance_messages[0]["content"]
    assert "sample.txt" in guidance_messages[0]["content"]


def test_agentic_loop_stops_repeated_failed_build_and_surfaces_compiler_error(tmp_path: Path):
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    compiler_error = (
        "src/App.tsx(4,7): error TS2322: "
        "Type 'string' is not assignable to type 'number'."
    )

    def failing_build(params: BashInput):
        return ToolResult(
            ok=False,
            error_code="NON_ZERO_EXIT",
            error_message="Command exited with code 1.",
            output={
                "exit_code": 1,
                "stdout": "",
                "stderr": compiler_error,
            },
        )

    registry.register("Bash", "Run build", BashInput, failing_build, lambda p: p.command)
    calls = {"n": 0}

    def fake_model(messages, schemas):
        calls["n"] += 1
        return ModelTurnResponse(
            content="Rerunning the build.",
            tool_calls=[
                ToolCallRequest(
                    call_id=f"build-{calls['n']}",
                    tool_name="Bash",
                    arguments={"command": "npm run build"},
                )
            ],
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.001,
        )

    loop = AgenticLoop(
        model_fn=fake_model,
        registry=registry,
        limits=LoopLimits(max_turns=10, max_failed_bash_commands=3),
        approval_callback=lambda *args: True,
    )
    result = loop.run("Fix the build")

    assert calls["n"] == 3
    assert result.status == "limit_reached"
    assert result.stop_reason == "NO_PROGRESS"
    assert "npm run build" in result.final_message
    assert compiler_error in result.final_message
    assert "MAX_TOKENS_EXCEEDED" not in result.final_message


def test_agentic_loop_stops_non_progressing_turns():
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    calls = {"n": 0}

    def fake_model(messages, schemas):
        calls["n"] += 1
        return ModelTurnResponse(
            content="Trying an unavailable tool.",
            tool_calls=[
                ToolCallRequest(
                    call_id=f"missing-{calls['n']}",
                    tool_name="MissingTool",
                    arguments={},
                )
            ],
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.001,
        )

    loop = AgenticLoop(
        model_fn=fake_model,
        registry=registry,
        limits=LoopLimits(max_turns=10, max_no_progress_turns=2),
    )
    result = loop.run("Make progress")

    assert calls["n"] == 2
    assert result.status == "limit_reached"
    assert result.stop_reason == "NO_PROGRESS"
    assert "UNKNOWN_TOOL" in result.final_message


def test_agentic_loop_build_guard_survives_interleaved_reads(tmp_path: Path):
    target = tmp_path / "src" / "App.tsx"
    target.parent.mkdir()
    target.write_text("export const App = () => <div />;\n", encoding="utf-8")

    file_tools = FileToolSet(tmp_path)
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)
    compiler_error = "src/App.tsx(4,7): error TS2322: Type 'string' is not assignable to type 'number'."

    def failing_build(params: BashInput):
        return ToolResult(
            ok=False,
            error_code="NON_ZERO_EXIT",
            error_message="Command exited with code 1.",
            output={"exit_code": 1, "stdout": "", "stderr": compiler_error},
        )

    registry.register("Bash", "Run build", BashInput, failing_build, lambda p: p.command)
    turn_calls = ["build", "read", "build", "read", "build"]
    calls: list[str] = []

    def fake_model(messages, schemas):
        action = turn_calls[len(calls)]
        calls.append(action)
        if action == "build":
            return ModelTurnResponse(
                content="Rerunning the build.",
                tool_calls=[
                    ToolCallRequest(
                        call_id=f"build-{len(calls)}",
                        tool_name="Bash",
                        arguments={"command": "npm run build"},
                    )
                ],
                input_tokens=10,
                output_tokens=5,
                cost_usd=0.001,
            )
        return ModelTurnResponse(
            content="Inspecting the referenced file.",
            tool_calls=[
                ToolCallRequest(
                    call_id=f"read-{len(calls)}",
                    tool_name="Read",
                    arguments={"path": "src/App.tsx"},
                )
            ],
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.001,
        )

    loop = AgenticLoop(
        model_fn=fake_model,
        registry=registry,
        limits=LoopLimits(max_turns=10, max_failed_bash_commands=3, max_repeated_reads=3),
        approval_callback=lambda *args: True,
    )
    result = loop.run("Fix the build")

    assert calls == ["build", "read", "build", "read", "build"]
    assert result.status == "limit_reached"
    assert result.stop_reason == "NO_PROGRESS"
    assert compiler_error in result.final_message


def test_agentic_loop_stops_cross_file_reads_after_failed_build(tmp_path: Path):
    read_paths = ["app/page.tsx", "app/projects/page.tsx", "app/skills/page.tsx"]
    for relative_path in read_paths:
        target = tmp_path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"export default function {target.stem}() {{ return null; }}\n", encoding="utf-8")

    class FakeBashTool:
        def __init__(self):
            self.pending_changes: list[str] = []

        def take_workspace_changes(self) -> list[str]:
            changes = self.pending_changes
            self.pending_changes = []
            return changes

        def stop_all_jobs(self) -> None:
            return None

    bash_tool = FakeBashTool()
    file_tools = FileToolSet(tmp_path)
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS))
    registry.register("Write", "Write file", WriteInput, file_tools.write, lambda p: p.path)
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)
    build_stdout = "> forge@1.0.0 build\n> tsc -b\n"
    build_stderr = (
        "src/App.tsx(4,7): error TS2322: "
        "Type 'string' is not assignable to type 'number'.\n"
    )

    def failing_build(params: BashInput):
        return ToolResult(
            ok=False,
            error_code="NON_ZERO_EXIT",
            error_message="Command exited with code 1.",
            output={"exit_code": 1, "stdout": build_stdout, "stderr": build_stderr},
        )

    registry.register("Bash", "Run build", BashInput, failing_build, lambda p: p.command)
    actions = ["write", "build", *read_paths]
    calls: list[str] = []

    def fake_model(messages, schemas):
        action = actions[len(calls)]
        calls.append(action)
        if action == "write":
            return ModelTurnResponse(
                content="Reproduce the compiler error.",
                tool_calls=[
                    ToolCallRequest(
                        call_id=f"write-{len(calls)}",
                        tool_name="Write",
                        arguments={"path": "src/App.tsx", "content": "export const App = () => <div />;\n"},
                    )
                ],
                input_tokens=10,
                output_tokens=5,
                cost_usd=0.001,
            )
        if action == "build":
            bash_tool.pending_changes = ["tsconfig.tsbuildinfo"]
            return ModelTurnResponse(
                content="Run the build.",
                tool_calls=[
                    ToolCallRequest(
                        call_id=f"build-{len(calls)}",
                        tool_name="Bash",
                        arguments={"command": "npm run build"},
                    )
                ],
                input_tokens=10,
                output_tokens=5,
                cost_usd=0.001,
            )
        return ModelTurnResponse(
            content="Inspect another source file.",
            tool_calls=[
                ToolCallRequest(
                    call_id=f"read-{len(calls)}",
                    tool_name="Read",
                    arguments={"path": action},
                )
            ],
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.001,
        )

    loop = AgenticLoop(
        model_fn=fake_model,
        registry=registry,
        bash_tool=bash_tool,
        limits=LoopLimits(
            max_turns=12,
            max_tokens=500_000,
            max_repeated_reads=10,
            max_failed_bash_commands=10,
            max_diagnostic_turns_after_failure=3,
        ),
        approval_callback=lambda *args: True,
    )
    result = loop.run("Fix the build")

    assert calls == actions
    assert result.status == "limit_reached"
    assert result.stop_reason == "NO_PROGRESS"
    assert result.turns_used == 5
    assert "3 read/diagnostic turn(s)" in result.final_message
    assert "npm run build" in result.final_message
    assert build_stdout in result.final_message
    assert build_stderr in result.final_message
    assert result.touched_files == ["src/App.tsx", "tsconfig.tsbuildinfo"]
    assert "Modified files: src/App.tsx, tsconfig.tsbuildinfo" in result.final_message
    assert "MAX_TOKENS_EXCEEDED" not in result.final_message


def test_agentic_loop_resets_diagnostic_guard_after_edit(tmp_path: Path):
    target = tmp_path / "sample.txt"
    target.write_text("one\n", encoding="utf-8")

    file_tools = FileToolSet(tmp_path)
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS))
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)
    registry.register("Edit", "Edit file", EditInput, file_tools.edit, lambda p: p.path)

    def failing_build(params: BashInput):
        return ToolResult(
            ok=False,
            error_code="NON_ZERO_EXIT",
            error_message="Command exited with code 1.",
            output={"exit_code": 1, "stdout": "", "stderr": "compiler error"},
        )

    registry.register("Bash", "Run build", BashInput, failing_build, lambda p: p.command)
    responses = [
        ModelTurnResponse(
            content="Build failed.",
            tool_calls=[ToolCallRequest(call_id="b1", tool_name="Bash", arguments={"command": "npm run build"})],
        ),
        ModelTurnResponse(
            content="Inspect the source before editing.",
            tool_calls=[ToolCallRequest(call_id="r1", tool_name="Read", arguments={"path": "sample.txt"})],
        ),
        ModelTurnResponse(
            content="Fix the source.",
            tool_calls=[
                ToolCallRequest(
                    call_id="e1",
                    tool_name="Edit",
                    arguments={"path": "sample.txt", "old_string": "one", "new_string": "two"},
                )
            ],
        ),
        ModelTurnResponse(
            content="Verify the edit.",
            tool_calls=[ToolCallRequest(call_id="r2", tool_name="Read", arguments={"path": "sample.txt"})],
        ),
        ModelTurnResponse(content="Done."),
    ]

    loop = AgenticLoop(
        model_fn=lambda messages, schemas: responses.pop(0),
        registry=registry,
        limits=LoopLimits(max_turns=10, max_diagnostic_turns_after_failure=2),
        approval_callback=lambda *args: True,
    )
    result = loop.run("Fix the build")

    assert result.status == "completed"
    assert result.turns_used == 5
    assert result.touched_files == ["sample.txt"]


@pytest.mark.parametrize(
    ("max_turns", "max_tokens", "max_cost_usd", "expected_stop_reason", "expected_calls"),
    [
        (4, 10_000, 1.0, "MAX_TURNS_EXCEEDED", 4),
        (10, 100, 1.0, "MAX_TOKENS_EXCEEDED", 5),
        (10, 10_000, 0.01, "MAX_COST_EXCEEDED", 5),
    ],
)
def test_agentic_loop_limit_stops_preserve_failure_diagnostics(
    tmp_path: Path,
    max_turns: int,
    max_tokens: int,
    max_cost_usd: float,
    expected_stop_reason: str,
    expected_calls: int,
):
    read_paths = ["app/page.tsx", "app/projects/page.tsx"]
    for relative_path in read_paths:
        target = tmp_path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("export default function Page() { return null; }\n", encoding="utf-8")

    file_tools = FileToolSet(tmp_path)
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS))
    registry.register("Write", "Write file", WriteInput, file_tools.write, lambda p: p.path)
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)
    build_stdout = "> forge@1.0.0 build\n> tsc -b\n"
    build_stderr = "src/App.tsx(4,7): error TS2322: Type 'string' is not assignable to type 'number'.\n"

    def failing_build(params: BashInput):
        return ToolResult(
            ok=False,
            error_code="NON_ZERO_EXIT",
            error_message="Command exited with code 1.",
            output={"exit_code": 1, "stdout": build_stdout, "stderr": build_stderr},
        )

    registry.register("Bash", "Run build", BashInput, failing_build, lambda p: p.command)
    actions = ["write", "build", *read_paths, "over-budget"]
    calls: list[str] = []

    def fake_model(messages, schemas):
        action = actions[len(calls)]
        calls.append(action)
        if action == "over-budget":
            return ModelTurnResponse(
                content="Still working.",
                input_tokens=200,
                output_tokens=200,
                cost_usd=0.02,
            )
        if action == "write":
            tool_name = "Write"
            arguments = {"path": "src/App.tsx", "content": "export const App = () => <div />;\n"}
        elif action == "build":
            tool_name = "Bash"
            arguments = {"command": "npm run build"}
        else:
            tool_name = "Read"
            arguments = {"path": action}
        return ModelTurnResponse(
            content=f"Running {tool_name}.",
            tool_calls=[ToolCallRequest(call_id=f"call-{len(calls)}", tool_name=tool_name, arguments=arguments)],
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.001,
        )

    loop = AgenticLoop(
        model_fn=fake_model,
        registry=registry,
        limits=LoopLimits(
            max_turns=max_turns,
            max_tokens=max_tokens,
            max_cost_usd=max_cost_usd,
            max_repeated_reads=10,
            max_failed_bash_commands=10,
            max_diagnostic_turns_after_failure=10,
        ),
        approval_callback=lambda *args: True,
    )
    result = loop.run("Fix the build")

    assert len(calls) == expected_calls
    assert result.status == "limit_reached"
    assert result.stop_reason == expected_stop_reason
    assert result.turns_used == expected_calls
    assert "npm run build" in result.final_message
    assert build_stdout in result.final_message
    assert build_stderr in result.final_message
    assert "Handoff summary:" in result.final_message
    assert "Modified files: src/App.tsx" in result.final_message


def test_agentic_loop_resets_repeated_read_guard_after_edit(tmp_path: Path):
    target = tmp_path / "sample.txt"
    target.write_text("one\n", encoding="utf-8")

    file_tools = FileToolSet(tmp_path)
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS))
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)
    registry.register("Edit", "Edit file", EditInput, file_tools.edit, lambda p: p.path)
    responses = [
        ModelTurnResponse(
            content="Read before editing.",
            tool_calls=[ToolCallRequest(call_id="r1", tool_name="Read", arguments={"path": "sample.txt"})],
        ),
        ModelTurnResponse(
            content="Apply the fix.",
            tool_calls=[
                ToolCallRequest(
                    call_id="e1",
                    tool_name="Edit",
                    arguments={"path": "sample.txt", "old_string": "one", "new_string": "two"},
                )
            ],
        ),
        ModelTurnResponse(
            content="Verify the edit.",
            tool_calls=[ToolCallRequest(call_id="r2", tool_name="Read", arguments={"path": "sample.txt"})],
        ),
        ModelTurnResponse(content="Done."),
    ]

    loop = AgenticLoop(
        model_fn=lambda messages, schemas: responses.pop(0),
        registry=registry,
        limits=LoopLimits(max_turns=10, max_repeated_reads=2),
    )
    result = loop.run("Update the file")

    assert result.status == "completed"
    assert result.turns_used == 4
    assert result.touched_files == ["sample.txt"]


def test_agentic_loop_resets_failed_build_guard_after_edit(tmp_path: Path):
    target = tmp_path / "sample.txt"
    target.write_text("one\n", encoding="utf-8")

    file_tools = FileToolSet(tmp_path)
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS))
    registry.register("Edit", "Edit file", EditInput, file_tools.edit, lambda p: p.path)

    def failing_build(params: BashInput):
        return ToolResult(
            ok=False,
            error_code="NON_ZERO_EXIT",
            error_message="Command exited with code 1.",
            output={"exit_code": 1, "stdout": "", "stderr": "compiler error"},
        )

    registry.register("Bash", "Run build", BashInput, failing_build, lambda p: p.command)
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)
    responses = [
        ModelTurnResponse(
            content="Build failed.",
            tool_calls=[ToolCallRequest(call_id="b1", tool_name="Bash", arguments={"command": "npm run build"})],
        ),
        ModelTurnResponse(
            content="Inspect the source before editing.",
            tool_calls=[ToolCallRequest(call_id="r1", tool_name="Read", arguments={"path": "sample.txt"})],
        ),
        ModelTurnResponse(
            content="Fix the source.",
            tool_calls=[
                ToolCallRequest(
                    call_id="e1",
                    tool_name="Edit",
                    arguments={"path": "sample.txt", "old_string": "one", "new_string": "two"},
                )
            ],
        ),
        ModelTurnResponse(
            content="Build after the fix.",
            tool_calls=[ToolCallRequest(call_id="b2", tool_name="Bash", arguments={"command": "npm run build"})],
        ),
        ModelTurnResponse(content="Done."),
    ]

    loop = AgenticLoop(
        model_fn=lambda messages, schemas: responses.pop(0),
        registry=registry,
        limits=LoopLimits(max_turns=10, max_failed_bash_commands=2),
        approval_callback=lambda *args: True,
    )
    result = loop.run("Fix the build")

    assert result.status == "completed"
    assert result.turns_used == 5
    assert result.touched_files == ["sample.txt"]
