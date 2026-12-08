from pathlib import Path

from forge.orchestrator.loop import AgenticLoop, LoopLimits, ModelTurnResponse
from forge.policy.permissions import Decision, PermissionEngine, PermissionMode
from forge.tools.file_tools import FileToolSet, WriteInput
from forge.tools.registry import ToolCallRequest, ToolRegistry


def test_accept_edits_protects_sensitive_env_and_key_files() -> None:
    engine = PermissionEngine(mode=PermissionMode.ACCEPT_EDITS)

    # Sensitive files must require ASK even in accept-edits mode
    for target in (".env", ".env.local", "config/.env.production", "certs/server.pem", "secrets/api.key"):
        for tool in ("Write", "Edit", "MultiEdit"):
            decision = engine.check(tool, target)
            assert decision.decision == Decision.ASK, f"Expected ASK for {tool} on {target}"
            assert "Sensitive file" in decision.reason

    # Safe templates and normal code files remain ALLOW
    for target in (".env.example", ".env.sample", ".env.template", "src/app.py"):
        decision = engine.check("Write", target)
        assert decision.decision == Decision.ALLOW, f"Expected ALLOW for Write on {target}"


def test_loop_tracks_touched_files_and_formats_handoff_on_limit(tmp_path: Path) -> None:
    engine = PermissionEngine(mode=PermissionMode.ACCEPT_EDITS)
    registry = ToolRegistry(engine)
    file_tools = FileToolSet(tmp_path)
    registry.register("Write", "Write a file.", WriteInput, file_tools.write, lambda p: p.path)

    turn_counter = {"n": 0}

    def model_fn(messages, tool_schemas):
        turn_counter["n"] += 1
        if turn_counter["n"] == 1:
            return ModelTurnResponse(
                content="Writing app.py",
                tool_calls=[
                    ToolCallRequest(
                        call_id="c1",
                        tool_name="Write",
                        arguments={"path": "app.py", "content": "print('hi')\n"},
                    )
                ],
                input_tokens=100,
                output_tokens=50,
                cost_usd=0.001,
            )
        # Second turn exceeds token budget
        return ModelTurnResponse(
            content="Still working...",
            input_tokens=500,
            output_tokens=500,
            cost_usd=0.001,
        )

    loop = AgenticLoop(
        model_fn=model_fn,
        registry=registry,
        limits=LoopLimits(max_turns=5, max_tokens=500, max_cost_usd=1.0),
    )

    result = loop.run("Create app.py")
    assert result.status == "limit_reached"
    assert result.stop_reason == "MAX_TOKENS_EXCEEDED"
    assert result.touched_files == ["app.py"]
    assert "Handoff summary:" in result.final_message
    assert "Modified files: app.py" in result.final_message
    assert "--resume <session_id>" in result.final_message


def test_loop_handoff_on_max_turns_reached(tmp_path: Path) -> None:
    engine = PermissionEngine(mode=PermissionMode.ACCEPT_EDITS)
    registry = ToolRegistry(engine)
    file_tools = FileToolSet(tmp_path)
    registry.register("Write", "Write a file.", WriteInput, file_tools.write, lambda p: p.path)

    def always_tool_model(messages, tool_schemas):
        return ModelTurnResponse(
            content="Writing file",
            tool_calls=[
                ToolCallRequest(
                    call_id="c1",
                    tool_name="Write",
                    arguments={"path": "notes.txt", "content": "hello\n"},
                )
            ],
            input_tokens=10,
            output_tokens=10,
            cost_usd=0.0001,
        )

    loop = AgenticLoop(
        model_fn=always_tool_model,
        registry=registry,
        limits=LoopLimits(max_turns=1, max_tokens=10_000, max_cost_usd=1.0),
    )

    result = loop.run("Write notes")
    assert result.status == "limit_reached"
    assert result.stop_reason == "MAX_TURNS_EXCEEDED"
    assert result.touched_files == ["notes.txt"]
    assert "Modified files: notes.txt" in result.final_message


def test_handoff_includes_actual_session_id():
    loop = AgenticLoop(
        model_fn=lambda messages, schemas: ModelTurnResponse(
            content="Finished",
            input_tokens=100,
            output_tokens=100,
        ),
        registry=ToolRegistry(PermissionEngine(mode=PermissionMode.ASK)),
        limits=LoopLimits(max_tokens=10),
        session_id="resume-session-42",
    )

    result = loop.run("Continue work")

    assert result.status == "limit_reached"
    assert "Use --resume resume-session-42" in result.final_message
    assert "<session_id>" not in result.final_message