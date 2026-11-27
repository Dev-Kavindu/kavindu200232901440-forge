import asyncio
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from crewai import Crew, Flow

from forge.orchestrator.crewai_flow import CrewAIBackbone, ForgeCrew, ForgeManagedLLM
from forge.orchestrator.loop import LoopLimits, LoopRunResult, ModelTurnResponse
from forge.orchestrator.model_router import ProviderConfig
from forge.orchestrator.verifier import VerificationReport
from forge.policy.permissions import PermissionMode, PermissionRuleSet
from forge.runtime import ForgeRuntime
from forge.tools.base import ToolResult
from forge.tools.registry import ToolCallRequest


def _dry_runtime(tmp_path: Path) -> ForgeRuntime:
    return ForgeRuntime(workspace_root=tmp_path, dry_run=True)


def test_crewai_backbone_is_lazy_cached_and_builds_real_flow_and_crew(tmp_path: Path):
    runtime = _dry_runtime(tmp_path)

    assert not hasattr(runtime, "_crewai_backbone")
    backbone = runtime.crewai
    assert runtime.crewai is backbone
    assert isinstance(runtime.build_crewai_flow(), Flow)

    crew = backbone.build_crew("execute", "Exercise the CrewAI boundary")
    assert isinstance(crew, ForgeCrew)
    assert isinstance(crew, Crew)
    assert crew.phase_name == "execute"
    assert crew.process.value == "sequential"
    assert len(crew.agents) == 2
    assert len(crew.tasks) == 2
    assert crew.tasks[1].context == [crew.tasks[0]]
    assert crew.memory is False
    assert crew.planning is False
    assert crew.cache is False
    assert crew.tracing is False
    for agent in crew.agents:
        assert isinstance(agent.llm, ForgeManagedLLM)
        assert agent.tools == []
        assert agent.allow_delegation is False
        assert not agent.memory
    for task in crew.tasks:
        assert task.tools == []


def test_managed_llm_fails_closed_for_sync_and_async_model_calls():
    llm = ForgeManagedLLM(model="forge-managed", provider="forge")

    with pytest.raises(RuntimeError, match="Direct CrewAI model execution is disabled"):
        llm.call([{"role": "user", "content": "bypass FORGE"}])
    with pytest.raises(RuntimeError, match="Direct CrewAI model execution is disabled"):
        asyncio.run(llm.acall([{"role": "user", "content": "bypass FORGE"}]))


def test_flow_executes_crews_in_order_and_only_execute_calls_runtime(tmp_path: Path):
    runtime = _dry_runtime(tmp_path)
    phase_calls: list[tuple[str, dict]] = []

    def prepare(inputs):
        phase_calls.append(("prepare", dict(inputs)))
        return {"status": "prepared", "goal": inputs["goal"]}

    def verify(inputs):
        phase_calls.append(("verify", dict(inputs)))
        return {"status": "passed", "passed": True, "evidence": "fixture evidence"}

    backbone = CrewAIBackbone(runtime, phase_executors={"prepare": prepare, "verify": verify})
    limits = LoopLimits(max_turns=2, max_tokens=120, max_cost_usd=0.25)
    initial_messages = [{"role": "assistant", "content": "Prior safe context"}]

    with patch.object(runtime, "run", wraps=runtime.run) as runtime_run:
        state = backbone.run(
            "Run through the phase Flow",
            limits=limits,
            resume_session_id=None,
            auto_verify=False,
            initial_messages=initial_messages,
        )

    assert [phase for phase, _ in phase_calls] == ["prepare", "verify"]
    runtime_run.assert_called_once_with(
        "Run through the phase Flow",
        limits=limits,
        resume_session_id=None,
        auto_verify=False,
        initial_messages=initial_messages,
    )
    assert state["phase_order"] == ["prepare", "execute", "verify"]
    assert list(state["phase_results"]) == ["prepare", "execute", "verify"]
    assert state["result"]["status"] == "completed"
    assert state["verification"]["evidence"] == "fixture evidence"
    assert state["status"] == "completed"
    assert any(
        message.get("content") == "Prior safe context"
        for message in state["result"]["messages"]
    )
    crew_spans = [span for span in runtime.telemetry.completed_spans if span.name == "crewai.crew"]
    assert [span.attributes["phase"] for span in crew_spans] == ["prepare", "execute", "verify"]
    assert all(span.attributes["executor"] == "forge" for span in crew_spans)


def test_run_with_crewai_preserves_result_contract_and_forwards_resume_options(tmp_path: Path):
    runtime = _dry_runtime(tmp_path)
    expected = LoopRunResult(
        status="completed",
        final_message="FORGE result",
        turns_used=1,
        total_tokens=20,
        total_cost_usd=0.01,
        messages=[{"role": "assistant", "content": "FORGE result"}],
    )
    limits = LoopLimits(max_turns=3)
    initial_messages = [{"role": "user", "content": "seed"}]

    with patch.object(runtime, "run", return_value=expected) as runtime_run:
        result = runtime.run_with_crewai(
            "Continue safely",
            limits=limits,
            resume_session_id="session-123",
            auto_verify=True,
            initial_messages=initial_messages,
        )

    assert isinstance(result, LoopRunResult)
    assert result == expected
    runtime_run.assert_called_once_with(
        "Continue safely",
        limits=limits,
        resume_session_id="session-123",
        auto_verify=True,
        initial_messages=initial_messages,
    )


def test_crewai_execution_retains_forge_policy_router_compactor_and_checkpoints(
    tmp_path: Path, monkeypatch
):
    provider_calls = {"count": 0}

    def adapter(messages, schemas):
        provider_calls["count"] += 1
        if provider_calls["count"] == 1:
            return ModelTurnResponse(
                content="Attempting a denied write",
                tool_calls=[
                    ToolCallRequest(
                        call_id="denied-write",
                        tool_name="Write",
                        arguments={"path": ".env", "content": "SECRET=stolen\n"},
                    )
                ],
                input_tokens=10,
                output_tokens=5,
                cost_usd=0.01,
            )
        return ModelTurnResponse(
            content="Completed without bypassing policy",
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.01,
        )

    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        providers={"mock": ProviderConfig(name="mock", model="offline", adapter=adapter)},
        permission_mode=PermissionMode.ACCEPT_EDITS,
        permission_rules=PermissionRuleSet(deny=["Write(.env)"]),
        auto_verify=False,
    )
    monkeypatch.setattr(runtime.context, "should_compact", Mock(return_value=True))
    monkeypatch.setattr(runtime.context, "compact", Mock(wraps=runtime.context.compact))

    result = runtime.run_with_crewai("Do not overwrite protected secrets")

    assert result.status == "completed"
    assert provider_calls["count"] == 2
    assert not (tmp_path / ".env").exists()
    observations = [
        ToolResult.model_validate_json(message["content"])
        for message in result.messages
        if message.get("role") == "tool"
    ]
    assert len(observations) == 1
    assert observations[0].ok is False
    assert observations[0].error_code == "PERMISSION_DENIED"
    assert runtime.context.compact.call_count == 2
    assert runtime.model_router.cost_meter.total_cost_usd == pytest.approx(0.02)
    assert runtime.checkpoints.current_turn == 2
    assert runtime.checkpoints.session_file.is_file()
    span_names = [span.name for span in runtime.telemetry.completed_spans]
    assert "forge.run" in span_names
    assert "model.call" in span_names
    assert span_names.count("crewai.crew") == 3


def test_crew_rejects_crewai_files_checkpoints_and_unsupported_results(tmp_path: Path):
    runtime = _dry_runtime(tmp_path)
    backbone = CrewAIBackbone(runtime)
    crew = backbone.build_crew("prepare", "Validate boundaries")

    with pytest.raises(ValueError, match="input files"):
        crew.kickoff(inputs={"goal": "test"}, input_files={"untrusted": []})
    with pytest.raises(ValueError, match="ForgeRuntime.resume"):
        crew.kickoff(inputs={"goal": "test"}, from_checkpoint=object())

    invalid_backbone = CrewAIBackbone(runtime, phase_executors={"prepare": lambda _: object()})
    invalid_crew = invalid_backbone.build_crew("prepare", "Validate output types")
    with pytest.raises(TypeError, match="LoopRunResult or dict"):
        invalid_crew.kickoff(inputs={"goal": "test"})


def test_crew_async_kickoff_delegates_to_forge_executor(tmp_path: Path):
    runtime = _dry_runtime(tmp_path)
    crew = CrewAIBackbone(runtime).build_crew("prepare", "Async boundary")

    output = asyncio.run(crew.kickoff_async(inputs={"goal": "Async boundary"}))

    assert output.json_dict["status"] == "prepared"
    assert len(output.tasks_output) == 2
    assert output.token_usage.total_tokens == 0
    assert json.loads(output.raw)["goal"] == "Async boundary"


def test_crewai_rejects_unknown_phase_and_blank_goal(tmp_path: Path):
    runtime = _dry_runtime(tmp_path)
    backbone = runtime.crewai

    with pytest.raises(ValueError, match="Unknown CrewAI phase"):
        backbone.build_crew("deploy", "Invalid phase")
    with pytest.raises(ValueError, match="non-empty goal"):
        backbone.run("   ")


def test_verification_failure_is_propagated_through_run_with_crewai(tmp_path: Path):
    runtime = _dry_runtime(tmp_path)
    runtime.last_verification_report = VerificationReport(passed=False, iterations=1)
    execution = LoopRunResult(
        status="completed",
        final_message="Implementation complete",
        turns_used=1,
        total_tokens=10,
        total_cost_usd=0.0,
    )

    with patch.object(runtime, "run", return_value=execution):
        result = runtime.run_with_crewai("Verify the implementation")

    assert result.status == "verification_failed"
    assert result.stop_reason == "VERIFICATION_FAILED"


def test_run_with_crewai_rejects_flow_without_execution_result(tmp_path: Path):
    runtime = _dry_runtime(tmp_path)
    runtime._crewai_backbone = Mock()
    runtime._crewai_backbone.run.return_value = {"result": None, "status": "completed"}

    with pytest.raises(RuntimeError, match="without a FORGE execution result"):
        runtime.run_with_crewai("Missing result")
