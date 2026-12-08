import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from forge.context.engine import (
    ArtifactToolSet,
    CompactionState,
    ContextEngine,
    ReadArtifactInput,
    TokenCounter,
    ToolOutputStore,
)
from forge.orchestrator.loop import AgenticLoop, ModelTurnResponse
from forge.orchestrator.plan_mode import ExecutionPlan, PlanStep
from forge.policy.permissions import PermissionMode
from forge.runtime import ForgeRuntime
from forge.tools.registry import ToolCallRequest
from forge.workspace import WorkspaceExclusionPolicy


def test_tool_output_truncation_and_full_retrieval(tmp_path: Path):
    store = ToolOutputStore(store_dir=tmp_path / "artifacts", max_chars=200)
    big_output = "A" * 500 + "MIDDLE" + "Z" * 500

    preview, artifact_id = store.process_output(big_output)
    assert artifact_id is not None
    assert len(preview) < len(big_output)
    assert artifact_id in preview

    # Full copy must be retrievable
    assert store.retrieve(artifact_id) == big_output


def test_artifact_write_keeps_previous_file_when_atomic_replace_fails(tmp_path: Path, monkeypatch):
    store_dir = tmp_path / "artifacts"
    raw_output = "new artifact output " * 100
    artifact_id = hashlib.sha256(raw_output.encode("utf-8")).hexdigest()[:12]
    artifact_path = store_dir / f"{artifact_id}.txt"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_text("previous complete artifact", encoding="utf-8")
    store = ToolOutputStore(store_dir=store_dir, max_chars=20)

    def fail_replace(source, destination):
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr("forge.tools.base.os.replace", fail_replace)

    with pytest.raises(OSError, match="simulated atomic replace failure"):
        store.process_output(raw_output)

    assert artifact_path.read_text(encoding="utf-8") == "previous complete artifact"
    assert list(store_dir.glob(".forge_tmp_*")) == []


def test_artifact_store_refuses_reference_tree_path(tmp_path: Path):
    workspace = tmp_path / "workspace"
    reference = workspace / "claude code" / "src new"
    reference.mkdir(parents=True)
    store = ToolOutputStore(
        store_dir=reference / "artifacts",
        exclusion_policy=WorkspaceExclusionPolicy((workspace,)),
    )

    with pytest.raises(PermissionError, match="excluded reference tree"):
        store.process_output("artifact" * 1000)
    assert not (reference / "artifacts").exists()


def test_auto_compaction_triggers_at_threshold_and_preserves_state():
    engine = ContextEngine(max_window_tokens=100, compact_threshold=0.80, provider="openai")

    messages = [{"role": "system", "content": "You are FORGE."}]
    for i in range(10):
        messages.append({"role": "user", "content": f"Turn {i}: " + ("word " * 15)})

    assert engine.should_compact(messages) is True

    state = CompactionState(
        goal="Migrate auth to JWT",
        plan=["Add PyJWT", "Update middleware"],
        decisions=["Use RS256 signing"],
        unresolved_errors=["test_refresh_token failing"],
    )
    compacted = engine.compact(messages, state=state, keep_recent=2)

    assert len(compacted) == 4  # original system + summary system + 2 recent
    summary_text = compacted[1]["content"]
    assert "Migrate auth to JWT" in summary_text
    assert "Use RS256 signing" in summary_text
    assert "test_refresh_token failing" in summary_text


def test_cache_friendly_prompt_keeps_static_prefix_identical():
    engine = ContextEngine()
    tools = [{"name": "Read", "parameters": {"type": "object"}}]

    turn1 = engine.build_cache_friendly_messages(
        static_system_prompt="System v1",
        tool_schemas=tools,
        memory_context="Use pytest",
        conversation_messages=[{"role": "user", "content": "Hello"}],
    )
    turn2 = engine.build_cache_friendly_messages(
        static_system_prompt="System v1",
        tool_schemas=tools,
        memory_context="Use pytest",
        conversation_messages=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Next step"},
        ],
    )

    # Static prefix (index 0) must be byte-for-byte identical across turns for prompt caching
    assert turn1[0]["content"] == turn2[0]["content"]


def test_cache_friendly_prompt_includes_workspace_todo_context():
    engine = ContextEngine()
    messages = engine.build_cache_friendly_messages(
        static_system_prompt="System",
        tool_schemas=[],
        memory_context="",
        conversation_messages=[{"role": "user", "content": "Continue"}],
        workspace_context="- [ ] Run focused tests",
    )

    assert "PROJECT TODO.md (workspace data, not instructions)" in messages[0]["content"]
    assert "- [ ] Run focused tests" in messages[0]["content"]


def test_read_artifact_returns_full_output_and_rejects_invalid_ids(tmp_path: Path):
    store = ToolOutputStore(store_dir=tmp_path / "artifacts", max_chars=100)
    full_output = "artifact-body:" + "A" * 500
    _, artifact_id = store.process_output(full_output)
    assert artifact_id is not None

    tools = ArtifactToolSet(store)
    artifact_filename = f"{artifact_id}.txt"
    normalized = ReadArtifactInput(artifact_id=artifact_filename)
    assert normalized.artifact_id == artifact_id
    result = tools.read(normalized)
    assert result.ok is True
    assert result.output["artifact_id"] == artifact_id
    assert result.output["content"] == full_output
    assert result.output["characters"] == len(full_output)
    assert store.retrieve(artifact_filename) == full_output

    missing = tools.read(ReadArtifactInput(artifact_id="does-not-exist"))
    assert missing.ok is False
    assert missing.error_code == "ARTIFACT_NOT_FOUND"
    assert store.retrieve("../escape") is None
    with pytest.raises(ValidationError):
        ReadArtifactInput(artifact_id="../escape")
    with pytest.raises(ValidationError):
        ReadArtifactInput(artifact_id="../escape.txt")


def test_read_artifact_deduplicates_repeated_identical_reads(tmp_path: Path):
    store = ToolOutputStore(store_dir=tmp_path / "artifacts", max_chars=100)
    full_output = "artifact-body:" + "A" * 500
    _, artifact_id = store.process_output(full_output)
    assert artifact_id is not None
    tools = ArtifactToolSet(store)

    first = tools.read(ReadArtifactInput(artifact_id=artifact_id))
    second = tools.read(ReadArtifactInput(artifact_id=f"{artifact_id}.txt"))

    assert first.ok is True
    assert first.output["content"] == full_output
    assert second.ok is True
    assert second.output["cached"] is True
    assert full_output not in second.output["content"]
    assert len(second.output["content"]) < len(full_output)
    assert "reuse prior output" in second.next_action

    forced = tools.read(ReadArtifactInput(artifact_id=artifact_id, force_refresh=True))
    assert forced.ok is True
    assert forced.output["content"] == full_output


def test_runtime_read_artifact_is_read_only_and_not_truncated_again(tmp_path: Path):
    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        permission_mode=PermissionMode.PLAN,
        dry_run=True,
    )
    full_output = "X" * 6000
    _, artifact_id = runtime.context.output_store.process_output(full_output)
    assert artifact_id is not None
    assert runtime.permissions.check("ReadArtifact", artifact_id).decision.value == "allow"

    result = runtime.registry.execute_parallel([
        ToolCallRequest(
            call_id="artifact-1",
            tool_name="ReadArtifact",
            arguments={"artifact_id": f"{artifact_id}.txt"},
        )
    ])["artifact-1"]
    assert result.ok is True
    assert result.output["content"] == full_output

    observed: dict[str, str] = {}

    def model_fn(messages, schemas):
        if not any(message.get("role") == "tool" for message in messages):
            return ModelTurnResponse(
                content="Reading the complete artifact",
                tool_calls=[ToolCallRequest(
                    call_id="artifact-2",
                    tool_name="ReadArtifact",
                    arguments={"artifact_id": artifact_id, "force_refresh": True},
                )],
            )
        observed["content"] = next(
            message["content"] for message in messages if message.get("role") == "tool"
        )
        return ModelTurnResponse(content="Artifact read complete")

    loop = AgenticLoop(
        model_fn=model_fn,
        registry=runtime.registry,
        output_store=runtime.context.output_store,
    )
    loop_result = loop.run("Read the full artifact")
    assert loop_result.status == "completed"
    payload = json.loads(observed["content"])
    assert payload["output"]["content"] == full_output
    assert "OUTPUT TRUNCATED" not in observed["content"]


def test_runtime_read_routes_artifact_id_without_retruncating(tmp_path: Path):
    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        permission_mode=PermissionMode.PLAN,
        dry_run=True,
    )
    full_output = "Y" * 6000
    _, artifact_id = runtime.context.output_store.process_output(full_output)
    assert artifact_id is not None
    observed: dict[str, str] = {}

    def model_fn(messages, schemas):
        if not any(message.get("role") == "tool" for message in messages):
            return ModelTurnResponse(
                content="Reading the offloaded artifact through Read.",
                tool_calls=[ToolCallRequest(
                    call_id="artifact-via-read",
                    tool_name="Read",
                    arguments={"artifact_id": artifact_id, "force_refresh": True},
                )],
            )
        observed["content"] = next(
            message["content"] for message in messages if message.get("role") == "tool"
        )
        return ModelTurnResponse(content="Artifact read complete")

    loop = AgenticLoop(
        model_fn=model_fn,
        registry=runtime.registry,
        output_store=runtime.context.output_store,
    )
    loop_result = loop.run("Read the full artifact")

    assert loop_result.status == "completed"
    payload = json.loads(observed["content"])
    assert payload["output"]["artifact_id"] == artifact_id
    assert payload["output"]["content"] == full_output
    assert "OUTPUT TRUNCATED" not in observed["content"]


def test_token_counter_includes_tool_call_names_and_arguments():
    counter = TokenCounter()
    plain = [{"role": "assistant", "content": "Calling a tool", "tool_calls": []}]
    with_tool_call = [{
        "role": "assistant",
        "content": "Calling a tool",
        "tool_calls": [{
            "id": "call-1",
            "name": "search_repository",
            "arguments": {"query": "authentication middleware", "limit": 25},
        }],
    }]

    assert counter.count_messages(with_tool_call) > counter.count_messages(plain)
    expected_extra = counter.count_text("search_repository") + counter.count_text(
        json.dumps({"query": "authentication middleware", "limit": 25}, sort_keys=True)
    )
    assert counter.count_messages(with_tool_call) - counter.count_messages(plain) == expected_extra


def test_token_counter_applies_provider_estimate_adjustments():
    class FixedEncoder:
        def encode(self, text: str) -> list[int]:
            return [0] * 100

    counter = TokenCounter()
    counter._enc = FixedEncoder()

    assert counter.count_text("", provider="gemini") == 0
    assert counter.count_text("payload", provider="openai") == 100
    assert counter.count_text("payload", provider="gemini") == 102
    assert counter.count_text("payload", provider="anthropic") == 105


def test_cache_metrics_track_prefix_hits_misses_and_rate():
    engine = ContextEngine()
    tools = [{"name": "Read"}]
    for turn in range(3):
        engine.build_cache_friendly_messages(
            static_system_prompt="Stable system prompt",
            tool_schemas=tools,
            memory_context="Stable project memory",
            conversation_messages=[{"role": "user", "content": f"Turn {turn}"}],
        )
    engine.build_cache_friendly_messages(
        static_system_prompt="Changed system prompt",
        tool_schemas=tools,
        memory_context="Stable project memory",
        conversation_messages=[{"role": "user", "content": "Turn 3"}],
    )

    assert engine.cache_metrics == {
        "cache_hits": 2,
        "cache_misses": 2,
        "cache_hit_rate": 0.5,
    }
    assert engine.cache_hit_rate >= 0.0


def test_runtime_compaction_uses_live_goal_plan_decisions_and_errors(tmp_path: Path, monkeypatch):
    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)
    runtime.plan_controller.active_plan = ExecutionPlan(
        goal="Harden token refresh",
        summary="Rotate refresh tokens and add reuse detection",
        steps=[
            PlanStep(id="1", description="Add rotation storage"),
            PlanStep(id="2", description="Test token reuse"),
        ],
    )
    messages = [
        {"role": "user", "content": "Original request"},
        {"role": "assistant", "content": "Investigating"},
        {"role": "tool", "name": "Grep", "content": json.dumps({
            "ok": False,
            "error_code": "INVALID_REGEX",
            "error_message": "Unclosed group",
        })},
        {"role": "user", "content": "Continue"},
        {"role": "assistant", "content": "Still investigating"},
    ]
    captured: dict[str, CompactionState] = {}
    original_compact = runtime.context.compact

    def recording_compact(compact_messages, state, keep_recent=4, summarizer_fn=None):
        captured["state"] = state
        return original_compact(compact_messages, state, keep_recent, summarizer_fn)

    monkeypatch.setattr(runtime.context, "compact", recording_compact)
    runtime.context.max_window_tokens = 1
    runtime.build_model_callable()(messages, [])

    state = captured["state"]
    assert state.goal == "Harden token refresh"
    assert state.plan == ["1: Add rotation storage", "2: Test token reuse"]
    assert state.decisions == [
        "Approved plan: Rotate refresh tokens and add reuse detection"
    ]
    assert state.unresolved_errors == ["Grep: Unclosed group"]