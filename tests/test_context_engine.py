from pathlib import Path
from forge.context.engine import (
    CompactionState,
    ContextEngine,
    ToolOutputStore,
)


def test_tool_output_truncation_and_full_retrieval(tmp_path: Path):
    store = ToolOutputStore(store_dir=tmp_path / "artifacts", max_chars=200)
    big_output = "A" * 500 + "MIDDLE" + "Z" * 500

    preview, artifact_id = store.process_output(big_output)
    assert artifact_id is not None
    assert len(preview) < len(big_output)
    assert artifact_id in preview

    # Full copy must be retrievable
    assert store.retrieve(artifact_id) == big_output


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