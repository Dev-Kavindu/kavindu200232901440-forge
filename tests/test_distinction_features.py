from pathlib import Path
import pytest
from forge.cli.commands_and_skills import LazySkillRegistry, SlashCommandManager
from forge.state.telemetry import TelemetryTracer, TranscriptRecorder, TranscriptReplayer


def test_slash_command_expands_arguments(tmp_path: Path):
    cmd_dir = tmp_path / ".forge" / "commands"
    cmd_dir.mkdir(parents=True)
    (cmd_dir / "review.md").write_text(
        "Review the following module for security and style issues:\nTarget: $ARGUMENTS\n",
        encoding="utf-8",
    )

    mgr = SlashCommandManager(cmd_dir)
    assert mgr.list_commands() == ["review"]

    expanded = mgr.expand("/review src/auth/jwt.py")
    assert expanded is not None
    assert "Target: src/auth/jwt.py" in expanded

    assert mgr.expand("/unknown foo") is None
    assert mgr.expand("regular user message") is None


def test_lazy_skills_index_without_loading_body_until_requested(tmp_path: Path):
    skills_dir = tmp_path / ".forge" / "skills"
    skills_dir.mkdir(parents=True)
    (skills_dir / "docker_debug.md").write_text(
        "---\n"
        "name: docker_debug\n"
        "description: Diagnose Docker container startup failures.\n"
        "triggers:\n"
        "  - dockerfile\n"
        "  - container crash\n"
        "---\n"
        "Step 1: Run docker logs.\nStep 2: Inspect exit code.\n",
        encoding="utf-8",
    )

    registry = LazySkillRegistry(skills_dir)

    # Metadata is indexed, but body is NOT loaded yet
    assert "docker_debug: Diagnose Docker container startup failures." in registry.get_index_prompt()
    assert registry.is_loaded("docker_debug") is False

    # Trigger matching finds the skill
    assert registry.match_triggers("My Dockerfile build failed") == ["docker_debug"]

    # Explicit load reads and caches the body
    body = registry.load_skill("docker_debug")
    assert "Run docker logs" in body
    assert registry.is_loaded("docker_debug") is True


def test_otel_nested_spans_and_jsonl_transcript_replay(tmp_path: Path):
    transcript_file = tmp_path / "session_001.jsonl"
    recorder = TranscriptRecorder(transcript_file, session_id="sess_001")
    tracer = TelemetryTracer(recorder=recorder)

    with tracer.start_span("agent.turn", {"turn": 1}) as parent:
        recorder.record("tool_call", {"tool": "Read", "path": "app.py"})
        with tracer.start_span("tool.execute", {"tool": "Read"}) as child:
            assert child.parent_span_id == parent.span_id

    # Verify error status capture
    with pytest.raises(ValueError, match="boom"):
        with tracer.start_span("tool.failing"):
            raise ValueError("boom")

    replayer = TranscriptReplayer.from_file(transcript_file)
    assert replayer.verify_sequence_integrity() is True

    spans = replayer.get_spans()
    assert len(spans) == 3
    assert spans[0]["name"] == "tool.execute"
    assert spans[1]["name"] == "agent.turn"
    assert spans[2]["status"] == "ERROR"
    assert spans[2]["error_message"] == "boom"

    tool_calls = replayer.replay_tool_calls()
    assert len(tool_calls) == 1
    assert tool_calls[0]["tool"] == "Read"


def test_transcript_hash_chain_detects_tampering(tmp_path: Path):
    transcript_file = tmp_path / "tamper.jsonl"
    recorder = TranscriptRecorder(transcript_file, session_id="tamper")
    recorder.record("event", {"value": "one"})
    recorder.record("event", {"value": "two"})

    replayer = TranscriptReplayer.from_file(transcript_file)
    assert replayer.verify_hash_chain() is True

    lines = transcript_file.read_text(encoding="utf-8").splitlines()
    entry = __import__("json").loads(lines[1])
    entry["data"]["value"] = "modified"
    lines[1] = __import__("json").dumps(entry, ensure_ascii=False)
    transcript_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tampered = TranscriptReplayer.from_file(transcript_file)
    assert tampered.verify_hash_chain() is False