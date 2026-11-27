import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from forge.cli.commands_and_skills import LazySkillRegistry, SlashCommandManager
from forge.orchestrator.loop import ModelTurnResponse
from forge.orchestrator.model_router import ProviderConfig
from forge.orchestrator.subagents import SubagentScheduler, SubagentSpec, SubagentTask
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.runtime import ForgeRuntime
from forge.state.dashboard import ForgeDashboardServer
from forge.state.telemetry import TelemetryTracer, TranscriptRecorder, TranscriptReplayer
from forge.tools.registry import ToolCallRequest, ToolRegistry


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


def test_builtin_commands_and_nested_skills_are_available():
    forge_root = Path(__file__).resolve().parents[1]
    commands = SlashCommandManager(forge_root / ".forge" / "commands")
    assert {"review", "test-gen"}.issubset(commands.list_commands())
    assert "src/forge/runtime.py" in commands.expand("/review src/forge/runtime.py")
    assert "tests/test_api.py" in commands.expand("/test-gen tests/test_api.py")

    skills = LazySkillRegistry(forge_root / ".forge" / "skills")
    assert {"security-audit", "refactor-plan"}.issubset(skills._index)
    prompt = skills.get_index_prompt()
    assert "security-audit" in prompt
    assert "refactor-plan" in prompt
    assert "# Security Audit" not in prompt
    assert "# Refactor Plan" not in prompt
    assert skills.is_loaded("security-audit") is False
    assert skills.is_loaded("refactor-plan") is False


def test_runtime_prompt_has_only_skill_metadata_and_load_skill_reads_body(tmp_path: Path):
    skill_file = tmp_path / ".forge" / "skills" / "nested-audit" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    skill_file.write_text(
        "---\n"
        "name: nested-audit\n"
        "description: Inspect a narrow trust boundary.\n"
        "triggers:\n"
        "  - trust boundary\n"
        "---\n"
        "# Nested Audit\n"
        "FULL_BODY_SENTINEL: validate inputs before reporting findings.\n",
        encoding="utf-8",
    )
    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True, auto_verify=False)

    prompt = runtime._build_static_system_prompt()
    assert "nested-audit: Inspect a narrow trust boundary." in prompt
    assert "FULL_BODY_SENTINEL" not in prompt
    assert runtime.skills.is_loaded("nested-audit") is False

    result = runtime.registry.execute_one(
        ToolCallRequest(
            call_id="load-skill",
            tool_name="LoadSkill",
            arguments={"skill_name": "nested-audit"},
        )
    )
    assert result.ok is True
    assert "FULL_BODY_SENTINEL" in result.output["content"]
    assert runtime.skills.is_loaded("nested-audit") is True


def test_telemetry_span_stack_is_thread_local():
    tracer = TelemetryTracer()
    barrier = threading.Barrier(2)
    parents: dict[str, str] = {}
    children: dict[str, str] = {}
    errors: list[BaseException] = []

    def worker(name: str) -> None:
        try:
            with tracer.start_span("parent", {"worker": name}) as parent:
                parents[name] = parent.span_id
                barrier.wait(timeout=5)
                assert tracer.current_span_id == parent.span_id
                with tracer.start_span("child") as child:
                    children[name] = child.span_id
                    barrier.wait(timeout=5)
                    assert child.parent_span_id == parent.span_id
                    assert tracer.current_span_id == child.span_id
                assert tracer.current_span_id == parent.span_id
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(name,)) for name in ("one", "two")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert errors == []
    assert len(set(parents.values())) == 2
    assert len(set(children.values())) == 2
    assert tracer.current_span_id is None
    spans = tracer.snapshot()
    assert len(spans) == 4
    for name, child_id in children.items():
        child = next(span for span in spans if span["span_id"] == child_id)
        assert child["parent_span_id"] == parents[name]


def test_runtime_records_turn_tool_spans_and_replayable_tool_calls(tmp_path: Path):
    (tmp_path / "one.txt").write_text("one", encoding="utf-8")
    (tmp_path / "two.txt").write_text("two", encoding="utf-8")
    calls = {"count": 0}

    def adapter(messages, schemas):
        calls["count"] += 1
        if calls["count"] == 1:
            return ModelTurnResponse(
                content="Reading both files",
                tool_calls=[
                    ToolCallRequest(call_id="read-one", tool_name="Read", arguments={"path": "one.txt"}),
                    ToolCallRequest(call_id="read-two", tool_name="Read", arguments={"path": "two.txt"}),
                ],
                input_tokens=10,
                output_tokens=5,
                cost_usd=0.001,
            )
        return ModelTurnResponse(content="Done", input_tokens=4, output_tokens=2, cost_usd=0.001)

    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        providers={"mock": ProviderConfig(name="mock", model="offline", adapter=adapter)},
        permission_mode=PermissionMode.ACCEPT_EDITS,
        auto_verify=False,
    )
    result = runtime.run("Read both files")
    assert result.status == "completed"

    replayer = TranscriptReplayer.from_file(runtime.transcript.transcript_path)
    tool_calls = replayer.replay_tool_calls()
    assert {call["tool"] for call in tool_calls} == {"Read"}
    assert {call["call_id"] for call in tool_calls} == {"read-one", "read-two"}
    assert all(call["ok"] is True for call in tool_calls)
    assert replayer.verify_hash_chain() is True

    spans = replayer.get_spans()
    run_span = next(span for span in spans if span["name"] == "forge.run")
    turns = [span for span in spans if span["name"] == "agent.turn"]
    tools = [span for span in spans if span["name"] == "tool.execute"]
    assert len(turns) == 2
    assert len(tools) == 2
    assert all(span["parent_span_id"] == run_span["span_id"] for span in turns)
    turn_ids = {span["span_id"] for span in turns}
    assert all(span["parent_span_id"] in turn_ids for span in tools)
    assert {call["parent_span_id"] for call in tool_calls}.issubset(turn_ids)


def test_concurrent_subagents_have_isolated_parent_child_spans(tmp_path: Path):
    recorder = TranscriptRecorder(tmp_path / "subagents.jsonl", session_id="subagents")
    tracer = TelemetryTracer(recorder=recorder)
    specs = {
        name: SubagentSpec(name=name, description=name, model="offline", prompt=f"Act as {name}.")
        for name in ("explorer", "reviewer")
    }

    def model_factory(model):
        return lambda messages, schemas: ModelTurnResponse(
            content="Summary", input_tokens=5, output_tokens=2, cost_usd=0.001
        )

    scheduler = SubagentScheduler(
        specs,
        model_factory,
        lambda spec: ToolRegistry(PermissionEngine(mode=PermissionMode.ASK, auto_load=False)),
        max_concurrency=2,
        telemetry=tracer,
        transcript=recorder,
    )
    with tracer.start_span("parent") as parent:
        results = scheduler.run_concurrent(
            [
                SubagentTask(agent_name="explorer", goal="Explore"),
                SubagentTask(agent_name="reviewer", goal="Review"),
            ]
        )

    assert all(result.status == "completed" for result in results)
    spans = tracer.snapshot()
    subagents = [span for span in spans if span["name"] == "subagent.run"]
    turns = [span for span in spans if span["name"] == "agent.turn"]
    assert len(subagents) == 2
    assert len(turns) == 2
    assert all(span["parent_span_id"] == parent.span_id for span in subagents)
    subagent_ids = {span["span_id"] for span in subagents}
    assert all(span["parent_span_id"] in subagent_ids for span in turns)
    assert TranscriptReplayer.from_file(recorder.transcript_path).verify_hash_chain() is True


def test_dashboard_serves_live_json_span_tree_and_html(tmp_path: Path):
    transcript_path = tmp_path / "dashboard.jsonl"
    recorder = TranscriptRecorder(transcript_path, session_id="dashboard-session")
    tracer = TelemetryTracer(recorder=recorder)
    with tracer.start_span("forge.run") as root:
        with tracer.start_span("agent.turn", {"turn": 1}) as turn:
            with tracer.start_span("tool.execute", {"tool": "Read"}):
                pass
    recorder.record("model_call", {
        "provider": "mock",
        "input_tokens": 12,
        "output_tokens": 8,
        "cost_usd": 0.03,
        "hard_cap_usd": 0.60,
    })
    recorder.record("tool_call", {"tool": "Read", "call_id": "read-1", "ok": True})

    with ForgeDashboardServer(transcript_path=transcript_path, port=0) as server:
        with urllib.request.urlopen(server.url + "/api/state", timeout=5) as response:
            state = json.load(response)
        with urllib.request.urlopen(server.url + "/", timeout=5) as response:
            html = response.read().decode("utf-8")
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(server.url + "/missing", timeout=5)

    assert state["session_id"] == "dashboard-session"
    assert state["usage"]["input_tokens"] == 12
    assert state["usage"]["output_tokens"] == 8
    assert state["usage"]["cost_usd"] == pytest.approx(0.03)
    assert state["totals"] == {"turns": 1, "tool_calls": 1, "subagents": 0}
    assert state["spans"][0]["span_id"] == root.span_id
    assert state["spans"][0]["children"][0]["span_id"] == turn.span_id
    assert "FORGE Observability" in html
    assert "/api/state" in html
    assert missing.value.code == 404


def test_dashboard_cli_entry_point_dispatches_options(monkeypatch):
    import forge.main as main_module

    captured = {}

    def fake_dashboard(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(main_module, "run_dashboard", fake_dashboard)
    assert main_module.run([
        "dashboard",
        "--dashboard-host",
        "127.0.0.1",
        "--dashboard-port",
        "9001",
        "--dashboard-session",
        "session-123",
    ]) == 0
    assert captured == {
        "host": "127.0.0.1",
        "port": 9001,
        "session_id": "session-123",
    }