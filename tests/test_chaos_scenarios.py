import errno
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

from forge.cli.headless import ForgeExitCode, run_headless
from forge.context.engine import ToolOutputStore
from forge.orchestrator.loop import AgenticLoop, LoopLimits, ModelTurnResponse
from forge.orchestrator.model_router import ModelRouter, ProviderConfig, ProviderError
from forge.orchestrator.providers import OpenAIProviderAdapter
from forge.orchestrator.subagents import SubagentScheduler, SubagentSpec, SubagentTask
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.sandbox.worktrees import GitWorktreeManager
from forge.state.checkpoints import CheckpointManager
from forge.state.telemetry import TranscriptRecorder
from forge.tools import base as tools_base
from forge.tools.base import ToolResult
from forge.tools.file_tools import FileToolSet, ReadInput, WriteInput
from forge.tools.registry import ToolCallRequest, ToolRegistry


class _HTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def read(self) -> bytes:
        return self._payload


def _completion_payload(content: str = "", tool_calls: list[dict] | None = None) -> dict:
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "choices": [{"message": message}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }


def _write_tool_call(call_id: str, path: str, content: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "Write",
            "arguments": json.dumps({"path": path, "content": content}),
        },
    }


def _parse_stream_events(stream: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]


def _init_repo(repo: Path) -> None:
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "forge@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "FORGE Test"], cwd=repo, check=True)
    (repo / "shared.txt").write_text("base line\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=repo, check=True, capture_output=True)


def test_network_cut_mid_run_fails_over_without_duplicate_or_corrupt_writes(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "result.txt"
    files = FileToolSet(tmp_path)
    write_calls: list[str] = []

    def tracked_write(params: WriteInput) -> ToolResult:
        write_calls.append(params.content)
        return files.write(params)

    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS))
    registry.register("Write", "Write a file", WriteInput, tracked_write, lambda p: p.path)
    checkpoints = CheckpointManager(tmp_path, session_id="network-cut", store_root=tmp_path / "sessions")

    def checkpoint(messages, touched_files) -> None:
        checkpoints.save_checkpoint(checkpoints.current_turn + 1, messages, touched_files)

    primary = OpenAIProviderAdapter(api_key="offline-test-key", model="gpt-test")
    transport_calls = {"count": 0}

    def disconnected_urlopen(request, timeout):
        transport_calls["count"] += 1
        if transport_calls["count"] == 1:
            return _HTTPResponse(_completion_payload(tool_calls=[
                _write_tool_call("write-once", "result.txt", "complete payload\n")
            ]))
        raise urllib.error.URLError(ConnectionResetError("connection reset mid-response"))

    monkeypatch.setattr("forge.orchestrator.providers.urllib.request.urlopen", disconnected_urlopen)

    fallback_messages: list[list[dict]] = []

    def fallback(messages, schemas):
        fallback_messages.append([dict(message) for message in messages])
        return ModelTurnResponse(content="Recovered after transport disconnect.", input_tokens=5, output_tokens=2)

    router = ModelRouter(
        providers={
            "primary": ProviderConfig(name="primary", model="gpt-test", adapter=primary),
            "backup": ProviderConfig(name="backup", model="offline-backup", adapter=fallback),
        },
        role_routes={"default": ["primary", "backup"]},
        max_retries=0,
        free_tier_pacing=False,
    )
    result = AgenticLoop(
        model_fn=lambda messages, schemas: router.call("default", messages, schemas)[1],
        registry=registry,
        checkpoint_callback=checkpoint,
        limits=LoopLimits(max_turns=4),
    ).run("Write one durable result")

    assert result.status == "completed"
    assert result.turns_used == 2
    assert write_calls == ["complete payload\n"]
    assert target.read_text(encoding="utf-8") == "complete payload\n"
    assert transport_calls["count"] == 2
    assert len(fallback_messages) == 1
    observations = [message for message in fallback_messages[0] if message.get("role") == "tool"]
    assert len(observations) == 1
    assert ToolResult.model_validate_json(observations[0]["content"]).ok is True
    _, resumed = CheckpointManager.resume(tmp_path, "network-cut", store_root=tmp_path / "sessions")
    assert resumed.current_turn == 2
    assert resumed.messages[-1]["content"] == "Recovered after transport disconnect."
    assert target.read_text(encoding="utf-8") == "complete payload\n"


def test_provider_outage_retries_5xx_and_429_then_fails_over(tmp_path: Path) -> None:
    primary_calls = {"count": 0}
    fallback_calls = {"count": 0}
    sleeps: list[float] = []

    def primary(messages, schemas):
        primary_calls["count"] += 1
        if primary_calls["count"] == 1:
            raise ProviderError("primary unavailable", status_code=503)
        raise ProviderError("rate limited", status_code=429, retry_after=0.0)

    def fallback(messages, schemas):
        fallback_calls["count"] += 1
        return ModelTurnResponse(content="fallback succeeded", input_tokens=8, output_tokens=3, cost_usd=0.001)

    router = ModelRouter(
        providers={
            "primary": ProviderConfig(name="primary", model="gpt-test", adapter=primary),
            "backup": ProviderConfig(name="backup", model="offline-backup", adapter=fallback),
        },
        role_routes={"default": ["primary", "backup"]},
        max_retries=1,
        base_delay_sec=0.0,
        free_tier_pacing=False,
        sleep_fn=sleeps.append,
        random_fn=lambda low, high: 0.0,
    )

    provider, response = router.call("default", [{"role": "user", "content": "hello"}], [])

    assert provider == "backup"
    assert response.content == "fallback succeeded"
    assert primary_calls["count"] == 2
    assert fallback_calls["count"] == 1
    assert sleeps == [0.0]
    assert router.cost_meter.reserved_usd == 0.0
    assert router.cost_meter.total_cost_usd == 0.001
    assert router.cost_meter.by_provider == {"backup": 0.001}


def test_real_sigkill_mid_edit_resumes_without_corrupted_state(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    store = tmp_path / "sessions"
    workspace.mkdir()
    target = workspace / "app.py"
    target.write_text("version = 1\n", encoding="utf-8")

    child_source = r'''
import sys
import time
from pathlib import Path
from forge.state.checkpoints import CheckpointManager
from forge.tools import base
from forge.tools.file_tools import EditInput, FileToolSet, ReadInput

workspace = Path(sys.argv[1])
store = Path(sys.argv[2])
manager = CheckpointManager(workspace, session_id="killed-edit", store_root=store)
manager.save_checkpoint(
    1,
    [{"role": "user", "content": "checkpoint before editing"}],
    ["app.py"],
)
files = FileToolSet(workspace)
assert files.read(ReadInput(path="app.py")).ok
original_replace = base.os.replace

def pause_before_replace(source, destination):
    print("EDIT_AT_ATOMIC_REPLACE", flush=True)
    while True:
        time.sleep(1)

base.os.replace = pause_before_replace
files.edit(EditInput(path="app.py", old_string="version = 1", new_string="version = 2"))
'''
    env = os.environ.copy()
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [src_root, env.get("PYTHONPATH")]))
    process = subprocess.Popen(
        [sys.executable, "-c", child_source, str(workspace), str(store)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    try:
        deadline = time.monotonic() + 15
        temporary_files: list[Path] = []
        while time.monotonic() < deadline:
            temporary_files = list(workspace.glob(".forge_tmp_*"))
            if temporary_files and process.poll() is None:
                break
            if process.poll() is not None:
                stdout, stderr = process.communicate()
                raise AssertionError(f"Child exited before mid-edit kill: {stdout}\n{stderr}")
            time.sleep(0.02)
        else:
            raise AssertionError("Child did not reach the interrupted atomic edit")

        assert target.read_text(encoding="utf-8") == "version = 1\n"
        assert temporary_files
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/F"],
                check=True,
                capture_output=True,
            )
        else:
            os.kill(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()

    assert process.returncode != 0
    assert target.read_text(encoding="utf-8") == "version = 1\n"
    session_payload = json.loads((store / "killed-edit" / "session.json").read_text(encoding="utf-8"))
    assert session_payload["current_turn"] == 1

    _, state = CheckpointManager.resume(workspace, "killed-edit", store_root=store)
    assert state.current_turn == 1
    assert state.messages == [{"role": "user", "content": "checkpoint before editing"}]
    assert state.tracked_files == ["app.py"]
    assert target.read_text(encoding="utf-8") == "version = 1\n"


def test_disk_full_enospc_is_structured_and_preserves_existing_files(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "durable.txt"
    target.write_text("original payload\n", encoding="utf-8")
    files = FileToolSet(tmp_path)
    assert files.read(ReadInput(path="durable.txt")).ok is True
    registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS))
    registry.register("Write", "Write a file", WriteInput, files.write, lambda p: p.path)

    def enospc(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(tools_base.os, "replace", enospc)
        write_result = registry.execute_one(ToolCallRequest(
            call_id="disk-full-write",
            tool_name="Write",
            arguments={"path": "durable.txt", "content": "replacement payload\n"},
        ))
    assert write_result.ok is False
    assert write_result.error_code == "TOOL_EXECUTION_ERROR"
    assert "ENOSPC" in write_result.error_message or "No space left on device" in write_result.error_message
    assert target.read_text(encoding="utf-8") == "original payload\n"
    assert list(tmp_path.glob(".forge_tmp_*")) == []

    checkpoints = CheckpointManager(tmp_path, session_id="disk-full", store_root=tmp_path / "sessions")
    checkpoints.save_checkpoint(1, [{"role": "user", "content": "safe"}], ["durable.txt"])
    session_file = checkpoints.session_file
    original_session = session_file.read_bytes()

    def failing_checkpoint(messages, touched_files) -> None:
        checkpoints.save_checkpoint(2, messages, touched_files)

    checkpoint_stream = io.StringIO()
    with monkeypatch.context() as patch:
        patch.setattr("forge.state.checkpoints.os.replace", enospc)
        checkpoint_exit = run_headless(
            AgenticLoop(
                model_fn=lambda messages, schemas: ModelTurnResponse(content="done"),
                registry=ToolRegistry(PermissionEngine(mode=PermissionMode.ASK)),
                checkpoint_callback=failing_checkpoint,
            ),
            prompt="trigger checkpoint",
            output_format="stream-json",
            out_stream=checkpoint_stream,
        )
    assert checkpoint_exit == ForgeExitCode.RUNTIME_ERROR
    checkpoint_error = next(event for event in _parse_stream_events(checkpoint_stream) if event["type"] == "error")
    assert checkpoint_error["code"] == "RUNTIME_ERROR"
    assert "No space left on device" in checkpoint_error["message"]
    assert session_file.read_bytes() == original_session
    assert checkpoints.current_turn == 1

    artifact_dir = tmp_path / "artifacts"
    artifact_store = ToolOutputStore(store_dir=artifact_dir, max_chars=20)
    original_raw = "original artifact " * 10
    _, original_artifact_id = artifact_store.process_output(original_raw)
    original_artifact = artifact_dir / f"{original_artifact_id}.txt"
    original_artifact_bytes = original_artifact.read_bytes()
    new_raw = "new artifact " * 10
    serialized_output = ToolResult(ok=True, output=new_raw).model_dump_json()
    new_artifact_id = hashlib.sha256(serialized_output.encode("utf-8")).hexdigest()[:12]
    new_artifact = artifact_dir / f"{new_artifact_id}.txt"

    original_replace = tools_base.os.replace

    def fail_artifact_replace(source, destination):
        if Path(destination) == new_artifact:
            raise OSError(errno.ENOSPC, "No space left on device")
        return original_replace(source, destination)

    artifact_registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    artifact_registry.register(
        "Read",
        "Return a large output",
        ReadInput,
        lambda params: ToolResult(ok=True, output=new_raw),
        lambda p: p.path,
    )
    artifact_turn = {"count": 0}

    def artifact_model(messages, schemas):
        artifact_turn["count"] += 1
        if artifact_turn["count"] == 1:
            return ModelTurnResponse(tool_calls=[ToolCallRequest(
                call_id="large-output",
                tool_name="Read",
                arguments={"path": "unused"},
            )])
        return ModelTurnResponse(content="done")

    artifact_stream = io.StringIO()
    with monkeypatch.context() as patch:
        patch.setattr(tools_base.os, "replace", fail_artifact_replace)
        artifact_exit = run_headless(
            AgenticLoop(
                model_fn=artifact_model,
                registry=artifact_registry,
                output_store=artifact_store,
            ),
            prompt="trigger artifact",
            output_format="stream-json",
            out_stream=artifact_stream,
        )
    assert artifact_exit == ForgeExitCode.RUNTIME_ERROR
    artifact_error = next(event for event in _parse_stream_events(artifact_stream) if event["type"] == "error")
    assert artifact_error["code"] == "RUNTIME_ERROR"
    assert "No space left on device" in artifact_error["message"]
    assert original_artifact.read_bytes() == original_artifact_bytes
    assert not new_artifact.exists()

    transcript_path = tmp_path / "transcript.jsonl"
    recorder = TranscriptRecorder(transcript_path, session_id="disk-full")
    recorder.record("baseline", {"safe": True})
    original_transcript = transcript_path.read_bytes()
    original_record = recorder.record

    def fail_transcript(event_type, data):
        if event_type == "tool_call":
            raise OSError(errno.ENOSPC, "No space left on device")
        return original_record(event_type, data)

    transcript_registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    transcript_registry.register(
        "Noop",
        "Return success",
        WriteInput,
        lambda params: ToolResult(ok=True, output="safe"),
        lambda p: "noop",
    )
    transcript_model = lambda messages, schemas: ModelTurnResponse(tool_calls=[ToolCallRequest(
        call_id="noop",
        tool_name="Noop",
        arguments={"path": "unused", "content": "unused"},
    )])
    transcript_stream = io.StringIO()
    with monkeypatch.context() as patch:
        patch.setattr(recorder, "record", fail_transcript)
        transcript_exit = run_headless(
            AgenticLoop(model_fn=transcript_model, registry=transcript_registry, transcript=recorder),
            prompt="trigger transcript",
            output_format="stream-json",
            out_stream=transcript_stream,
        )
    assert transcript_exit == ForgeExitCode.RUNTIME_ERROR
    transcript_error = next(event for event in _parse_stream_events(transcript_stream) if event["type"] == "error")
    assert transcript_error["code"] == "RUNTIME_ERROR"
    assert "No space left on device" in transcript_error["message"]
    assert transcript_path.read_bytes() == original_transcript


def test_concurrent_implementer_merge_conflict_preserves_details_and_escalates(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "worktrees")
    spec = SubagentSpec(
        name="implementer",
        description="edit shared file",
        model="offline",
        tools=["Read", "Write"],
        prompt="Edit the shared file in your isolated worktree.",
    )

    def model_factory(model_name: str):
        def model(messages, schemas):
            goal = messages[1]["content"]
            observations = [message for message in messages if message.get("role") == "tool"]
            if not observations:
                return ModelTurnResponse(tool_calls=[ToolCallRequest(
                    call_id="read", tool_name="Read", arguments={"path": "shared.txt"}
                )])
            if len(observations) == 1:
                return ModelTurnResponse(tool_calls=[ToolCallRequest(
                    call_id="write",
                    tool_name="Write",
                    arguments={"path": "shared.txt", "content": f"change from {goal}\n"},
                )])
            return ModelTurnResponse(content=f"Implemented {goal}")

        return model

    scheduler = SubagentScheduler(
        {"implementer": spec},
        model_factory,
        lambda current_spec: ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS)),
        max_concurrency=2,
        worktree_manager=manager,
    )
    results = scheduler.run_concurrent([
        SubagentTask(agent_name="implementer", goal="agent-a", task_id="chaos-a"),
        SubagentTask(agent_name="implementer", goal="agent-b", task_id="chaos-b"),
    ])

    assert sorted(result.status for result in results) == ["completed", "conflict"]
    conflict = next(result for result in results if result.status == "conflict")
    assert conflict.escalation_required is True
    assert conflict.conflicts == ["shared.txt"]
    assert conflict.merge_details
    assert "Escalation is required" in conflict.summary
    assert conflict.branch_name is not None
    assert conflict.worktree_path is not None
    assert conflict.worktree_path.is_dir()
    assert (conflict.worktree_path / "shared.txt").read_text(encoding="utf-8") in {
        "change from agent-a\n",
        "change from agent-b\n",
    }
    assert (repo / "shared.txt").read_text(encoding="utf-8") != "base line\n"
    preserved = next(info for info in manager._active.values() if info.branch_name == conflict.branch_name)
    branch = subprocess.run(
        ["git", "branch", "--list", conflict.branch_name],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    assert conflict.branch_name in branch.stdout
    manager.cleanup_worktree(preserved)
