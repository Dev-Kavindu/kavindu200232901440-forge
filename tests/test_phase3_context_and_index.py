from pathlib import Path

from forge.context.engine import ToolOutputStore
from forge.orchestrator.loop import AgenticLoop, LoopLimits, ModelTurnResponse
from forge.orchestrator.model_router import ProviderConfig
from forge.policy.permissions import Decision, PermissionEngine, PermissionMode
from forge.runtime import ForgeRuntime
from forge.tools.file_tools import FileToolSet, ReadInput
from forge.tools.registry import ToolCallRequest, ToolRegistry


def test_loop_offloads_large_tool_output_to_store(tmp_path: Path) -> None:
    big_file = tmp_path / "huge.txt"
    big_file.write_text("A" * 6000, encoding="utf-8")

    engine = PermissionEngine(mode=PermissionMode.ACCEPT_EDITS)
    registry = ToolRegistry(engine)
    file_tools = FileToolSet(tmp_path)
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)

    store = ToolOutputStore(store_dir=tmp_path / ".forge" / "artifacts", max_chars=500)
    turn = {"n": 0}

    def model_fn(messages, schemas):
        turn["n"] += 1
        if turn["n"] == 1:
            return ModelTurnResponse(
                content="Reading huge file",
                tool_calls=[ToolCallRequest(call_id="c1", tool_name="Read", arguments={"path": "huge.txt"})],
            )
        return ModelTurnResponse(content="Done")

    loop = AgenticLoop(model_fn=model_fn, registry=registry, output_store=store)
    result = loop.run("Read huge.txt")

    assert result.status == "completed"
    tool_msg = next(m for m in result.messages if m.get("role") == "tool")
    assert "OUTPUT TRUNCATED" in tool_msg["content"]
    assert "artifact_id=" in tool_msg["content"]
    assert len(list((tmp_path / ".forge" / "artifacts").glob("*.txt"))) == 1


def test_runtime_saves_touched_files_in_checkpoint(tmp_path: Path) -> None:
    turn = {"n": 0}

    def adapter(messages, schemas):
        turn["n"] += 1
        if turn["n"] == 1:
            return ModelTurnResponse(
                content="Creating file",
                tool_calls=[
                    ToolCallRequest(
                        call_id="w1",
                        tool_name="Write",
                        arguments={"path": "hello.py", "content": "print('ok')\n"},
                    )
                ],
            )
        return ModelTurnResponse(content="Created hello.py")

    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        permission_mode=PermissionMode.ACCEPT_EDITS,
        providers={"mock": ProviderConfig(name="mock", model="mock-1", adapter=adapter)},
    )
    result = runtime.run("Create hello.py", limits=LoopLimits(max_turns=5))

    assert result.status == "completed"
    assert result.touched_files == ["hello.py"]
    _, state = runtime.resume(runtime.session_id)
    assert "hello.py" in state.tracked_files


def test_symbol_search_tool_registered_and_read_only(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text(
        "def compute_total(a, b):\n    return a + b\n\nresult = compute_total(1, 2)\n",
        encoding="utf-8",
    )
    ignored = tmp_path / ".next" / "chunk.js"
    ignored.parent.mkdir(parents=True)
    ignored.write_text("function compute_total() {}\n", encoding="utf-8")

    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        permission_mode=PermissionMode.PLAN,
        dry_run=True,
    )

    # Read-only allowed even in PLAN mode
    assert runtime.permissions.check("SymbolSearch", "compute_total").decision == Decision.ALLOW

    results = runtime.registry.execute_parallel([
        ToolCallRequest(call_id="s1", tool_name="SymbolSearch", arguments={"query": "compute_total", "mode": "definition"}),
        ToolCallRequest(call_id="s2", tool_name="SymbolSearch", arguments={"query": "compute_total", "mode": "references"}),
        ToolCallRequest(call_id="s3", tool_name="SymbolSearch", arguments={"query": "compute_total", "mode": "semantic"}),
    ])

    def_res = results["s1"]
    assert def_res.ok is True
    assert def_res.output["count"] == 1
    assert def_res.output["results"][0]["file"] == "calc.py"

    ref_res = results["s2"]
    assert ref_res.ok is True
    assert ref_res.output["count"] >= 1

    sem_res = results["s3"]
    assert sem_res.ok is True
    assert sem_res.output["results"][0]["file"] == "calc.py"