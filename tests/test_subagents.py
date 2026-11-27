from pathlib import Path
import subprocess
import threading

from forge.orchestrator import subagents as subagents_module
from forge.orchestrator.loop import ModelTurnResponse
from forge.orchestrator.subagents import (
    SubagentScheduler,
    SubagentSpec,
    SubagentTask,
    ensure_default_subagents,
    load_subagents,
)
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.sandbox.container import ExecutionSandbox, SandboxConfig
from forge.sandbox.worktrees import GitWorktreeManager
from forge.tools.bash_tool import BashInput
from forge.tools.registry import ToolCallRequest, ToolRegistry


def test_load_all_six_default_subagents(tmp_path: Path):
    agents_dir = tmp_path / ".forge" / "agents"
    ensure_default_subagents(agents_dir)

    specs = load_subagents(agents_dir)
    expected = {"explorer", "architect", "implementer", "tester", "reviewer", "security_auditor"}
    assert expected.issubset(specs.keys())
    assert "Read" in specs["explorer"].tools
    assert "Bash" in specs["implementer"].tools


def test_subagents_run_concurrently_with_isolated_contexts(tmp_path: Path):
    agents_dir = tmp_path / ".forge" / "agents"
    ensure_default_subagents(agents_dir)
    specs = load_subagents(agents_dir)

    seen_prompts: list[str] = []

    def model_factory(model_name: str):
        def fake_model(messages, schemas):
            # Isolated context: only system + user message on turn 1
            assert len(messages) == 2
            seen_prompts.append(messages[0]["content"])
            return ModelTurnResponse(
                content=f"[{model_name}] Summary for: {messages[1]['content']}",
                input_tokens=50,
                output_tokens=20,
                cost_usd=0.005,
            )
        return fake_model

    def registry_factory(spec):
        return ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))

    scheduler = SubagentScheduler(specs, model_factory, registry_factory, max_concurrency=3)
    results = scheduler.run_concurrent(
        [
            SubagentTask(agent_name="explorer", goal="Find auth files"),
            SubagentTask(agent_name="reviewer", goal="Check style"),
            SubagentTask(agent_name="security_auditor", goal="Audit secrets"),
        ]
    )

    assert len(results) == 3
    assert all(r.status == "completed" for r in results)
    assert "Find auth files" in results[0].summary
    assert len(seen_prompts) == 3


def test_implementer_subagent_uses_git_worktree(tmp_path: Path):
    agents_dir = tmp_path / ".forge" / "agents"
    ensure_default_subagents(agents_dir)
    specs = load_subagents(agents_dir)

    class FakeManager:
        def __init__(self):
            self.created = []
            self.committed = []
            self.merged = []
            self.cleaned = []

        def create_worktree(self, agent_id, base_ref="HEAD"):
            from forge.sandbox.worktrees import WorktreeInfo
            info = WorktreeInfo(agent_id, "forge/implementer-test", tmp_path / "worktree")
            self.created.append(info)
            return info

        def commit_worktree(self, info, message):
            self.committed.append((info, message))
            return True

        def merge_worktree(self, info):
            self.merged.append(info)

        def cleanup_worktree(self, info, delete_branch=True):
            self.cleaned.append(info)

    manager = FakeManager()
    scheduler = SubagentScheduler(
        specs,
        lambda model_name: (
            lambda messages, schemas: ModelTurnResponse(content="implemented", input_tokens=5, output_tokens=2)
        ),
        lambda spec: ToolRegistry(PermissionEngine(mode=PermissionMode.ASK)),
        worktree_manager=manager,
    )
    result = scheduler.run_one(SubagentTask(agent_name="implementer", goal="Implement fix"))

    assert result.status == "completed"
    assert len(manager.created) == 1
    assert len(manager.committed) == 1
    assert len(manager.merged) == 1
    assert len(manager.cleaned) == 1


def test_worktree_tools_inherit_configured_sandbox(tmp_path: Path):
    parent = ExecutionSandbox(SandboxConfig(
        tmp_path,
        backend="e2b",
        e2b_api_key="test-e2b-key-123456",
        allowlist=("example.com",),
    ))
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    spec = SubagentSpec(
        name="implementer",
        description="test",
        model="offline",
        tools=["Bash", "NotebookExecute"],
        prompt="test",
    )
    template = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    scheduler = SubagentScheduler(
        {},
        lambda model: lambda messages, schemas: ModelTurnResponse(content="done"),
        lambda spec: template,
        sandbox_factory=parent.for_workspace,
    )

    registry, bash = scheduler._build_worktree_registry(spec, worktree, template)
    notebook = registry._tools["NotebookExecute"].handler.__self__

    assert bash.sandbox is notebook.sandbox
    assert bash.sandbox.config.workspace_root == worktree.resolve()
    assert bash.sandbox.backend == "e2b"
    assert bash.sandbox.config.allowlist == ("example.com",)


def test_concurrent_implementers_write_only_in_their_worktrees(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "forge@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "FORGE Test"], cwd=repo, check=True)
    shared = repo / "shared.txt"
    shared.write_text("base line\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=repo, check=True, capture_output=True)

    agents_dir = tmp_path / ".forge" / "agents"
    ensure_default_subagents(agents_dir)
    specs = load_subagents(agents_dir)
    specs["implementer"].tools.append("SymbolSearch")
    tasks = [
        SubagentTask(agent_name="implementer", goal="agent-a", task_id="run-a"),
        SubagentTask(agent_name="implementer", goal="agent-b", task_id="run-b"),
    ]
    captured_loops: dict[str, object] = {}
    original_run = subagents_module.AgenticLoop.run

    def recording_run(loop, user_goal, *args, **kwargs):
        captured_loops[user_goal] = loop
        return original_run(loop, user_goal, *args, **kwargs)

    monkeypatch.setattr(subagents_module.AgenticLoop, "run", recording_run)

    def model_factory(model_name: str):
        def fake_model(messages, schemas):
            goal = messages[1]["content"]
            observations = [message for message in messages if message.get("role") == "tool"]
            if not observations:
                return ModelTurnResponse(
                    content="Reading shared file",
                    tool_calls=[
                        ToolCallRequest(call_id="read", tool_name="Read", arguments={"path": "shared.txt"})
                    ],
                )
            if len(observations) == 1:
                return ModelTurnResponse(
                    content=f"Writing {goal}",
                    tool_calls=[
                        ToolCallRequest(
                            call_id="write",
                            tool_name="Write",
                            arguments={"path": "shared.txt", "content": f"change from {goal}\n"},
                        )
                    ],
                )
            return ModelTurnResponse(content=f"Implemented {goal}")

        return fake_model

    manager = GitWorktreeManager(repo, worktrees_base=tmp_path / "worktrees")
    both_ready = threading.Barrier(2)
    original_merge = manager.merge_worktree

    def gated_merge(info):
        # Neither task may touch the main file before both isolated writes finish.
        assert shared.read_text(encoding="utf-8") == "base line\n"
        goal = "agent-a" if info.task_id == "run-a" else "agent-b"
        assert (info.path / "shared.txt").read_text(encoding="utf-8") == f"change from {goal}\n"
        loop = captured_loops[goal]
        assert loop.bash_tool is not None
        assert loop.bash_tool.cwd == info.path.resolve()
        assert loop.registry._tools["Write"].handler.__self__.workspace_root == info.path.resolve()
        assert loop.registry._tools["Glob"].handler.__self__.workspace_root == info.path.resolve()
        assert loop.registry._tools["SymbolSearch"].handler.__self__.workspace_root == info.path.resolve()
        escaped = loop.bash_tool.run(BashInput(command=f'cd "{repo}"'))
        assert escaped.ok is False
        assert escaped.error_code == "PATH_OUTSIDE_WORKSPACE"
        assert loop.bash_tool.cwd == info.path.resolve()
        both_ready.wait(timeout=10)
        return original_merge(info)

    manager.merge_worktree = gated_merge
    scheduler = SubagentScheduler(
        specs,
        model_factory,
        lambda spec: ToolRegistry(PermissionEngine(mode=PermissionMode.ACCEPT_EDITS)),
        max_concurrency=2,
        worktree_manager=manager,
    )
    results = scheduler.run_concurrent(tasks)

    assert sorted(result.status for result in results) == ["completed", "conflict"]
    conflict = next(result for result in results if result.status == "conflict")
    assert conflict.escalation_required is True
    assert conflict.conflicts == ["shared.txt"]
    assert conflict.branch_name is not None
    assert conflict.worktree_path is not None
    assert conflict.worktree_path.is_dir()
    assert "preserved" in conflict.summary
    assert len(manager._active) == 1
    preserved = next(info for info in manager._active.values() if info.branch_name == conflict.branch_name)
    assert preserved.task_id in {"run-a", "run-b"}
    branch = subprocess.run(
        ["git", "branch", "--list", conflict.branch_name],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    assert conflict.branch_name in branch.stdout
    manager.cleanup_worktree(preserved)


def test_runtime_delegate_subagent_uses_isolated_role_registry_and_spans(tmp_path: Path):
    from forge.orchestrator.model_router import ProviderConfig
    from forge.runtime import ForgeRuntime

    ensure_default_subagents(tmp_path / ".forge" / "agents")
    calls: list[tuple[str, list[dict], list[str]]] = []

    def adapter(messages, schemas):
        calls.append((messages[0]["content"], messages, [schema["name"] for schema in schemas]))
        assert len(messages) == 2
        return ModelTurnResponse(content="isolated explorer summary")

    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        providers={"mock": ProviderConfig(name="mock", model="offline", adapter=adapter)},
        role_routes={"default": ["mock"], "explorer": ["mock"]},
        auto_verify=False,
    )
    delegate_schema = next(schema for schema in runtime.registry.schemas() if schema["name"] == "DelegateSubagent")
    agent_schema = delegate_schema["parameters"]["properties"]["agent_name"]
    assert set(agent_schema["enum"]) == set(runtime.subagent_specs)
    assert "`explorer`" in delegate_schema["description"]
    assert "`explorer`" in agent_schema["description"]

    result = runtime.registry.execute_one(
        ToolCallRequest(
            call_id="delegate",
            tool_name="DelegateSubagent",
            arguments={"agent_name": "explorer", "goal": "Locate authentication flow"},
        ),
        approval_callback=lambda tool, target, reason: True,
    )

    assert result.ok is True
    assert result.output["status"] == "completed"
    assert result.output["summary"] == "isolated explorer summary"
    assert "messages" not in result.output
    assert calls[0][0].startswith("You are the Explorer subagent.")
    assert set(calls[0][2]) == {"Read", "Glob", "Grep"}
    spans = runtime.telemetry.snapshot()
    subagent_span = next(span for span in spans if span["name"] == "subagent.run")
    assert subagent_span["attributes"]["agent"] == "explorer"
    assert any(span["span_id"] == subagent_span["parent_span_id"] for span in spans)

    unknown = runtime.registry.execute_one(
        ToolCallRequest(
            call_id="unknown",
            tool_name="DelegateSubagent",
            arguments={"agent_name": "shell-operator", "goal": "Do work"},
        ),
        approval_callback=lambda tool, target, reason: True,
    )
    assert unknown.ok is False
    assert unknown.error_code == "INVALID_ARGUMENTS"
    assert "shell-operator" in unknown.error_message
    assert len(calls) == 1