from pathlib import Path
from forge.orchestrator.loop import ModelTurnResponse
from forge.orchestrator.subagents import (
    SubagentScheduler,
    SubagentTask,
    ensure_default_subagents,
    load_subagents,
)
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.tools.registry import ToolRegistry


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