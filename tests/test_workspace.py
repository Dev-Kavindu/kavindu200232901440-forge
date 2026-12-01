from pathlib import Path

import pytest

from forge.workspace import RootKind, WorkspaceRegistry
from forge.workspace import WorkspaceExclusionPolicy
from forge.memory.code_index import CodeIndex, SymbolSearchInput
from forge.memory.forge_md import ForgeMemoryManager
from forge.cli.commands_and_skills import LazySkillRegistry
from forge.orchestrator.subagents import ensure_default_subagents, load_subagents
from forge.policy.permissions import Decision, PermissionEngine, PermissionMode


def test_workspace_registry_discovers_projects_without_activating_them(tmp_path: Path):
    workspace = tmp_path / "workspace"
    additional = tmp_path / "shared"
    reference = workspace / "claude code" / "src new"
    (workspace / "services" / "api").mkdir(parents=True)
    additional.mkdir()
    reference.mkdir(parents=True)
    (workspace / "pyproject.toml").write_text("[project]\nname='workspace'\n", encoding="utf-8")
    (workspace / "services" / "api" / "package.json").write_text("{}", encoding="utf-8")
    (reference / "package.json").write_text('{"name":"reference"}', encoding="utf-8")

    registry = WorkspaceRegistry(workspace, additional_roots=[additional])

    assert [root.kind for root in registry.roots] == [
        RootKind.PRIMARY,
        RootKind.ADDITIONAL_READ_ONLY,
    ]
    projects = registry.discover_projects()
    assert {(project.root_name, project.marker) for project in projects} == {
        ("primary", "pyproject.toml"),
        ("primary", "package.json"),
    }
    assert all("src new" not in str(project.path).casefold() for project in projects)
    assert registry.resolve_path("@additional-1") == additional.resolve()


def test_workspace_registry_rejects_duplicate_and_overlapping_roots(tmp_path: Path):
    workspace = tmp_path / "workspace"
    nested = workspace / "nested"
    nested.mkdir(parents=True)

    with pytest.raises(ValueError, match="must not overlap"):
        WorkspaceRegistry(workspace, additional_roots=[nested])
    with pytest.raises(ValueError, match="must not overlap"):
        WorkspaceRegistry(workspace, additional_roots=[workspace])


def test_workspace_registry_resolves_symlink_aliases_to_reference_exclusion(tmp_path: Path):
    workspace = tmp_path / "workspace"
    reference = workspace / "claude code" / "src new"
    reference.mkdir(parents=True)
    (reference / "reference.py").write_text("def reference_only():\n    pass\n", encoding="utf-8")
    alias = workspace / "alias"
    try:
        alias.symlink_to(reference, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation is not permitted on this platform.")

    registry = WorkspaceRegistry(workspace)

    with pytest.raises(PermissionError, match="outside approved"):
        registry.resolve_path("alias/reference.py")
    assert not any(path.name == "reference.py" for _, path in registry.iter_files())


def test_root_registration_invalidates_index_generation(tmp_path: Path):
    workspace = tmp_path / "workspace"
    shared = tmp_path / "shared"
    workspace.mkdir()
    shared.mkdir()
    (shared / "shared.py").write_text("def shared_symbol():\n    pass\n", encoding="utf-8")
    registry = WorkspaceRegistry(workspace)
    index = CodeIndex(workspace, workspace_registry=registry)

    before = index.search_tool(SymbolSearchInput(query="shared_symbol"))
    generation = registry.generation
    root = registry.register_root(shared, name="shared")
    after = index.search_tool(SymbolSearchInput(query="shared_symbol"))

    assert before.output["count"] == 0
    assert registry.generation == generation + 1
    assert root.cache_generation == registry.generation
    assert after.output["count"] == 1


def test_explicit_worktree_root_remains_scannable_without_scanning_nested_worktrees(tmp_path: Path):
    worktree = tmp_path / ".forge" / "worktrees" / "active"
    (worktree / "src").mkdir(parents=True)
    (worktree / "src" / "active.py").write_text("active = True\n", encoding="utf-8")
    (worktree / ".forge" / "worktrees" / "nested").mkdir(parents=True)
    (worktree / ".forge" / "worktrees" / "nested" / "ignored.py").write_text(
        "ignored = True\n", encoding="utf-8"
    )

    registry = WorkspaceRegistry(worktree)
    scanned = {path.relative_to(worktree).as_posix() for _, path in registry.iter_files()}

    assert scanned == {"src/active.py"}


def test_reference_tree_is_excluded_from_memory_and_skill_loading(tmp_path: Path):
    workspace = tmp_path / "workspace"
    reference = workspace / "claude code" / "src new"
    skills = reference / "skills"
    skills.mkdir(parents=True)
    (reference / "FORGE.md").write_text("reference memory", encoding="utf-8")
    (skills / "example.md").write_text(
        "---\nname: reference-skill\ndescription: hidden\n---\nreference body",
        encoding="utf-8",
    )
    policy = WorkspaceExclusionPolicy((workspace,))

    memory = ForgeMemoryManager(workspace, exclusion_policy=policy)
    skill_registry = LazySkillRegistry(skills, exclusion_policy=policy)

    assert "reference memory" not in memory.load_hierarchy(target_dir=reference)
    assert "reference-skill" not in skill_registry.get_index_prompt()
    assert skill_registry._index == {}


def test_reference_tree_cannot_supply_or_receive_subagent_configuration(tmp_path: Path):
    workspace = tmp_path / "workspace"
    reference_agents = workspace / "claude code" / "src new" / "agents"
    reference_agents.mkdir(parents=True)
    (reference_agents / "not-for-forge.md").write_text(
        "---\nname: reference-agent\n---\nreference body",
        encoding="utf-8",
    )
    policy = WorkspaceExclusionPolicy((workspace,))

    assert load_subagents(reference_agents, exclusion_policy=policy) == {}
    with pytest.raises(PermissionError, match="Reference-tree"):
        ensure_default_subagents(reference_agents, exclusion_policy=policy)
    assert sorted(path.name for path in reference_agents.iterdir()) == ["not-for-forge.md"]


def test_reference_tree_commands_are_denied_even_when_edits_are_accepted(tmp_path: Path):
    workspace = tmp_path / "workspace"
    reference = workspace / "claude code" / "src new"
    reference.mkdir(parents=True)
    (reference / "reference.py").write_text("print('design only')\n", encoding="utf-8")
    alias = workspace / "reference-alias"
    try:
        alias.symlink_to(reference, target_is_directory=True)
    except OSError:
        alias = None
    permissions = PermissionEngine(
        mode=PermissionMode.ACCEPT_EDITS,
        workspace_root=workspace,
        exclusion_policy=WorkspaceExclusionPolicy((workspace,)),
    )

    direct = permissions.check("Bash", 'python "claude code/src new/reference.py"')
    assert direct.decision == Decision.DENY
    if alias is not None:
        symlink = permissions.check("Bash", "python reference-alias/reference.py")
        assert symlink.decision == Decision.DENY
