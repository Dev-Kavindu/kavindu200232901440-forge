from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Optional, Sequence
import uuid
import yaml
from pydantic import BaseModel, Field, create_model
from forge.memory.code_index import CodeIndex, SymbolSearchInput
from forge.orchestrator.loop import AgenticLoop, LoopLimits, ModelCallable
from forge.orchestrator.model_router import ModelRouter
from forge.policy.hooks import HookEvent
from forge.sandbox.container import ExecutionSandbox
from forge.sandbox.worktrees import GitWorktreeManager
from forge.state.telemetry import TelemetryTracer, TranscriptRecorder
from forge.tools.bash_tool import BashInput, BashJobStatusInput, PersistentBashTool
from forge.tools.file_tools import EditInput, FileToolSet, MultiEditInput, ReadInput, WriteInput
from forge.tools.notebook_tools import NotebookEditInput, NotebookExecuteInput, NotebookToolSet
from forge.tools.base import ToolResult
from forge.tools.registry import ToolRegistry
from forge.tools.search_tools import (
    GlobInput,
    GrepInput,
    SearchAndTodoToolSet,
    TodoWriteInput,
)
from forge.workspace import WorkspaceExclusionPolicy


class DelegateSubagentInput(BaseModel):
    agent_name: str = Field(..., min_length=1, description="Configured subagent role to invoke.")
    goal: str = Field(..., min_length=1, description="Isolated task goal for the subagent.")
    max_turns: int = Field(12, ge=1, le=35, description="Maximum turns for this isolated subagent run.")


def build_delegate_subagent_input(agent_names: Sequence[str]) -> type[DelegateSubagentInput]:
    """Build a schema whose agent enum matches the runtime's configured subagents."""
    names = tuple(sorted(set(agent_names)))
    if not names:
        raise ValueError("At least one configured subagent is required for delegation.")
    allowed_names = ", ".join(f"`{name}`" for name in names)
    return create_model(
        "DelegateSubagentInput",
        __base__=DelegateSubagentInput,
        agent_name=(
            Literal.__getitem__(names),
            Field(
                ...,
                description=(
                    "Configured subagent role to invoke. "
                    f"Allowed values: {allowed_names}."
                ),
            ),
        ),
    )


class SubagentSpec(BaseModel):
    name: str
    description: str
    model: str
    tools: list[str] = Field(default_factory=list)
    prompt: str


@dataclass
class SubagentTask:
    agent_name: str
    goal: str
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)


@dataclass
class SubagentResult:
    agent_name: str
    status: str
    summary: str
    turns_used: int
    total_tokens: int
    total_cost_usd: float
    worktree_path: Optional[Path] = None
    branch_name: Optional[str] = None
    conflicts: list[str] = field(default_factory=list)
    merge_details: str = ""
    escalation_required: bool = False


DEFAULT_SUBAGENTS: dict[str, str] = {
    "explorer.md": """---
name: explorer
description: Fast read-only codebase explorer for locating symbols, files, and architecture.
model: gemini/gemini-3.5-flash-lite
tools:
  - Read
  - Glob
  - Grep
---
You are the Explorer subagent. Inspect the repository using read-only tools and return a concise, factual summary of relevant files, symbols, and call paths.
""",
    "architect.md": """---
name: architect
description: Designs technical plans, interfaces, and migration strategies.
model: gemini/gemini-3.8-flash
tools:
  - Read
  - Glob
  - Grep
---
You are the Architect subagent. Produce a clear, minimal design plan with exact file paths, interface contracts, and edge cases.
""",
    "implementer.md": """---
name: implementer
description: Writes and edits production code cleanly in an isolated workspace.
model: gemini/gemini-3.8-flash
tools:
  - Read
  - Write
  - Edit
  - MultiEdit
  - Glob
  - Grep
  - Bash
---
You are the Implementer subagent. Read files before editing, apply minimal exact edits, and verify your changes compile and pass tests.
""",
    "tester.md": """---
name: tester
description: Writes and executes automated tests and verifies edge cases.
model: gemini/gemini-3.8-flash
tools:
  - Read
  - Write
  - Edit
  - Glob
  - Grep
  - Bash
---
You are the Tester subagent. Write deterministic offline unit tests, run the test suite, and report exact pass/fail evidence.
""",
    "reviewer.md": """---
name: reviewer
description: Reviews diffs for correctness, maintainability, and adherence to specs.
model: gemini/gemini-3.8-flash
tools:
  - Read
  - Glob
  - Grep
---
You are the Reviewer subagent. Inspect the diff, flag bugs or missing edge cases, and return a prioritized review summary.
""",
    "security_auditor.md": """---
name: security_auditor
description: Audits code for prompt injection, secret leaks, and unsafe shell/file operations.
model: gemini/gemini-3.8-flash
tools:
  - Read
  - Glob
  - Grep
---
You are the Security Auditor subagent. Identify vulnerabilities, hardcoded secrets, injection vectors, and policy bypasses, then return a concise security report.
""",
}


def ensure_default_subagents(
    agents_dir: Path,
    exclusion_policy: WorkspaceExclusionPolicy | None = None,
) -> list[Path]:
    """Write the 6 required default subagent Markdown definitions if missing."""
    exclusions = exclusion_policy or WorkspaceExclusionPolicy((agents_dir,))
    if exclusions.is_reference_tree(agents_dir):
        raise PermissionError("Reference-tree paths are excluded from subagent configuration.")
    agents_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for filename, content in DEFAULT_SUBAGENTS.items():
        path = agents_dir / filename
        if not path.exists():
            path.write_text(content.strip() + "\n", encoding="utf-8")
        created.append(path)
    return created


def parse_subagent_markdown(
    path: Path,
    exclusion_policy: WorkspaceExclusionPolicy | None = None,
) -> SubagentSpec:
    """Parse a Markdown file with YAML frontmatter into a SubagentSpec."""
    exclusions = exclusion_policy or WorkspaceExclusionPolicy((path,))
    if exclusions.is_reference_tree(path):
        raise PermissionError("Reference-tree paths are excluded from subagent configuration.")
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"Subagent file '{path}' is missing YAML frontmatter.")

    parts = raw.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"Subagent file '{path}' has malformed YAML frontmatter.")

    meta = yaml.safe_load(parts[1]) or {}
    body = parts[2].strip()
    return SubagentSpec(
        name=meta["name"],
        description=meta.get("description", ""),
        model=meta.get("model", "gemini/gemini-3.8-flash"),
        tools=meta.get("tools", []),
        prompt=body,
    )


def load_subagents(
    agents_dir: Path,
    exclusion_policy: WorkspaceExclusionPolicy | None = None,
) -> dict[str, SubagentSpec]:
    """Load all subagent definitions from .forge/agents/*.md."""
    specs: dict[str, SubagentSpec] = {}
    exclusions = exclusion_policy or WorkspaceExclusionPolicy((agents_dir,))
    if not agents_dir.exists() or exclusions.is_reference_tree(agents_dir):
        return specs
    for md_file in sorted(agents_dir.glob("*.md")):
        if exclusions.is_reference_tree(md_file):
            continue
        spec = parse_subagent_markdown(md_file, exclusion_policy=exclusions)
        specs[spec.name] = spec
    return specs


class SubagentScheduler:
    """Runs subagents in isolated context windows concurrently and returns summaries only (FR-06)."""

    def __init__(
        self,
        specs: dict[str, SubagentSpec],
        model_factory: Callable[[str], ModelCallable],
        registry_factory: Callable[[SubagentSpec], ToolRegistry],
        max_concurrency: int = 4,
        worktree_manager: Optional[GitWorktreeManager] = None,
        approval_callback: Optional[Callable[[str, str, str], bool]] = None,
        model_router: Optional[ModelRouter] = None,
        telemetry: Optional[TelemetryTracer] = None,
        transcript: Optional[TranscriptRecorder] = None,
        sandbox_factory: Optional[Callable[[Path], ExecutionSandbox]] = None,
    ) -> None:
        self.specs = specs
        self.model_factory = model_factory
        self.registry_factory = registry_factory
        self.max_concurrency = max_concurrency
        self.worktree_manager = worktree_manager
        self.approval_callback = approval_callback
        self.model_router = model_router
        self.telemetry = telemetry
        self.transcript = transcript
        self.sandbox_factory = sandbox_factory

    def _build_worktree_registry(
        self,
        spec: SubagentSpec,
        worktree_path: Path,
        template: ToolRegistry,
    ) -> tuple[ToolRegistry, PersistentBashTool]:
        """Build fresh tools whose filesystem roots cannot reach the main workspace."""
        registry = ToolRegistry(
            template.policy_engine,
            hook_runner=template.hook_runner,
            telemetry=self.telemetry or template.telemetry,
        )
        code_index = CodeIndex(worktree_path)
        artifact_tool = template._tools.get("ReadArtifact")
        file_tools = FileToolSet(
            worktree_path,
            on_change=code_index.update_file,
            artifact_reader=artifact_tool.handler if artifact_tool is not None else None,
        )
        sandbox = self.sandbox_factory(worktree_path) if self.sandbox_factory is not None else None
        notebook_tools = NotebookToolSet(
            worktree_path,
            tracker=file_tools.tracker,
            on_change=code_index.update_file,
            sandbox=sandbox,
        )
        search_tools = SearchAndTodoToolSet(worktree_path)
        bash = PersistentBashTool(worktree_path, confine_to_workspace=True, sandbox=sandbox)
        core_tools = {
            "Read": ("Read a text file or artifact; prefer offset/limit for targeted line ranges.", ReadInput, file_tools.read, lambda p: p.path or p.artifact_id or ""),
            "Write": ("Create or replace a text file.", WriteInput, file_tools.write, lambda p: p.path),
            "Edit": ("Apply one exact text edit.", EditInput, file_tools.edit, lambda p: p.path),
            "MultiEdit": ("Apply multiple exact text edits atomically.", MultiEditInput, file_tools.multi_edit, lambda p: p.path),
            "NotebookEdit": ("Atomically edit, insert, or delete a notebook cell.", NotebookEditInput, notebook_tools.edit, lambda p: p.path),
            "NotebookExecute": ("Execute notebook code cells in a subprocess.", NotebookExecuteInput, notebook_tools.execute, lambda p: p.path),
            "Bash": ("Run a shell command.", BashInput, bash.run, lambda p: p.command),
            "BashJobStatus": ("Poll or stop a background Bash job.", BashJobStatusInput, bash.job_status, lambda p: f"{p.action}:{p.job_id}"),
            "Glob": ("Find files using a glob pattern.", GlobInput, search_tools.glob, lambda p: p.path or str(worktree_path)),
            "Grep": ("Search file contents.", GrepInput, search_tools.grep, lambda p: p.path or str(worktree_path)),
            "TodoWrite": ("Update the live task list.", TodoWriteInput, search_tools.todo_write, lambda p: "plan"),
            "SymbolSearch": (
                "Find function/class definitions, references, or semantically relevant files.",
                SymbolSearchInput,
                code_index.search_tool,
                lambda p: p.query,
            ),
        }
        allowed = set(spec.tools)
        for name, (description, input_model, handler, target_extractor) in core_tools.items():
            if not allowed or name in allowed:
                registry.register(name, description, input_model, handler, target_extractor)

        # Preserve extension tools supplied by the caller without retaining core handlers.
        for name, tool in template._tools.items():
            if name not in core_tools and (not allowed or name in allowed):
                registry.register(
                    name,
                    tool.description,
                    tool.input_model,
                    tool.handler,
                    tool.target_extractor,
                )
        return registry, bash

    def run_one(
        self,
        task: SubagentTask,
        limits: Optional[LoopLimits] = None,
        parent_span_id: Optional[str] = None,
    ) -> SubagentResult:
        if self.telemetry is None:
            return self._run_one(task, limits)
        with self.telemetry.start_span(
            "subagent.run",
            {"agent": task.agent_name, "task_id": task.task_id},
            parent_span_id=parent_span_id,
        ) as span:
            result = self._run_one(task, limits)
            span.attributes.update({
                "status": result.status,
                "turns_used": result.turns_used,
                "total_tokens": result.total_tokens,
                "total_cost_usd": result.total_cost_usd,
            })
            if result.status != "completed":
                span.status = "ERROR"
                span.error_message = result.summary
            return result

    def _run_one(self, task: SubagentTask, limits: Optional[LoopLimits] = None) -> SubagentResult:
        if task.agent_name not in self.specs:
            return SubagentResult(
                agent_name=task.agent_name,
                status="error",
                summary=f"Unknown subagent '{task.agent_name}'.",
                turns_used=0,
                total_tokens=0,
                total_cost_usd=0.0,
            )

        spec = self.specs[task.agent_name]
        if self.model_router is not None:
            def model_fn(messages, tool_schemas):
                if self.telemetry is None:
                    provider_name, response = self.model_router.call(spec.name, messages, tool_schemas)
                else:
                    with self.telemetry.start_span("model.call", {"role": spec.name}):
                        provider_name, response = self.model_router.call(spec.name, messages, tool_schemas)
                if self.transcript is not None:
                    self.transcript.record("model_call", {
                        "provider": provider_name,
                        "role": spec.name,
                        "input_tokens": response.input_tokens,
                        "output_tokens": response.output_tokens,
                        "cost_usd": response.cost_usd,
                        "hard_cap_usd": self.model_router.cost_meter.hard_cap_usd,
                    })
                return response
        else:
            model_fn = self.model_factory(spec.model)
        registry = self.registry_factory(spec)
        if self.telemetry is not None:
            registry.telemetry = self.telemetry
        bash = None
        worktree_info = None
        preserve_conflict = False
        if spec.name == "implementer" and self.worktree_manager is not None:
            worktree_info = self.worktree_manager.create_worktree(task.task_id)
            registry, bash = self._build_worktree_registry(spec, worktree_info.path, registry)

        # Fresh AgenticLoop guarantees a completely isolated context window.
        loop = AgenticLoop(
            model_fn=model_fn,
            registry=registry,
            limits=limits,
            bash_tool=bash,
            approval_callback=self.approval_callback,
            hook_runner=registry.hook_runner,
            lifecycle_hooks=False,
            telemetry=self.telemetry,
            transcript=self.transcript,
        )
        try:
            result = loop.run(user_goal=task.goal, system_prompt=spec.prompt)
            if registry.hook_runner is not None:
                subagent_stop = registry.hook_runner.trigger(HookEvent.SUBAGENT_STOP, {
                    "agent_name": spec.name,
                    "task_id": task.task_id,
                    "goal": task.goal,
                    "status": result.status,
                    "turns_used": result.turns_used,
                    "total_tokens": result.total_tokens,
                    "total_cost_usd": result.total_cost_usd,
                    "worktree_path": str(worktree_info.path) if worktree_info is not None else None,
                })
                if subagent_stop.blocked:
                    return SubagentResult(
                        agent_name=spec.name,
                        status="hook_blocked",
                        summary=subagent_stop.feedback or "SubagentStop hook blocked completion.",
                        turns_used=result.turns_used,
                        total_tokens=result.total_tokens,
                        total_cost_usd=result.total_cost_usd,
                    )
            if worktree_info is not None:
                committed = self.worktree_manager.commit_worktree(
                    worktree_info,
                    f"Implementer subagent: {task.goal[:80]}",
                )
                if committed:
                    merge_result = self.worktree_manager.merge_worktree(worktree_info)
                    # None is accepted only for compatibility with older manager adapters.
                    if merge_result is not None and not merge_result.ok:
                        preserve_conflict = True
                        detail = merge_result.message or "Merge failed."
                        return SubagentResult(
                            agent_name=spec.name,
                            status="conflict",
                            summary=(
                                f"{detail} Escalation is required; branch "
                                f"{merge_result.branch_name} and worktree {worktree_info.path} were preserved."
                            ),
                            turns_used=result.turns_used,
                            total_tokens=result.total_tokens,
                            total_cost_usd=result.total_cost_usd,
                            worktree_path=worktree_info.path,
                            branch_name=merge_result.branch_name,
                            conflicts=list(merge_result.conflicts),
                            merge_details=merge_result.details,
                            escalation_required=True,
                        )
        finally:
            if worktree_info is not None:
                if bash is not None:
                    bash.stop_all_jobs()
                if not preserve_conflict:
                    self.worktree_manager.cleanup_worktree(worktree_info)

        # Return only the final summary to the parent orchestrator
        return SubagentResult(
            agent_name=spec.name,
            status=result.status,
            summary=result.final_message,
            turns_used=result.turns_used,
            total_tokens=result.total_tokens,
            total_cost_usd=result.total_cost_usd,
        )

    def run_concurrent(
        self,
        tasks: list[SubagentTask],
        limits: Optional[LoopLimits] = None,
    ) -> list[SubagentResult]:
        if not tasks:
            return []
        workers = min(self.max_concurrency, len(tasks))
        parent_span_id = self.telemetry.current_span_id if self.telemetry is not None else None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(self.run_one, task, limits, parent_span_id)
                for task in tasks
            ]
            return [f.result() for f in futures]