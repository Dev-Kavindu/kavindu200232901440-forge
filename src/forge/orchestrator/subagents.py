from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
import yaml
from pydantic import BaseModel, Field
from forge.orchestrator.loop import AgenticLoop, LoopLimits, ModelCallable
from forge.tools.registry import ToolRegistry
from forge.sandbox.worktrees import GitWorktreeManager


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


@dataclass
class SubagentResult:
    agent_name: str
    status: str
    summary: str
    turns_used: int
    total_tokens: int
    total_cost_usd: float


DEFAULT_SUBAGENTS: dict[str, str] = {
    "explorer.md": """---
name: explorer
description: Fast read-only codebase explorer for locating symbols, files, and architecture.
model: gemini/gemini-2.5-flash-lite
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
model: gemini/gemini-2.5-flash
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
model: gemini/gemini-2.5-flash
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
model: gemini/gemini-2.5-flash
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
model: gemini/gemini-2.5-flash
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
model: gemini/gemini-2.5-flash
tools:
  - Read
  - Glob
  - Grep
---
You are the Security Auditor subagent. Identify vulnerabilities, hardcoded secrets, injection vectors, and policy bypasses, then return a concise security report.
""",
}


def ensure_default_subagents(agents_dir: Path) -> list[Path]:
    """Write the 6 required default subagent Markdown definitions if missing."""
    agents_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for filename, content in DEFAULT_SUBAGENTS.items():
        path = agents_dir / filename
        if not path.exists():
            path.write_text(content.strip() + "\n", encoding="utf-8")
        created.append(path)
    return created


def parse_subagent_markdown(path: Path) -> SubagentSpec:
    """Parse a Markdown file with YAML frontmatter into a SubagentSpec."""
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
        model=meta.get("model", "gemini/gemini-2.5-flash"),
        tools=meta.get("tools", []),
        prompt=body,
    )


def load_subagents(agents_dir: Path) -> dict[str, SubagentSpec]:
    """Load all subagent definitions from .forge/agents/*.md."""
    specs: dict[str, SubagentSpec] = {}
    if not agents_dir.exists():
        return specs
    for md_file in sorted(agents_dir.glob("*.md")):
        spec = parse_subagent_markdown(md_file)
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
    ) -> None:
        self.specs = specs
        self.model_factory = model_factory
        self.registry_factory = registry_factory
        self.max_concurrency = max_concurrency
        self.worktree_manager = worktree_manager

    def run_one(self, task: SubagentTask, limits: Optional[LoopLimits] = None) -> SubagentResult:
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
        model_fn = self.model_factory(spec.model)
        registry = self.registry_factory(spec)

        # Fresh AgenticLoop guarantees a completely isolated context window
        loop = AgenticLoop(model_fn=model_fn, registry=registry, limits=limits)
        worktree_info = None
        if spec.name == "implementer" and self.worktree_manager is not None:
            worktree_info = self.worktree_manager.create_worktree(task.agent_name)
            if loop.bash_tool is not None:
                loop.bash_tool.cwd = worktree_info.path
        try:
            result = loop.run(user_goal=task.goal, system_prompt=spec.prompt)
            if worktree_info is not None:
                if self.worktree_manager.commit_worktree(worktree_info, f"Implementer subagent: {task.goal[:80]}"):
                    self.worktree_manager.merge_worktree(worktree_info)
        finally:
            if worktree_info is not None:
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
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.run_one, task, limits) for task in tasks]
            return [f.result() for f in futures]