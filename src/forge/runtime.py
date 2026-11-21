import os
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from forge.cli.commands_and_skills import LazySkillRegistry, SlashCommandManager
from forge.context.engine import ContextEngine, ToolOutputStore
from forge.context.engine import CompactionState
from forge.mcp.mcp_bridge import MCPServer
from forge.memory.code_index import CodeIndex
from forge.memory.forge_md import ForgeMemoryManager
from forge.orchestrator.loop import AgenticLoop, LoopLimits, LoopRunResult, ModelCallable, ModelTurnResponse
from forge.orchestrator.model_router import CostMeter, ModelRouter, ProviderConfig
from forge.orchestrator.providers import GeminiProviderAdapter, OpenAIProviderAdapter
from forge.orchestrator.subagents import SubagentScheduler, load_subagents
from forge.orchestrator.verifier import SelfVerificationEngine
from forge.policy.hooks import HookRunner
from forge.policy.permissions import PermissionEngine, PermissionMode, PermissionRuleSet
from forge.policy.redactor import SecretRedactor
from forge.sandbox.worktrees import GitWorktreeManager
from forge.state.checkpoints import CheckpointManager, SessionState
from forge.state.telemetry import TelemetryTracer, TranscriptRecorder
from forge.tools.bash_tool import BashInput, PersistentBashTool
from forge.tools.file_tools import (
    EditInput,
    FileToolSet,
    MultiEditInput,
    ReadInput,
    WriteInput,
)
from forge.tools.registry import ToolRegistry
from forge.tools.search_tools import (
    GlobInput,
    GrepInput,
    SearchAndTodoToolSet,
    TodoWriteInput,
)


class ForgeRuntime:
    """Composition root for all eight FORGE architecture layers."""

    def __init__(
        self,
        workspace_root: Path | str | None = None,
        session_id: Optional[str] = None,
        permission_mode: PermissionMode = PermissionMode.ASK,
        permission_rules: Optional[PermissionRuleSet] = None,
        providers: Optional[dict[str, ProviderConfig]] = None,
        role_routes: Optional[dict[str, list[str]]] = None,
        cost_meter: Optional[CostMeter] = None,
        redactor: Optional[SecretRedactor] = None,
        hook_runner: Optional[HookRunner] = None,
        model_router: Optional[ModelRouter] = None,
        dry_run: bool = False,
        hard_cap_usd: Optional[float] = None,
        approval_callback: Optional[Callable[[str, str, str], bool]] = None,
        http_timeout_seconds: float = 60.0,
    ) -> None:
        self.workspace_root = Path(workspace_root or Path.cwd()).resolve()
        self.session_id = session_id or uuid.uuid4().hex
        self.redactor = redactor or SecretRedactor()
        self.hook_runner = hook_runner or HookRunner()

        project_rules = permission_rules
        self.permissions = PermissionEngine(
            mode=permission_mode,
            project_rules=project_rules,
        )
        self.registry = ToolRegistry(self.permissions, hook_runner=self.hook_runner)

        self.file_tools = FileToolSet(self.workspace_root)
        self.registry.register("Read", "Read a text file.", ReadInput, self.file_tools.read, lambda p: p.path)
        self.registry.register("Write", "Create or replace a text file.", WriteInput, self.file_tools.write, lambda p: p.path)
        self.registry.register("Edit", "Apply one exact text edit.", EditInput, self.file_tools.edit, lambda p: p.path)
        self.registry.register("MultiEdit", "Apply multiple exact text edits atomically.", MultiEditInput, self.file_tools.multi_edit, lambda p: p.path)

        self.bash = PersistentBashTool(self.workspace_root)
        self.registry.register("Bash", "Run a shell command.", BashInput, self.bash.run, lambda p: p.command)

        self.search_tools = SearchAndTodoToolSet(self.workspace_root)
        self.registry.register("Glob", "Find files using a glob pattern.", GlobInput, self.search_tools.glob, lambda p: p.path or str(self.workspace_root))
        self.registry.register("Grep", "Search file contents.", GrepInput, self.search_tools.grep, lambda p: p.path or str(self.workspace_root))
        self.registry.register("TodoWrite", "Update the live task list.", TodoWriteInput, self.search_tools.todo_write, lambda p: "plan")

        self.context = ContextEngine(output_store=ToolOutputStore(store_dir=self.workspace_root / ".forge" / "artifacts"))
        self.memory = ForgeMemoryManager(self.repo_root)
        self.code_index = CodeIndex(self.workspace_root)
        self.worktrees = GitWorktreeManager(self.repo_root)
        self.checkpoints = CheckpointManager(self.repo_root, session_id=self.session_id)
        self.transcript = TranscriptRecorder(
            self.repo_root / ".forge" / "transcripts" / f"{self.session_id}.jsonl",
            session_id=self.session_id,
        )
        self.telemetry = TelemetryTracer(recorder=self.transcript)
        self.verifier = SelfVerificationEngine(self.repo_root)
        self.slash_commands = SlashCommandManager(self.repo_root / ".forge" / "commands")
        self.skills = LazySkillRegistry(self.repo_root / ".forge" / "skills")
        self.mcp_server = MCPServer(self.registry)

        self.subagent_specs = load_subagents(self.repo_root / ".forge" / "agents")
        self.approval_callback = approval_callback

        meter = cost_meter or CostMeter(hard_cap_usd=hard_cap_usd or 0.60)
        if model_router is not None:
            self.model_router = model_router
        elif providers:
            self.model_router = ModelRouter(
                providers=providers,
                role_routes=role_routes or {"default": list(providers.keys())},
                cost_meter=meter,
                redactor=self.redactor,
            )
        elif dry_run:
            from forge.orchestrator.model_router import ProviderConfig

            def dry_adapter(messages: list[dict[str, Any]], schemas: list[dict[str, Any]]) -> ModelTurnResponse:
                prompt = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
                return ModelTurnResponse(content=f"FORGE received: {prompt}")

            self.model_router = ModelRouter(
                providers={"dry-run": ProviderConfig(name="dry-run", model="offline", adapter=dry_adapter)},
                role_routes={"default": ["dry-run"]},
                cost_meter=meter,
                redactor=self.redactor,
            )
        else:
            env_providers = self._providers_from_environment(http_timeout_seconds)
            if not env_providers:
                raise RuntimeError(
                    "No model provider configured. Set OPENAI_API_KEY or GEMINI_API_KEY, "
                    "or construct ForgeRuntime with explicit providers/dry_run=True."
                )
            self.model_router = ModelRouter(
                providers=env_providers,
                role_routes=role_routes or {"default": list(env_providers.keys())},
                cost_meter=meter,
                redactor=self.redactor,
            )

    @property
    def repo_root(self) -> Path:
        return self.workspace_root

    def _providers_from_environment(self, timeout_seconds: float) -> dict[str, ProviderConfig]:
        providers: dict[str, ProviderConfig] = {}
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            providers["openai"] = ProviderConfig(
                name="openai",
                model=model,
                adapter=OpenAIProviderAdapter(api_key=openai_key, model=model, timeout_seconds=timeout_seconds),
            )
        gemini_key = os.getenv("GEMINI_API_KEY")
        if gemini_key:
            model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            providers["gemini"] = ProviderConfig(
                name="gemini",
                model=model,
                adapter=GeminiProviderAdapter(api_key=gemini_key, model=model, timeout_seconds=timeout_seconds),
            )
        return providers

    def build_model_callable(self) -> ModelCallable:
        def model_callable(messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> ModelTurnResponse:
            memory_context = self.memory.load_hierarchy()
            cache_messages = self.context.build_cache_friendly_messages(
                static_system_prompt="You are FORGE, an autonomous software engineering agent.",
                tool_schemas=tool_schemas,
                memory_context=memory_context,
                conversation_messages=messages,
            )
            if self.context.should_compact(cache_messages):
                cache_messages = self.context.compact(
                    cache_messages,
                    state=CompactionState(
                        goal=cache_messages[-1].get("content", "") if cache_messages else "",
                    ),
                )
            with self.telemetry.start_span("model.call", {"provider": "routed"}):
                provider_name, response = self.model_router.call("default", cache_messages, tool_schemas)
                self.transcript.record("model_call", {"provider": provider_name})
                return response

        return model_callable

    def create_loop(self, limits: Optional[LoopLimits] = None) -> AgenticLoop:
        return AgenticLoop(
            model_fn=self.build_model_callable(),
            registry=self.registry,
            limits=limits,
            bash_tool=self.bash,
            approval_callback=self.approval_callback,
        )

    def resume(self, session_id: str) -> tuple[CheckpointManager, SessionState]:
        manager, state = CheckpointManager.resume(self.repo_root, session_id)
        self.checkpoints = manager
        self.session_id = session_id
        return manager, state

    def run(
        self,
        prompt: str,
        limits: Optional[LoopLimits] = None,
        resume_session_id: Optional[str] = None,
    ) -> LoopRunResult:
        initial_messages: Optional[list[dict[str, Any]]] = None
        if resume_session_id:
            _, state = self.resume(resume_session_id)
            initial_messages = state.messages
        loop = self.create_loop(limits)
        with self.telemetry.start_span("forge.run", {"prompt": prompt, "session_id": self.session_id}):
            result = loop.run(
                user_goal=prompt,
                initial_messages=initial_messages,
                cancel_event=None,
            )
        self.checkpoints.save_checkpoint(
            turn=max(1, result.turns_used),
            messages=result.messages,
            touched_files=[],
        )
        self.transcript.record("loop_result", {
            "status": result.status,
            "turns_used": result.turns_used,
            "total_tokens": result.total_tokens,
            "total_cost_usd": result.total_cost_usd,
            "stop_reason": result.stop_reason,
        })
        return result
