import ast
import json
import os
import re
import sys
import uuid
from pathlib import Path
from threading import Event
from typing import Any, Callable, Optional

from forge.cli.commands_and_skills import (
    LazySkillRegistry,
    LoadSkillInput,
    SkillToolSet,
    SlashCommandManager,
)
from forge.cli.git_ops import SafeGitIntegration
from forge.context.engine import (
    ArtifactToolSet,
    CompactionState,
    ContextEngine,
    ReadArtifactInput,
    ToolOutputStore,
)
from forge.context.todo_context import TodoContextSync
from forge.config_store import GlobalConfigStore
from forge.mcp.mcp_bridge import MCPClient, MCPServer, load_mcp_server_configs
from forge.memory.code_index import CodeIndex, SymbolSearchInput
from forge.memory.forge_md import ForgeMemoryManager
from forge.orchestrator.loop import AgenticLoop, LoopLimits, LoopRunResult, ModelCallable, ModelTurnResponse
from forge.orchestrator.model_router import (
    NVIDIA_CODING_MODELS,
    CostMeter,
    ModelRouter,
    ProviderConfig,
)
from forge.orchestrator.plan_mode import ExecutionPlan, PlanModeController, PlanReviewResult
from forge.orchestrator.providers import GeminiProviderAdapter, OpenAIProviderAdapter
from forge.orchestrator.subagents import (
    DelegateSubagentInput,
    SubagentScheduler,
    SubagentTask,
    build_delegate_subagent_input,
    load_subagents,
)
from forge.orchestrator.verifier import SelfVerificationEngine, VerificationReport
from forge.policy.hooks import HookEvent, HookRunner, load_hook_runner
from forge.policy.permissions import PermissionEngine, PermissionMode, PermissionRuleSet
from forge.policy.redactor import SecretRedactor
from forge.sandbox.container import ExecutionSandbox, SandboxConfig
from forge.sandbox.worktrees import GitWorktreeManager
from forge.state.checkpoints import CheckpointManager, SessionState
from forge.state.telemetry import TelemetryTracer, TranscriptRecorder
from forge.tools.base import ToolResult
from forge.tools.bash_tool import (
    BASH_PACKAGE_MANAGER_GUIDANCE,
    BashInput,
    BashJobStatusInput,
    PersistentBashTool,
)
from forge.tools.git_tools import (
    GitBranchInput,
    GitCommitInput,
    GitCreatePRInput,
    GitDraftPRInput,
    GitToolSet,
)
from forge.tools.file_tools import (
    EditInput,
    FileToolSet,
    MultiEditInput,
    ReadInput,
    WriteInput,
)
from forge.tools.notebook_tools import NotebookEditInput, NotebookExecuteInput, NotebookToolSet
from forge.tools.registry import ToolRegistry
from forge.tools.web_fetch import WebFetchInput, WebFetchTool
from forge.tools.search_tools import (
    GlobInput,
    GrepInput,
    SearchAndTodoToolSet,
    TodoWriteInput,
)
from forge.workspace import WorkspaceRegistry, WorkspaceRoot


class ForgeRuntime:
    """Composition root for all eight FORGE architecture layers."""

    AVAILABLE_MODELS: dict[str, list[str]] = {
        "gemini": [
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-4-hydrogen",
            "gemini-4-carbon",
            "gemini-4-neon",
            "gemini-4-argon",
            "gemini-3.1-pro-preview",
            "gemini-3-flash-preview",
        ],
        "openai": [
            "gpt-6.2-sol",
            "gpt-6.2-astra",
            "gpt-6.1-terra",
            "gpt-6-luna",
            "gpt-6.1-sol",
            "gpt-6-sol",
            "gpt-6-astra",
        ],
        "nvidia": list(NVIDIA_CODING_MODELS),
    }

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
        provider: Optional[str] = None,
        model: Optional[str] = None,
        status_callback: Optional[Callable[[str], None]] = None,
        config_store: Optional[GlobalConfigStore] = None,
        auto_verify: Optional[bool] = None,
        web_allowed_hosts: Optional[list[str]] = None,
        sandbox: Optional[ExecutionSandbox] = None,
        additional_workspace_roots: Optional[list[Path | str | WorkspaceRoot]] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root or Path.cwd()).resolve()
        self.workspace_registry = WorkspaceRegistry(
            self.workspace_root,
            additional_roots=additional_workspace_roots or (),
        )
        self.session_id = session_id or uuid.uuid4().hex
        self.dry_run = dry_run
        self.auto_verify = auto_verify
        self.last_verification_report: Optional[VerificationReport] = None
        self._active_goal: str = ""
        self._key_decisions: list[str] = []
        self.status_callback = status_callback
        self.active_provider: Optional[str] = "dry-run" if dry_run else None
        self.active_model: str = "offline" if dry_run else ""
        self.config_store = config_store or GlobalConfigStore()
        self.global_config = self.config_store.load()
        self.workspace_env = self._load_workspace_env()
        resolved_extra_secrets = [
            key for key in self.global_config.api_keys.values() if key
        ]
        resolved_extra_secrets.extend(
            key for key in self._resolved_api_keys_from_env_workspace().values() if key
        )
        e2b_api_key = os.getenv("E2B_API_KEY") or self.workspace_env.get("E2B_API_KEY")
        if e2b_api_key and not e2b_api_key.strip().lower().startswith("your-"):
            resolved_extra_secrets.append(e2b_api_key.strip())
        if redactor is None:
            self.redactor = SecretRedactor(extra_secrets=resolved_extra_secrets)
        else:
            existing = list(getattr(redactor, "extra_secrets", []))
            redactor.extra_secrets = list(dict.fromkeys(existing + resolved_extra_secrets))
            self.redactor = redactor
        self.hook_runner = (
            hook_runner
            if hook_runner is not None
            else load_hook_runner(self.workspace_root)
        )

        project_rules = permission_rules
        self.permissions = PermissionEngine(
            mode=permission_mode,
            project_rules=project_rules,
            workspace_root=self.workspace_root,
            exclusion_policy=self.workspace_registry.exclusions,
        )
        self.registry = ToolRegistry(self.permissions, hook_runner=self.hook_runner)
        configured_web_hosts = web_allowed_hosts
        if configured_web_hosts is None and os.getenv("FORGE_WEB_ALLOWED_HOSTS") is not None:
            configured_web_hosts = [host.strip() for host in os.getenv("FORGE_WEB_ALLOWED_HOSTS", "").split(",") if host.strip()]
        sandbox_backend = (os.getenv("FORGE_SANDBOX_BACKEND") or self.workspace_env.get("FORGE_SANDBOX_BACKEND") or "local").strip().lower()
        e2b_template = e2b_timeout = e2b_fallback = None
        if sandbox is None and sandbox_backend == "e2b":
            e2b_template = os.getenv("E2B_TEMPLATE") or self.workspace_env.get("E2B_TEMPLATE")
            e2b_timeout = os.getenv("E2B_TIMEOUT_SEC") or self.workspace_env.get("E2B_TIMEOUT_SEC")
            e2b_fallback = os.getenv("FORGE_E2B_FALLBACK") or self.workspace_env.get("FORGE_E2B_FALLBACK")
        self.sandbox = sandbox or ExecutionSandbox(
            SandboxConfig(
                self.workspace_root,
                allowlist=configured_web_hosts or (),
                backend=sandbox_backend,
                e2b_api_key=e2b_api_key,
                e2b_template=e2b_template,
                e2b_timeout_sec=e2b_timeout,
                e2b_fallback_backend=e2b_fallback,
            )
        )
        self.sandbox.redactor = self.redactor
        self.hook_runner.sandbox = self.sandbox
        self.context = ContextEngine(
            output_store=ToolOutputStore(
                store_dir=self.workspace_root / ".forge" / "artifacts",
                exclusion_policy=self.workspace_registry.exclusions,
            )
        )
        self.todo_context = TodoContextSync(self.workspace_registry)
        self.memory = ForgeMemoryManager(
            self.repo_root,
            exclusion_policy=self.workspace_registry.exclusions,
        )
        self.code_index = CodeIndex(self.workspace_root, workspace_registry=self.workspace_registry)
        self.artifact_tools = ArtifactToolSet(self.context.output_store)

        self.file_tools = FileToolSet(
            self.workspace_root,
            on_change=self.code_index.update_file,
            artifact_reader=self.artifact_tools.read,
            workspace_registry=self.workspace_registry,
        )
        self.registry.register(
            "Read",
            "Read a workspace file or retrieve an offloaded tool output with artifact_id. Prefer offset/limit for targeted line ranges.",
            ReadInput,
            self.file_tools.read,
            lambda p: p.path or p.artifact_id or "",
        )
        self.registry.register("Write", "Create or replace a text file.", WriteInput, self.file_tools.write, lambda p: p.path)
        self.registry.register("Edit", "Apply one exact text edit.", EditInput, self.file_tools.edit, lambda p: p.path)
        self.registry.register("MultiEdit", "Apply multiple exact text edits atomically.", MultiEditInput, self.file_tools.multi_edit, lambda p: p.path)

        self.notebook_tools = NotebookToolSet(
            self.workspace_root,
            tracker=self.file_tools.tracker,
            on_change=self.code_index.update_file,
            sandbox=self.sandbox,
            workspace_registry=self.workspace_registry,
        )
        self.registry.register("NotebookEdit", "Atomically edit, insert, or delete a notebook cell.", NotebookEditInput, self.notebook_tools.edit, lambda p: p.path)
        self.registry.register("NotebookExecute", "Execute notebook code cells in a subprocess.", NotebookExecuteInput, self.notebook_tools.execute, lambda p: p.path)

        self.bash = PersistentBashTool(self.workspace_root, confine_to_workspace=True, sandbox=self.sandbox)
        self.registry.register(
            "Bash",
            f"Run a shell command. {BASH_PACKAGE_MANAGER_GUIDANCE}",
            BashInput,
            self.bash.run,
            lambda p: p.command,
        )
        self.registry.register("BashJobStatus", "Poll or stop a background Bash job.", BashJobStatusInput, self.bash.job_status, lambda p: f"{p.action}:{p.job_id}")

        self.web_fetch = WebFetchTool(allowed_hosts=configured_web_hosts)
        self.registry.register("WebFetch", "Fetch an allowlisted web resource as untrusted content.", WebFetchInput, self.web_fetch.fetch, lambda p: p.url)

        self.search_tools = SearchAndTodoToolSet(
            self.workspace_root,
            workspace_registry=self.workspace_registry,
            todo_context_sync=self.todo_context.sync,
        )
        self.registry.register("Glob", "Find files using a glob pattern.", GlobInput, self.search_tools.glob, lambda p: p.path or str(self.workspace_root))
        self.registry.register("Grep", "Search file contents.", GrepInput, self.search_tools.grep, lambda p: p.path or str(self.workspace_root))
        self.registry.register("TodoWrite", "Update the live task list.", TodoWriteInput, self.search_tools.todo_write, lambda p: "plan")
        self.plan_controller = PlanModeController(
            self.permissions,
            self.search_tools,
            execution_mode=permission_mode if permission_mode != PermissionMode.PLAN else PermissionMode.ASK,
        )

        self.registry.register(
            "ReadArtifact",
            "Retrieve a truncated tool output by artifact_id only when its preview is insufficient; prefer targeted source reads.",
            ReadArtifactInput,
            self.artifact_tools.read,
            lambda p: p.artifact_id,
        )
        self.registry.register(
            "SymbolSearch",
            "Find function/class definitions, references, or semantically relevant files.",
            SymbolSearchInput,
            self.code_index.search_tool,
            lambda p: p.query,
        )
        self.worktrees = GitWorktreeManager(self.repo_root)
        self.git = SafeGitIntegration(self.repo_root, workspace_registry=self.workspace_registry)
        self.git_tools = GitToolSet(self.repo_root, self.git)
        self.registry.register("GitBranch", "Create a new local Git branch.", GitBranchInput, self.git_tools.branch, lambda p: p.branch_name)
        self.registry.register("GitCommit", "Commit workspace changes with an optional generated message.", GitCommitInput, self.git_tools.commit, lambda p: p.message or "generated")
        self.registry.register("GitDraftPR", "Build a safe draft pull-request command.", GitDraftPRInput, self.git_tools.draft_pr, lambda p: p.title)
        self.registry.register(
            "GitCreatePR",
            "Preview or create a GitHub pull request with gh after explicit approval; never force-pushes.",
            GitCreatePRInput,
            self.git_tools.create_pr,
            lambda p: p.title,
        )
        self.checkpoints = CheckpointManager(
            self.repo_root,
            session_id=self.session_id,
            workspace_registry=self.workspace_registry,
        )
        self.plan_controller.set_state_path(self.checkpoints.session_dir / "plan.json")
        self._bind_session_recording()
        self.verifier = SelfVerificationEngine(self.repo_root, sandbox=self.sandbox)
        if self.auto_verify is None:
            self.auto_verify = bool(self.verifier.commands) and not self.dry_run
        self.slash_commands = SlashCommandManager(
            self.repo_root / ".forge" / "commands",
            exclusion_policy=self.workspace_registry.exclusions,
        )
        self.skills = LazySkillRegistry(
            self.repo_root / ".forge" / "skills",
            exclusion_policy=self.workspace_registry.exclusions,
        )
        self.skill_tools = SkillToolSet(self.skills)
        self.registry.register(
            "LoadSkill",
            "Load the full instructions for an available skill by name.",
            LoadSkillInput,
            self.skill_tools.load,
            lambda p: p.skill_name,
        )
        self.mcp_server = MCPServer(self.registry)
        self.mcp_clients: dict[str, MCPClient] = {}
        self.mcp_tool_names: list[str] = []
        self.mcp_errors: dict[str, str] = {}
        self.mcp_server_configs = load_mcp_server_configs(self.workspace_root)
        self._configure_mcp_servers()

        self.subagent_specs = load_subagents(
            self.repo_root / ".forge" / "agents",
            exclusion_policy=self.workspace_registry.exclusions,
        )
        self.approval_callback = approval_callback

        pacing_env = os.getenv("FORGE_FREE_TIER_PACING")
        free_tier_pacing = (
            pacing_env == "1"
            if pacing_env is not None
            else self.global_config.free_tier_pacing
        )
        try:
            min_request_interval = float(os.getenv("FORGE_MIN_REQUEST_INTERVAL_SEC", "4.0"))
        except ValueError:
            min_request_interval = 4.0

        meter = cost_meter or CostMeter(hard_cap_usd=hard_cap_usd or 0.60)
        if model_router is not None:
            self.model_router = model_router
            self.model_router.free_tier_pacing = free_tier_pacing
            self.model_router.min_request_interval_sec = min_request_interval
            self.model_router.status_callback = self._record_router_status
        elif providers:
            self.model_router = ModelRouter(
                providers=providers,
                role_routes=role_routes or {"default": list(providers.keys())},
                cost_meter=meter,
                redactor=self.redactor,
                free_tier_pacing=free_tier_pacing,
                min_request_interval_sec=min_request_interval,
                status_callback=self._record_router_status,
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
                free_tier_pacing=False,
                min_request_interval_sec=min_request_interval,
                status_callback=self._record_router_status,
            )
        else:
            if provider and not dry_run:
                key_name = {
                    "openai": "OPENAI_API_KEY",
                    "gemini": "GEMINI_API_KEY",
                    "nvidia": "NVIDIA_API_KEY",
                }.get(provider, "GEMINI_API_KEY")
                resolved_keys = self._resolved_api_keys_from_env_workspace()
                if provider not in resolved_keys:
                    raise RuntimeError(
                        f"Missing API key: {key_name} is required for provider '{provider}'."
                    )
            if model and provider is None and not dry_run:
                inferred = self.infer_provider(model)
                if inferred:
                    key_name = {
                        "openai": "OPENAI_API_KEY",
                        "gemini": "GEMINI_API_KEY",
                        "nvidia": "NVIDIA_API_KEY",
                    }.get(inferred, "GEMINI_API_KEY")
                    if inferred not in self._resolved_api_keys_from_env_workspace():
                        raise RuntimeError(
                            f"Missing API key: {key_name} is required for provider '{inferred}'."
                        )
            env_providers = self._providers_from_environment(http_timeout_seconds)
            if not env_providers:
                raise RuntimeError(
                    "No model provider configured. Set OPENAI_API_KEY, GEMINI_API_KEY, "
                    "or NVIDIA_API_KEY, or use --dry-run."
                )
            self.model_router = ModelRouter(
                providers=env_providers,
                role_routes=role_routes or {"default": list(env_providers.keys())},
                cost_meter=meter,
                redactor=self.redactor,
                free_tier_pacing=free_tier_pacing,
                min_request_interval_sec=min_request_interval,
                status_callback=self._record_router_status,
            )

        if provider or model:
            selected_provider = provider
            selected_model = model
            if selected_model and selected_provider is None:
                selected_provider = self.infer_provider(selected_model)
            if selected_model:
                self.set_active_model(selected_provider, selected_model)
            elif selected_provider:
                if selected_provider in self.model_router.providers:
                    default_model = self.model_router.providers[selected_provider].model
                    self.set_active_model(selected_provider, default_model)
        elif not self.dry_run:
            resolved_provider, resolved_model = self.resolve_provider_model(provider, model)
            if resolved_provider in self.model_router.providers:
                config = self.model_router.providers[resolved_provider]
                if resolved_model:
                    config.model = resolved_model
                    if hasattr(config.adapter, "model"):
                        config.adapter.model = resolved_model
                configured = [
                    name
                    for name in self.model_router.providers
                    if name != resolved_provider
                ]
                self.model_router.role_routes["default"] = [
                    resolved_provider,
                    *configured,
                ]
                self.active_provider = resolved_provider
                self.active_model = config.model

        self.subagent_scheduler = SubagentScheduler(
            self.subagent_specs,
            model_factory=lambda model: self.build_model_callable(),
            registry_factory=self._build_subagent_registry,
            worktree_manager=self.worktrees,
            approval_callback=self.approval_callback,
            model_router=self.model_router,
            telemetry=self.telemetry,
            transcript=self.transcript,
            sandbox_factory=self.sandbox.for_workspace,
        )
        if self.subagent_specs:
            delegate_input = build_delegate_subagent_input(self.subagent_specs)
            allowed_subagents = ", ".join(f"`{name}`" for name in sorted(self.subagent_specs))
            self.registry.register(
                "DelegateSubagent",
                (
                    "Delegate an isolated task to a configured .forge/agents subagent and return its summary. "
                    f"Allowed agent_name values: {allowed_subagents}."
                ),
                delegate_input,
                self._delegate_subagent,
                lambda p: f"{p.agent_name}:{p.goal}",
            )

        session_start = self.hook_runner.trigger(HookEvent.SESSION_START, {
            "session_id": self.session_id,
            "workspace": str(self.workspace_root),
            "provider": self.active_provider,
            "model": self.active_model,
        })
        if session_start.blocked:
            raise PermissionError(
                session_start.feedback or "SessionStart hook blocked the session."
            )

    @property
    def repo_root(self) -> Path:
        return self.workspace_root

    @property
    def crewai(self) -> Any:
        """Lazily construct the CrewAI backbone without changing normal startup."""
        backbone = getattr(self, "_crewai_backbone", None)
        if backbone is None:
            from forge.orchestrator.crewai_flow import CrewAIBackbone

            backbone = CrewAIBackbone(self)
            self._crewai_backbone = backbone
        return backbone

    def build_crewai_flow(self) -> Any:
        """Build a CrewAI Flow that delegates execution to this FORGE runtime."""
        return self.crewai.build_flow()

    def _bind_session_recording(self) -> None:
        self.transcript = TranscriptRecorder(
            self.repo_root / ".forge" / "transcripts" / f"{self.session_id}.jsonl",
            session_id=self.session_id,
        )
        self.telemetry = TelemetryTracer(recorder=self.transcript, redactor=self.redactor)
        self.registry.telemetry = self.telemetry
        if hasattr(self, "subagent_scheduler"):
            self.subagent_scheduler.telemetry = self.telemetry
            self.subagent_scheduler.transcript = self.transcript

    def _build_subagent_registry(self, spec) -> ToolRegistry:
        """Create a fresh, role-filtered registry while retaining configured extensions."""
        registry = ToolRegistry(
            self.permissions,
            hook_runner=self.hook_runner,
            telemetry=self.telemetry,
        )
        allowed = set(spec.tools)
        for name, tool in self.registry._tools.items():
            if name == "DelegateSubagent":
                continue
            if not allowed or name in allowed:
                registry.register(
                    name,
                    tool.description,
                    tool.input_model,
                    tool.handler,
                    tool.target_extractor,
                )
        return registry

    def _delegate_subagent(self, params: DelegateSubagentInput) -> ToolResult:
        result = self.subagent_scheduler.run_one(
            SubagentTask(agent_name=params.agent_name, goal=params.goal),
            limits=LoopLimits(max_turns=params.max_turns),
        )
        output = {
            "agent_name": result.agent_name,
            "status": result.status,
            "summary": result.summary,
            "turns_used": result.turns_used,
            "total_tokens": result.total_tokens,
            "total_cost_usd": result.total_cost_usd,
            "worktree_path": str(result.worktree_path) if result.worktree_path is not None else None,
            "branch_name": result.branch_name,
            "conflicts": result.conflicts,
            "merge_details": result.merge_details,
            "escalation_required": result.escalation_required,
        }
        if result.status == "completed":
            return ToolResult(ok=True, output=output)
        return ToolResult(
            ok=False,
            output=output,
            error_code=f"SUBAGENT_{result.status.upper()}",
            error_message=result.summary,
            next_action=(
                "Resolve the preserved merge conflict before retrying."
                if result.escalation_required
                else "Inspect the subagent summary and choose a permitted alternative."
            ),
        )

    def _configure_mcp_servers(self) -> None:
        """Connect configured MCP servers and register permission-checked remote tools."""
        for name, config in self.mcp_server_configs.items():
            client = MCPClient(
                server_name=name,
                transport=config.transport,
                command=config.command,
                url=config.url,
                headers=config.headers,
                env=config.env,
                bearer_token=config.bearer_token,
                timeout_seconds=config.timeout_seconds,
            )
            try:
                client.connect()
                names = client.register_into(self.registry)
            except (RuntimeError, OSError, ValueError, KeyError) as error:
                self.mcp_errors[name] = str(error)
                client.close()
                continue
            self.mcp_clients[name] = client
            self.mcp_tool_names.extend(names)

    def close_mcp_clients(self) -> None:
        for client in self.mcp_clients.values():
            client.close()
        self.mcp_clients.clear()

    def _load_workspace_env(self) -> dict[str, str]:
        env_path = self.workspace_root / ".env"
        values: dict[str, str] = {}
        if not env_path.is_file() or self.workspace_registry.is_excluded(env_path):
            return values
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
        except OSError:
            return {}
        return values

    def _resolved_api_keys_from_env_workspace(self) -> dict[str, str]:
        keys: dict[str, str] = {}
        for provider, env_name in (
            ("gemini", "GEMINI_API_KEY"),
            ("openai", "OPENAI_API_KEY"),
            ("nvidia", "NVIDIA_API_KEY"),
        ):
            key = os.getenv(env_name)
            if not key:
                key = self.workspace_env.get(env_name)
            if not key:
                key = self.global_config.api_keys.get(provider)
            if key:
                clean = key.strip()
                lower = clean.lower()
                if (
                    clean
                    and not lower.startswith("your-")
                    and lower not in {"placeholder", "changeme", "replace-me"}
                ):
                    keys[provider] = clean
        return keys

    def has_valid_api_key(self, provider: Optional[str] = None) -> bool:
        providers = [provider] if provider in ("gemini", "openai", "nvidia") else [
            "gemini",
            "openai",
            "nvidia",
        ]
        resolved = self._resolved_api_keys_from_env_workspace()
        for candidate in providers:
            key = resolved.get(candidate)
            if key and key.strip():
                lower = key.strip().lower()
                if not lower.startswith("your-") and lower not in {"placeholder", "changeme", "replace-me"}:
                    return True
        return False

    def resolve_provider_model(self, provider: Optional[str], model: Optional[str]) -> tuple[Optional[str], Optional[str]]:
        selected_provider = provider
        selected_model = model

        if selected_provider is None:
            if os.getenv("GEMINI_MODEL"):
                selected_provider = "gemini"
            elif os.getenv("OPENAI_MODEL"):
                selected_provider = "openai"
            elif os.getenv("GEMINI_API_KEY"):
                selected_provider = "gemini"
            elif os.getenv("OPENAI_API_KEY"):
                selected_provider = "openai"
            elif os.getenv("NVIDIA_MODEL") or os.getenv("NVIDIA_API_KEY"):
                selected_provider = "nvidia"
            elif self.workspace_env.get("GEMINI_MODEL"):
                selected_provider = "gemini"
            elif self.workspace_env.get("OPENAI_MODEL"):
                selected_provider = "openai"
            elif self.workspace_env.get("GEMINI_API_KEY"):
                selected_provider = "gemini"
            elif self.workspace_env.get("OPENAI_API_KEY"):
                selected_provider = "openai"
            elif self.workspace_env.get("NVIDIA_MODEL") or self.workspace_env.get("NVIDIA_API_KEY"):
                selected_provider = "nvidia"
            else:
                selected_provider = self.global_config.default_provider

        if selected_model is None:
            if selected_provider == "gemini":
                selected_model = (
                    os.getenv("GEMINI_MODEL")
                    or self.workspace_env.get("GEMINI_MODEL")
                    or (
                        self.global_config.default_model
                        if self.global_config.default_provider == "gemini"
                        else "gemini-3.8-flash"
                    )
                )
            elif selected_provider == "openai":
                selected_model = (
                    os.getenv("OPENAI_MODEL")
                    or self.workspace_env.get("OPENAI_MODEL")
                    or (
                        self.global_config.default_model
                        if self.global_config.default_provider == "openai"
                        else "gpt-6.2-sol"
                    )
                )
            else:
                selected_model = (
                    os.getenv("NVIDIA_MODEL")
                    or self.workspace_env.get("NVIDIA_MODEL")
                    or (
                        self.global_config.default_model
                        if self.global_config.default_provider == "nvidia"
                        else NVIDIA_CODING_MODELS[0]
                    )
                )
        return selected_provider, selected_model

    def _providers_from_environment(self, timeout_seconds: float) -> dict[str, ProviderConfig]:
        providers: dict[str, ProviderConfig] = {}
        openai_key = (
            os.getenv("OPENAI_API_KEY")
            or self.workspace_env.get("OPENAI_API_KEY")
            or self.global_config.api_keys.get("openai")
        )
        if openai_key:
            clean = openai_key.strip()
            lower = clean.lower()
            if lower.startswith("your-") or lower in {"placeholder", "changeme", "replace-me"}:
                openai_key = None
        if openai_key:
            model = (
                os.getenv("OPENAI_MODEL")
                or self.workspace_env.get("OPENAI_MODEL")
                or (
                    self.global_config.default_model
                    if self.global_config.default_provider == "openai"
                    else "gpt-6.2-sol"
                )
            )
            providers["openai"] = ProviderConfig(
                name="openai",
                model=model,
                adapter=OpenAIProviderAdapter(api_key=openai_key, model=model, timeout_seconds=timeout_seconds),
            )
        nvidia_key = (
            os.getenv("NVIDIA_API_KEY")
            or self.workspace_env.get("NVIDIA_API_KEY")
            or self.global_config.api_keys.get("nvidia")
        )
        if nvidia_key:
            clean = nvidia_key.strip()
            lower = clean.lower()
            if lower.startswith("your-") or lower in {"placeholder", "changeme", "replace-me"}:
                nvidia_key = None
        if nvidia_key:
            model = (
                os.getenv("NVIDIA_MODEL")
                or self.workspace_env.get("NVIDIA_MODEL")
                or (
                    self.global_config.default_model
                    if self.global_config.default_provider == "nvidia"
                    else NVIDIA_CODING_MODELS[0]
                )
            )
            providers["nvidia"] = ProviderConfig(
                name="nvidia",
                model=model,
                adapter=OpenAIProviderAdapter(
                    api_key=nvidia_key,
                    model=model,
                    base_url="https://integrate.api.nvidia.com/v1",
                    timeout_seconds=timeout_seconds,
                    provider_label="NVIDIA NIM",
                ),
            )
        gemini_key = (
            os.getenv("GEMINI_API_KEY")
            or self.workspace_env.get("GEMINI_API_KEY")
            or self.global_config.api_keys.get("gemini")
        )
        if gemini_key:
            clean = gemini_key.strip()
            lower = clean.lower()
            if lower.startswith("your-") or lower in {"placeholder", "changeme", "replace-me"}:
                gemini_key = None
        if gemini_key:
            model = (
                os.getenv("GEMINI_MODEL")
                or self.workspace_env.get("GEMINI_MODEL")
                or (
                    self.global_config.default_model
                    if self.global_config.default_provider == "gemini"
                    else "gemini-3.8-flash"
                )
            )
            providers["gemini"] = ProviderConfig(
                name="gemini",
                model=model,
                adapter=GeminiProviderAdapter(api_key=gemini_key, model=model, timeout_seconds=timeout_seconds),
            )
        return providers

    def infer_provider(self, model: str) -> Optional[str]:
        normalized = model.strip().lower()
        if normalized.startswith("gemini-"):
            return "gemini"
        if normalized.startswith("gpt-"):
            return "openai"
        if normalized.startswith(("qwen/", "moonshotai/", "deepseek/", "minimaxai/")):
            return "nvidia"
        return None

    def set_active_model(self, provider: str | None, model: str) -> str:
        clean_model = model.strip()
        if not clean_model:
            raise ValueError("Model name cannot be empty.")

        selected_provider = provider.strip().lower() if provider else self.infer_provider(clean_model)
        if selected_provider not in ("openai", "gemini", "nvidia", "dry-run"):
            raise ValueError(
                f"Unknown provider '{selected_provider}'. Use 'openai', 'gemini', or 'nvidia'."
            )

        if self.dry_run:
            self.active_provider = "dry-run"
            self.active_model = clean_model
            return f"Switched to dry-run model '{clean_model}'."

        if selected_provider not in self.model_router.providers:
            key_name = {
                "openai": "OPENAI_API_KEY",
                "gemini": "GEMINI_API_KEY",
                "nvidia": "NVIDIA_API_KEY",
            }[selected_provider]
            if selected_provider not in self._resolved_api_keys_from_env_workspace():
                raise RuntimeError(
                    f"Missing API key: {key_name} is required for provider '{selected_provider}'."
                )
            raise RuntimeError(
                f"Provider '{selected_provider}' is not configured in this runtime."
            )

        config = self.model_router.providers[selected_provider]
        config.model = clean_model
        adapter = config.adapter
        if hasattr(adapter, "model"):
            adapter.model = clean_model

        if selected_provider == "gemini":
            self.model_router.set_preferred_gemini_model(clean_model)

        configured = [name for name in self.model_router.providers if name != selected_provider]
        self.model_router.role_routes["default"] = [selected_provider, *configured]
        self.active_provider = selected_provider
        self.active_model = clean_model
        return f"Switched to {selected_provider}:{clean_model}"

    def update_api_key(self, provider: str, api_key: str) -> str:
        provider = provider.strip().lower()
        if provider not in ("openai", "gemini", "nvidia"):
            raise ValueError("Provider must be 'openai', 'gemini', or 'nvidia'.")
        clean_key = api_key.strip()
        if not clean_key:
            raise ValueError("API key cannot be empty.")

        self.global_config = self.config_store.set_api_key(provider, clean_key)
        self.global_config.api_keys[provider] = clean_key
        extra = list(getattr(self.redactor, "extra_secrets", []))
        self.redactor.extra_secrets = list(dict.fromkeys(extra + [clean_key]))

        model = (
            self.global_config.default_model
            if self.global_config.default_provider == provider
            else {
                "gemini": "gemini-3.8-flash",
                "openai": "gpt-6.2-sol",
                "nvidia": NVIDIA_CODING_MODELS[0],
            }[provider]
        )
        if provider == "gemini":
            adapter = GeminiProviderAdapter(api_key=clean_key, model=model)
        elif provider == "nvidia":
            adapter = OpenAIProviderAdapter(
                api_key=clean_key,
                model=model,
                base_url="https://integrate.api.nvidia.com/v1",
                provider_label="NVIDIA NIM",
            )
        else:
            adapter = OpenAIProviderAdapter(api_key=clean_key, model=model)
        self.model_router.providers[provider] = ProviderConfig(
            name=provider,
            model=model,
            adapter=adapter,
        )
        if provider == "gemini":
            self.model_router.set_preferred_gemini_model(model)
        return f"Updated {provider} API key. Provider is available immediately."

    def list_available_models(self) -> dict[str, list[str]]:
        available: dict[str, list[str]] = {}
        for provider_name in self.model_router.providers:
            if provider_name in self.AVAILABLE_MODELS:
                available[provider_name] = list(self.AVAILABLE_MODELS[provider_name])
        if self.dry_run:
            available["dry-run"] = ["offline"]
        return available

    def _build_compaction_state(self, messages: list[dict[str, Any]]) -> CompactionState:
        """Build compaction state from the live goal, plan, decisions, and tool errors."""
        active_plan = self.plan_controller.active_plan
        goal = active_plan.goal if active_plan is not None else self._active_goal
        if not goal:
            goal = next(
                (str(message.get("content") or "") for message in messages if message.get("role") == "user"),
                "",
            )

        if active_plan is not None:
            plan = [f"{step.id}: {step.description}" for step in active_plan.steps]
        else:
            plan = [
                f"{todo.status}: {todo.content}"
                for todo in self.search_tools.get_todos()
                if todo.status != "completed"
            ]

        decisions = list(self._key_decisions)
        if active_plan is not None and active_plan.summary:
            decision = f"Approved plan: {active_plan.summary}"
            if decision not in decisions:
                decisions.append(decision)

        unresolved: dict[str, str] = {}
        for message in messages:
            if message.get("role") != "tool":
                continue
            try:
                payload = json.loads(message.get("content", ""))
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict) or "ok" not in payload:
                continue
            tool_name = str(message.get("name") or "tool")
            if payload["ok"]:
                unresolved.pop(tool_name, None)
            else:
                detail = payload.get("error_message") or payload.get("error_code") or "Tool call failed."
                unresolved[tool_name] = f"{tool_name}: {detail}"

        return CompactionState(
            goal=goal,
            plan=plan,
            decisions=decisions,
            unresolved_errors=list(unresolved.values()),
        )

    def _build_static_system_prompt(self) -> str:
        lines = [
            "You are FORGE, an autonomous software engineering agent.",
            "Efficiency rules: Batch independent Read calls. Use Read offset (zero-based) and limit for only the needed lines; reuse cached or earlier output instead of re-reading files or full artifacts.",
            "Build/type/lint recovery: Diagnose from compiler stdout/stderr file, line, and message. Read a small surrounding range with offset/limit, apply an exact Edit, then rerun the failed command; do not dump whole files.",
            BASH_PACKAGE_MANAGER_GUIDANCE,
        ]

        skill_index = self.skills.get_index_prompt()
        if skill_index:
            lines.append(skill_index)

        # 1. OS / Shell awareness
        if sys.platform == "win32":
            lines.append(
                "Environment: Windows (PowerShell/cmd). Avoid POSIX-only flags (e.g., `ls -F`) and prefer PowerShell-safe command chaining (`; if ($?) { ... }`)."
            )
        else:
            lines.append(f"Environment: {sys.platform} (POSIX shell).")

        # 2. Stack guardrails (package.json / pyproject.toml)
        pkg_path = self.workspace_root / "package.json"
        if pkg_path.is_file() and not self.workspace_registry.is_excluded(pkg_path):
            try:
                pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
                deps = {**(pkg.get("dependencies") or {}), **(pkg.get("devDependencies") or {})}
                stack_notes: list[str] = []
                if "next" in deps:
                    stack_notes.append(
                        f"Next.js ({deps['next']}): For Server Actions in forms, put '\"use server\"' at top of action files and pass FormData/hidden inputs instead of .bind() into Client Components."
                    )
                if "tailwindcss" in deps:
                    tw = str(deps["tailwindcss"])
                    if "4" in tw:
                        stack_notes.append(
                            f"Tailwind CSS v4 ({tw}): Ensure `@tailwindcss/postcss` is configured in postcss.config and `@import \"tailwindcss\";` is in globals.css."
                        )
                if stack_notes:
                    lines.append("Stack guardrails:\n- " + "\n- ".join(stack_notes))
            except (OSError, json.JSONDecodeError):
                pass
        elif (
            (self.workspace_root / "pyproject.toml").is_file()
            and not self.workspace_registry.is_excluded(self.workspace_root / "pyproject.toml")
        ):
            lines.append("Stack: Python project (prefer `uv run pytest` if uv is used).")

        # 3. Compact approved workspace map (max 45 files, excluding generated/reference trees)
        repo_files: list[str] = []
        try:
            for _, path in self.workspace_registry.iter_files(max_entries=10_000):
                if path.name.startswith(".env"):
                    continue
                repo_files.append(self.workspace_registry.display_path(path))
                if len(repo_files) >= 45:
                    break
        except OSError:
            pass

        roots_prompt = "\n".join(
            f"- {root.name}: {root.allowed_purpose} ({'writable' if root.writable else 'read-only'})"
            for root in self.workspace_registry.roots
        )
        lines.append(
            "Approved workspace roots:\n"
            + roots_prompt
            + "\nUse @<root-name>/<relative-path> for non-primary roots."
        )

        discovered = self.workspace_registry.discover_projects(max_projects=10)
        if discovered:
            projects_prompt = "\n".join(
                f"- {self.workspace_registry.display_path(project.path)} ({project.marker})"
                for project in discovered
            )
            lines.append("Discovered project manifests (not automatically added as roots):\n" + projects_prompt)

        if repo_files:
            suffix = "\n... (truncated)" if len(repo_files) >= 45 else ""
            lines.append("Workspace files:\n" + "\n".join(repo_files) + suffix)

        if self.permissions.mode == PermissionMode.PLAN:
            lines.append(
                "Plan Mode is active (READ-ONLY). Strictly DO NOT call Write, Edit, MultiEdit, "
                "NotebookEdit, Bash, GitCommit, GitBranch, or TodoWrite — they are blocked in Plan Mode. "
                "Only use Read, Glob, Grep, or SymbolSearch if needed, then respond with ONLY a raw JSON "
                "object (no markdown prose outside JSON) matching:\n"
                '{"goal": "...", "summary": "...", "phases": [{"id": "1", "title": "...", '
                '"steps": [{"id": "1", "description": "..."}]}]}'
            )

        return "\n\n".join(lines)

    def _record_router_status(self, message: str) -> None:
        safe_message = self.redactor.redact_text(message)
        lowered = safe_message.lower()
        category = "pacing" if "pacing" in lowered else "balancer"
        is_error = any(
            marker in lowered
            for marker in ("error", "failed", "unavailable", "rate limit", "quota")
        )
        with self.telemetry.start_span(
            f"router.{category}",
            {"category": category, "message": safe_message},
        ) as span:
            if is_error:
                span.status = "ERROR"
                span.error_message = safe_message
        if self.status_callback is not None:
            self.status_callback(message)

    def build_model_callable(self, role: str = "default") -> ModelCallable:
        def model_callable(messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> ModelTurnResponse:
            memory_context = self.memory.load_hierarchy()
            cache_messages = self.context.build_cache_friendly_messages(
                static_system_prompt=self._build_static_system_prompt(),
                tool_schemas=tool_schemas,
                memory_context=memory_context,
                conversation_messages=messages,
                workspace_context=self.todo_context.load_context(),
            )
            if self.context.should_compact(cache_messages):
                cache_messages = self.context.compact(
                    cache_messages,
                    state=self._build_compaction_state(cache_messages),
                )
            with self.telemetry.start_span(
                "model.call",
                {"provider": "routed"},
            ) as span:
                provider_name, response = self.model_router.call(role, cache_messages, tool_schemas)
                model_name = self.model_router.providers[provider_name].model
                response.provider = provider_name
                response.model = model_name
                span.attributes.update({
                    "provider": provider_name,
                    "model": model_name,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                })
                self.transcript.record("model_call", {
                    "provider": provider_name,
                    "model": model_name,
                    "role": role,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "cost_usd": response.cost_usd,
                    "hard_cap_usd": self.model_router.cost_meter.hard_cap_usd,
                    "span_id": span.span_id,
                    "parent_span_id": span.parent_span_id,
                })
                return response

        return model_callable

    def enter_plan_mode(self) -> None:
        if self.permissions.mode != PermissionMode.PLAN:
            self.plan_controller.execution_mode = self.permissions.mode
        self.plan_controller.enter_plan_mode()

    @staticmethod
    def parse_execution_plan(content: str) -> ExecutionPlan:
        original = content.strip()
        if not original:
            raise ValueError("The model did not provide an execution plan.")

        candidates = re.findall(
            r"```(?:json)?\s*(.*?)\s*```",
            original,
            flags=re.IGNORECASE | re.DOTALL,
        )
        candidates.append(original)
        extracted = ForgeRuntime._extract_plan_json(original)
        if extracted is not None:
            candidates.append(extracted)

        parse_error: Optional[Exception] = None
        validation_error: Optional[Exception] = None
        for candidate in dict.fromkeys(item.strip() for item in candidates if item.strip()):
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError as err:
                parse_error = err
                repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
                try:
                    payload = json.loads(repaired)
                except json.JSONDecodeError:
                    try:
                        payload = ast.literal_eval(candidate)
                    except (SyntaxError, ValueError):
                        continue
            if not isinstance(payload, dict):
                continue
            try:
                return ExecutionPlan.model_validate(payload)
            except ValueError as err:
                validation_error = err

        phased_plan = ForgeRuntime._parse_phase_sections(original)
        if phased_plan is not None:
            return phased_plan
        if validation_error is not None:
            raise ValueError(
                f"The model response is not a valid execution plan: {validation_error}"
            ) from validation_error
        if parse_error is not None and "{" in original:
            raise ValueError("The model response contains invalid plan JSON.") from parse_error
        raise ValueError("The model response does not contain a JSON or phased execution plan.")

    @staticmethod
    def _extract_plan_json(text: str) -> Optional[str]:
        start = text.find("{")
        if start < 0:
            return None
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index + 1]
        return None

    @staticmethod
    def _parse_phase_sections(text: str) -> Optional[ExecutionPlan]:
        heading = re.compile(
            r"^(?:Phase|Step)\s+([A-Za-z0-9_-]+)\s*(?:[:\-–—]\s*(.*))?$",
            flags=re.IGNORECASE,
        )
        lines = [
            line for line in text.splitlines()
            if not line.strip().startswith("```")
        ]
        sections = []
        for index, line in enumerate(lines):
            normalized = line.strip()
            normalized = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", normalized)
            normalized = re.sub(r"^#{1,6}\s*", "", normalized)
            match = heading.match(normalized.strip().strip("*").strip())
            if match:
                sections.append((index, match))
        if not sections:
            return None

        phases: list[dict[str, Any]] = []
        for section_index, (start, match) in enumerate(sections):
            end = sections[section_index + 1][0] if section_index + 1 < len(sections) else len(lines)
            identifier = match.group(1)
            title = (match.group(2) or "").strip().strip("*").strip() or f"Phase {identifier}"
            steps: list[str] = []
            for line in lines[start + 1:end]:
                stripped = line.strip()
                if not stripped or stripped.lower() in {"steps", "steps:"}:
                    continue
                if stripped.startswith("---") or stripped.startswith("|"):
                    continue
                bullet = re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)(.+)$", stripped)
                if bullet:
                    steps.append(bullet.group(1).strip())
                elif steps:
                    steps[-1] = f"{steps[-1]} {stripped}"
                else:
                    steps.append(stripped)
            if not steps:
                steps = [title]
            phase: dict[str, Any] = {
                "id": identifier,
                "title": title,
                "steps": steps,
            }
            if identifier.isdigit():
                phase["number"] = int(identifier)
            phases.append(phase)
        if not phases:
            return None

        preamble = [line.strip() for line in lines[:sections[0][0]] if line.strip()]
        goal = next(
            (
                match.group(1).strip()
                for line in preamble
                if (match := re.match(r"^Goal\s*:\s*(.+)$", line, re.IGNORECASE))
            ),
            None,
        )
        summary = next(
            (
                match.group(1).strip()
                for line in preamble
                if (match := re.match(r"^Summary\s*:\s*(.+)$", line, re.IGNORECASE))
            ),
            None,
        )
        if goal is None:
            goal = next(
                (
                    line.lstrip("# ").strip()
                    for line in preamble
                    if not re.match(r"^(?:Goal|Summary)\s*:", line, re.IGNORECASE)
                ),
                phases[0]["title"],
            )
        return ExecutionPlan(
            goal=goal,
            summary=summary or f"Phased execution plan for {goal}",
            phases=phases,
        )

    def submit_plan(
        self,
        plan: ExecutionPlan,
        review_callback: Callable[[ExecutionPlan], PlanReviewResult],
    ) -> PlanReviewResult:
        result = self.plan_controller.submit_plan(plan, review_callback)
        self.sync_plan_checkpoint()
        return result

    def sync_plan_checkpoint(self) -> None:
        self.checkpoints.update_plan_state(self.plan_controller.checkpoint_state())

    def rewind(self, target_turn: int) -> SessionState:
        state = self.checkpoints.rewind(target_turn)
        self.plan_controller.restore_checkpoint_state(state.plan_state)
        return state

    def _save_loop_checkpoint(
        self,
        messages: list[dict[str, Any]],
        touched_files: list[str],
    ) -> None:
        for changed_path in self.bash.take_workspace_changes():
            if changed_path not in touched_files:
                touched_files.append(changed_path)
        self.checkpoints.save_checkpoint(
            turn=self.checkpoints.current_turn + 1,
            messages=messages,
            touched_files=touched_files,
            plan_state=self.plan_controller.checkpoint_state(),
        )

    def ensure_result_checkpoint(
        self,
        result: LoopRunResult,
        checkpoint_turn_before: int,
    ) -> None:
        needs_checkpoint = self.checkpoints.current_turn == checkpoint_turn_before
        if not needs_checkpoint:
            try:
                saved = json.loads(
                    self.checkpoints.session_file.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    "Unable to verify the latest session checkpoint."
                ) from error
            needs_checkpoint = saved.get("messages") != result.messages
        if needs_checkpoint:
            self._save_loop_checkpoint(result.messages, result.touched_files)

    def create_loop(self, limits: Optional[LoopLimits] = None) -> AgenticLoop:
        return AgenticLoop(
            model_fn=self.build_model_callable(),
            registry=self.registry,
            limits=limits,
            bash_tool=self.bash,
            approval_callback=self.approval_callback,
            output_store=self.context.output_store,
            checkpoint_callback=self._save_loop_checkpoint,
            hook_runner=self.hook_runner,
            telemetry=self.telemetry,
            transcript=self.transcript,
            session_id=self.session_id,
        )

    def resume(self, session_id: str) -> tuple[CheckpointManager, SessionState]:
        manager, state = CheckpointManager.resume(self.repo_root, session_id)
        self.checkpoints = manager
        self.session_id = session_id
        self.plan_controller.set_state_path(manager.session_dir / "plan.json")
        self.plan_controller.restore_checkpoint_state(state.plan_state)
        self._bind_session_recording()
        return manager, state

    def run_with_crewai(
        self,
        prompt: str,
        limits: Optional[LoopLimits] = None,
        resume_session_id: Optional[str] = None,
        auto_verify: Optional[bool] = None,
        initial_messages: Optional[list[dict[str, Any]]] = None,
    ) -> LoopRunResult:
        """Run the CrewAI phase Flow while preserving FORGE's result contract."""
        state = self.crewai.run(
            prompt,
            limits=limits,
            resume_session_id=resume_session_id,
            auto_verify=auto_verify,
            initial_messages=initial_messages,
        )
        payload = state.get("result")
        if not isinstance(payload, dict):
            raise RuntimeError("CrewAI flow completed without a FORGE execution result.")
        result = LoopRunResult(**payload)
        if state.get("status") == "verification_failed" and result.status == "completed":
            result.status = "verification_failed"
            result.stop_reason = "VERIFICATION_FAILED"
        return result

    def run(
        self,
        prompt: str,
        limits: Optional[LoopLimits] = None,
        resume_session_id: Optional[str] = None,
        auto_verify: Optional[bool] = None,
        initial_messages: Optional[list[dict[str, Any]]] = None,
    ) -> LoopRunResult:
        if resume_session_id:
            _, state = self.resume(resume_session_id)
            initial_messages = state.messages
        self._active_goal = prompt
        loop = self.create_loop(limits)
        checkpoint_turn_before = self.checkpoints.current_turn
        with self.telemetry.start_span("forge.run", {"prompt": prompt, "session_id": self.session_id}):
            result = loop.run(
                user_goal=prompt,
                initial_messages=initial_messages,
                cancel_event=None,
            )
            result = self.verify_result(result, loop, auto_verify=auto_verify)
        self.ensure_result_checkpoint(result, checkpoint_turn_before)
        self.transcript.record("loop_result", {
            "status": result.status,
            "turns_used": result.turns_used,
            "total_tokens": result.total_tokens,
            "total_cost_usd": result.total_cost_usd,
            "stop_reason": result.stop_reason,
        })
        return result

    def verify_result(
        self,
        result: LoopRunResult,
        loop: AgenticLoop,
        *,
        auto_verify: Optional[bool] = None,
        cancel_event: Optional[Event] = None,
    ) -> LoopRunResult:
        """Verify a completed run and make bounded, evidence-guided repair attempts."""
        should_verify = self.auto_verify if auto_verify is None else auto_verify
        self.last_verification_report = None
        if (
            not should_verify
            or result.status != "completed"
            or not self.verifier.commands
            or not (result.touched_files or not self.dry_run)
        ):
            return result

        report = self.verifier.verify_once()
        self.last_verification_report = report
        max_fix_attempts = 2
        attempt = 0
        while not report.passed and attempt < max_fix_attempts:
            attempt += 1
            fix_prompt = (
                "Self-verification failed on your recent changes. Diagnose each failure from the compiler output below. "
                "Use Read offset/limit for only the referenced lines, apply targeted Edit changes, and rerun the failed command; "
                "do not re-read whole files or full artifacts unless necessary.\n\n"
                f"{report.format_evidence_report()}"
            )
            fix_result = loop.run(
                user_goal=fix_prompt,
                initial_messages=result.messages,
                cancel_event=cancel_event,
            )
            merged_touched = list(result.touched_files)
            for path in fix_result.touched_files:
                if path not in merged_touched:
                    merged_touched.append(path)
            result = LoopRunResult(
                status=fix_result.status,
                final_message=fix_result.final_message,
                turns_used=result.turns_used + fix_result.turns_used,
                total_tokens=result.total_tokens + fix_result.total_tokens,
                total_cost_usd=result.total_cost_usd + fix_result.total_cost_usd,
                stop_reason=fix_result.stop_reason,
                messages=fix_result.messages,
                touched_files=merged_touched,
            )
            if fix_result.status != "completed":
                break
            report = self.verifier.verify_once()
            report.iterations = attempt + 1
            self.last_verification_report = report

        if result.status == "completed" and not report.passed:
            result.status = "verification_failed"
            result.stop_reason = "VERIFICATION_FAILED"
        result.final_message = (
            f"{result.final_message}\n\n{report.format_evidence_report()}"
        )
        return result