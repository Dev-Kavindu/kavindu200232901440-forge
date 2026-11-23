import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from forge.cli.commands_and_skills import LazySkillRegistry, SlashCommandManager
from forge.context.engine import ContextEngine, ToolOutputStore
from forge.context.engine import CompactionState
from forge.config_store import GlobalConfigStore
from forge.mcp.mcp_bridge import MCPServer
from forge.memory.code_index import CodeIndex, SymbolSearchInput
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
    DEFAULT_IGNORES,
    GlobInput,
    GrepInput,
    SearchAndTodoToolSet,
    TodoWriteInput,
)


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
    ) -> None:
        self.workspace_root = Path(workspace_root or Path.cwd()).resolve()
        self.session_id = session_id or uuid.uuid4().hex
        self.dry_run = dry_run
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
        if redactor is None:
            self.redactor = SecretRedactor(extra_secrets=resolved_extra_secrets)
        else:
            existing = list(getattr(redactor, "extra_secrets", []))
            redactor.extra_secrets = list(dict.fromkeys(existing + resolved_extra_secrets))
            self.redactor = redactor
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
        self.registry.register(
            "SymbolSearch",
            "Find function/class definitions, references, or semantically relevant files.",
            SymbolSearchInput,
            self.code_index.search_tool,
            lambda p: p.query,
        )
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
            self.model_router.status_callback = self.status_callback
        elif providers:
            self.model_router = ModelRouter(
                providers=providers,
                role_routes=role_routes or {"default": list(providers.keys())},
                cost_meter=meter,
                redactor=self.redactor,
                free_tier_pacing=free_tier_pacing,
                min_request_interval_sec=min_request_interval,
                status_callback=self.status_callback,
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
                status_callback=self.status_callback,
            )
        else:
            if provider and not dry_run:
                key_name = "OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY"
                resolved_keys = self._resolved_api_keys_from_env_workspace()
                if provider not in resolved_keys:
                    raise RuntimeError(
                        f"Missing API key: {key_name} is required for provider '{provider}'."
                    )
            if model and provider is None and not dry_run:
                normalized = model.lower()
                inferred = (
                    "gemini"
                    if normalized.startswith("gemini-")
                    else "openai"
                    if normalized.startswith("gpt-")
                    else None
                )
                if inferred:
                    key_name = "OPENAI_API_KEY" if inferred == "openai" else "GEMINI_API_KEY"
                    if inferred not in self._resolved_api_keys_from_env_workspace():
                        raise RuntimeError(
                            f"Missing API key: {key_name} is required for provider '{inferred}'."
                        )
            env_providers = self._providers_from_environment(http_timeout_seconds)
            if not env_providers:
                raise RuntimeError(
                    "No model provider configured. Set OPENAI_API_KEY or GEMINI_API_KEY "
                    "or use --dry-run."
                )
            self.model_router = ModelRouter(
                providers=env_providers,
                role_routes=role_routes or {"default": list(env_providers.keys())},
                cost_meter=meter,
                redactor=self.redactor,
                free_tier_pacing=free_tier_pacing,
                min_request_interval_sec=min_request_interval,
                status_callback=self.status_callback,
            )

        if provider or model:
            selected_provider = provider
            selected_model = model
            if selected_model and selected_provider is None:
                normalized = selected_model.lower()
                if normalized.startswith("gemini-"):
                    selected_provider = "gemini"
                elif normalized.startswith("gpt-"):
                    selected_provider = "openai"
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

    @property
    def repo_root(self) -> Path:
        return self.workspace_root

    def _load_workspace_env(self) -> dict[str, str]:
        env_path = self.workspace_root / ".env"
        values: dict[str, str] = {}
        if not env_path.is_file():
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
        providers = [provider] if provider in ("gemini", "openai") else ["gemini", "openai"]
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
            elif self.workspace_env.get("GEMINI_MODEL"):
                selected_provider = "gemini"
            elif self.workspace_env.get("OPENAI_MODEL"):
                selected_provider = "openai"
            elif self.workspace_env.get("GEMINI_API_KEY"):
                selected_provider = "gemini"
            elif self.workspace_env.get("OPENAI_API_KEY"):
                selected_provider = "openai"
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
            else:
                selected_model = (
                    os.getenv("OPENAI_MODEL")
                    or self.workspace_env.get("OPENAI_MODEL")
                    or (
                        self.global_config.default_model
                        if self.global_config.default_provider == "openai"
                        else "gpt-6.2-sol"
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
        return None

    def set_active_model(self, provider: str | None, model: str) -> str:
        clean_model = model.strip()
        if not clean_model:
            raise ValueError("Model name cannot be empty.")

        selected_provider = provider.strip().lower() if provider else self.infer_provider(clean_model)
        if selected_provider not in ("openai", "gemini", "dry-run"):
            raise ValueError(
                f"Unknown provider '{selected_provider}'. Use 'openai' or 'gemini'."
            )

        if self.dry_run:
            self.active_provider = "dry-run"
            self.active_model = clean_model
            return f"Switched to dry-run model '{clean_model}'."

        if selected_provider not in self.model_router.providers:
            key_name = "OPENAI_API_KEY" if selected_provider == "openai" else "GEMINI_API_KEY"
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

        configured = [name for name in self.model_router.providers if name != selected_provider]
        self.model_router.role_routes["default"] = [selected_provider, *configured]
        self.active_provider = selected_provider
        self.active_model = clean_model
        return f"Switched to {selected_provider}:{clean_model}"

    def update_api_key(self, provider: str, api_key: str) -> str:
        provider = provider.strip().lower()
        if provider not in ("openai", "gemini"):
            raise ValueError("Provider must be 'openai' or 'gemini'.")
        clean_key = api_key.strip()
        if not clean_key:
            raise ValueError("API key cannot be empty.")

        self.global_config = self.config_store.set_api_key(provider, clean_key)
        self.global_config.api_keys[provider] = clean_key
        extra = list(getattr(self.redactor, "extra_secrets", []))
        self.redactor.extra_secrets = list(dict.fromkeys(extra + [clean_key]))

        model = (
            "gemini-3.8-flash"
            if provider == "gemini"
            else "gpt-6.2-sol"
        )
        if provider == "gemini":
            adapter = GeminiProviderAdapter(api_key=clean_key, model=model)
        else:
            adapter = OpenAIProviderAdapter(api_key=clean_key, model=model)
        self.model_router.providers[provider] = ProviderConfig(
            name=provider,
            model=model,
            adapter=adapter,
        )
        return f"Updated {provider} API key. Provider is available immediately."

    def list_available_models(self) -> dict[str, list[str]]:
        available: dict[str, list[str]] = {}
        for provider_name in self.model_router.providers:
            if provider_name in self.AVAILABLE_MODELS:
                available[provider_name] = list(self.AVAILABLE_MODELS[provider_name])
        if self.dry_run:
            available["dry-run"] = ["offline"]
        return available

    def _build_static_system_prompt(self) -> str:
        lines = [
            "You are FORGE, an autonomous software engineering agent.",
            "Efficiency rules: Batch independent Read calls in a single turn. Do not re-read unchanged files or run redundant ls/dir/Glob commands when paths are already listed below.",
        ]

        # 1. OS / Shell awareness
        if sys.platform == "win32":
            lines.append(
                "Environment: Windows (PowerShell/cmd). Avoid POSIX-only flags (e.g., `ls -F`) and prefer PowerShell-safe command chaining (`; if ($?) { ... }`)."
            )
        else:
            lines.append(f"Environment: {sys.platform} (POSIX shell).")

        # 2. Stack guardrails (package.json / pyproject.toml)
        pkg_path = self.workspace_root / "package.json"
        if pkg_path.is_file():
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
        elif (self.workspace_root / "pyproject.toml").is_file():
            lines.append("Stack: Python project (prefer `uv run pytest` if uv is used).")

        # 3. Compact Repo Map (max 45 files, ignoring build/cache/secret dirs)
        repo_files: list[str] = []
        ignore_names = DEFAULT_IGNORES | {".forge"}
        try:
            for root, dirs, files in os.walk(self.workspace_root):
                dirs[:] = sorted(d for d in dirs if d not in ignore_names)
                for fname in sorted(files):
                    if fname.startswith(".env"):
                        continue
                    rel = Path(root, fname).relative_to(self.workspace_root).as_posix()
                    repo_files.append(rel)
                    if len(repo_files) >= 45:
                        break
                if len(repo_files) >= 45:
                    break
        except OSError:
            pass

        if repo_files:
            suffix = "\n... (truncated)" if len(repo_files) >= 45 else ""
            lines.append("Workspace files:\n" + "\n".join(repo_files) + suffix)

        return "\n\n".join(lines)

    def build_model_callable(self) -> ModelCallable:
        def model_callable(messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> ModelTurnResponse:
            memory_context = self.memory.load_hierarchy()
            cache_messages = self.context.build_cache_friendly_messages(
                static_system_prompt=self._build_static_system_prompt(),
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
            output_store=self.context.output_store,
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
            touched_files=result.touched_files,
        )
        self.transcript.record("loop_result", {
            "status": result.status,
            "turns_used": result.turns_used,
            "total_tokens": result.total_tokens,
            "total_cost_usd": result.total_cost_usd,
            "stop_reason": result.stop_reason,
        })
        return result