import difflib
import json
import os
import re
import signal
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from prompt_toolkit import PromptSession
from prompt_toolkit.keys import Keys
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from forge.cli.commands_and_skills import SlashCommandManager
from forge.config_store import GlobalConfigStore
from forge.orchestrator.loop import LoopRunResult
from forge.orchestrator.plan_mode import ExecutionPlan, PlanAction, PlanReviewResult
from forge.policy.permissions import PermissionMode
from forge.runtime import ForgeRuntime


class _WindowsInterruptReader:
    def __init__(self) -> None:
        import msvcrt

        self._msvcrt = msvcrt

    def read_key(self, stop: threading.Event) -> Optional[str]:
        while not stop.is_set():
            if self._msvcrt.kbhit():
                return self._msvcrt.getwch()
            stop.wait(0.05)
        return None

    def close(self) -> None:
        return None


class _PosixInterruptReader:
    def __init__(self) -> None:
        import termios
        import tty

        self._termios = termios
        self._descriptor = sys.stdin.fileno()
        self._original = termios.tcgetattr(self._descriptor)
        tty.setraw(self._descriptor, termios.TCSANOW)

    def read_key(self, stop: threading.Event) -> Optional[str]:
        import select

        while not stop.is_set():
            readable, _, _ = select.select([self._descriptor], [], [], 0.1)
            if readable:
                return os.read(self._descriptor, 1).decode("latin-1")
        return None

    def close(self) -> None:
        try:
            self._termios.tcsetattr(self._descriptor, self._termios.TCSANOW, self._original)
        except (OSError, self._termios.error):
            pass


def _create_interrupt_reader() -> Any:
    return _WindowsInterruptReader() if os.name == "nt" else _PosixInterruptReader()


def _masked_prompt(session: Any, message: str) -> str:
    try:
        return session.prompt(message, is_password=True).strip()
    except TypeError:
        return session.prompt(message).strip()
    finally:
        if hasattr(session, "is_password"):
            session.is_password = False


def run_onboarding_wizard(
    workspace_root: Path,
    config_store: Optional[GlobalConfigStore] = None,
    console: Optional[Console] = None,
    prompt_session: Optional[Any] = None,
    dry_run: bool = False,
    auto_verify: Optional[bool] = None,
) -> "ForgeRuntime":
    store = config_store or GlobalConfigStore()
    output = console or Console()
    prompt = prompt_session or PromptSession("FORGE> ")

    output.print(
        Panel(
            "Welcome to FORGE.\n"
            "Choose a provider and model once; your settings will be saved globally "
            "so they work in every workspace.",
            title="FORGE First-Run Setup",
            border_style="cyan",
        )
    )

    while True:
        try:
            choice = prompt.prompt(
                "Select provider [1] Gemini Free Tier (recommended), [2] OpenAI Paid, "
                "[3] NVIDIA NIM: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            raise RuntimeError("Onboarding cancelled.")
        provider = {
            "": "gemini",
            "1": "gemini",
            "2": "openai",
            "3": "nvidia",
        }.get(choice)
        if provider:
            break
        output.print("[yellow]Enter 1, 2, or 3.[/yellow]")

    hints = {
        "gemini": "[https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)",
        "openai": "[https://platform.openai.com/api-keys](https://platform.openai.com/api-keys)",
        "nvidia": "[https://build.nvidia.com/](https://build.nvidia.com/)",
    }
    hint = hints[provider]
    output.print(f"Get a key: {hint}")
    provider_label = "NVIDIA NIM" if provider == "nvidia" else provider.title()
    while True:
        try:
            api_key = _masked_prompt(prompt, f"{provider_label} API key: ")
        except (EOFError, KeyboardInterrupt):
            raise RuntimeError("Onboarding cancelled.")
        if api_key:
            break
        output.print("[yellow]API key cannot be empty.[/yellow]")

    provider_models = {
        "gemini": [
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
        ],
        "openai": [
            "gpt-6.2-sol",
            "gpt-6.2-astra",
            "gpt-6.1-terra",
            "gpt-6-luna",
        ],
        "nvidia": list(ForgeRuntime.AVAILABLE_MODELS["nvidia"]),
    }
    recommendations = {
        "gemini": "gemini-3.8-flash",
        "openai": "gpt-6.2-sol",
        "nvidia": "qwen/qwen3-coder-480b-a35b-instruct",
    }
    models = provider_models[provider]
    saved_config = store.load()
    recommended = (
        saved_config.default_model
        if saved_config.default_provider == provider
        and saved_config.default_model in models
        else recommendations[provider]
    )

    table = Table(title="Choose a default model", show_header=True, header_style="bold cyan")
    table.add_column("No.")
    table.add_column("Model")
    for index, model in enumerate(models, start=1):
        label = f"{model} [free-tier]" if provider == "gemini" else model
        table.add_row(str(index), escape(label))
    output.print(table)

    while True:
        try:
            choice = prompt.prompt(
                f"Model number (Enter for {recommended}): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            raise RuntimeError("Onboarding cancelled.")
        if not choice:
            model = recommended
            break
        try:
            index = int(choice)
            if 1 <= index <= len(models):
                model = models[index - 1]
                break
        except ValueError:
            pass
        if choice in models:
            model = choice
            break
        output.print("[yellow]Choose a listed number or model name.[/yellow]")

    config = store.load()
    config.default_provider = provider
    config.default_model = model
    config.api_keys[provider] = api_key
    store.save(config)
    output.print(Panel("Setup saved. Starting FORGE...", title="Ready", border_style="green"))

    return ForgeRuntime(
        workspace_root=workspace_root,
        dry_run=dry_run,
        provider=provider,
        model=model,
        config_store=store,
        auto_verify=auto_verify,
    )


class ForgeInteractiveTUI:
    """Claude Code-style interactive terminal shell for FORGE."""

    def __init__(
        self,
        runtime: ForgeRuntime,
        console: Optional[Console] = None,
        prompt_session: Optional[PromptSession[str]] = None,
        version: str = "0.1.0",
        dry_run: bool = False,
    ) -> None:
        self.runtime = runtime
        self.console = console or Console()
        if prompt_session is not None:
            self.prompt = prompt_session
        elif os.getenv("PYTEST_CURRENT_TEST"):
            class _OfflinePromptSession:
                def prompt(self, message: str = "") -> str:
                    raise EOFError
            self.prompt = _OfflinePromptSession()
        else:
            self.prompt = PromptSession("FORGE> ")
        self.version = version
        self.dry_run = dry_run
        self.running = True
        self.messages: list[dict[str, Any]] = []
        self.cancel_event = threading.Event()
        self.always_allowed: set[tuple[str, str]] = set()
        self.previous_permission_mode = runtime.permissions.mode
        self.plan_mode = runtime.permissions.mode == PermissionMode.PLAN
        self.pending_plan: Optional[ExecutionPlan] = None
        self._pending_phase_id: Optional[str] = None
        self._active_status: Optional[Any] = None
        self._active_loop: Optional[Any] = None
        self._interrupt_requested = False
        self._interrupt_reader_factory: Optional[Callable[[], Any]] = None
        self._interrupt_reader: Optional[Any] = None
        self._interrupt_thread: Optional[threading.Thread] = None
        self._interrupt_cleanup_thread: Optional[threading.Thread] = None
        self._interrupt_stop = threading.Event()
        self.slash_commands = SlashCommandManager(runtime.repo_root / ".forge" / "commands")
        runtime.approval_callback = None if self.plan_mode else self.approval_callback
        runtime.status_callback = self.show_balancer_status
        if hasattr(runtime.model_router, "status_callback"):
            runtime.model_router.status_callback = self.show_balancer_status

    def show_balancer_status(self, message: str) -> None:
        self.console.print(Panel(message, title="Model Balancer", border_style="yellow"))

    def active_provider_and_model(self) -> tuple[str, str]:
        if self.dry_run:
            return "dry-run", self.runtime.active_model or "offline"
        chain = self.runtime.model_router.role_routes.get("default") or list(
            self.runtime.model_router.providers.keys()
        )
        if chain:
            name = chain[0]
            config = self.runtime.model_router.providers[name]
            return name, config.model
        return "none", "none"

    def show_banner(self) -> None:
        provider, model = self.active_provider_and_model()
        mode = self.runtime.permissions.mode.value.upper()
        title_line = Text()
        title_line.append("◆ FORGE", style="bold bright_cyan")
        title_line.append(f"  v{self.version}", style="dim")
        title_line.append("   •   ", style="dim")
        title_line.append(f"{provider}:{model}", style="bold green")
        title_line.append("   •   ", style="dim")
        mode_style = "bold magenta" if mode == "PLAN" else "bold yellow" if mode == "ASK" else "bold cyan"
        title_line.append(f"Mode: {mode}", style=mode_style)

        banner = Table.grid(padding=(0, 1))
        banner.add_column()
        banner.add_row(title_line)
        banner.add_row(
            Text(
                f"Version {self.version}  |  Workspace: {self.runtime.workspace_root}  "
                f"|  Provider: {provider}  |  Model: {model}  |  Permission: {mode}",
                style="dim",
            )
        )
        self.console.print(
            Panel(banner, title="[bold cyan]Interactive Engineering Session[/bold cyan]", border_style="cyan")
        )
        self.console.print("[dim]FORGE CLI ready. Type /help for commands or enter a coding goal.[/dim]")

    def approval_callback(self, tool_name: str, target: str, reason: str) -> bool:
        key = (tool_name, target)
        if key in self.always_allowed:
            return True
        if self._active_status is not None:
            self._active_status.stop()
            self._stop_interrupt_listener()
        try:
            if reason:
                self.console.print(
                    Panel(
                        f"[bold]{escape(tool_name)}[/bold] → [cyan]{escape(target)}[/cyan]\n"
                        f"[dim]{escape(reason)}[/dim]",
                        title="[bold yellow]Approval Required[/bold yellow]",
                        border_style="yellow",
                    )
                )
            answer = self.prompt.prompt(
                f"[y/n/a] Allow {tool_name}({target})? "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        finally:
            if self._active_status is not None:
                self._active_status.start()
                self._start_interrupt_listener()
        if answer == "a":
            self.always_allowed.add(key)
            return True
        return answer in ("y", "yes")

    def show_help(self) -> None:
        table = Table(title="FORGE Commands", show_header=True, header_style="bold cyan")
        table.add_column("Command")
        table.add_column("Description")
        table.add_row("/help", "Show available commands")
        table.add_row("/plan", "Toggle read-only Plan Mode")
        table.add_row("/phase [id]", "Show phase status or execute a plan phase")
        table.add_row("/rewind [turn|select]", "Step back one checkpoint, choose a turn, or select explicitly")
        table.add_row(
            "/remember [--scope repo|global|subdirectory] [--path DIR] <note>",
            "Save scoped FORGE memory (repository by default)",
        )
        table.add_row("/cost", "Display tokens and USD spend")
        table.add_row("/model [provider:model]", "Display or switch the active model")
        table.add_row("/login, /keys", "Add or update a provider API key")
        table.add_row("/clear", "Clear in-memory conversation; preserve session history and todos")
        table.add_row("/exit, /quit", "Exit FORGE")
        for name in self.slash_commands.list_commands():
            table.add_row(f"/{name}", "Run a custom project slash command")
        self.console.print(table)

    def show_cost(self) -> None:
        meter = self.runtime.model_router.cost_meter
        self.console.print(Panel(meter.format_report(), title="Session Cost", border_style="yellow"))

    def login(self) -> None:
        table = Table(title="Provider Login", show_header=True, header_style="bold cyan")
        table.add_column("No.")
        table.add_column("Provider")
        table.add_row("1", "Google Gemini")
        table.add_row("2", "OpenAI")
        table.add_row("3", "NVIDIA NIM")
        self.console.print(table)
        try:
            choice = self.prompt.prompt("Select provider [1/2/3]: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        provider = {
            "": "gemini",
            "1": "gemini",
            "2": "openai",
            "3": "nvidia",
        }.get(choice)
        if provider is None:
            self.console.print("[yellow]Enter 1, 2, or 3.[/yellow]")
            return
        hints = {
            "gemini": "[https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)",
            "openai": "[https://platform.openai.com/api-keys](https://platform.openai.com/api-keys)",
            "nvidia": "[https://build.nvidia.com/](https://build.nvidia.com/)",
        }
        hint = hints[provider]
        self.console.print(f"Get a key: {hint}")
        provider_label = "NVIDIA NIM" if provider == "nvidia" else provider.title()
        try:
            api_key = _masked_prompt(self.prompt, f"{provider_label} API key: ")
        except (EOFError, KeyboardInterrupt):
            return
        if not api_key:
            self.console.print("[yellow]API key cannot be empty.[/yellow]")
            return
        try:
            message = self.runtime.update_api_key(provider, api_key)
        except (RuntimeError, ValueError) as error:
            self.console.print(Panel(str(error), title="Login Failed", border_style="red"))
            return
        self.console.print(Panel(message, title="Login", border_style="green"))

    def show_model(self, arguments: str = "") -> None:
        if arguments.strip():
            spec = arguments.strip()
            save_default = spec.endswith(" --save")
            if save_default:
                spec = spec[:-7].strip()
            if spec.isdigit():
                index = int(spec)
                choices: list[tuple[str, str]] = []
                for provider_name, models in self.runtime.list_available_models().items():
                    if provider_name == "dry-run":
                        continue
                    choices.extend((provider_name, model) for model in models)
                if not (1 <= index <= len(choices)):
                    self.console.print("[yellow]Invalid model number.[/yellow]")
                    return
                provider, model = choices[index - 1]
            else:
                if ":" in spec:
                    provider, model = spec.split(":", 1)
                    provider = provider.strip() or None
                    model = model.strip()
                else:
                    provider = None
                    model = spec
            try:
                message = self.runtime.set_active_model(provider, model)
            except (RuntimeError, ValueError) as error:
                self.console.print(Panel(str(error), title="Model Switch Failed", border_style="red"))
                return
            if save_default:
                provider_name = provider or self.runtime.infer_provider(model) or "gemini"
                self.runtime.config_store.set_default_model(provider_name, model)
                message += " Saved as the global default."
            self.console.print(Panel(message, title="Active Model", border_style="green"))
            self.show_banner()
            return

        provider, model = self.active_provider_and_model()
        table = Table(title=f"Active Model: {provider}:{model}", show_header=True, header_style="bold cyan")
        table.add_column("No.")
        table.add_column("Provider")
        table.add_column("Model")
        number = 1
        for provider_name, models in self.runtime.list_available_models().items():
            if provider_name == "dry-run":
                continue
            for model_name in models:
                label = model_name
                if provider_name == "gemini" and model_name in {
                        "gemini-3.8-flash",
                        "gemini-3.6-flash",
                        "gemini-3.5-flash-lite",
                        "gemini-3.1-flash-lite",
                    }:
                    label = f"{model_name} {escape('[free-tier]')}"
                active = " <- active" if provider_name == provider and model_name == model else ""
                table.add_row(str(number), provider_name, f"{label}{active}")
                number += 1
        self.console.print(table)

    def remember(self, arguments: str) -> None:
        usage = (
            "Usage: /remember [--scope repo|global|subdirectory] "
            "[--path DIR] <note>"
        )
        remaining = arguments.strip()
        if not remaining:
            self.console.print(f"[yellow]{usage}[/yellow]")
            return

        scope: Literal["repo", "global", "subdir"] = "repo"
        subdir: Optional[Path] = None
        if remaining == "--global" or remaining.startswith("--global "):
            scope = "global"
            remaining = remaining[len("--global"):].strip()
        elif remaining == "--scope" or remaining.startswith("--scope "):
            requested_scope, separator, remaining = remaining[len("--scope"):].strip().partition(" ")
            if not separator or requested_scope not in {"repo", "global", "subdir", "subdirectory"}:
                self.console.print(f"[yellow]{usage}[/yellow]")
                return
            if requested_scope in {"subdir", "subdirectory"}:
                scope = "subdir"
            elif requested_scope == "global":
                scope = "global"
            else:
                scope = "repo"
            remaining = remaining.strip()

        if scope == "subdir":
            match = re.match(
                r"""^--path\s+(?:"([^"]+)"|'([^']+)'|(\S+))\s+(.+)$""",
                remaining,
            )
            if match is None:
                self.console.print(f"[yellow]{usage}[/yellow]")
                return
            subdir = Path(match.group(1) or match.group(2) or match.group(3))
            remaining = match.group(4).strip()
        elif remaining.startswith("--path "):
            self.console.print(f"[yellow]{usage}[/yellow]")
            return

        if not remaining:
            self.console.print(f"[yellow]{usage}[/yellow]")
            return

        try:
            path = self.runtime.memory.remember(
                remaining,
                scope=scope,
                subdir=subdir,
            )
        except ValueError as err:
            self.console.print(f"[yellow]Unable to save memory: {err}[/yellow]")
            return
        self.console.print(Panel(f"Saved memory note to {path}", title="Memory", border_style="green"))

    def rewind(self, arguments: str) -> bool:
        checkpoints = self.runtime.checkpoints
        available = checkpoints.available_turns()
        if not available:
            self.console.print("[yellow]No checkpoints are available to rewind.[/yellow]")
            return True
        selector = arguments.strip()
        earlier_turns = [turn for turn in available if turn < checkpoints.current_turn]
        if not selector:
            if not earlier_turns:
                self.console.print(
                    f"[yellow]No earlier checkpoint is available before turn {checkpoints.current_turn}.[/yellow]"
                )
                return True
            target = max(earlier_turns)
        elif selector.casefold() in {"select", "choose"}:
            if not earlier_turns:
                self.console.print(
                    f"[yellow]No earlier checkpoint is available before turn {checkpoints.current_turn}.[/yellow]"
                )
                return True
            table = Table(title="Available Checkpoints")
            table.add_column("Turn", style="cyan")
            for turn in earlier_turns:
                table.add_row(str(turn))
            self.console.print(table)
            try:
                answer = self.prompt.prompt("Rewind to turn: ").strip()
                target = int(answer)
            except (EOFError, KeyboardInterrupt, ValueError):
                return True
        else:
            try:
                target = int(selector)
            except ValueError:
                self.console.print("[yellow]Checkpoint turn must be an integer.[/yellow]")
                return True
        if target not in earlier_turns:
            self.console.print(f"[yellow]Checkpoint turn {target} is not an earlier checkpoint.[/yellow]")
            return True
        try:
            state = self.runtime.rewind(target)
            self.messages = [dict(message) for message in state.messages]
            self.pending_plan = None
            self._pending_phase_id = None
            self.console.print(Panel(f"Rewound to checkpoint turn {target}", title="Rewind", border_style="green"))
        except (FileNotFoundError, PermissionError, OSError, ValueError) as error:
            self.console.print(Panel(str(error), title="Rewind Failed", border_style="red"))
        return True

    def show_plan(self, plan: ExecutionPlan) -> None:
        table = Table(title="Proposed Execution Plan", show_header=True, header_style="bold cyan")
        table.add_column("Phase")
        table.add_column("Step")
        table.add_column("Description")
        for index, phase in enumerate(plan.phases, start=1):
            phase_label = str(phase.number or index)
            for step in phase.steps:
                table.add_row(escape(phase_label), escape(step.id), escape(step.description))
        self.console.print(Panel(escape(plan.summary), title="Plan Summary", border_style="magenta"))
        self.console.print(table)

    def show_todos(self) -> None:
        todos = self.runtime.search_tools.get_todos()
        if not todos:
            return
        table = Table(title="Live Plan Todos", show_header=True, header_style="bold cyan")
        table.add_column("ID")
        table.add_column("Status")
        table.add_column("Task")
        for todo in todos:
            table.add_row(escape(todo.id), escape(todo.status), escape(todo.content))
        self.console.print(table)

    def show_phase_status(self) -> None:
        plan = self.runtime.plan_controller.active_plan
        if plan is None:
            self.console.print("[yellow]No approved plan is available.[/yellow]")
            return
        table = Table(title="Plan Phase Status", show_header=True, header_style="bold cyan")
        table.add_column("Phase")
        table.add_column("Title")
        table.add_column("Status")
        for index, phase in enumerate(plan.phases, start=1):
            table.add_row(
                str(phase.number or index),
                escape(phase.title),
                self.runtime.plan_controller.phase_status(phase.id),
            )
        self.console.print(table)

    def prepare_phase_execution(self, selector: str) -> Optional[str]:
        plan = self.runtime.plan_controller.active_plan
        if plan is None:
            self.console.print("[yellow]Capture and approve a plan before executing a phase.[/yellow]")
            return None
        if self.plan_mode or self.runtime.permissions.mode == PermissionMode.PLAN:
            self.console.print("[yellow]Approve the plan and exit Plan Mode before phase execution.[/yellow]")
            return None

        normalized = selector.strip().casefold().removeprefix("phase").strip().rstrip(".")
        selected = None
        selected_number = 0
        for index, phase in enumerate(plan.phases, start=1):
            number = phase.number or index
            if normalized in {
                phase.id.casefold(),
                str(number).casefold(),
                f"phase {number}".casefold(),
            }:
                selected = phase
                selected_number = number
                break
        if selected is None:
            self.console.print(f"[yellow]Phase '{selector}' was not found in the approved plan.[/yellow]")
            return None
        if self.runtime.plan_controller.phase_status(selected.id) == "completed":
            self.console.print(f"[yellow]Phase {selected_number} is already completed.[/yellow]")
            return None

        self.runtime.plan_controller.set_phase_status(selected.id, "in_progress")
        self._pending_phase_id = selected.id
        phase_steps = "\n".join(f"- {step.description}" for step in selected.steps)
        return (
            f"Execute only Phase {selected_number}: {selected.title}.\n"
            f"Overall goal: {plan.goal}\n"
            f"Plan summary: {plan.summary}\n"
            f"Steps for this phase:\n{phase_steps}\n"
            "Carry out these steps now using workspace tools where needed: inspect and edit "
            "files, then run relevant focused checks. Do not produce another plan or merely "
            "restate the summary. Do not execute steps from other phases. Finish by reporting "
            "concrete actions, files changed, and verification results."
        )

    def finish_phase_execution(self, status: str) -> None:
        phase_id = self._pending_phase_id
        if phase_id is None:
            return
        final_status = "completed" if status == "completed" else "in_progress"
        self.runtime.plan_controller.set_phase_status(phase_id, final_status)
        self.runtime.sync_plan_checkpoint()
        if final_status == "in_progress":
            plan = self.runtime.plan_controller.active_plan
            number = phase_id
            if plan is not None:
                number = str(
                    next(
                        (
                            phase.number or index
                            for index, phase in enumerate(plan.phases, start=1)
                            if phase.id == phase_id
                        ),
                        phase_id,
                    )
                )
            self.console.print(
                Panel(
                    f"Phase {number} remains in progress. Resume with "
                    f"`forge --resume {self.runtime.session_id}`, then run `/phase {number}`.",
                    title="Phase Resume",
                    border_style="yellow",
                )
            )
        self._pending_phase_id = None

    def _review_plan_callback(self, plan: ExecutionPlan) -> Optional[PlanReviewResult]:
        self.show_plan(plan)
        try:
            decision = self.prompt.prompt(
                "Approve, edit, or reject this plan? [approve/edit/reject]: "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return PlanReviewResult(action=PlanAction.REJECT, reason="Review cancelled")

        if decision == "approve":
            return PlanReviewResult(action=PlanAction.APPROVE)
        if decision == "reject":
            return PlanReviewResult(action=PlanAction.REJECT)
        if decision != "edit":
            self.console.print("[yellow]Choose approve, edit, or reject.[/yellow]")
            return None

        self.console.print("[dim]Paste the edited plan as JSON with goal, summary, and steps.[/dim]")
        try:
            edited_text = self.prompt.prompt("Edited plan JSON: ")
            edited_plan = self.runtime.parse_execution_plan(edited_text)
        except (EOFError, KeyboardInterrupt, ValueError) as error:
            self.console.print(Panel(str(error), title="Plan Edit Failed", border_style="red"))
            return None
        return PlanReviewResult(action=PlanAction.EDIT, edited_plan=edited_plan)

    def review_plan(self, plan: ExecutionPlan) -> None:
        review = self._review_plan_callback(plan)
        if review is None:
            return
        result = self.runtime.submit_plan(plan, lambda _: review)
        if result.action == PlanAction.REJECT:
            self.runtime.approval_callback = None
            self.console.print("[yellow]Plan rejected. Read-only Plan Mode remains active.[/yellow]")
            return

        self.pending_plan = None
        self.plan_mode = False
        self.runtime.approval_callback = self.approval_callback
        action = "edited" if result.action == PlanAction.EDIT else "approved"
        self.console.print(
            f"[green]Plan {action}. Execution tools are unlocked and TODO.md synced.[/green]"
        )
        self.show_todos()

    def review_generated_plan(self, content: str) -> None:
        try:
            plan = self.runtime.parse_execution_plan(content)
        except ValueError as error:
            self.console.print(Panel(str(error), title="Plan Not Captured", border_style="red"))
            return
        self.pending_plan = plan
        self.review_plan(plan)

    def toggle_plan(self) -> None:
        if not self.plan_mode:
            self.previous_permission_mode = self.runtime.permissions.mode
            self.pending_plan = None
            self.runtime.enter_plan_mode()
            self.runtime.approval_callback = None
            self.plan_mode = True
            self.console.print(
                Panel(
                    "Plan Mode is active. Read-only tools are allowed; writes, Bash, and todo updates are denied.",
                    title="Plan Mode",
                    border_style="magenta",
                )
            )
            return

        if self.pending_plan is not None:
            self.review_plan(self.pending_plan)
            return

        try:
            decision = self.prompt.prompt("Approve or reject this plan? [approve/reject]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            decision = "reject"
        if decision == "approve":
            self.runtime.permissions.mode = self.previous_permission_mode
            self.runtime.approval_callback = self.approval_callback
            self.plan_mode = False
            self.console.print("[green]Plan approved. Execution tools are unlocked.[/green]")
        else:
            self.console.print("[yellow]Plan rejected. Read-only Plan Mode remains active.[/yellow]")

    def clear(self) -> None:
        self.messages = []
        self.console.print(
            Panel(
                "The next prompt starts with fresh in-memory conversation context. "
                "This session's checkpoints, plan, and todos are preserved.",
                title="Conversation Context Cleared",
                border_style="green",
            )
        )

    def handle_slash_command(self, text: str) -> tuple[bool, Optional[str]]:
        """Return (continue_running, prompt_to_submit)."""
        stripped = text.strip()
        if stripped == "/help":
            self.show_help()
            return True, None
        if stripped == "/cost":
            self.show_cost()
            return True, None
        if stripped in ("/login", "/keys"):
            self.login()
            return True, None
        if stripped == "/model" or stripped.startswith("/model "):
            arguments = stripped[len("/model"):].strip()
            self.show_model(arguments)
            return True, None
        if stripped.startswith("/remember"):
            arguments = stripped[len("/remember"):].strip()
            self.remember(arguments)
            return True, None
        if stripped == "/clear":
            self.clear()
            return True, None
        if stripped == "/rewind" or stripped.startswith("/rewind "):
            arguments = stripped[len("/rewind"):].strip()
            self.rewind(arguments)
            return True, None
        if stripped == "/plan":
            self.toggle_plan()
            return True, None
        if stripped == "/phase":
            self.show_phase_status()
            return True, None
        if stripped.startswith("/phase "):
            selector = stripped[len("/phase"):].strip()
            if selector.casefold() == "status":
                self.show_phase_status()
                return True, None
            if selector.casefold().startswith("execute "):
                selector = selector[len("execute "):].strip()
            return True, self.prepare_phase_execution(selector)
        match = re.fullmatch(r"execute\s+phase\s+(.+)", stripped, flags=re.IGNORECASE)
        if match:
            return True, self.prepare_phase_execution(match.group(1))
        if stripped in ("/exit", "/quit"):
            return False, None

        expanded = self.slash_commands.expand(stripped)
        if expanded is not None:
            return True, expanded
        if stripped.startswith("/"):
            self.console.print(f"[yellow]Unknown command: {stripped}[/yellow]")
            return True, None
        return True, stripped

    def _format_tool_call(self, name: str, args: dict[str, Any]) -> str:
        if name == "SymbolSearch" and "query" in args:
            mode = args.get("mode", "definition")
            return f"SymbolSearch({mode}: {args['query']})"
        if "path" in args:
            return f"{name}({args['path']})"
        if "command" in args:
            cmd = str(args["command"]).replace("\n", " ")
            if len(cmd) > 80:
                cmd = cmd[:77] + "..."
            return f"{name}({cmd})"
        if "pattern" in args:
            return f"{name}({args['pattern']})"
        if "todos" in args and isinstance(args["todos"], list):
            return f"{name}({len(args['todos'])} tasks)"
        summary = str(args)
        if len(summary) > 80:
            summary = summary[:77] + "..."
        return f"{name}({summary})"

    def _render_diff_preview(self, name: str, args: dict[str, Any]) -> None:
        """Render a compact colorized unified diff for Edit and MultiEdit tool calls."""
        pairs: list[tuple[str, str]] = []
        if name == "Edit" and "old_text" in args and "new_text" in args:
            pairs.append((str(args["old_text"]), str(args["new_text"])))
        elif name == "Edit" and "old_string" in args and "new_string" in args:
            pairs.append((str(args["old_string"]), str(args["new_string"])))
        elif name == "MultiEdit" and isinstance(args.get("edits"), list):
            for item in args["edits"][:5]:
                if isinstance(item, dict):
                    old_val = item.get("old_text", item.get("old_string"))
                    new_val = item.get("new_text", item.get("new_string"))
                    if old_val is not None and new_val is not None:
                        pairs.append((str(old_val), str(new_val)))

        if not pairs:
            return

        diff_text = Text()
        rendered_lines = 0
        for old_str, new_str in pairs:
            diff_lines = list(
                difflib.unified_diff(
                    old_str.splitlines(),
                    new_str.splitlines(),
                    lineterm="",
                    n=1,
                )
            )
            for line in diff_lines:
                if line.startswith(("---", "+++")):
                    continue
                if rendered_lines >= 20:
                    diff_text.append("... (diff truncated)\n", style="dim")
                    break
                if line.startswith("+"):
                    diff_text.append(line + "\n", style="green")
                elif line.startswith("-"):
                    diff_text.append(line + "\n", style="red")
                elif line.startswith("@@"):
                    diff_text.append(line + "\n", style="cyan")
                else:
                    diff_text.append(line + "\n", style="dim")
                rendered_lines += 1

        if diff_text.plain.strip():
            path = str(args.get("path", name))
            self.console.print(
                Panel(diff_text, title=f"[dim]Diff: {escape(path)}[/dim]", border_style="dim")
            )

    def _format_tool_result(self, name: str, content: Any) -> tuple[str, str]:
        raw = str(content)
        if "OUTPUT TRUNCATED" in raw and "artifact_id=" in raw:
            return "[green]✓[/green]", f"{name}: large output offloaded to artifact store"
        try:
            data = json.loads(raw) if isinstance(content, str) else content
        except Exception:
            data = None

        if isinstance(data, dict) and "ok" in data:
            ok = bool(data.get("ok"))
            icon = "[green]✓[/green]" if ok else "[red]✗[/red]"
            if not ok:
                err = data.get("error_message") or data.get("error_code") or "failed"
                return icon, f"{name}: {err}"
            out = data.get("output") or {}
            if isinstance(out, dict):
                if out.get("unchanged"):
                    return icon, f"{name}: cached (unchanged)"
                if "bytes_written" in out:
                    return icon, f"{name}: wrote {out.get('path', '')} ({out['bytes_written']} bytes)"
                if "exit_code" in out:
                    return icon, f"{name}: exit {out['exit_code']}"
                if "count" in out:
                    return icon, f"{name}: {out['count']} items"
            return icon, f"{name}: ok"

        short = raw.replace("\n", " ")
        if len(short) > 100:
            short = short[:97] + "..."
        return "[green]✓[/green]", f"{name}: {short}"

    def render_result(self, result: LoopRunResult, start_index: int = 0) -> None:
        new_messages = result.messages[start_index:] if start_index > 0 else result.messages
        for message in new_messages:
            if message.get("role") == "assistant" and message.get("tool_calls"):
                for call in message["tool_calls"]:
                    name = str(call.get("name", "unknown"))
                    args = call.get("arguments") or {}
                    safe_args = args if isinstance(args, dict) else {}
                    label = self._format_tool_call(name, safe_args)
                    self.console.print(f"[bold blue]▸[/bold blue] [cyan]{escape(label)}[/cyan]")
                    if name in ("Edit", "MultiEdit"):
                        self._render_diff_preview(name, safe_args)
            if message.get("role") == "tool":
                name = str(message.get("name", "unknown"))
                icon, summary = self._format_tool_result(name, message.get("content", ""))
                self.console.print(f"  {icon} [dim]{escape(summary)}[/dim]")

        self.console.print()
        self.console.print(Markdown(result.final_message or "(no response)"))

        # Compact Turn Telemetry Footer
        parts = [
            f"{result.turns_used} turn{'s' if result.turns_used != 1 else ''}",
            f"{result.total_tokens:,} tokens",
            f"${result.total_cost_usd:.4f}",
        ]
        if result.touched_files:
            files_str = ", ".join(result.touched_files[:3])
            if len(result.touched_files) > 3:
                files_str += f" (+{len(result.touched_files) - 3})"
            parts.append(f"modified: {files_str}")
        self.console.print(Rule(title=f"[dim]{' · '.join(parts)}[/dim]", style="dim"))

    @staticmethod
    def _cleanup_interrupt(loop: Any) -> None:
        try:
            loop._cleanup_on_interrupt()
        except Exception:
            pass

    def _request_interrupt(self, *, defer_cleanup: bool) -> None:
        self.cancel_event.set()
        if self._interrupt_requested:
            return
        self._interrupt_requested = True
        loop = self._active_loop
        if loop is None:
            return
        if defer_cleanup:
            self._interrupt_cleanup_thread = threading.Thread(
                target=self._cleanup_interrupt,
                args=(loop,),
                name="forge-interrupt-cleanup",
                daemon=True,
            )
            self._interrupt_cleanup_thread.start()
        else:
            loop._cleanup_on_interrupt()

    def request_interrupt(self) -> None:
        """Cancel the active loop and terminate its foreground/background Bash jobs."""
        self._request_interrupt(defer_cleanup=False)

    def _handle_sigint(self, _signum: int, _frame: Any) -> None:
        self._request_interrupt(defer_cleanup=True)

    def _watch_interrupt_keys(self, reader: Any) -> None:
        try:
            while not self._interrupt_stop.is_set():
                key = reader.read_key(self._interrupt_stop)
                if key in {"\x03", "\x1b", Keys.ControlC, Keys.Escape}:
                    self.request_interrupt()
                    return
        except (EOFError, KeyboardInterrupt):
            self.request_interrupt()
        except Exception:
            return

    def _start_interrupt_listener(self) -> None:
        factory = self._interrupt_reader_factory
        if factory is None and (os.getenv("PYTEST_CURRENT_TEST") or not sys.stdin.isatty()):
            return
        try:
            reader = factory() if factory is not None else _create_interrupt_reader()
        except Exception:
            return
        self._interrupt_reader = reader
        self._interrupt_stop.clear()
        self._interrupt_thread = threading.Thread(
            target=self._watch_interrupt_keys,
            args=(reader,),
            name="forge-interrupt-listener",
            daemon=True,
        )
        self._interrupt_thread.start()

    def _stop_interrupt_listener(self) -> None:
        self._interrupt_stop.set()
        if self._interrupt_reader is not None:
            try:
                self._interrupt_reader.close()
            except Exception:
                pass
        if self._interrupt_thread is not None:
            self._interrupt_thread.join(timeout=0.5)
        self._interrupt_reader = None
        self._interrupt_thread = None

    def run_loop(self, prompt: str) -> LoopRunResult:
        loop = self.runtime.create_loop()
        loop.approval_callback = None if self.plan_mode else self.approval_callback
        status = self.console.status("[bold cyan]FORGE is thinking and executing tools...[/bold cyan]", spinner="dots")
        self._active_status = status
        self._active_loop = loop
        self._interrupt_requested = False
        self.cancel_event.clear()
        previous_sigint = None
        if threading.current_thread() is threading.main_thread():
            previous_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle_sigint)
        self._start_interrupt_listener()
        try:
            with status:
                checkpoint_turn_before = self.runtime.checkpoints.current_turn
                result = loop.run(
                    user_goal=prompt,
                    initial_messages=self.messages or None,
                    cancel_event=self.cancel_event,
                )
                result = self.runtime.verify_result(
                    result,
                    loop,
                    auto_verify=False if self.plan_mode else None,
                    cancel_event=self.cancel_event,
                )
                self.runtime.ensure_result_checkpoint(result, checkpoint_turn_before)
                return result
        finally:
            self._stop_interrupt_listener()
            if self._interrupt_cleanup_thread is not None:
                self._interrupt_cleanup_thread.join(timeout=5)
                self._interrupt_cleanup_thread = None
            self._active_loop = None
            self._active_status = None
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)

    def run(self) -> int:
        self.show_banner()
        while self.running:
            try:
                text = self.prompt.prompt("FORGE> ").strip()
            except KeyboardInterrupt:
                self.console.print("\n[yellow]Interrupted. Type /exit to quit.[/yellow]")
                continue
            except EOFError:
                self.console.print("\n[yellow]Goodbye.[/yellow]")
                break
            if not text:
                continue
            continue_running, prompt_to_submit = self.handle_slash_command(text)
            if not continue_running:
                self.console.print("[cyan]Goodbye.[/cyan]")
                break
            if prompt_to_submit is None:
                continue
            try:
                prev_len = len(self.messages)
                result = self.run_loop(prompt_to_submit)
                self.messages = [dict(message) for message in result.messages]
                self.render_result(result, start_index=prev_len)
                was_phase_run = self._pending_phase_id is not None
                self.finish_phase_execution(result.status)
                if not self.plan_mode and result.status == "completed" and not was_phase_run:
                    if self.runtime.plan_controller.mark_all_completed():
                        self.runtime.sync_plan_checkpoint()
                        self.console.print("[dim]Updated TODO.md tasks to completed.[/dim]")
                if self.plan_mode and result.status == "completed":
                    self.review_generated_plan(result.final_message)
                if result.status == "limit_reached":
                    self.console.print(f"[yellow]{result.stop_reason}: {result.final_message}[/yellow]")
                elif result.status == "interrupted":
                    self.console.print("[yellow]Execution interrupted.[/yellow]")
            except PermissionError as error:
                self.finish_phase_execution("failed")
                self.console.print(Panel(str(error), title="Policy Blocked", border_style="red"))
            except Exception as error:
                self.finish_phase_execution("failed")
                self.console.print(Panel(str(error), title="Runtime Error", border_style="red"))
        return 0