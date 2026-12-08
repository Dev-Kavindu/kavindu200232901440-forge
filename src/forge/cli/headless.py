import argparse
import json
import sys
from enum import IntEnum
from io import StringIO
from typing import Any, Optional, TextIO
from forge.orchestrator.loop import AgenticLoop, LoopRunResult
from forge.orchestrator.model_router import BudgetExceededError


class ForgeExitCode(IntEnum):
    SUCCESS = 0
    RUNTIME_ERROR = 1
    BUDGET_OR_LIMIT_REACHED = 2
    POLICY_BLOCKED = 3
    INTERRUPTED = 130


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forge", description="FORGE Autonomous Software Engineering CLI")
    parser.add_argument("-p", "--prompt", type=str, help="Run unattended in headless/CI mode with the given prompt.")
    parser.add_argument(
        "--output-format",
        choices=["text", "stream-json"],
        default="text",
        help="Output format for headless runs.",
    )
    parser.add_argument("--resume", type=str, default=None, help="Resume a previous session by ID.")
    parser.add_argument(
        "command",
        nargs="?",
        choices=["mcp-server", "dashboard"],
        help="Run FORGE as an MCP stdio server or a local observability dashboard.",
    )
    parser.add_argument(
        "--mcp-server",
        action="store_true",
        help="Expose FORGE tools over stdio JSON-RPC 2.0.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Serve the local observability dashboard.",
    )
    parser.add_argument(
        "--dashboard-host",
        default="127.0.0.1",
        help="Dashboard bind address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=8765,
        help="Dashboard port (default: 8765; 0 selects an available port).",
    )
    parser.add_argument(
        "--dashboard-session",
        default=None,
        help="Observe one session ID instead of the most recently updated transcript.",
    )
    parser.add_argument(
        "--auto-verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run evidence-backed verification after file changes (default: enabled).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use the explicit offline stub adapter instead of a configured provider.",
    )
    parser.add_argument(
        "--allow-headless-approval",
        action="store_true",
        help="Allow ASK policies to approve tool calls without interactive confirmation.",
    )
    parser.add_argument("--setup", action="store_true", help="Run first-run provider setup.")
    parser.add_argument("--login", action="store_true", help="Run provider API-key login/setup.")
    parser.add_argument(
        "--provider",
        choices=["openai", "gemini", "nvidia"],
        default=None,
        help="Primary model provider: openai, gemini, or nvidia.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Model name override, for example gpt-6.2-sol, gemini-3.8-flash, "
            "or qwen/qwen3-coder-480b-a35b-instruct."
        ),
    )
    return parser


def infer_provider_from_model(model: str) -> Optional[str]:
    """Infer an OpenAI, Gemini, or NVIDIA provider from a model name."""
    normalized = model.strip().lower()
    if normalized.startswith(("gemini-", "gemini/")):
        return "gemini"
    if normalized.startswith("gpt-"):
        return "openai"
    if normalized.startswith(("qwen/", "moonshotai/", "deepseek/", "minimaxai/")):
        return "nvidia"
    return None


def emit_event(stream: TextIO, event_type: str, data: dict[str, Any], output_format: str) -> None:
    if output_format == "stream-json":
        payload = {"type": event_type, **data}
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    else:
        if event_type == "result":
            stream.write(str(data.get("final_message", "")) + "\n")
    stream.flush()


def map_result_to_exit_code(result: LoopRunResult) -> ForgeExitCode:
    if result.status == "completed":
        return ForgeExitCode.SUCCESS
    if result.status == "interrupted":
        return ForgeExitCode.INTERRUPTED
    if result.status == "limit_reached":
        return ForgeExitCode.BUDGET_OR_LIMIT_REACHED
    if result.status in {"hook_blocked", "policy_blocked"}:
        return ForgeExitCode.POLICY_BLOCKED
    return ForgeExitCode.RUNTIME_ERROR


def run_headless(
    loop: AgenticLoop,
    prompt: str,
    output_format: str = "stream-json",
    out_stream: Optional[TextIO] = None,
    initial_messages: Optional[list[dict[str, Any]]] = None,
    session_id: Optional[str] = None,
) -> ForgeExitCode:
    """Execute FORGE unattended, streaming JSONL events and returning a deterministic exit code (FR-14)."""
    stream = out_stream or sys.stdout
    resolved_session_id = session_id or getattr(loop, "session_id", None)
    start_data: dict[str, Any] = {"prompt": prompt}
    if resolved_session_id:
        start_data["session_id"] = resolved_session_id
    emit_event(stream, "session_start", start_data, output_format)

    set_progress_callback = getattr(loop, "set_progress_callback", None)
    previous_progress_callback = None
    callback_installed = output_format == "stream-json" and callable(set_progress_callback)
    if callback_installed:
        def emit_progress(event_type: str, data: dict[str, Any]) -> None:
            event_data = dict(data)
            if resolved_session_id:
                event_data.setdefault("session_id", resolved_session_id)
            emit_event(stream, event_type, event_data, output_format)

        previous_progress_callback = set_progress_callback(emit_progress)

    try:
        result = loop.run(user_goal=prompt, initial_messages=initial_messages)
    except BudgetExceededError as err:
        emit_event(stream, "error", {
            "code": "BUDGET_OR_LIMIT_REACHED",
            "message": str(err),
            **({"session_id": resolved_session_id} if resolved_session_id else {}),
        }, output_format)
        return ForgeExitCode.BUDGET_OR_LIMIT_REACHED
    except PermissionError as err:
        emit_event(stream, "error", {
            "code": "POLICY_BLOCKED",
            "message": str(err),
            **({"session_id": resolved_session_id} if resolved_session_id else {}),
        }, output_format)
        return ForgeExitCode.POLICY_BLOCKED
    except Exception as err:
        emit_event(stream, "error", {
            "code": "RUNTIME_ERROR",
            "message": str(err),
            **({"session_id": resolved_session_id} if resolved_session_id else {}),
        }, output_format)
        return ForgeExitCode.RUNTIME_ERROR
    finally:
        if callback_installed:
            set_progress_callback(previous_progress_callback)

    exit_code = map_result_to_exit_code(result)
    result_data: dict[str, Any] = {
        "status": result.status,
        "exit_code": int(exit_code),
        "turns_used": result.turns_used,
        "total_tokens": result.total_tokens,
        "total_cost_usd": round(result.total_cost_usd, 6),
        "stop_reason": result.stop_reason,
        "final_message": result.final_message,
    }
    if resolved_session_id:
        result_data["session_id"] = resolved_session_id
    emit_event(
        stream,
        "result",
        result_data,
        output_format,
    )
    return exit_code