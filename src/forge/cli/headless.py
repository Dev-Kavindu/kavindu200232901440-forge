import argparse
import json
import sys
from enum import IntEnum
from io import StringIO
from typing import Any, Optional, TextIO
from forge.orchestrator.loop import AgenticLoop, LoopRunResult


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
        choices=["openai", "gemini"],
        default=None,
        help="Primary model provider: openai or gemini.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name override, for example gpt-6.2-sol or gemini-3.8-flash.",
    )
    return parser


def infer_provider_from_model(model: str) -> Optional[str]:
    """Infer an OpenAI or Gemini provider from a model name."""
    normalized = model.strip().lower()
    if normalized.startswith(("gemini-", "gemini/")):
        return "gemini"
    if normalized.startswith("gpt-"):
        return "openai"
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
    return ForgeExitCode.RUNTIME_ERROR


def run_headless(
    loop: AgenticLoop,
    prompt: str,
    output_format: str = "stream-json",
    out_stream: Optional[TextIO] = None,
    initial_messages: Optional[list[dict[str, Any]]] = None,
) -> ForgeExitCode:
    """Execute FORGE unattended, streaming JSONL events and returning a deterministic exit code (FR-14)."""
    stream = out_stream or sys.stdout
    emit_event(stream, "session_start", {"prompt": prompt}, output_format)

    try:
        result = loop.run(user_goal=prompt, initial_messages=initial_messages)
    except PermissionError as err:
        emit_event(stream, "error", {"code": "POLICY_BLOCKED", "message": str(err)}, output_format)
        return ForgeExitCode.POLICY_BLOCKED
    except Exception as err:
        emit_event(stream, "error", {"code": "RUNTIME_ERROR", "message": str(err)}, output_format)
        return ForgeExitCode.RUNTIME_ERROR

    exit_code = map_result_to_exit_code(result)
    emit_event(
        stream,
        "result",
        {
            "status": result.status,
            "exit_code": int(exit_code),
            "turns_used": result.turns_used,
            "total_tokens": result.total_tokens,
            "total_cost_usd": round(result.total_cost_usd, 6),
            "stop_reason": result.stop_reason,
            "final_message": result.final_message,
        },
        output_format,
    )
    return exit_code