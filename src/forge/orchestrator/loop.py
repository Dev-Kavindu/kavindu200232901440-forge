import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from pydantic import BaseModel, Field
from forge.context.engine import ToolOutputStore
from forge.tools.bash_tool import PersistentBashTool
from forge.tools.registry import ToolCallRequest, ToolRegistry

MUTATING_FILE_TOOLS = {"Write", "Edit", "MultiEdit"}


class LoopLimits(BaseModel):
    max_turns: int = Field(35, ge=1)
    max_tokens: int = Field(500_000, ge=1)
    max_cost_usd: float = Field(1.0, gt=0.0)


@dataclass
class ModelTurnResponse:
    content: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class LoopRunResult:
    status: str  # "completed" | "interrupted" | "limit_reached"
    final_message: str
    turns_used: int
    total_tokens: int
    total_cost_usd: float
    stop_reason: Optional[str] = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    touched_files: list[str] = field(default_factory=list)


# Model callable signature: (messages, tool_schemas) -> ModelTurnResponse
ModelCallable = Callable[[list[dict[str, Any]], list[dict[str, Any]]], ModelTurnResponse]


class AgenticLoop:
    """Core model -> tool -> observation loop with parallel dispatch, budgets, and safe interrupt (FR-01)."""

    def __init__(
        self,
        model_fn: ModelCallable,
        registry: ToolRegistry,
        limits: Optional[LoopLimits] = None,
        bash_tool: Optional[PersistentBashTool] = None,
        approval_callback: Optional[Callable[[str, str, str], bool]] = None,
        output_store: Optional[ToolOutputStore] = None,
    ) -> None:
        self.model_fn = model_fn
        self.registry = registry
        self.limits = limits or LoopLimits()
        self.bash_tool = bash_tool
        self.approval_callback = approval_callback
        self.output_store = output_store

    def _cleanup_on_interrupt(self) -> None:
        if self.bash_tool is not None:
            self.bash_tool.stop_all_jobs()

    @staticmethod
    def _format_handoff_message(
        base_reason: str,
        turns: int,
        total_tokens: int,
        touched_files: list[str],
    ) -> str:
        files_summary = ", ".join(touched_files) if touched_files else "none"
        return (
            f"{base_reason}\n"
            f"Handoff summary: {turns} turn(s), {total_tokens} tokens used. "
            f"Modified files: {files_summary}. "
            "Use --resume <session_id> to continue from this checkpoint."
        )

    def run(
        self,
        user_goal: str,
        system_prompt: str = "You are FORGE, an autonomous software engineering agent.",
        cancel_event: Optional[threading.Event] = None,
        initial_messages: Optional[list[dict[str, Any]]] = None,
    ) -> LoopRunResult:
        if initial_messages is not None:
            messages = [dict(message) for message in initial_messages]
            if not any(message.get("role") == "system" for message in messages):
                messages.insert(0, {"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_goal})
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_goal},
            ]
        tool_schemas = self.registry.schemas()

        turns = 0
        total_tokens = 0
        total_cost = 0.0
        touched_files: list[str] = []

        while turns < self.limits.max_turns:
            if cancel_event and cancel_event.is_set():
                self._cleanup_on_interrupt()
                return LoopRunResult(
                    status="interrupted",
                    final_message="Execution interrupted by user.",
                    turns_used=turns,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost,
                    stop_reason="USER_INTERRUPT",
                    messages=messages,
                    touched_files=touched_files,
                )

            turns += 1
            try:
                response = self.model_fn(messages, tool_schemas)
            except Exception as err:
                return LoopRunResult(
                    status="runtime_error",
                    final_message=f"Model/runtime error: {err}",
                    turns_used=turns,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost,
                    stop_reason="RUNTIME_ERROR",
                    messages=messages,
                    touched_files=touched_files,
                )

            total_tokens += response.input_tokens + response.output_tokens
            total_cost += response.cost_usd

            if total_tokens > self.limits.max_tokens:
                return LoopRunResult(
                    status="limit_reached",
                    final_message=self._format_handoff_message(
                        "Stopped: token budget exceeded.",
                        turns,
                        total_tokens,
                        touched_files,
                    ),
                    turns_used=turns,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost,
                    stop_reason="MAX_TOKENS_EXCEEDED",
                    messages=messages,
                    touched_files=touched_files,
                )

            if total_cost > self.limits.max_cost_usd:
                return LoopRunResult(
                    status="limit_reached",
                    final_message=self._format_handoff_message(
                        "Stopped: dollar budget exceeded.",
                        turns,
                        total_tokens,
                        touched_files,
                    ),
                    turns_used=turns,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost,
                    stop_reason="MAX_COST_EXCEEDED",
                    messages=messages,
                    touched_files=touched_files,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {"id": tc.call_id, "name": tc.tool_name, "arguments": tc.arguments}
                        for tc in response.tool_calls
                    ],
                }
            )

            # No tool calls means the model has finished its response
            if not response.tool_calls:
                return LoopRunResult(
                    status="completed",
                    final_message=response.content,
                    turns_used=turns,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost,
                    messages=messages,
                    touched_files=touched_files,
                )

            if cancel_event and cancel_event.is_set():
                self._cleanup_on_interrupt()
                return LoopRunResult(
                    status="interrupted",
                    final_message="Execution interrupted before tool dispatch.",
                    turns_used=turns,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost,
                    stop_reason="USER_INTERRUPT",
                    messages=messages,
                    touched_files=touched_files,
                )

            # Execute all tool calls in this turn in parallel
            results = self.registry.execute_parallel(
                response.tool_calls,
                cancel_event=cancel_event,
                approval_callback=self.approval_callback,
            )

            for tc in response.tool_calls:
                res = results[tc.call_id]
                if res.ok and tc.tool_name in MUTATING_FILE_TOOLS:
                    path_arg = tc.arguments.get("path")
                    if isinstance(path_arg, str) and path_arg and path_arg not in touched_files:
                        touched_files.append(path_arg)
                raw_content = res.model_dump_json()
                if self.output_store is not None:
                    content_for_llm, _ = self.output_store.process_output(raw_content)
                else:
                    content_for_llm = raw_content
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.call_id,
                        "name": tc.tool_name,
                        "content": content_for_llm,
                    }
                )

        return LoopRunResult(
            status="limit_reached",
            final_message=self._format_handoff_message(
                "Stopped: maximum turn limit reached.",
                turns,
                total_tokens,
                touched_files,
            ),
            turns_used=turns,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            stop_reason="MAX_TURNS_EXCEEDED",
            messages=messages,
            touched_files=touched_files,
        )