import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from pydantic import BaseModel, Field
from forge.tools.bash_tool import PersistentBashTool
from forge.tools.registry import ToolCallRequest, ToolRegistry


class LoopLimits(BaseModel):
    max_turns: int = Field(20, ge=1)
    max_tokens: int = Field(200_000, ge=1)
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
    ) -> None:
        self.model_fn = model_fn
        self.registry = registry
        self.limits = limits or LoopLimits()
        self.bash_tool = bash_tool
        self.approval_callback = approval_callback

    def _cleanup_on_interrupt(self) -> None:
        if self.bash_tool is not None:
            self.bash_tool.stop_all_jobs()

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
                )

            total_tokens += response.input_tokens + response.output_tokens
            total_cost += response.cost_usd

            if total_tokens > self.limits.max_tokens:
                return LoopRunResult(
                    status="limit_reached",
                    final_message="Stopped: token budget exceeded.",
                    turns_used=turns,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost,
                    stop_reason="MAX_TOKENS_EXCEEDED",
                    messages=messages,
                )

            if total_cost > self.limits.max_cost_usd:
                return LoopRunResult(
                    status="limit_reached",
                    final_message="Stopped: dollar budget exceeded.",
                    turns_used=turns,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost,
                    stop_reason="MAX_COST_EXCEEDED",
                    messages=messages,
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
                )

            # Execute all tool calls in this turn in parallel
            results = self.registry.execute_parallel(
                response.tool_calls,
                cancel_event=cancel_event,
                approval_callback=self.approval_callback,
            )

            for tc in response.tool_calls:
                res = results[tc.call_id]
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.call_id,
                        "name": tc.tool_name,
                        "content": res.model_dump_json(),
                    }
                )

        return LoopRunResult(
            status="limit_reached",
            final_message="Stopped: maximum turn limit reached.",
            turns_used=turns,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            stop_reason="MAX_TURNS_EXCEEDED",
            messages=messages,
        )