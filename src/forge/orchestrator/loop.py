import threading
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from pydantic import BaseModel, Field
from forge.context.engine import ToolOutputStore
from forge.policy.hooks import HookEvent, HookRunner
from forge.state.telemetry import TelemetryTracer, TraceSpan, TranscriptRecorder
from forge.tools.bash_tool import PersistentBashTool
from forge.tools.registry import ToolCallRequest, ToolRegistry

MUTATING_FILE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}


class BudgetExceededError(Exception):
    """Raised when the hard dollar budget cap is reached."""


class LoopLimits(BaseModel):
    max_turns: int = Field(35, ge=1)
    max_tokens: int = Field(500_000, ge=1)
    max_cost_usd: float = Field(0.60, gt=0.0)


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
CheckpointCallback = Callable[[list[dict[str, Any]], list[str]], None]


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
        checkpoint_callback: Optional[CheckpointCallback] = None,
        hook_runner: Optional[HookRunner] = None,
        lifecycle_hooks: bool = True,
        telemetry: Optional[TelemetryTracer] = None,
        transcript: Optional[TranscriptRecorder] = None,
    ) -> None:
        self.model_fn = model_fn
        self.registry = registry
        self.limits = limits or LoopLimits()
        self.bash_tool = bash_tool
        self.approval_callback = approval_callback
        self.output_store = output_store
        self.checkpoint_callback = checkpoint_callback
        self.hook_runner = hook_runner
        self.lifecycle_hooks = lifecycle_hooks
        self.telemetry = telemetry
        self.transcript = transcript
        if telemetry is not None:
            self.registry.telemetry = telemetry

    def _turn_span(self, turn: int) -> AbstractContextManager[Optional[TraceSpan]]:
        if self.telemetry is None:
            return nullcontext(None)
        return self.telemetry.start_span("agent.turn", {"turn": turn})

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

    def _finish_with_stop_hook(self, result: LoopRunResult, user_goal: str) -> LoopRunResult:
        if self.hook_runner is None or not self.lifecycle_hooks:
            return result
        stop = self.hook_runner.trigger(HookEvent.STOP, {
            "user_goal": user_goal,
            "status": result.status,
            "stop_reason": result.stop_reason,
            "turns_used": result.turns_used,
            "total_tokens": result.total_tokens,
            "total_cost_usd": result.total_cost_usd,
            "touched_files": result.touched_files,
        })
        if not stop.blocked:
            return result
        return LoopRunResult(
            status="hook_blocked",
            final_message=stop.feedback or "Stop hook blocked completion.",
            turns_used=result.turns_used,
            total_tokens=result.total_tokens,
            total_cost_usd=result.total_cost_usd,
            stop_reason="STOP_HOOK_BLOCKED",
            messages=result.messages,
            touched_files=result.touched_files,
        )

    def run(
        self,
        user_goal: str,
        system_prompt: str = "You are FORGE, an autonomous software engineering agent.",
        cancel_event: Optional[threading.Event] = None,
        initial_messages: Optional[list[dict[str, Any]]] = None,
    ) -> LoopRunResult:
        if self.hook_runner is not None and self.lifecycle_hooks:
            submission = self.hook_runner.trigger(
                HookEvent.USER_PROMPT_SUBMIT,
                {"prompt": user_goal},
            )
            if submission.blocked:
                messages = [dict(message) for message in (initial_messages or [])]
                if not any(message.get("role") == "system" for message in messages):
                    messages.insert(0, {"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": user_goal})
                result = LoopRunResult(
                    status="hook_blocked",
                    final_message=submission.feedback or "UserPromptSubmit hook blocked the prompt.",
                    turns_used=0,
                    total_tokens=0,
                    total_cost_usd=0.0,
                    stop_reason="USER_PROMPT_SUBMIT_BLOCKED",
                    messages=messages,
                )
                return self._finish_with_stop_hook(result, user_goal)
        try:
            result = self._run(user_goal, system_prompt, cancel_event, initial_messages)
        except Exception as err:
            if self.hook_runner is not None and self.lifecycle_hooks:
                self.hook_runner.trigger(HookEvent.STOP, {
                    "user_goal": user_goal,
                    "status": "runtime_error",
                    "error": f"{type(err).__name__}: {err}",
                })
            raise
        return self._finish_with_stop_hook(result, user_goal)

    def _run(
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
            with self._turn_span(turns) as turn_span:
                try:
                    response = self.model_fn(messages, tool_schemas)
                except BudgetExceededError as err:
                    if turn_span is not None:
                        turn_span.status = "ERROR"
                        turn_span.error_message = str(err)
                    return LoopRunResult(
                        status="limit_reached",
                        final_message=f"Stopped: {err}",
                        turns_used=turns,
                        total_tokens=total_tokens,
                        total_cost_usd=total_cost,
                        stop_reason="BUDGET_EXCEEDED",
                        messages=messages,
                        touched_files=touched_files,
                    )
                except Exception as err:
                    if turn_span is not None:
                        turn_span.status = "ERROR"
                        turn_span.error_message = str(err)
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
                if turn_span is not None:
                    turn_span.attributes.update({
                        "input_tokens": response.input_tokens,
                        "output_tokens": response.output_tokens,
                        "cost_usd": response.cost_usd,
                    })

                if total_tokens > self.limits.max_tokens:
                    if turn_span is not None:
                        turn_span.status = "ERROR"
                        turn_span.error_message = "Token budget exceeded."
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
                    if turn_span is not None:
                        turn_span.status = "ERROR"
                        turn_span.error_message = "Dollar budget exceeded."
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
                    if self.checkpoint_callback is not None:
                        self.checkpoint_callback(messages, touched_files)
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
                if turn_span is None:
                    results = self.registry.execute_parallel(
                        response.tool_calls,
                        cancel_event=cancel_event,
                        approval_callback=self.approval_callback,
                    )
                else:
                    results = self.registry.execute_parallel(
                        response.tool_calls,
                        cancel_event=cancel_event,
                        approval_callback=self.approval_callback,
                        parent_span_id=turn_span.span_id,
                    )

                if cancel_event and cancel_event.is_set():
                    self._cleanup_on_interrupt()

                if self.bash_tool is not None:
                    for changed_path in self.bash_tool.take_workspace_changes():
                        if changed_path not in touched_files:
                            touched_files.append(changed_path)

                for tc in response.tool_calls:
                    res = results[tc.call_id]
                    if self.transcript is not None:
                        self.transcript.record("tool_call", {
                            "tool": tc.tool_name,
                            "tool_name": tc.tool_name,
                            "call_id": tc.call_id,
                            "arguments": tc.arguments,
                            "ok": res.ok,
                            "error_code": res.error_code,
                            "error_message": res.error_message,
                            "parent_span_id": turn_span.span_id if turn_span is not None else None,
                        })
                    if res.ok and tc.tool_name in MUTATING_FILE_TOOLS:
                        path_arg = tc.arguments.get("path")
                        if isinstance(path_arg, str) and path_arg and path_arg not in touched_files:
                            touched_files.append(path_arg)
                    raw_content = res.model_dump_json()
                    if self.output_store is not None and tc.tool_name != "ReadArtifact":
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

                if self.checkpoint_callback is not None:
                    self.checkpoint_callback(messages, touched_files)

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