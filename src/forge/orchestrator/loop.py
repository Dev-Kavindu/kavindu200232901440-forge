import inspect
import json
import os
import threading
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from pydantic import BaseModel, Field
from forge.context.engine import ToolOutputStore
from forge.policy.hooks import HookEvent, HookRunner
from forge.state.telemetry import TelemetryTracer, TraceSpan, TranscriptRecorder
from forge.tools.base import ToolResult
from forge.tools.bash_tool import PersistentBashTool
from forge.tools.registry import ToolCallRequest, ToolRegistry

MUTATING_FILE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
READ_TOOLS = {"Read", "ReadArtifact"}
DIAGNOSTIC_TOOLS = READ_TOOLS | {"Glob", "Grep", "SymbolSearch", "BashJobStatus"}
NO_PROGRESS_STOP_REASON = "NO_PROGRESS"
READ_RANGE_OVERLAP_THRESHOLD = 0.8


class BudgetExceededError(Exception):
    """Raised when the hard dollar budget cap is reached."""


class LoopLimits(BaseModel):
    max_turns: int = Field(35, ge=1)
    max_tokens: int = Field(500_000, ge=1)
    max_cost_usd: float = Field(0.60, gt=0.0)
    max_repeated_reads: int = Field(3, ge=1)
    read_nudge_threshold: int = Field(2, ge=1)
    max_failed_bash_commands: int = Field(3, ge=1)
    max_no_progress_turns: int = Field(3, ge=1)
    max_diagnostic_turns_after_failure: int = Field(4, ge=1)


@dataclass
class ModelTurnResponse:
    content: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    provider: Optional[str] = None
    model: Optional[str] = None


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


@dataclass
class _RepeatedRead:
    target_key: str
    target: str
    start_line: int
    end_line: Optional[int]
    count: int = 1
    nudged: bool = False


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
        session_id: Optional[str] = None,
        progress_callback: Optional[Callable[[str, dict[str, Any]], None]] = None,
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
        self.session_id = session_id
        self.progress_callback = progress_callback
        if telemetry is not None:
            self.registry.telemetry = telemetry

    def set_progress_callback(
        self,
        callback: Optional[Callable[[str, dict[str, Any]], None]],
    ) -> Optional[Callable[[str, dict[str, Any]], None]]:
        previous = self.progress_callback
        self.progress_callback = callback
        return previous

    def _emit_progress(self, event_type: str, **data: Any) -> None:
        if self.progress_callback is not None:
            self.progress_callback(event_type, data)

    def _turn_span(self, turn: int) -> AbstractContextManager[Optional[TraceSpan]]:
        if self.telemetry is None:
            return nullcontext(None)
        return self.telemetry.start_span("agent.turn", {"turn": turn})

    def _cleanup_on_interrupt(self) -> None:
        if self.bash_tool is not None:
            self.bash_tool.stop_all_jobs()

    def _resume_hint(self, message: str) -> str:
        if not self.session_id:
            return message
        return f"{message}\nResume with `forge --resume {self.session_id}`."

    def _invoke_model(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        cancel_event: Optional[threading.Event] = None,
    ) -> ModelTurnResponse:
        """Invoke model_fn, passing cancel_event/on_token when supported for mid-stream cancellation."""
        try:
            sig = inspect.signature(self.model_fn)
            params = sig.parameters
            kwargs: dict[str, Any] = {}
            if "cancel_event" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                kwargs["cancel_event"] = cancel_event
            if "on_token" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                kwargs["on_token"] = lambda token: self._emit_progress("token_delta", token=token)
            if kwargs:
                return self.model_fn(messages, tool_schemas, **kwargs)
        except (TypeError, ValueError):
            pass
        return self.model_fn(messages, tool_schemas)

    @staticmethod
    def _call_signature(tool_name: str, arguments: dict[str, Any]) -> str:
        normalized = {key: value for key, value in arguments.items() if key != "force_refresh"}
        return f"{tool_name}:{json.dumps(normalized, sort_keys=True, separators=(',', ':'), default=str)}"

    @classmethod
    def _read_target(
        cls,
        tool_name: str,
        arguments: dict[str, Any],
        result: ToolResult,
    ) -> tuple[str, str]:
        output = result.output if isinstance(result.output, dict) else {}
        artifact_id = output.get("artifact_id") or arguments.get("artifact_id")
        if artifact_id:
            target = str(artifact_id)
            return f"artifact:{target}", target

        path = arguments.get("path") or output.get("path")
        if isinstance(path, str) and path:
            normalized_path = path.replace("\\", os.sep).replace("/", os.sep)
            target_key = os.path.normcase(os.path.normpath(normalized_path))
            return f"file:{target_key}", path

        signature = cls._call_signature(tool_name, arguments)
        return f"tool:{signature}", signature

    @staticmethod
    def _read_range(
        arguments: dict[str, Any],
        result: ToolResult,
    ) -> tuple[int, Optional[int]]:
        output = result.output if isinstance(result.output, dict) else {}
        start = output.get("start_line")
        end = output.get("end_line")
        if isinstance(start, int) and not isinstance(start, bool) and start >= 1:
            if not isinstance(end, int) or isinstance(end, bool) or end < start:
                end = None
            return start, end

        start = arguments.get("start_line")
        offset = arguments.get("offset")
        if not isinstance(start, int) or isinstance(start, bool) or start < 1:
            if isinstance(offset, int) and not isinstance(offset, bool) and offset >= 0:
                start = offset + 1
            else:
                start = 1
        end = arguments.get("end_line")
        if not isinstance(end, int) or isinstance(end, bool) or end < start:
            limit = arguments.get("limit")
            end = start + limit - 1 if isinstance(limit, int) and not isinstance(limit, bool) and limit >= 1 else None
        return start, end

    @staticmethod
    def _near_identical_ranges(
        first: tuple[int, Optional[int]],
        second: tuple[int, Optional[int]],
    ) -> bool:
        if first == second:
            return True
        start_a, end_a = first
        start_b, end_b = second
        if end_a is None or end_b is None:
            return False
        length_a = end_a - start_a + 1
        length_b = end_b - start_b + 1
        overlap = min(end_a, end_b) - max(start_a, start_b) + 1
        return (
            overlap > 0
            and overlap / max(length_a, length_b) >= READ_RANGE_OVERLAP_THRESHOLD
        )

    @staticmethod
    def _format_tool_diagnostic(result: ToolResult) -> str:
        parts: list[str] = []
        if result.error_code:
            parts.append(result.error_code)
        if result.error_message:
            parts.append(result.error_message)
        output = result.output
        if isinstance(output, dict):
            stream_texts = [output.get(stream) for stream in ("stdout", "stderr")]
            for stream, text in zip(("stdout", "stderr"), stream_texts):
                if text:
                    parts.append(f"{stream}:\n{text}")
            if not any(stream_texts) and output:
                parts.append(json.dumps(output, ensure_ascii=False, default=str))
        elif output:
            parts.append(str(output))
        return "\n".join(parts).strip()

    @classmethod
    def _format_bash_failure(cls, command: str, result: ToolResult) -> str:
        diagnostic = cls._format_tool_diagnostic(result)
        return f"Bash command `{command}` failed:\n{diagnostic or 'No diagnostic output.'}"

    def _no_progress_result(
        self,
        reason: str,
        detail: str,
        turns: int,
        total_tokens: int,
        total_cost: float,
        messages: list[dict[str, Any]],
        touched_files: list[str],
        turn_span: Optional[TraceSpan] = None,
        diagnostic: str = "",
    ) -> LoopRunResult:
        if turn_span is not None:
            turn_span.status = "ERROR"
            turn_span.error_message = reason
        base = f"Stopped: {reason}"
        if detail:
            base = f"{base}\n{detail}"
        return LoopRunResult(
            status="limit_reached",
            final_message=self._format_handoff_message(
                base,
                turns,
                total_tokens,
                touched_files,
                diagnostic=diagnostic,
                session_id=self.session_id,
            ),
            turns_used=turns,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            stop_reason=NO_PROGRESS_STOP_REASON,
            messages=messages,
            touched_files=touched_files,
        )

    @staticmethod
    def _format_handoff_message(
        base_reason: str,
        turns: int,
        total_tokens: int,
        touched_files: list[str],
        diagnostic: str = "",
        session_id: Optional[str] = None,
    ) -> str:
        files_summary = ", ".join(touched_files) if touched_files else "none"
        resume_command = (
            f"Use --resume {session_id} to continue from this checkpoint."
            if session_id
            else "Use --resume <session_id> to continue from this checkpoint."
        )
        handoff = (
            f"Handoff summary: {turns} turn(s), {total_tokens} tokens used. "
            f"Modified files: {files_summary}. "
            f"{resume_command}"
        )
        if diagnostic:
            return f"{base_reason}\nLast error output:\n{diagnostic}\n{handoff}"
        return f"{base_reason}\n{handoff}"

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
        repeated_reads: list[_RepeatedRead] = []
        failed_bash_streak = 0
        last_failed_bash: Optional[tuple[str, ToolResult]] = None
        failure_context_active = False
        diagnostic_turns_after_failure = 0
        no_progress_turns = 0
        last_failure_detail = ""

        while turns < self.limits.max_turns:
            if cancel_event and cancel_event.is_set():
                self._cleanup_on_interrupt()
                return LoopRunResult(
                    status="interrupted",
                    final_message=self._resume_hint("Execution interrupted by user."),
                    turns_used=turns,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost,
                    stop_reason="USER_INTERRUPT",
                    messages=messages,
                    touched_files=touched_files,
                )

            turns += 1
            self._emit_progress("turn_start", turn=turns)
            with self._turn_span(turns) as turn_span:
                try:
                    response = self._invoke_model(messages, tool_schemas, cancel_event=cancel_event)
                except BudgetExceededError as err:
                    self._emit_progress(
                        "turn_end",
                        turn=turns,
                        status="limit_reached",
                        error_code="BUDGET_EXCEEDED",
                    )
                    if turn_span is not None:
                        turn_span.status = "ERROR"
                        turn_span.error_message = str(err)
                    return LoopRunResult(
                        status="limit_reached",
                        final_message=self._format_handoff_message(
                            f"Stopped: {err}",
                            turns,
                            total_tokens,
                            touched_files,
                            diagnostic=last_failure_detail,
                            session_id=self.session_id,
                        ),
                        turns_used=turns,
                        total_tokens=total_tokens,
                        total_cost_usd=total_cost,
                        stop_reason="BUDGET_EXCEEDED",
                        messages=messages,
                        touched_files=touched_files,
                    )
                except Exception as err:
                    if type(err).__name__ == "StreamInterruptedError" or (
                        cancel_event is not None and cancel_event.is_set()
                    ):
                        self._cleanup_on_interrupt()
                        self._emit_progress(
                            "turn_end",
                            turn=turns,
                            status="interrupted",
                            error_code="USER_INTERRUPT",
                        )
                        if turn_span is not None:
                            turn_span.status = "ERROR"
                            turn_span.error_message = "Execution interrupted mid-stream by user."
                        return LoopRunResult(
                            status="interrupted",
                            final_message=self._resume_hint("Execution interrupted mid-stream by user."),
                            turns_used=turns,
                            total_tokens=total_tokens,
                            total_cost_usd=total_cost,
                            stop_reason="USER_INTERRUPT",
                            messages=messages,
                            touched_files=touched_files,
                        )
                    self._emit_progress(
                        "turn_end",
                        turn=turns,
                        status="error",
                        error_code=type(err).__name__,
                    )
                    if turn_span is not None:
                        turn_span.status = "ERROR"
                        turn_span.error_message = str(err)
                    return LoopRunResult(
                        status="runtime_error",
                        final_message=self._resume_hint(f"Model/runtime error: {err}"),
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
                    turn_span_attributes: dict[str, Any] = {
                        "input_tokens": response.input_tokens,
                        "output_tokens": response.output_tokens,
                        "cost_usd": response.cost_usd,
                    }
                    if response.provider is not None:
                        turn_span_attributes["provider"] = response.provider
                    if response.model is not None:
                        turn_span_attributes["model"] = response.model
                    turn_span.attributes.update(turn_span_attributes)

                turn_event: dict[str, Any] = {
                    "turn": turns,
                    "status": "completed",
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "tool_call_count": len(response.tool_calls),
                }
                if response.provider is not None:
                    turn_event["provider"] = response.provider
                if response.model is not None:
                    turn_event["model"] = response.model

                if total_tokens > self.limits.max_tokens:
                    self._emit_progress(
                        "turn_end",
                        **{
                            **turn_event,
                            "status": "limit_reached",
                            "stop_reason": "MAX_TOKENS_EXCEEDED",
                        },
                    )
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
                            diagnostic=last_failure_detail,
                            session_id=self.session_id,
                        ),
                        turns_used=turns,
                        total_tokens=total_tokens,
                        total_cost_usd=total_cost,
                        stop_reason="MAX_TOKENS_EXCEEDED",
                        messages=messages,
                        touched_files=touched_files,
                    )

                if total_cost > self.limits.max_cost_usd:
                    self._emit_progress(
                        "turn_end",
                        **{
                            **turn_event,
                            "status": "limit_reached",
                            "stop_reason": "MAX_COST_EXCEEDED",
                        },
                    )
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
                            diagnostic=last_failure_detail,
                            session_id=self.session_id,
                        ),
                        turns_used=turns,
                        total_tokens=total_tokens,
                        total_cost_usd=total_cost,
                        stop_reason="MAX_COST_EXCEEDED",
                        messages=messages,
                        touched_files=touched_files,
                    )

                self._emit_progress("turn_end", **turn_event)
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
                        final_message=self._resume_hint(
                            "Execution interrupted before tool dispatch."
                        ),
                        turns_used=turns,
                        total_tokens=total_tokens,
                        total_cost_usd=total_cost,
                        stop_reason="USER_INTERRUPT",
                        messages=messages,
                        touched_files=touched_files,
                    )

                for tool_call in response.tool_calls:
                    self._emit_progress(
                        "tool_start",
                        turn=turns,
                        call_id=tool_call.call_id,
                        tool_name=tool_call.tool_name,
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

                for tool_call in response.tool_calls:
                    tool_result = results[tool_call.call_id]
                    tool_event: dict[str, Any] = {
                        "turn": turns,
                        "call_id": tool_call.call_id,
                        "tool_name": tool_call.tool_name,
                        "status": "completed" if tool_result.ok else "failed",
                        "ok": tool_result.ok,
                    }
                    if tool_result.error_code:
                        tool_event["error_code"] = tool_result.error_code
                    self._emit_progress("tool_end", **tool_event)

                workspace_changes: list[str] = []
                if self.bash_tool is not None:
                    workspace_changes = self.bash_tool.take_workspace_changes()
                    for changed_path in workspace_changes:
                        if changed_path not in touched_files:
                            touched_files.append(changed_path)

                turn_progress = bool(workspace_changes)
                mutation_occurred = False
                bash_failed_this_turn = False
                bash_succeeded_this_turn = False
                non_diagnostic_progress = False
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
                        mutation_occurred = True
                        path_arg = tc.arguments.get("path")
                        if isinstance(path_arg, str) and path_arg and path_arg not in touched_files:
                            touched_files.append(path_arg)

                    if tc.tool_name in READ_TOOLS:
                        target_key, target = self._read_target(tc.tool_name, tc.arguments, res)
                        read_range = self._read_range(tc.arguments, res)
                        output = res.output if isinstance(res.output, dict) else {}
                        cached_read = output.get("cached") is True
                        repeated_read = next(
                            (
                                read for read in repeated_reads
                                if read.target_key == target_key
                                and (
                                    cached_read
                                    or self._near_identical_ranges(
                                        (read.start_line, read.end_line),
                                        read_range,
                                    )
                                )
                            ),
                            None,
                        )
                        if repeated_read is None:
                            repeated_reads.append(
                                _RepeatedRead(
                                    target_key=target_key,
                                    target=target,
                                    start_line=read_range[0],
                                    end_line=read_range[1],
                                )
                            )
                        else:
                            repeated_read.count += 1

                    if tc.tool_name == "Bash":
                        command = str(tc.arguments.get("command", ""))
                        if res.ok:
                            bash_succeeded_this_turn = True
                            failed_bash_streak = 0
                            if last_failed_bash is not None and command == last_failed_bash[0]:
                                last_failed_bash = None
                                last_failure_detail = ""
                        else:
                            bash_failed_this_turn = True
                            failed_bash_streak += 1
                            last_failed_bash = (command, res)

                    if res.ok:
                        turn_progress = True
                        if tc.tool_name not in DIAGNOSTIC_TOOLS:
                            non_diagnostic_progress = True
                    else:
                        diagnostic = self._format_tool_diagnostic(res)
                        if tc.tool_name == "Bash":
                            command = str(tc.arguments.get("command", ""))
                            last_failure_detail = self._format_bash_failure(command, res)
                        else:
                            last_failure_detail = (
                                f"{tc.tool_name} failed:\n{diagnostic or 'No diagnostic output.'}"
                            )

                    raw_content = res.model_dump_json()
                    is_artifact_read = tc.tool_name == "ReadArtifact" or (
                        tc.tool_name == "Read" and bool(tc.arguments.get("artifact_id"))
                    )
                    if self.output_store is not None and not is_artifact_read:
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

                if mutation_occurred or workspace_changes:
                    repeated_reads.clear()
                if mutation_occurred:
                    failed_bash_streak = 0
                    last_failed_bash = None
                    failure_context_active = False
                    diagnostic_turns_after_failure = 0
                    turn_progress = True
                elif bash_failed_this_turn:
                    failure_context_active = True
                    diagnostic_turns_after_failure = 0
                elif workspace_changes or bash_succeeded_this_turn:
                    failed_bash_streak = 0
                    last_failed_bash = None
                    failure_context_active = False
                    diagnostic_turns_after_failure = 0
                    turn_progress = True
                elif failure_context_active:
                    if non_diagnostic_progress:
                        diagnostic_turns_after_failure = 0
                    else:
                        diagnostic_turns_after_failure += 1

                if self.checkpoint_callback is not None:
                    self.checkpoint_callback(messages, touched_files)

                read_nudge = next(
                    (
                        read
                        for read in repeated_reads
                        if read.count >= self.limits.read_nudge_threshold
                        and not read.nudged
                        and read.count < self.limits.max_repeated_reads
                    ),
                    None,
                )
                if read_nudge is not None:
                    read_nudge.nudged = True
                    messages.append({
                        "role": "system",
                        "content": (
                            f"FORGE loop guidance: '{read_nudge.target}' has been read "
                            f"{read_nudge.count} times without a workspace edit. Reuse prior output "
                            "or inspect a non-overlapping range, then apply a targeted Edit/Write or "
                            "summarize findings and progress. Do not repeat the same or substantially "
                            "overlapping read."
                        ),
                    })

                repeated_read = next(
                    (
                        read for read in repeated_reads
                        if read.count >= self.limits.max_repeated_reads
                    ),
                    None,
                )
                if repeated_read is not None:
                    diagnostic = last_failure_detail
                    if failure_context_active and last_failed_bash is not None:
                        diagnostic = self._format_bash_failure(*last_failed_bash)
                    return self._no_progress_result(
                        f"no progress after {repeated_read.count} repeated reads of "
                        f"'{repeated_read.target}'.",
                        "The same or substantially overlapping file/artifact range was read repeatedly "
                        "without a workspace edit. Reuse prior output or inspect a non-overlapping range.",
                        turns,
                        total_tokens,
                        total_cost,
                        messages,
                        touched_files,
                        turn_span,
                        diagnostic=diagnostic,
                    )

                if (
                    failed_bash_streak >= self.limits.max_failed_bash_commands
                    and last_failed_bash is not None
                ):
                    command, failure = last_failed_bash
                    return self._no_progress_result(
                        f"no progress after {failed_bash_streak} failed shell command(s) "
                        "without a successful command or code change.",
                        "",
                        turns,
                        total_tokens,
                        total_cost,
                        messages,
                        touched_files,
                        turn_span,
                        diagnostic=self._format_bash_failure(command, failure),
                    )

                if (
                    failure_context_active
                    and last_failed_bash is not None
                    and diagnostic_turns_after_failure >= self.limits.max_diagnostic_turns_after_failure
                ):
                    command, failure = last_failed_bash
                    return self._no_progress_result(
                        f"no progress after {diagnostic_turns_after_failure} read/diagnostic turn(s) "
                        "following a failed shell command without an edit or successful command.",
                        "",
                        turns,
                        total_tokens,
                        total_cost,
                        messages,
                        touched_files,
                        turn_span,
                        diagnostic=self._format_bash_failure(command, failure),
                    )

                if turn_progress:
                    no_progress_turns = 0
                else:
                    no_progress_turns += 1

                if no_progress_turns >= self.limits.max_no_progress_turns:
                    diagnostic = last_failure_detail
                    if failure_context_active and last_failed_bash is not None:
                        diagnostic = self._format_bash_failure(*last_failed_bash)
                    return self._no_progress_result(
                        f"no progress after {no_progress_turns} turn(s) without new information or changes.",
                        "",
                        turns,
                        total_tokens,
                        total_cost,
                        messages,
                        touched_files,
                        turn_span,
                        diagnostic=diagnostic,
                    )

        return LoopRunResult(
            status="limit_reached",
            final_message=self._format_handoff_message(
                "Stopped: maximum turn limit reached.",
                turns,
                total_tokens,
                touched_files,
                diagnostic=last_failure_detail,
                session_id=self.session_id,
            ),
            turns_used=turns,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            stop_reason="MAX_TURNS_EXCEEDED",
            messages=messages,
            touched_files=touched_files,
        )