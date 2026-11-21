import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Optional, Type
from pydantic import BaseModel, ValidationError
from forge.policy.permissions import Decision, PermissionEngine
from forge.policy.hooks import HookEvent, HookRunner
from .base import ToolResult


@dataclass
class RegisteredTool:
    name: str
    description: str
    input_model: Type[BaseModel]
    handler: Callable[[Any], ToolResult]
    target_extractor: Callable[[Any], str]


@dataclass
class ToolCallRequest:
    call_id: str
    tool_name: str
    arguments: dict[str, Any]


class ToolRegistry:
    """Typed tool registry with JSON-Schema export, policy enforcement, parallel dispatch, and cancellation."""

    def __init__(
        self,
        policy_engine: PermissionEngine,
        hook_runner: Optional[HookRunner] = None,
    ) -> None:
        self.policy_engine = policy_engine
        self.hook_runner = hook_runner
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        input_model: Type[BaseModel],
        handler: Callable[[Any], ToolResult],
        target_extractor: Callable[[Any], str],
    ) -> None:
        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            input_model=input_model,
            handler=handler,
            target_extractor=target_extractor,
        )

    def schemas(self) -> list[dict[str, Any]]:
        """Export JSON-Schema definitions for all registered tools."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_model.model_json_schema(),
            }
            for t in self._tools.values()
        ]

    def execute_one(
        self,
        request: ToolCallRequest,
        cancel_event: Optional[threading.Event] = None,
        approval_callback: Optional[Callable[[str, str, str], bool]] = None,
    ) -> ToolResult:
        if cancel_event and cancel_event.is_set():
            return ToolResult(
                ok=False,
                error_code="CANCELLED",
                error_message="Tool execution was cancelled by user interrupt.",
                next_action="Wait for new instructions from the user.",
            )

        tool = self._tools.get(request.tool_name)
        if not tool:
            return ToolResult(
                ok=False,
                error_code="UNKNOWN_TOOL",
                error_message=f"Tool '{request.tool_name}' is not registered.",
                next_action="Use one of the available registered tools.",
            )

        try:
            parsed_input = tool.input_model.model_validate(request.arguments)
        except ValidationError as e:
            return ToolResult(
                ok=False,
                error_code="INVALID_ARGUMENTS",
                error_message=f"Invalid arguments for '{request.tool_name}': {e}",
                next_action="Fix the JSON arguments to match the tool schema and retry.",
            )

        target = tool.target_extractor(parsed_input)
        decision = self.policy_engine.check(tool.name, target)

        if decision.decision == Decision.DENY:
            return ToolResult(
                ok=False,
                error_code="PERMISSION_DENIED",
                error_message=decision.reason,
                next_action="Do not retry this blocked action; choose a permitted alternative.",
            )

        if decision.decision == Decision.ASK:
            approved = approval_callback(tool.name, target, decision.reason) if approval_callback else False
            if not approved:
                return ToolResult(
                    ok=False,
                    error_code="USER_REJECTED",
                    error_message=f"User denied approval for {tool.name}({target}).",
                    next_action="Ask the user how they would like to proceed.",
                )

        hook_payload = {
            "tool": tool.name,
            "target": target,
            "arguments": parsed_input.model_dump(),
        }
        if self.hook_runner is not None:
            pre = self.hook_runner.trigger(HookEvent.PRE_TOOL_USE, hook_payload)
            if pre.blocked:
                return ToolResult(
                    ok=False,
                    error_code="HOOK_BLOCKED",
                    error_message=pre.feedback or "PreToolUse hook blocked the action.",
                    next_action="Review the hook policy and choose a permitted alternative.",
                )

        result = tool.handler(parsed_input)

        if self.hook_runner is not None:
            post_payload = {**hook_payload, "result": result.model_dump()}
            post = self.hook_runner.trigger(HookEvent.POST_TOOL_USE, post_payload)
            if post.blocked:
                return ToolResult(
                    ok=False,
                    error_code="HOOK_BLOCKED",
                    error_message=post.feedback or "PostToolUse hook blocked the action.",
                    next_action="Review the hook policy and inspect the tool result.",
                )
        return result

    def execute_parallel(
        self,
        requests: list[ToolCallRequest],
        cancel_event: Optional[threading.Event] = None,
        approval_callback: Optional[Callable[[str, str, str], bool]] = None,
        max_workers: int = 4,
    ) -> dict[str, ToolResult]:
        """Dispatch multiple tool calls concurrently in one turn (FR-01)."""
        results: dict[str, ToolResult] = {}
        with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(requests)))) as pool:
            futures = {
                req.call_id: pool.submit(self.execute_one, req, cancel_event, approval_callback)
                for req in requests
            }
            for call_id, fut in futures.items():
                results[call_id] = fut.result()
        return results