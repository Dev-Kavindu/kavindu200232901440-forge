import json
import urllib.parse
import urllib.error
import urllib.request
from typing import Any, Optional

from forge.orchestrator.loop import ModelTurnResponse
from forge.orchestrator.model_router import ProviderError
from forge.tools.registry import ToolCallRequest


def _retry_after(headers: Any) -> Optional[float]:
    value = headers.get("Retry-After") if headers is not None else None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


class OpenAIProviderAdapter:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("OpenAI API key is required.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def __call__(self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> ModelTurnResponse:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": schema["name"],
                    "description": schema.get("description", ""),
                    "parameters": schema["parameters"],
                },
            }
            for schema in tool_schemas
        ]
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = tools

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise ProviderError(
                f"OpenAI HTTP {error.code}: {detail}",
                status_code=error.code,
                retry_after=_retry_after(error.headers),
            ) from error
        except urllib.error.URLError as error:
            raise ProviderError(f"OpenAI transport error: {error.reason}", status_code=503) from error
        except TimeoutError as error:
            raise ProviderError("OpenAI request timed out.", status_code=504) from error

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        tool_calls: list[ToolCallRequest] = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments") or "{}"
            try:
                parsed_arguments = json.loads(arguments)
            except json.JSONDecodeError:
                parsed_arguments = {"_invalid_json": arguments}
            tool_calls.append(
                ToolCallRequest(
                    call_id=str(call.get("id") or f"openai-{len(tool_calls)}"),
                    tool_name=str(function.get("name") or ""),
                    arguments=parsed_arguments,
                )
            )

        usage = data.get("usage") or {}
        return ModelTurnResponse(
            content=message.get("content") or "",
            tool_calls=tool_calls,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            cost_usd=0.0,
        )


class GeminiProviderAdapter:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("Gemini API key is required.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def __call__(self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> ModelTurnResponse:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if role == "system":
                if isinstance(content, str):
                    system_parts.append(content)
                continue
            if role == "tool":
                continue
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": content if isinstance(content, str) else json.dumps(content)}]})

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tool_schemas:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": schema["name"],
                            "description": schema.get("description", ""),
                            "parameters": schema["parameters"],
                        }
                        for schema in tool_schemas
                    ]
                }
            ]

        url = f"{self.base_url}/models/{self.model}:generateContent?key={urllib.parse.quote(self.api_key, safe='')}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise ProviderError(
                f"Gemini HTTP {error.code}: {detail}",
                status_code=error.code,
                retry_after=_retry_after(error.headers),
            ) from error
        except urllib.error.URLError as error:
            raise ProviderError(f"Gemini transport error: {error.reason}", status_code=503) from error
        except TimeoutError as error:
            raise ProviderError("Gemini request timed out.", status_code=504) from error

        text_parts: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        for candidate in data.get("candidates") or []:
            for part in (candidate.get("content") or {}).get("parts") or []:
                if "text" in part:
                    text_parts.append(part["text"])
                function_call = part.get("functionCall")
                if function_call:
                    tool_calls.append(
                        ToolCallRequest(
                            call_id=f"gemini-{len(tool_calls)}",
                            tool_name=str(function_call.get("name") or ""),
                            arguments=function_call.get("args") or {},
                        )
                    )

        usage = data.get("usageMetadata") or {}
        return ModelTurnResponse(
            content="\n".join(text_parts),
            tool_calls=tool_calls,
            input_tokens=int(usage.get("promptTokenCount") or 0),
            output_tokens=int(usage.get("candidatesTokenCount") or usage.get("totalTokenCount") or 0),
            cost_usd=0.0,
        )
