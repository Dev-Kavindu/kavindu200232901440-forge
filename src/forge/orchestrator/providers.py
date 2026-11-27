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


def _sanitize_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline $ref/$defs and strip JSON Schema fields unsupported by Gemini API."""
    defs = schema.get("$defs", {})

    def _clean(node: Any, *, property_map: bool = False) -> Any:
        if isinstance(node, list):
            return [_clean(item) for item in node]
        if not isinstance(node, dict):
            return node

        # Keys in a properties mapping are field names, not schema keywords.
        if property_map:
            return {name: _clean(property_schema) for name, property_schema in node.items()}

        if "$ref" in node:
            ref_name = str(node["$ref"]).split("/")[-1]
            if ref_name in defs:
                return _clean(defs[ref_name])
            return {"type": "object"}

        if "anyOf" in node:
            non_null = [opt for opt in node["anyOf"] if isinstance(opt, dict) and opt.get("type") != "null"]
            if non_null:
                cleaned = _clean(non_null[0])
                if isinstance(cleaned, dict):
                    cleaned["nullable"] = True
                    if "description" in node and "description" not in cleaned:
                        cleaned["description"] = node["description"]
                return cleaned

        skip = {"$defs", "$ref", "title", "default", "additionalProperties", "$schema"}
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in skip:
                continue
            if k == "properties" and isinstance(v, dict):
                out[k] = _clean(v, property_map=True)
            else:
                out[k] = _clean(v)

        if "required" in out:
            properties = out.get("properties")
            required = out["required"]
            valid_required = (
                [
                    name
                    for name in required
                    if isinstance(name, str) and isinstance(properties, dict) and name in properties
                ]
                if isinstance(required, list)
                else []
            )
            if valid_required:
                out["required"] = valid_required
            else:
                out.pop("required", None)
        return out

    cleaned = _clean(schema)
    return cleaned if isinstance(cleaned, dict) else {"type": "object", "properties": {}}


class OpenAIProviderAdapter:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-6.2-sol",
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
        model: str = "gemini-3.8-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("Gemini API key is required.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._call_counter = 0
        self._thought_signatures: dict[str, str] = {}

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
                tool_name = str(message.get("name") or "tool")
                try:
                    resp_obj = json.loads(content) if isinstance(content, str) else content
                    if not isinstance(resp_obj, dict):
                        resp_obj = {"result": resp_obj}
                except Exception:
                    resp_obj = {"result": str(content)}
                contents.append(
                    {
                        "role": "user",
                        "parts": [{"functionResponse": {"name": tool_name, "response": resp_obj}}],
                    }
                )
                continue
            if role == "assistant":
                parts: list[dict[str, Any]] = []
                if isinstance(content, str) and content.strip():
                    parts.append({"text": content})
                for tc in message.get("tool_calls") or []:
                    tc_id = str(tc.get("id") or "")
                    fc_part: dict[str, Any] = {
                        "functionCall": {
                            "name": str(tc.get("name") or ""),
                            "args": tc.get("arguments") or {},
                        },
                        "thoughtSignature": self._thought_signatures.get(
                            tc_id, "skip_thought_signature_validator"
                        ),
                    }
                    parts.append(fc_part)
                if parts:
                    contents.append({"role": "model", "parts": parts})
                continue
            text = content if isinstance(content, str) else json.dumps(content)
            contents.append({"role": "user", "parts": [{"text": text}]})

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
                            "parameters": _sanitize_gemini_schema(schema["parameters"]),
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
                    self._call_counter += 1
                    call_id = f"gemini-{self._call_counter}"
                    thought_sig = part.get("thoughtSignature")
                    if thought_sig:
                        self._thought_signatures[call_id] = str(thought_sig)
                    tool_calls.append(
                        ToolCallRequest(
                            call_id=call_id,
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