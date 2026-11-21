import json
import subprocess
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Optional, TextIO
from pydantic import BaseModel, ConfigDict
from forge.tools.base import ToolResult
from forge.tools.registry import ToolCallRequest, ToolRegistry


class DynamicMCPInput(BaseModel):
    """Accepts arbitrary JSON arguments validated by the remote MCP server schema."""
    model_config = ConfigDict(extra="allow")


@dataclass
class MCPToolDescriptor:
    name: str
    description: str
    input_schema: dict[str, Any]


class MCPServer:
    """Exposes FORGE's ToolRegistry as a JSON-RPC 2.0 MCP Server (FR-12)."""

    def __init__(self, registry: ToolRegistry, server_name: str = "forge-mcp") -> None:
        self.registry = registry
        self.server_name = server_name

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": request.get("id") if isinstance(request, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request."},
            }
        req_id = request.get("id")
        if req_id is None:
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "JSON-RPC request id is required."},
            }
        method = request.get("method", "")
        params = request.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": self.server_name, "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            tools = [
                {
                    "name": s["name"],
                    "description": s["description"],
                    "inputSchema": s["parameters"],
                }
                for s in self.registry.schemas()
            ]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            arguments = params.get("arguments") or {}
            res = self.registry.execute_one(
                ToolCallRequest(call_id=str(req_id), tool_name=tool_name, arguments=arguments)
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": not res.ok,
                    "content": [{"type": "text", "text": res.model_dump_json()}],
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: TextIO, stdout: TextIO) -> None:
        """Process newline-delimited JSON-RPC 2.0 requests over stdio."""
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = self.handle_request(req)
            except json.JSONDecodeError as e:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}}
            stdout.write(json.dumps(resp) + "\n")
            stdout.flush()


class MCPClient:
    """Connects to MCP servers over stdio or streamable HTTP and registers namespaced tools (FR-12)."""

    def __init__(
        self,
        server_name: str,
        transport: str,  # "stdio" | "http"
        command: Optional[list[str]] = None,
        url: Optional[str] = None,
        http_sender: Optional[Callable[[str, dict[str, Any]], dict[str, Any]]] = None,
        bearer_token: Optional[str] = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.server_name = server_name
        self.transport = transport
        self.command = command
        self.url = url
        self.http_sender = http_sender or self._default_http_post
        self.bearer_token = bearer_token
        self.timeout_seconds = timeout_seconds
        self._proc: Optional[subprocess.Popen] = None
        self._req_id = 0

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _default_http_post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        req = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                if resp.status >= 400:
                    raise RuntimeError(f"MCP HTTP status {resp.status}")
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"MCP HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"MCP HTTP transport error: {error.reason}") from error
        except TimeoutError as error:
            raise RuntimeError("MCP HTTP request timed out.") from error

    def connect(self) -> None:
        if self.transport == "stdio":
            if not self.command:
                raise ValueError("stdio transport requires `command`.")
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )
            if self._proc.stderr is not None:
                def _drain_stderr() -> None:
                    try:
                        for _line in self._proc.stderr:
                            pass
                    except (AttributeError, ValueError):
                        return

                threading.Thread(target=_drain_stderr, name="forge-mcp-stderr", daemon=True).start()
        elif self.transport == "http":
            if not self.url:
                raise ValueError("http transport requires `url`.")
        else:
            raise ValueError(f"Unsupported transport: {self.transport}")

        self._send("initialize", {"clientInfo": {"name": "forge", "version": "1.0.0"}})

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None

    def _send(self, method: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        payload = {"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params or {}}

        if self.transport == "stdio":
            assert self._proc and self._proc.stdin and self._proc.stdout
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            raw_line = self._proc.stdout.readline()
            if not raw_line:
                raise RuntimeError("MCP stdio server closed connection unexpectedly.")
            try:
                response = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise RuntimeError("MCP stdio returned invalid JSON.") from error
        else:
            assert self.url is not None
            try:
                response = self.http_sender(self.url, payload)
            except (RuntimeError, TimeoutError, OSError) as error:
                raise RuntimeError(str(error)) from error

        if not isinstance(response, dict):
            raise RuntimeError("MCP response must be a JSON object.")
        if response.get("jsonrpc") != "2.0":
            raise RuntimeError("MCP response is not valid JSON-RPC 2.0.")
        if response.get("id") != payload["id"]:
            raise RuntimeError(
                f"MCP response id mismatch: expected {payload['id']}, got {response.get('id')}"
            )
        return response

    def list_tools(self) -> list[MCPToolDescriptor]:
        try:
            resp = self._send("tools/list")
        except (RuntimeError, TimeoutError, OSError) as error:
            raise RuntimeError(f"MCP tools/list failed: {error}") from error
        tools = resp.get("result", {}).get("tools", [])
        return [
            MCPToolDescriptor(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {"type": "object"}),
            )
            for t in tools
        ]

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            resp = self._send("tools/call", {"name": tool_name, "arguments": arguments})
        except (RuntimeError, TimeoutError, OSError) as error:
            return ToolResult(
                ok=False,
                error_code="MCP_ERROR",
                error_message=str(error),
                next_action="Check MCP server availability and transport configuration.",
            )
        if "error" in resp:
            return ToolResult(
                ok=False,
                error_code="MCP_ERROR",
                error_message=resp["error"].get("message", "Unknown MCP error"),
                next_action="Check MCP tool arguments and retry.",
            )
        result = resp.get("result", {})
        is_error = bool(result.get("isError", False))
        return ToolResult(ok=not is_error, output=result.get("content", result))

    def register_into(self, registry: ToolRegistry) -> list[str]:
        """Register all remote MCP tools as `mcp_<server>_<tool>` under FORGE's PermissionEngine."""
        registered_names: list[str] = []
        for desc in self.list_tools():
            namespaced = f"mcp_{self.server_name}_{desc.name}"

            def _make_handler(remote_name: str):
                def _handler(parsed: DynamicMCPInput) -> ToolResult:
                    return self.call_tool(remote_name, parsed.model_dump())
                return _handler

            registry.register(
                name=namespaced,
                description=f"[MCP:{self.server_name}] {desc.description}",
                input_model=DynamicMCPInput,
                handler=_make_handler(desc.name),
                target_extractor=lambda p, n=namespaced: json.dumps(p.model_dump(), sort_keys=True),
            )
            registered_names.append(namespaced)
        return registered_names