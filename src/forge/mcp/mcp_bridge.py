import json
import subprocess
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
        req_id = request.get("id")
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
    ) -> None:
        self.server_name = server_name
        self.transport = transport
        self.command = command
        self.url = url
        self.http_sender = http_sender or self._default_http_post
        self._proc: Optional[subprocess.Popen] = None
        self._req_id = 0

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _default_http_post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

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
        elif self.transport == "http":
            if not self.url:
                raise ValueError("http transport requires `url`.")
        else:
            raise ValueError(f"Unsupported transport: {self.transport}")

        self._send("initialize", {"clientInfo": {"name": "forge", "version": "1.0.0"}})

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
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
            return json.loads(raw_line)

        assert self.url is not None
        return self.http_sender(self.url, payload)

    def list_tools(self) -> list[MCPToolDescriptor]:
        resp = self._send("tools/list")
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
        resp = self._send("tools/call", {"name": tool_name, "arguments": arguments})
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