import json
import os
import shlex
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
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


@dataclass
class MCPServerConfig:
    """Validated configuration for one local or remote MCP server."""

    server_name: str
    transport: str
    command: Optional[list[str]] = None
    url: Optional[str] = None
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    env: dict[str, str] = field(default_factory=dict, repr=False)
    bearer_token: Optional[str] = field(default=None, repr=False)
    timeout_seconds: float = 15.0


def load_mcp_server_configs(workspace_root: Path | str) -> dict[str, MCPServerConfig]:
    """Load `.forge/mcp.json`, falling back to settings.json `mcpServers`."""
    forge_dir = (Path(workspace_root) / ".forge").resolve()
    for path in (forge_dir / "mcp.json", forge_dir / "settings.json"):
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not load MCP configuration from {path}: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"MCP configuration in {path} must be a JSON object.")
        if path.name == "settings.json" and "mcpServers" not in payload:
            continue
        servers = payload.get("mcpServers", payload)
        if not isinstance(servers, dict):
            raise ValueError(f"mcpServers in {path} must be a JSON object.")

        configs: dict[str, MCPServerConfig] = {}
        for raw_name, raw in servers.items():
            name = str(raw_name).strip()
            if not name or any(not (char.isalnum() or char in "_-") for char in name):
                raise ValueError(f"Invalid MCP server name: {raw_name!r}")
            if not isinstance(raw, dict):
                raise ValueError(f"MCP server '{name}' must be a JSON object.")
            if raw.get("enabled") is False:
                continue
            url = raw.get("url")
            command = raw.get("command")
            transport = str(raw.get("transport") or raw.get("type") or ("http" if url else "stdio")).lower()
            if transport == "streamable-http":
                transport = "http"
            if transport not in {"http", "stdio"}:
                raise ValueError(f"Unsupported MCP transport for '{name}': {transport}")
            if isinstance(command, str):
                command = shlex.split(command, posix=os.name != "nt")
            if command is not None and (
                not isinstance(command, list)
                or not command
                or not all(isinstance(part, str) and part for part in command)
            ):
                raise ValueError(f"MCP server '{name}' has an invalid command.")
            if transport == "http":
                parsed = urllib.parse.urlparse(str(url or ""))
                if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                    raise ValueError(f"MCP server '{name}' requires an HTTP(S) URL.")
                url = parsed.geturl()
            elif not command:
                raise ValueError(f"MCP stdio server '{name}' requires a command.")

            headers = raw.get("headers") or {}
            env = raw.get("env") or {}
            if not isinstance(headers, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items()):
                raise ValueError(f"MCP server '{name}' headers must contain string keys and values.")
            if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
                raise ValueError(f"MCP server '{name}' env must contain string keys and values.")
            try:
                timeout = float(raw.get("timeoutSeconds", raw.get("timeout_seconds", 15.0)))
            except (TypeError, ValueError) as error:
                raise ValueError(f"MCP server '{name}' has an invalid timeout.") from error
            if timeout <= 0:
                raise ValueError(f"MCP server '{name}' timeout must be positive.")
            configs[name] = MCPServerConfig(
                server_name=name,
                transport=transport,
                command=command,
                url=url,
                headers=dict(headers),
                env=dict(env),
                bearer_token=raw.get("bearer_token") or raw.get("bearerToken"),
                timeout_seconds=timeout,
            )
        return configs
    return {}


PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = {PROTOCOL_VERSION, "2025-03-26", "2025-06-18"}


class MCPServer:
    """Exposes FORGE's ToolRegistry as a JSON-RPC 2.0 MCP Server (FR-12)."""

    def __init__(self, registry: ToolRegistry, server_name: str = "forge-mcp") -> None:
        self.registry = registry
        self.server_name = server_name

    def handle_request(self, request: dict[str, Any]) -> Optional[dict[str, Any]]:
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": request.get("id") if isinstance(request, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request."},
            }
        req_id = request.get("id")
        method = request.get("method", "")
        if req_id is None:
            if isinstance(method, str) and method.startswith("notifications/"):
                return None
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "JSON-RPC request id is required."},
            }
        params = request.get("params") or {}
        if not isinstance(params, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "JSON-RPC params must be an object."},
            }

        if method == "initialize":
            requested_version = params.get("protocolVersion")
            negotiated_version = (
                requested_version
                if isinstance(requested_version, str) and requested_version in SUPPORTED_PROTOCOL_VERSIONS
                else PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated_version,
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
            except json.JSONDecodeError as error:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(error)}}
            except Exception:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": "Internal server error."}}
            if resp is not None:
                stdout.write(json.dumps(resp) + "\n")
                stdout.flush()


def parse_sse_messages(raw: str) -> list[dict[str, Any]]:
    """Parse JSON-RPC objects from newline-delimited Server-Sent Events."""
    messages: list[dict[str, Any]] = []
    data_lines: list[str] = []
    for line in [*raw.splitlines(), ""]:
        if not line:
            if data_lines:
                try:
                    message = json.loads("\n".join(data_lines))
                except json.JSONDecodeError:
                    message = None
                if isinstance(message, dict):
                    messages.append(message)
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        field_name, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field_name == "data":
            data_lines.append(value)
    return messages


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
        headers: Optional[dict[str, str]] = None,
        env: Optional[dict[str, str]] = None,
        protocol_version: str = PROTOCOL_VERSION,
    ) -> None:
        self.server_name = server_name
        self.transport = transport
        self.command = command
        self.url = url
        self.http_sender = http_sender or self._default_http_post
        self.bearer_token = bearer_token
        self.timeout_seconds = timeout_seconds
        self.headers = dict(headers or {})
        self.env = dict(env or {})
        self.protocol_version = protocol_version
        self.session_id: Optional[str] = None
        self._proc: Optional[subprocess.Popen] = None
        self._req_id = 0
        self._id_lock = threading.Lock()

    def _next_id(self) -> int:
        with self._id_lock:
            self._req_id += 1
            return self._req_id

    def _http_headers(self) -> dict[str, str]:
        headers = {
            **self.headers,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": self.protocol_version,
        }
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    def _default_http_post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._http_headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                if resp.status >= 400:
                    raise RuntimeError(f"MCP HTTP status {resp.status}")
                response_headers = getattr(resp, "headers", {}) or {}
                session_id = response_headers.get("Mcp-Session-Id") or response_headers.get("mcp-session-id")
                if session_id:
                    self.session_id = str(session_id)
                content_type = str(response_headers.get("Content-Type") or response_headers.get("content-type") or "")
                raw = resp.read().decode("utf-8", errors="replace")
                if "text/event-stream" in content_type.lower() or raw.lstrip().startswith(("data:", "event:", ":")):
                    response = next(
                        (message for message in parse_sse_messages(raw) if message.get("id") == payload.get("id")),
                        None,
                    )
                    if response is None:
                        raise RuntimeError("MCP SSE stream did not contain a matching JSON-RPC response.")
                    return response
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as error:
                    raise RuntimeError("MCP HTTP returned invalid JSON.") from error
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
                env={**os.environ, **self.env} if self.env else None,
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

        initialized = self._send("initialize", {
            "protocolVersion": self.protocol_version,
            "clientInfo": {"name": "forge", "version": "1.0.0"},
            "capabilities": {},
        })
        if "error" in initialized:
            raise RuntimeError(f"MCP initialize failed: {initialized['error'].get('message', 'unknown error')}")
        negotiated = initialized.get("result", {}).get("protocolVersion")
        if isinstance(negotiated, str) and negotiated:
            self.protocol_version = negotiated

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