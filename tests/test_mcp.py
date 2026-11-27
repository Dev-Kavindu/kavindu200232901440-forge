import io
import json
import sys

import pytest
import urllib.error
import urllib.request
from unittest.mock import patch
from pathlib import Path
from forge.mcp.mcp_bridge import (
    MCPClient,
    MCPServer,
    load_mcp_server_configs,
    parse_sse_messages,
)
from forge.policy.permissions import PermissionEngine, PermissionMode, PermissionRuleSet
from forge.runtime import ForgeRuntime
from forge.tools.file_tools import FileToolSet, ReadInput
from forge.tools.registry import ToolCallRequest, ToolRegistry


def test_mcp_server_exposes_forge_tools_and_enforces_policy(tmp_path: Path):
    (tmp_path / "hello.txt").write_text("hi from forge", encoding="utf-8")

    file_tools = FileToolSet(tmp_path)
    policy = PermissionEngine(
        mode=PermissionMode.ASK,
        project_rules=PermissionRuleSet(allow=["Read(*)"]),
    )
    registry = ToolRegistry(policy)
    registry.register("Read", "Read file", ReadInput, file_tools.read, lambda p: p.path)

    server = MCPServer(registry)

    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp["result"]["serverInfo"]["name"] == "forge-mcp"

    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp["result"]["tools"][0]["name"] == "Read"

    call_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "Read", "arguments": {"path": "hello.txt"}},
        }
    )
    assert call_resp["result"]["isError"] is False
    assert "hi from forge" in call_resp["result"]["content"][0]["text"]


def test_mcp_client_http_namespaces_tools_and_obeys_permission_engine(tmp_path: Path):
    # Spin up an in-memory FORGE MCPServer as the remote HTTP target
    (tmp_path / "doc.txt").write_text("mcp http content", encoding="utf-8")
    remote_registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    remote_registry.register("Read", "Read file", ReadInput, FileToolSet(tmp_path).read, lambda p: p.path)
    remote_server = MCPServer(remote_registry)

    client = MCPClient(
        server_name="docs",
        transport="http",
        url="http://localhost:9999/mcp",
        http_sender=lambda url, payload: remote_server.handle_request(payload),
    )
    client.connect()

    # Local registry denies mcp_docs_Read
    local_policy = PermissionEngine(
        mode=PermissionMode.ASK,
        project_rules=PermissionRuleSet(deny=["mcp_docs_Read(*)"]),
    )
    local_registry = ToolRegistry(local_policy)
    names = client.register_into(local_registry)
    assert names == ["mcp_docs_Read"]

    blocked = local_registry.execute_one(
        ToolCallRequest(call_id="1", tool_name="mcp_docs_Read", arguments={"path": "doc.txt"})
    )
    assert blocked.ok is False
    assert blocked.error_code == "PERMISSION_DENIED"


def test_mcp_client_stdio_transport_roundtrip():
    # Minimal inline Python MCP server speaking JSON-RPC 2.0 over stdio
    server_script = (
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    m = req.get('method')\n"
        "    if m == 'initialize':\n"
        "        res = {'protocolVersion': '2024-11-05'}\n"
        "    elif m == 'tools/list':\n"
        "        res = {'tools': [{'name': 'ping', 'description': 'Ping tool', 'inputSchema': {'type': 'object'}}]}\n"
        "    elif m == 'tools/call':\n"
        "        res = {'isError': False, 'content': [{'type': 'text', 'text': 'pong'}]}\n"
        "    else:\n"
        "        res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )

    client = MCPClient(server_name="local", transport="stdio", command=[sys.executable, "-c", server_script])
    try:
        client.connect()
        local_policy = PermissionEngine(
            mode=PermissionMode.ASK,
            project_rules=PermissionRuleSet(allow=["mcp_local_ping(*)"]),
        )
        local_registry = ToolRegistry(local_policy)
        assert client.register_into(local_registry) == ["mcp_local_ping"]

        res = local_registry.execute_one(
            ToolCallRequest(call_id="1", tool_name="mcp_local_ping", arguments={})
        )
        assert res.ok is True
        assert res.output[0]["text"] == "pong"
    finally:
        client.close()


def test_mcp_server_rejects_invalid_requests():
    server = MCPServer(ToolRegistry(PermissionEngine(mode=PermissionMode.ASK)))
    invalid = server.handle_request({"id": 1, "method": "initialize"})
    assert invalid["error"]["code"] == -32600
    missing_id = server.handle_request({"jsonrpc": "2.0", "method": "initialize"})
    assert missing_id["error"]["code"] == -32600


def test_mcp_http_client_rejects_malformed_and_mismatched_responses():
    malformed = MCPClient(
        server_name="bad",
        transport="http",
        url="http://localhost/mcp",
        http_sender=lambda url, payload: {"jsonrpc": "1.0", "id": payload["id"], "result": {}},
    )
    malformed.connect = malformed.connect
    with pytest.raises(RuntimeError, match="JSON-RPC"):
        malformed.connect()

    mismatched = MCPClient(
        server_name="bad",
        transport="http",
        url="http://localhost/mcp",
        http_sender=lambda url, payload: {"jsonrpc": "2.0", "id": payload["id"] + 99, "result": {}},
    )
    with pytest.raises(RuntimeError, match="id mismatch"):
        mismatched.connect()


def test_mcp_http_transport_timeout_and_http_error_are_structured():
    timeout_client = MCPClient(
        server_name="timeout",
        transport="http",
        url="http://localhost/mcp",
        http_sender=lambda url, payload: (_ for _ in ()).throw(TimeoutError("slow")),
    )
    result = timeout_client.call_tool("Read", {})
    assert result.ok is False
    assert result.error_code == "MCP_ERROR"

    client = MCPClient(server_name="http", transport="http", url="http://localhost/mcp")
    error = urllib.error.HTTPError(
        url="http://localhost/mcp",
        code=503,
        msg="unavailable",
        hdrs=None,
        fp=io.BytesIO(b'{"error":"unavailable"}'),
    )
    with patch.object(urllib.request, "urlopen", side_effect=error):
        with pytest.raises(RuntimeError, match="MCP HTTP 503"):
            client._default_http_post("http://localhost/mcp", {"jsonrpc": "2.0", "id": 1})


def test_mcp_bearer_header_and_close():
    client = MCPClient(
        server_name="auth",
        transport="http",
        url="http://localhost/mcp",
        bearer_token="offline-token",
    )

    captured = {}

    class Response:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc, tb):
            return False
        def read(self):
            return b'{"jsonrpc":"2.0","id":1,"result":{"tools":[]}}'

    def sender(request, timeout):
        captured["authorization"] = request.headers.get("Authorization")
        return Response()

    with patch.object(urllib.request, "urlopen", side_effect=sender):
        payload = client._default_http_post(
            "http://localhost/mcp",
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
    assert payload["result"]["tools"] == []
    assert captured["authorization"] == "Bearer offline-token"
    client.close()


def test_mcp_streamable_http_parses_sse_and_propagates_session():
    captured = []

    class Response:
        status = 200

        def __init__(self, body, headers):
            self.body = body
            self.headers = headers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return self.body.encode("utf-8")

    def sender(request, timeout):
        payload = json.loads(request.data.decode("utf-8"))
        captured.append({key.lower(): value for key, value in request.headers.items()})
        if payload["method"] == "initialize":
            message = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {"protocolVersion": "2025-03-26"},
            }
            return Response(
                ": keepalive\n\nevent: message\ndata: " + json.dumps(message) + "\n\n",
                {"Content-Type": "text/event-stream; charset=utf-8", "Mcp-Session-Id": "session-123"},
            )
        message = {"jsonrpc": "2.0", "id": payload["id"], "result": {"tools": []}}
        return Response(json.dumps(message), {"Content-Type": "application/json"})

    client = MCPClient(server_name="stream", transport="http", url="https://example.test/mcp")
    with patch.object(urllib.request, "urlopen", side_effect=sender):
        client.connect()
        assert client.session_id == "session-123"
        assert client.protocol_version == "2025-03-26"
        assert client.list_tools() == []

    assert "text/event-stream" in captured[0]["accept"]
    assert captured[0]["mcp-protocol-version"] == "2024-11-05"
    assert "mcp-session-id" not in captured[0]
    assert captured[1]["mcp-session-id"] == "session-123"
    assert captured[1]["mcp-protocol-version"] == "2025-03-26"


def test_mcp_sse_parser_handles_comments_multiline_data_and_notifications():
    notification = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}}
    response = {"jsonrpc": "2.0", "id": 7, "result": {"tools": []}}
    raw = (
        ": ping\n\nevent: message\n"
        + "data: " + json.dumps(notification) + "\n\n"
        + "event: message\ndata: {\"jsonrpc\": \"2.0\",\n"
        + "data: \"id\": 7, \"result\": {\"tools\": []}}\n\n"
    )
    assert parse_sse_messages(raw) == [notification, response]


def test_mcp_config_loading_precedence_and_settings_fallback(tmp_path: Path):
    forge_dir = tmp_path / ".forge"
    forge_dir.mkdir()
    mcp_path = forge_dir / "mcp.json"
    settings_path = forge_dir / "settings.json"
    mcp_path.write_text(json.dumps({
        "mcpServers": {
            "docs": {
                "transport": "streamable-http",
                "url": "https://example.test/mcp",
                "headers": {"X-Team": "forge"},
                "timeoutSeconds": 2.5,
            },
            "local": {"command": [sys.executable, "-m", "example_server"],
                "env": {"MODE": "test"},
            },
            "disabled": {"enabled": False},
        }
    }), encoding="utf-8")
    settings_path.write_text(json.dumps({
        "mcpServers": {"settings": {"url": "https://settings.test/mcp"}}
    }), encoding="utf-8")

    configs = load_mcp_server_configs(tmp_path)
    assert set(configs) == {"docs", "local"}
    assert configs["docs"].transport == "http"
    assert configs["docs"].headers == {"X-Team": "forge"}
    assert configs["docs"].timeout_seconds == 2.5
    assert configs["local"].command == [sys.executable, "-m", "example_server"]
    assert configs["local"].env == {"MODE": "test"}

    mcp_path.unlink()
    assert set(load_mcp_server_configs(tmp_path)) == {"settings"}


def test_runtime_loads_configured_mcp_tools_offline(tmp_path: Path, monkeypatch):
    (tmp_path / "doc.txt").write_text("configured MCP content", encoding="utf-8")
    forge_dir = tmp_path / ".forge"
    forge_dir.mkdir()
    (forge_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {"docs": {"url": "https://example.test/mcp"}}
    }), encoding="utf-8")
    remote_registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
    remote_registry.register("Read", "Read file", ReadInput, FileToolSet(tmp_path).read, lambda p: p.path)
    remote_server = MCPServer(remote_registry)

    class OfflineClient(MCPClient):
        def __init__(self, **kwargs):
            super().__init__(**kwargs, http_sender=lambda url, payload: remote_server.handle_request(payload))

    monkeypatch.setattr("forge.runtime.MCPClient", OfflineClient)
    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        permission_mode=PermissionMode.ACCEPT_EDITS,
        permission_rules=PermissionRuleSet(allow=["mcp_docs_Read(*)"]),
        dry_run=True,
    )
    try:
        assert runtime.mcp_tool_names == ["mcp_docs_Read"]
        assert set(runtime.mcp_clients) == {"docs"}
        result = runtime.registry.execute_one(
            ToolCallRequest(call_id="mcp1", tool_name="mcp_docs_Read", arguments={"path": "doc.txt"})
        )
        assert result.ok is True
        assert "configured MCP content" in result.output[0]["text"]
    finally:
        runtime.close_mcp_clients()


@pytest.mark.parametrize("argv", [["mcp-server"], ["--mcp-server"]])
def test_cli_mcp_server_entry_point_serves_stdio(tmp_path: Path, monkeypatch, argv):
    import forge.main as main_module

    monkeypatch.chdir(tmp_path)
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    stdin = io.StringIO("\n".join(json.dumps(request) for request in requests) + "\n")
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)

    assert main_module.run(argv) == 0
    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert len(responses) == 2  # Notifications do not produce a response.
    assert responses[0]["result"]["protocolVersion"] == "2025-06-18"
    assert responses[0]["result"]["serverInfo"]["name"] == "forge-mcp"
    assert "Read" in {tool["name"] for tool in responses[1]["result"]["tools"]}