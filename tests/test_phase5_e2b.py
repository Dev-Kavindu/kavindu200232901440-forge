import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from forge.orchestrator.verifier import SelfVerificationEngine, VerificationCommand
from forge.runtime import ForgeRuntime
from forge.sandbox.container import EgressDenied, ExecutionSandbox, SandboxConfig
from forge.sandbox.e2b import E2BBackendError
from forge.tools.bash_tool import BashInput, PersistentBashTool


def _public_dns(host, port, type=socket.SOCK_STREAM):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


class FakeFiles:
    def __init__(self):
        self.data = {}
        self.writes = []
        self.list_calls = []

    def make_dir(self, path):
        return True

    def write(self, path, data):
        self.data[path] = bytes(data)
        self.writes.append(path)

    def read(self, path, format="bytes"):
        return bytearray(self.data[path])

    def list(self, path, depth=1):
        self.list_calls.append((path, depth))
        if depth is not None and depth < 1:
            raise ValueError("depth should be at least 1")
        return [
            SimpleNamespace(path=name, type="file", size=len(content))
            for name, content in sorted(self.data.items())
            if name.startswith(f"{path}/")
        ]


class FakeHandle:
    def __init__(self, client, stdout="ok\n", stderr="", exit_code=0, block=False):
        self.client = client
        self.pid = 4321
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code
        self.block = block
        self.started = threading.Event()
        self.released = threading.Event()
        self.killed = False
        self.stdin = None
        self.stdin_enabled = False
        self.stdin_closed = False
        self.stdin_event = threading.Event()
        self._result = SimpleNamespace(stdout=stdout, stderr=stderr, exit_code=exit_code)

    def __iter__(self):
        self.started.set()
        if self.block:
            self.released.wait(5)
        if not self.killed:
            self.client.files.write("/workspace/created.txt", b"created\n")
            self.client.files.write("/workspace/existing.txt", b"remote change\n")
            self.client.files.data.pop("/workspace/deleted.txt", None)
        yield self.stdout, self.stderr, None

    def wait(self):
        return self._result

    def kill(self):
        self.killed = True
        self.released.set()
        return True

    def send_stdin(self, data):
        if not self.stdin_enabled:
            raise RuntimeError("stdin was not enabled")
        self.stdin = data
        self.stdin_event.set()

    def close_stdin(self):
        self.stdin_closed = True
        self.stdin_event.set()


class FakeCommands:
    def __init__(self, client):
        self.client = client
        self.calls = []
        self.next_handle = None

    def run(self, command, **kwargs):
        self.calls.append((command, kwargs))
        if self.next_handle is not None:
            handle = self.next_handle
            self.next_handle = None
        else:
            handle = FakeHandle(self.client)
        handle.stdin_enabled = bool(kwargs.get("stdin", False))
        return handle


def _fake_client(monkeypatch, *, create_error=None, handle=None):
    files = FakeFiles()
    commands = FakeCommands(None)
    commands.next_handle = handle
    client = SimpleNamespace(files=files, commands=commands, kill=Mock(return_value=True))
    commands.client = client
    if handle is not None:
        handle.client = client
    create = Mock(return_value=client, side_effect=create_error)
    monkeypatch.setitem(sys.modules, "e2b", SimpleNamespace(Sandbox=SimpleNamespace(create=create)))
    return client, create


def _sandbox(tmp_path, **kwargs):
    sandbox = ExecutionSandbox(SandboxConfig(
        tmp_path,
        backend="e2b",
        e2b_api_key="test-e2b-key-123456",
        **kwargs,
    ))
    sandbox.egress.dns_resolver = _public_dns
    return sandbox


def test_e2b_config_reads_environment_and_redacts_key(tmp_path, monkeypatch):
    monkeypatch.setenv("E2B_API_KEY", "test-e2b-key-123456")
    monkeypatch.setenv("E2B_TEMPLATE", "forge-test-template")
    monkeypatch.setenv("E2B_TIMEOUT_SEC", "120")
    monkeypatch.setenv("FORGE_E2B_FALLBACK", "local")

    config = SandboxConfig(tmp_path, backend="e2b")

    assert config.e2b_api_key == "test-e2b-key-123456"
    assert config.e2b_template == "forge-test-template"
    assert config.e2b_timeout_sec == 120
    assert config.e2b_fallback_backend == "local"
    assert "test-e2b-key" not in repr(config)


@pytest.mark.parametrize("value", ["0", "-1", "86401", "invalid", "True"])
def test_e2b_config_rejects_invalid_timeout(tmp_path, monkeypatch, value):
    monkeypatch.setenv("E2B_TIMEOUT_SEC", value)
    with pytest.raises(ValueError, match="E2B_TIMEOUT_SEC"):
        SandboxConfig(tmp_path, backend="e2b", e2b_api_key="test-key")


def test_invalid_optional_e2b_environment_does_not_break_local_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("E2B_TIMEOUT_SEC", "invalid")
    monkeypatch.setenv("FORGE_E2B_FALLBACK", "invalid")
    sandbox = ExecutionSandbox(SandboxConfig(tmp_path))
    assert sandbox.backend == "local"


def test_missing_e2b_key_returns_structured_error_without_network(tmp_path, monkeypatch):
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    create = Mock(side_effect=AssertionError("must not create a sandbox"))
    monkeypatch.setitem(sys.modules, "e2b", SimpleNamespace(Sandbox=SimpleNamespace(create=create)))
    sandbox = ExecutionSandbox(SandboxConfig(tmp_path, backend="e2b", e2b_api_key=""))

    result = sandbox.execute("printf ok", shell=True)

    assert result.returncode == 126
    assert "E2B_NOT_CONFIGURED" in result.stderr
    create.assert_not_called()
    with pytest.raises(E2BBackendError) as error:
        sandbox.popen("printf ok", shell=True)
    assert error.value.code == "E2B_NOT_CONFIGURED"


def test_missing_e2b_key_can_use_explicit_local_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    sandbox = ExecutionSandbox(SandboxConfig(
        tmp_path,
        backend="e2b",
        e2b_api_key="",
        e2b_fallback_backend="local",
    ))

    result = sandbox.execute([sys.executable, "-c", "print('fallback')"])

    assert sandbox.backend == "local"
    assert result.returncode == 0
    assert "fallback" in result.stdout
    assert sandbox.last_backend_error.code == "E2B_NOT_CONFIGURED"


def test_e2b_sdk_unavailable_is_structured(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "e2b", None)
    sandbox = _sandbox(tmp_path)
    result = sandbox.execute("printf ok", shell=True)
    assert result.returncode == 126
    assert "E2B_SDK_UNAVAILABLE" in result.stderr


def test_e2b_creation_failure_can_fall_back_without_exposing_key(tmp_path, monkeypatch):
    key = "test-e2b-key-123456"
    _fake_client(monkeypatch, create_error=RuntimeError(f"offline failure with {key}"))
    sandbox = _sandbox(tmp_path, e2b_fallback_backend="local")

    result = sandbox.execute([sys.executable, "-c", "print('local fallback')"])

    assert result.returncode == 0
    assert sandbox.backend == "local"
    assert key not in str(sandbox.last_backend_error)
    assert "[REDACTED:SECRET]" in str(sandbox.last_backend_error)


def test_e2b_execution_syncs_bounded_workspace_and_tears_down(tmp_path, monkeypatch):
    (tmp_path / "existing.txt").write_text("original\n", encoding="utf-8")
    (tmp_path / "deleted.txt").write_text("delete me\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=do-not-upload\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.py").write_text("ignored", encoding="utf-8")
    (tmp_path / "private.pem").write_text("private", encoding="utf-8")
    reference = tmp_path / "claude code" / "src new"
    reference.mkdir(parents=True)
    (reference / "reference.py").write_text("not for upload", encoding="utf-8")
    client, create = _fake_client(monkeypatch)
    client.files.data["/workspace/deleted.txt"] = b"delete me\n"
    sandbox = _sandbox(tmp_path, e2b_template="test-template", e2b_timeout_sec=90)

    result = sandbox.execute(
        [sys.executable, "-c", "print('remote')"],
        env={"E2B_API_KEY": "test-e2b-key-123456", "SECRET_TOKEN": "secret-value", "SAFE_VALUE": "kept"},
    )

    assert result.returncode == 0
    assert result.stdout == "ok\n"
    assert (tmp_path / "created.txt").read_text(encoding="utf-8") == "created\n"
    assert (tmp_path / "existing.txt").read_text(encoding="utf-8") == "remote change\n"
    assert not (tmp_path / "deleted.txt").exists()
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "SECRET=do-not-upload\n"
    assert "/workspace/.env" not in client.files.writes
    assert "/workspace/.venv/ignored.py" not in client.files.writes
    assert "/workspace/private.pem" not in client.files.writes
    assert "/workspace/claude code/src new/reference.py" not in client.files.writes
    create.assert_called_once()
    assert create.call_args.kwargs["api_key"] == "test-e2b-key-123456"
    assert create.call_args.kwargs["template"] == "test-template"
    assert create.call_args.kwargs["timeout"] == 90
    command_env = client.commands.calls[0][1]["envs"]
    assert command_env == {"SAFE_VALUE": "kept"}
    assert "stdin" not in client.commands.calls[0][1]
    assert client.files.list_calls == [("/workspace", None)]
    client.kill.assert_called_once()


def test_e2b_oversized_remote_file_is_not_mistaken_for_deletion(tmp_path, monkeypatch):
    local = tmp_path / "large.txt"
    local.write_bytes(b"original")

    class OversizedHandle(FakeHandle):
        def __iter__(self):
            self.started.set()
            self.client.files.write("/workspace/large.txt", b"x" * 1_048_577)
            yield self.stdout, self.stderr, None

    _fake_client(monkeypatch, handle=OversizedHandle(None))
    sandbox = _sandbox(tmp_path)

    result = sandbox.execute("true", shell=True)

    assert result.returncode == 0
    assert local.read_bytes() == b"original"


def test_e2b_execute_enables_stdin_only_when_input_is_supplied(tmp_path, monkeypatch):
    class EchoHandle(FakeHandle):
        def __iter__(self):
            self.started.set()
            if not self.stdin_event.wait(2):
                raise RuntimeError("stdin was not delivered")
            text = self.stdin.decode("utf-8") if isinstance(self.stdin, bytes) else str(self.stdin)
            self._result = SimpleNamespace(stdout=text, stderr="", exit_code=0)
            yield text, "", None

    handle = EchoHandle(None)
    client, _create = _fake_client(monkeypatch, handle=handle)
    sandbox = _sandbox(tmp_path)

    result = sandbox.execute("cat", shell=True, input="hello\n")

    assert result.returncode == 0
    assert result.stdout == "hello\n"
    assert client.commands.calls[0][1]["stdin"] is True
    assert handle.stdin_closed is True


def test_verifier_executes_through_configured_e2b_sandbox(tmp_path, monkeypatch):
    client, create = _fake_client(monkeypatch)
    sandbox = _sandbox(tmp_path)
    engine = SelfVerificationEngine(
        tmp_path,
        commands=[VerificationCommand(stage="test", command="printf verified")],
        sandbox=sandbox,
    )
    monkeypatch.setattr(engine, "_collect_diff_summary", lambda: "No unstaged git diff.")

    report = engine.verify_once()

    assert report.passed is True
    assert report.outcomes[0].stdout == "ok\n"
    create.assert_called_once()
    assert client.commands.calls[0][0] == "printf verified"


def test_e2b_egress_allowlist_controls_remote_network_policy(tmp_path, monkeypatch):
    client, create = _fake_client(monkeypatch)
    sandbox = _sandbox(tmp_path, allowlist=("example.com",))

    result = sandbox.execute("curl https://example.com/resource", shell=True)

    assert result.returncode == 0
    network = create.call_args.kwargs["network"]
    assert "example.com" in network["allow_out"]
    assert "93.184.216.34" in network["allow_out"]
    assert network["deny_out"] == ["0.0.0.0/0", "::/0"]
    assert client.commands.calls[0][0] == "curl https://example.com/resource"


def test_e2b_approved_package_manager_allows_dynamic_destinations(tmp_path, monkeypatch):
    _client, create = _fake_client(monkeypatch)
    sandbox = _sandbox(tmp_path)

    result = sandbox.execute("npm install --offline", shell=True, approved=True)

    assert result.returncode == 0
    network = create.call_args.kwargs["network"]
    assert network["allow_out"] == ["0.0.0.0/0", "::/0"]
    assert network["deny_out"] == []


def test_e2b_approved_compound_command_does_not_open_unrelated_egress(tmp_path, monkeypatch):
    _client, create = _fake_client(monkeypatch)
    sandbox = _sandbox(tmp_path, allowlist=("example.com",))

    result = sandbox.execute(
        "npm install && curl https://example.com/resource",
        shell=True,
        approved=True,
    )

    assert result.returncode == 0
    network = create.call_args.kwargs["network"]
    assert "example.com" in network["allow_out"]
    assert "93.184.216.34" in network["allow_out"]
    assert network["deny_out"] == ["0.0.0.0/0", "::/0"]


def test_e2b_denies_network_and_workspace_escape_before_client_creation(tmp_path, monkeypatch):
    _client, create = _fake_client(monkeypatch)
    sandbox = _sandbox(tmp_path, allowlist=("example.com",))
    with pytest.raises(EgressDenied) as network_error:
        sandbox.execute("curl https://evil.example.net/", shell=True)
    assert network_error.value.code == "HOST_NOT_ALLOWED"
    with pytest.raises(EgressDenied) as path_error:
        sandbox.execute("printf data > ../escaped.txt", shell=True)
    assert path_error.value.code == "PATH_OUTSIDE_WORKSPACE"
    create.assert_not_called()


def test_e2b_nonzero_exit_and_binary_output_preserve_subprocess_contract(tmp_path, monkeypatch):
    handle = FakeHandle(None, stdout="out", stderr="bad", exit_code=7)
    _fake_client(monkeypatch, handle=handle)
    sandbox = _sandbox(tmp_path)

    result = sandbox.execute("false", shell=True, text=False)

    assert result.returncode == 7
    assert result.stdout == b"out"
    assert result.stderr == b"bad"


def test_e2b_popen_cancellation_kills_remote_handle_not_local_process_group(tmp_path, monkeypatch):
    handle = FakeHandle(None, block=True)
    _fake_client(monkeypatch, handle=handle)
    sandbox = _sandbox(tmp_path)
    bash = PersistentBashTool(tmp_path, confine_to_workspace=True, sandbox=sandbox)
    cancel = threading.Event()
    outcome = []

    thread = threading.Thread(target=lambda: outcome.append(bash.run(BashInput(command="sleep 10"), cancel)))
    thread.start()
    assert handle.started.wait(2)
    cancel.set()
    thread.join(5)

    assert not thread.is_alive()
    assert outcome[0].error_code == "CANCELLED"
    assert handle.killed is True


def test_e2b_transport_failure_is_structured_and_sanitized(tmp_path, monkeypatch):
    class BrokenHandle(FakeHandle):
        def __iter__(self):
            raise RuntimeError("transport failed with test-e2b-key-123456")

        def wait(self):
            raise RuntimeError("transport failed with test-e2b-key-123456")

    _fake_client(monkeypatch, handle=BrokenHandle(None))
    sandbox = _sandbox(tmp_path)
    result = sandbox.execute("printf ok", shell=True)

    assert result.returncode == 126
    assert "E2B_TRANSPORT_ERROR" in result.stderr
    assert "test-e2b-key-123456" not in result.stderr
    assert "[REDACTED:SECRET]" in result.stderr


def test_runtime_resolves_workspace_e2b_configuration_and_redacts_key(tmp_path, monkeypatch):
    monkeypatch.delenv("FORGE_SANDBOX_BACKEND", raising=False)
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    (tmp_path / ".env").write_text(
        "FORGE_SANDBOX_BACKEND=e2b\nE2B_API_KEY=test-e2b-key-123456\nE2B_TEMPLATE=workspace-template\nE2B_TIMEOUT_SEC=180\n",
        encoding="utf-8",
    )

    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)

    assert runtime.sandbox.backend == "e2b"
    assert runtime.sandbox.config.e2b_template == "workspace-template"
    assert runtime.sandbox.config.e2b_timeout_sec == 180
    assert "test-e2b-key-123456" not in runtime.redactor.redact_text("key=test-e2b-key-123456")
