import json
import socket
import urllib.request
from pathlib import Path

import pytest

from cassettes import Cassette, CassetteError, CassetteRecorder
from forge.orchestrator.providers import OpenAIProviderAdapter


class _OfflineResponse:
    status = 200
    headers: dict[str, str] = {}

    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def read(self) -> bytes:
        return self._raw


@pytest.fixture
def block_live_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Live network access is forbidden in cassette tests")

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)


def test_record_and_replay_provider_response_with_zero_network(tmp_path: Path, monkeypatch, block_live_network) -> None:
    payload = {
        "choices": [{"message": {"content": "recorded offline"}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
    }
    transport_calls: list[int] = []

    def fake_transport(request, timeout=None):
        transport_calls.append(timeout)
        return _OfflineResponse(payload)

    recorder = CassetteRecorder(fake_transport)
    monkeypatch.setattr("forge.orchestrator.providers.urllib.request.urlopen", recorder)
    recorded = OpenAIProviderAdapter(api_key="offline-test-key", model="gpt-offline")(
        [{"role": "user", "content": "Record this"}], []
    )
    cassette_path = tmp_path / "recorded.json"
    recorder.save(cassette_path)

    cassette = Cassette.load(cassette_path)
    monkeypatch.setattr("forge.orchestrator.providers.urllib.request.urlopen", cassette)
    replayed = OpenAIProviderAdapter(api_key="offline-test-key", model="gpt-offline")(
        [{"role": "user", "content": "Record this"}], []
    )

    assert transport_calls == [60.0]
    assert replayed.content == recorded.content == "recorded offline"
    assert replayed.input_tokens == recorded.input_tokens == 4
    assert replayed.output_tokens == recorded.output_tokens == 2
    assert cassette.remaining == 0
    serialized = cassette_path.read_text(encoding="utf-8")
    assert "offline-test-key" not in serialized
    assert "Authorization" not in serialized


def test_committed_cassette_replays_deterministically(monkeypatch, block_live_network) -> None:
    cassette_path = Path(__file__).parent / "cassettes" / "openai_chat.json"
    cassette = Cassette.load(cassette_path)
    monkeypatch.setattr("forge.orchestrator.providers.urllib.request.urlopen", cassette)
    adapter = OpenAIProviderAdapter(api_key="offline-test-key", model="gpt-offline")

    first = adapter([{"role": "user", "content": "Say hello"}], [])
    second_cassette = Cassette.load(cassette_path)
    monkeypatch.setattr("forge.orchestrator.providers.urllib.request.urlopen", second_cassette)
    second = adapter([{"role": "user", "content": "Say hello"}], [])

    assert first.content == second.content == "Hello from the offline cassette."
    assert first.input_tokens == second.input_tokens == 3
    assert first.output_tokens == second.output_tokens == 6
    assert cassette.remaining == second_cassette.remaining == 0


def test_cassette_mismatch_fails_closed_without_network(monkeypatch, block_live_network) -> None:
    cassette = Cassette.load(Path(__file__).parent / "cassettes" / "openai_chat.json")
    monkeypatch.setattr("forge.orchestrator.providers.urllib.request.urlopen", cassette)
    adapter = OpenAIProviderAdapter(api_key="offline-test-key", model="gpt-offline")

    with pytest.raises(CassetteError, match="No unused cassette interaction matches"):
        adapter([{"role": "user", "content": "A different request"}], [])

    assert cassette.remaining == 1


def test_recorder_strips_query_credentials_and_headers(tmp_path: Path) -> None:
    request = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models/gpt-offline:generateContent?key=secret-value",
        data=b'{"contents": []}',
        headers={"Authorization": "Bearer secret-value", "Content-Type": "application/json"},
        method="POST",
    )
    recorder = CassetteRecorder(lambda request, timeout=None: _OfflineResponse({"ok": True}))
    recorder(request)
    path = tmp_path / "sanitized.json"
    recorder.save(path)

    serialized = path.read_text(encoding="utf-8")
    assert "secret-value" not in serialized
    assert "Authorization" not in serialized
    assert "?key=" not in serialized
    assert json.loads(serialized)["interactions"][0]["request"]["body"] == {"contents": []}
