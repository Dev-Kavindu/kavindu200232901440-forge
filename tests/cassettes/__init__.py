"""Deterministic offline HTTP cassettes for provider adapter tests."""

from __future__ import annotations

import copy
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable


class CassetteError(RuntimeError):
    """Raised when a cassette cannot be loaded or does not match a request."""


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _request_payload(request: urllib.request.Request) -> dict[str, Any]:
    parsed = urllib.parse.urlsplit(request.full_url)
    safe_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
    body = request.data
    if body:
        try:
            body = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as err:
            raise CassetteError("Cassette requests must contain a UTF-8 JSON body.") from err
    return {"method": request.get_method(), "url": safe_url, "body": body}


def _response_payload(status: int, raw: bytes) -> dict[str, Any]:
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise CassetteError("Cassette responses must contain a UTF-8 JSON body.") from err
    return {"status_code": int(status), "body": body}


class CassetteResponse:
    """Minimal urllib-compatible response returned by a cassette player."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.status = int(payload["status_code"])
        self.headers: dict[str, str] = {}
        self._raw = json.dumps(payload["body"], ensure_ascii=False).encode("utf-8")

    def __enter__(self) -> "CassetteResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def read(self) -> bytes:
        return self._raw


class Cassette:
    """Replay recorded request/response pairs without opening a socket."""

    def __init__(self, interactions: list[dict[str, Any]]) -> None:
        self.interactions = copy.deepcopy(interactions)
        self._used: set[int] = set()

    @classmethod
    def load(cls, path: Path | str) -> "Cassette":
        cassette_path = Path(path)
        try:
            payload = json.loads(cassette_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
            raise CassetteError(f"Could not load cassette '{cassette_path}': {err}") from err
        if payload.get("version") != 1 or not isinstance(payload.get("interactions"), list):
            raise CassetteError("Cassette must have version 1 and an interactions list.")
        for interaction in payload["interactions"]:
            if not isinstance(interaction.get("request"), dict) or not isinstance(interaction.get("response"), dict):
                raise CassetteError("Every cassette interaction needs request and response objects.")
        return cls(payload["interactions"])

    @property
    def remaining(self) -> int:
        return len(self.interactions) - len(self._used)

    def save(self, path: Path | str) -> None:
        cassette_path = Path(path)
        cassette_path.parent.mkdir(parents=True, exist_ok=True)
        cassette_path.write_text(
            json.dumps({"version": 1, "interactions": self.interactions}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def __call__(self, request: urllib.request.Request, timeout: float | None = None) -> CassetteResponse:
        del timeout
        requested = _request_payload(request)
        for index, interaction in enumerate(self.interactions):
            if index in self._used:
                continue
            if _canonical(interaction["request"]) == _canonical(requested):
                self._used.add(index)
                return CassetteResponse(copy.deepcopy(interaction["response"]))
        raise CassetteError(
            "No unused cassette interaction matches "
            f"{requested['method']} {requested['url']} ({self.remaining} remaining)."
        )


class CassetteRecorder:
    """Record JSON HTTP interactions through an explicitly injected transport."""

    def __init__(self, transport: Callable[..., Any]) -> None:
        self.transport = transport
        self.interactions: list[dict[str, Any]] = []

    def __call__(self, request: urllib.request.Request, timeout: float | None = None):
        safe_request = _request_payload(request)
        with self.transport(request, timeout=timeout) as response:
            status = int(getattr(response, "status", getattr(response, "code", 200)))
            raw = response.read()
        self.interactions.append({
            "request": safe_request,
            "response": _response_payload(status, raw),
        })
        return CassetteResponse(self.interactions[-1]["response"])

    def save(self, path: Path | str) -> None:
        Cassette(self.interactions).save(path)
