import json
import time
import uuid
import hashlib
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Generator, Optional


@dataclass
class TraceSpan:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    start_time_ns: int
    end_time_ns: int = 0
    status: str = "OK"
    error_message: Optional[str] = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return (self.end_time_ns - self.start_time_ns) / 1_000_000.0


class TranscriptRecorder:
    """Writes an append-only, replayable JSONL transcript of a FORGE session (FR-17)."""

    def __init__(self, transcript_path: Path, session_id: str) -> None:
        self.transcript_path = transcript_path.resolve()
        self.session_id = session_id
        self._seq = 0
        self._previous_hash = "0" * 64
        self._lock = threading.Lock()
        self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
        if self.transcript_path.exists():
            entries = [
                json.loads(line)
                for line in self.transcript_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if entries:
                self._seq = int(entries[-1].get("seq", 0))
                self._previous_hash = str(entries[-1].get("entry_hash", "0" * 64))

    def record(self, event_type: str, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            entry = {
                "seq": self._seq,
                "timestamp_ns": time.time_ns(),
                "session_id": self.session_id,
                "event_type": event_type,
                "data": data,
                "previous_hash": self._previous_hash,
            }
            canonical = json.dumps(
                entry,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            entry_hash = hashlib.sha256(canonical).hexdigest()
            entry["entry_hash"] = entry_hash
            self._previous_hash = entry_hash
            with self.transcript_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()
            return entry


class TelemetryTracer:
    """OpenTelemetry-compatible tracer with nested spans and optional JSONL export (FR-17)."""

    def __init__(
        self,
        trace_id: Optional[str] = None,
        recorder: Optional[TranscriptRecorder] = None,
    ) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex
        self.recorder = recorder
        self._span_stack: list[str] = []
        self.completed_spans: list[TraceSpan] = []

    @contextmanager
    def start_span(
        self,
        name: str,
        attributes: Optional[dict[str, Any]] = None,
    ) -> Generator[TraceSpan, None, None]:
        parent_id = self._span_stack[-1] if self._span_stack else None
        span = TraceSpan(
            trace_id=self.trace_id,
            span_id=uuid.uuid4().hex[:16],
            parent_span_id=parent_id,
            name=name,
            start_time_ns=time.time_ns(),
            attributes=dict(attributes or {}),
        )
        self._span_stack.append(span.span_id)
        try:
            yield span
        except Exception as err:
            span.status = "ERROR"
            span.error_message = str(err)
            raise
        finally:
            span.end_time_ns = time.time_ns()
            self._span_stack.pop()
            self.completed_spans.append(span)
            if self.recorder is not None:
                self.recorder.record("otel_span", asdict(span))


class TranscriptReplayer:
    """Loads and replays a JSONL transcript for offline debugging and auditing (FR-17)."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events

    @classmethod
    def from_file(cls, transcript_path: Path) -> "TranscriptReplayer":
        events: list[dict[str, Any]] = []
        for line in transcript_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                events.append(json.loads(line))
        return cls(events)

    def get_spans(self) -> list[dict[str, Any]]:
        return [e["data"] for e in self.events if e.get("event_type") == "otel_span"]

    def replay_tool_calls(self) -> list[dict[str, Any]]:
        return [e["data"] for e in self.events if e.get("event_type") == "tool_call"]

    def verify_sequence_integrity(self) -> bool:
        expected = list(range(1, len(self.events) + 1))
        actual = [e.get("seq") for e in self.events]
        return actual == expected

    def verify_hash_chain(self) -> bool:
        previous_hash = "0" * 64
        for entry in self.events:
            entry_hash = entry.get("entry_hash")
            if not entry_hash or entry.get("previous_hash") != previous_hash:
                return False
            canonical_entry = dict(entry)
            canonical_entry.pop("entry_hash", None)
            canonical = json.dumps(
                canonical_entry,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            if hashlib.sha256(canonical).hexdigest() != entry_hash:
                return False
            previous_hash = entry_hash
        return True