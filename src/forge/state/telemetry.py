import json
import os
import time
import uuid
import hashlib
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Generator, Optional

from forge.policy.redactor import SecretRedactor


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
    """Local nested tracer with optional OpenTelemetry emission and JSONL export (FR-17)."""

    def __init__(
        self,
        trace_id: Optional[str] = None,
        recorder: Optional[TranscriptRecorder] = None,
        otel_tracer: Optional[Any] = None,
        otel_enabled: Optional[bool] = None,
        redactor: Optional[Any] = None,
    ) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex
        self.recorder = recorder
        self.redactor = redactor or SecretRedactor()
        self._otel_tracer = otel_tracer
        self._otel_initialized = otel_tracer is not None
        self._otel_enabled = otel_enabled
        self._otel_lock = threading.Lock()
        self._otel_spans: dict[str, Any] = {}
        self._span_stack = threading.local()
        self.completed_spans: list[TraceSpan] = []
        self._completed_lock = threading.Lock()

    @property
    def current_span_id(self) -> Optional[str]:
        stack = getattr(self._span_stack, "stack", [])
        return stack[-1] if stack else None

    def snapshot(self) -> list[dict[str, Any]]:
        """Return a thread-safe snapshot of completed spans for observability views."""
        with self._completed_lock:
            return [asdict(span) for span in self.completed_spans]

    def _get_otel_tracer(self) -> Optional[Any]:
        if self._otel_enabled is False:
            return None
        if self._otel_initialized:
            return self._otel_tracer
        with self._otel_lock:
            if self._otel_initialized:
                return self._otel_tracer
            try:
                if (
                    self._otel_enabled is None
                    and os.getenv("OTEL_SDK_DISABLED", "").strip().lower() == "true"
                ):
                    return None
                from opentelemetry import trace

                provider = trace.get_tracer_provider()
                if isinstance(provider, trace.ProxyTracerProvider):
                    return None
                self._otel_tracer = trace.get_tracer("forge")
            except Exception:
                self._otel_tracer = None
            finally:
                self._otel_initialized = True
            return self._otel_tracer

    def _otel_attributes(self, attributes: dict[str, Any]) -> dict[str, Any]:
        redacted = self.redactor.redact_value(attributes)
        converted: dict[str, Any] = {}
        for key, value in redacted.items():
            if value is None:
                continue
            if isinstance(value, (str, bool, int, float)):
                converted[str(key)] = value
            elif isinstance(value, bytes):
                converted[str(key)] = value.hex()
            elif isinstance(value, (list, tuple)) and all(
                isinstance(item, (str, bool, int, float)) for item in value
            ):
                converted[str(key)] = list(value)
            else:
                try:
                    converted[str(key)] = json.dumps(
                        value, sort_keys=True, ensure_ascii=False, default=str
                    )
                except Exception:
                    converted[str(key)] = str(value)
        return converted

    def _start_otel_span(self, span: TraceSpan) -> Optional[tuple[Any, Any]]:
        tracer = self._get_otel_tracer()
        if tracer is None:
            return None
        native_span = None
        scope = None
        try:
            from opentelemetry import trace

            context = None
            if span.parent_span_id is not None:
                with self._otel_lock:
                    parent = self._otel_spans.get(span.parent_span_id)
                if parent is not None:
                    context = trace.set_span_in_context(parent)
                else:
                    parent_context = trace.SpanContext(
                        trace_id=int(span.trace_id, 16),
                        span_id=int(span.parent_span_id, 16),
                        is_remote=True,
                        trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
                    )
                    context = trace.set_span_in_context(trace.NonRecordingSpan(parent_context))
            attributes = self._otel_attributes(span.attributes)
            attributes.update({
                "forge.trace_id": span.trace_id,
                "forge.span_id": span.span_id,
                "forge.status": span.status,
            })
            if span.parent_span_id is not None:
                attributes["forge.parent_span_id"] = span.parent_span_id
            native_span = tracer.start_span(
                span.name,
                context=context,
                attributes=attributes,
                start_time=span.start_time_ns,
            )
            scope = trace.use_span(
                native_span,
                end_on_exit=False,
                record_exception=False,
                set_status_on_exception=False,
            )
            scope.__enter__()
            with self._otel_lock:
                self._otel_spans[span.span_id] = native_span
            return native_span, scope
        except Exception:
            if scope is not None:
                try:
                    scope.__exit__(None, None, None)
                except Exception:
                    pass
            if native_span is not None:
                try:
                    native_span.end(end_time=span.end_time_ns or time.time_ns())
                except Exception:
                    pass
            return None

    def _finish_otel_span(self, span: TraceSpan, state: Optional[tuple[Any, Any]]) -> None:
        if state is None:
            return
        native_span, scope = state
        try:
            scope.__exit__(None, None, None)
        except Exception:
            pass
        try:
            from opentelemetry.trace import Status, StatusCode

            for key, value in self._otel_attributes(span.attributes).items():
                native_span.set_attribute(key, value)
            attributes = {
                "forge.duration_ms": span.duration_ms,
                "forge.status": span.status,
            }
            if span.error_message is not None:
                attributes["forge.error_message"] = span.error_message
            for key, value in self._otel_attributes(attributes).items():
                native_span.set_attribute(key, value)
            description = (
                self.redactor.redact_text(span.error_message)
                if span.error_message is not None
                else None
            )
            native_span.set_status(Status(
                StatusCode.ERROR if span.status == "ERROR" else StatusCode.OK,
                description,
            ))
        except Exception:
            pass
        try:
            native_span.end(end_time=span.end_time_ns)
        except Exception:
            pass

    @contextmanager
    def start_span(
        self,
        name: str,
        attributes: Optional[dict[str, Any]] = None,
        parent_span_id: Optional[str] = None,
    ) -> Generator[TraceSpan, None, None]:
        stack = getattr(self._span_stack, "stack", None)
        if stack is None:
            stack = []
            self._span_stack.stack = stack
        parent_id = parent_span_id if parent_span_id is not None else (stack[-1] if stack else None)
        span = TraceSpan(
            trace_id=self.trace_id,
            span_id=uuid.uuid4().hex[:16],
            parent_span_id=parent_id,
            name=name,
            start_time_ns=time.time_ns(),
            attributes=dict(attributes or {}),
        )
        stack.append(span.span_id)
        otel_state = self._start_otel_span(span)
        try:
            yield span
        except Exception as err:
            span.status = "ERROR"
            span.error_message = str(err)
            raise
        finally:
            span.end_time_ns = time.time_ns()
            stack.pop()
            with self._completed_lock:
                self.completed_spans.append(span)
            self._finish_otel_span(span, otel_state)
            with self._otel_lock:
                self._otel_spans.pop(span.span_id, None)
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