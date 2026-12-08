import builtins
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from forge.policy.redactor import SecretRedactor
from forge.state.telemetry import TelemetryTracer, TranscriptRecorder, TranscriptReplayer


def test_telemetry_works_when_opentelemetry_is_unavailable(tmp_path: Path, monkeypatch):
    original_import = builtins.__import__

    def without_opentelemetry(name, *args, **kwargs):
        if name == "opentelemetry" or name.startswith("opentelemetry."):
            raise ImportError("optional OpenTelemetry is not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_opentelemetry)
    recorder = TranscriptRecorder(tmp_path / "offline.jsonl", session_id="offline")
    tracer = TelemetryTracer(recorder=recorder)

    with tracer.start_span("agent.turn", {"turn": 1}) as parent:
        with tracer.start_span("tool.execute", {"tool": "Read"}) as child:
            assert child.parent_span_id == parent.span_id

    assert tracer._otel_tracer is None
    assert [span.name for span in tracer.completed_spans] == ["tool.execute", "agent.turn"]
    replayer = TranscriptReplayer.from_file(tmp_path / "offline.jsonl")
    assert replayer.verify_sequence_integrity() is True
    assert replayer.verify_hash_chain() is True
    assert len(replayer.get_spans()) == 2


def test_unconfigured_opentelemetry_provider_remains_noop(monkeypatch):
    trace = pytest.importorskip("opentelemetry.trace")
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: trace.ProxyTracerProvider())
    get_tracer = Mock(side_effect=AssertionError("unconfigured provider must not emit"))
    monkeypatch.setattr(trace, "get_tracer", get_tracer)
    tracer = TelemetryTracer()

    with tracer.start_span("agent.turn") as span:
        assert span.status == "OK"

    assert tracer._otel_tracer is None
    get_tracer.assert_not_called()


def test_otel_sdk_disabled_environment_prevents_provider_lookup(monkeypatch):
    trace = pytest.importorskip("opentelemetry.trace")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    provider = Mock(side_effect=AssertionError("disabled SDK must not be inspected"))
    monkeypatch.setattr(trace, "get_tracer_provider", provider)
    tracer = TelemetryTracer()

    with tracer.start_span("agent.turn"):
        pass

    assert tracer._otel_tracer is None
    provider.assert_not_called()


def test_configured_otel_sdk_exports_nested_redacted_spans(tmp_path: Path, monkeypatch):
    trace_sdk = pytest.importorskip("opentelemetry.sdk.trace")
    export_sdk = pytest.importorskip("opentelemetry.sdk.trace.export")
    exporter_sdk = pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    trace = pytest.importorskip("opentelemetry.trace")
    provider = trace_sdk.TracerProvider()
    exporter = exporter_sdk.InMemorySpanExporter()
    provider.add_span_processor(export_sdk.SimpleSpanProcessor(exporter))
    native_tracer = provider.get_tracer("forge-test")
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(trace, "get_tracer", lambda name: native_tracer)
    recorder = TranscriptRecorder(tmp_path / "configured.jsonl", session_id="configured")
    tracer = TelemetryTracer(
        trace_id="1234567890abcdef1234567890abcdef",
        recorder=recorder,
        redactor=SecretRedactor(["test-secret-value"]),
    )

    try:
        with tracer.start_span("agent.turn", {
            "turn": 1,
            "metadata": {"source": "test"},
            "secret": "test-secret-value",
        }) as parent:
            parent.attributes.update({
                "provider": "local",
                "model": "offline-model",
                "input_tokens": 12,
                "output_tokens": 4,
            })
            with tracer.start_span("tool.execute", {"tool": "Read"}) as child:
                assert child.parent_span_id == parent.span_id

        with pytest.raises(ValueError, match="boom"):
            with tracer.start_span("tool.failing"):
                raise ValueError("boom test-secret-value")

        native_spans = exporter.get_finished_spans()
        assert len(native_spans) == 3
        native_by_name = {span.name: span for span in native_spans}
        native_parent = native_by_name["agent.turn"]
        native_child = native_by_name["tool.execute"]
        native_error = native_by_name["tool.failing"]
        assert native_parent.parent is None
        assert native_child.parent.span_id == native_parent.context.span_id
        assert native_parent.attributes["forge.trace_id"] == "1234567890abcdef1234567890abcdef"
        assert native_parent.attributes["forge.span_id"] == parent.span_id
        assert native_child.attributes["forge.parent_span_id"] == parent.span_id
        assert native_parent.attributes["metadata"] == '{"source": "test"}'
        assert native_parent.attributes["provider"] == "local"
        assert native_parent.attributes["model"] == "offline-model"
        assert native_parent.attributes["input_tokens"] == 12
        assert native_parent.attributes["output_tokens"] == 4
        assert native_error.status.status_code == trace.StatusCode.ERROR
        assert "test-secret-value" not in json.dumps(dict(native_error.attributes), default=str)
        assert "test-secret-value" not in (native_error.status.description or "")

        replayer = TranscriptReplayer.from_file(tmp_path / "configured.jsonl")
        assert replayer.verify_sequence_integrity() is True
        assert replayer.verify_hash_chain() is True
        assert [span["name"] for span in replayer.get_spans()] == [
            "tool.execute", "agent.turn", "tool.failing"
        ]
        assert replayer.get_spans()[-1]["error_message"] == "boom test-secret-value"
    finally:
        provider.shutdown()


def test_otel_export_failures_never_break_forge_spans(monkeypatch):
    trace = pytest.importorskip("opentelemetry.trace")

    class BrokenSpan(trace.NonRecordingSpan):
        def set_attribute(self, key, value):
            raise RuntimeError("attribute export failed")

        def set_status(self, status):
            raise RuntimeError("status export failed")

        def end(self, end_time=None):
            raise RuntimeError("span export failed")

    class BrokenTracer:
        def start_span(self, name, **kwargs):
            return BrokenSpan(trace.SpanContext(
                trace_id=1,
                span_id=2,
                is_remote=False,
                trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
            ))

    tracer = TelemetryTracer(otel_tracer=BrokenTracer())

    with tracer.start_span("agent.turn", {"turn": 1}) as span:
        span.attributes["local"] = True

    assert span.status == "OK"
    assert span.end_time_ns >= span.start_time_ns
    assert tracer.completed_spans == [span]
    assert tracer._otel_spans == {}


def test_explicit_otel_disable_skips_injected_tracer():
    native_tracer = Mock()
    tracer = TelemetryTracer(otel_tracer=native_tracer, otel_enabled=False)

    with tracer.start_span("agent.turn"):
        pass

    native_tracer.start_span.assert_not_called()
    assert tracer.completed_spans[0].name == "agent.turn"
