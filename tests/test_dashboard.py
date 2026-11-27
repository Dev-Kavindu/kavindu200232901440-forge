import json
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from forge.state.dashboard import ForgeDashboardServer, build_dashboard_state


def _write_events(path: Path, events: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )


def test_dashboard_empty_and_dry_run_state_is_json_safe(tmp_path: Path):
    transcript_path = tmp_path / "dry-run.jsonl"
    transcript_path.touch()

    with ForgeDashboardServer(transcript_path=transcript_path, port=0) as server:
        assert server.host == "127.0.0.1"
        with urllib.request.urlopen(server.url + "/api/state", timeout=5) as response:
            state = json.load(response)

    assert state["session_id"] is None
    assert state["spans"] == []
    assert state["usage"] == {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "hard_cap_usd": 0.0,
        "by_provider": {},
    }
    assert state["totals"] == {"turns": 0, "tool_calls": 0, "subagents": 0}


def test_dashboard_partial_transcript_values_do_not_break_state():
    events = [
        {"event_type": "otel_span", "data": {"span_id": "root", "start_time_ns": 2}},
        {"event_type": "otel_span", "data": None},
        {"event_type": "otel_span", "data": {"span_id": "bad-root", "start_time_ns": "bad"}},
        {
            "event_type": "otel_span",
            "data": {
                "span_id": "child",
                "parent_span_id": "root",
                "name": "tool.execute",
                "start_time_ns": None,
                "duration_ms": "invalid",
                "attributes": None,
            },
        },
        {
            "event_type": "model_call",
            "data": {
                "provider": "local",
                "input_tokens": "12",
                "output_tokens": None,
                "cost_usd": "0.03",
                "hard_cap_usd": "0.6",
            },
        },
        {"event_type": "model_call", "data": {"provider": "local", "cost_usd": "NaN"}},
        {"event_type": "model_call", "data": {"provider": "local", "output_tokens": "8"}},
        {"event_type": "loop_result", "data": {"total_tokens": None, "total_cost_usd": None}},
        {"session_id": "partial-session", "timestamp_ns": None},
    ]

    state = build_dashboard_state(events)

    assert state["session_id"] == "partial-session"
    assert [span["span_id"] for span in state["spans"]] == ["bad-root", "root"]
    child = next(
        span for span in state["spans"] if span["span_id"] == "root"
    )["children"][0]
    assert child["duration_ms"] == 0.0
    assert child["attributes"] == {}
    assert state["usage"] == {
        "input_tokens": 12,
        "output_tokens": 8,
        "total_tokens": 20,
        "cost_usd": pytest.approx(0.03),
        "hard_cap_usd": 0.6,
        "by_provider": {"local": pytest.approx(0.03)},
    }
    assert state["totals"] == {"turns": 0, "tool_calls": 1, "subagents": 0}
    json.dumps(state, allow_nan=False)


def test_dashboard_loop_result_fallback_handles_total_and_split_tokens():
    total = build_dashboard_state([
        {"event_type": "loop_result", "data": {"total_tokens": "20", "total_cost_usd": "0.2"}},
        {"event_type": "loop_result", "data": None},
    ])
    split = build_dashboard_state([
        {"event_type": "loop_result", "data": {"input_tokens": "12", "output_tokens": "8"}},
    ])
    nulls = build_dashboard_state([
        {"event_type": "loop_result", "data": {"total_tokens": None, "total_cost_usd": None}},
    ])

    assert total["usage"]["total_tokens"] == 20
    assert total["usage"]["cost_usd"] == pytest.approx(0.2)
    assert split["usage"]["total_tokens"] == 20
    assert nulls["usage"]["total_tokens"] == 0
    assert nulls["usage"]["cost_usd"] == 0.0


@pytest.mark.parametrize("route", ["/?session=test", "/index.html?refresh=1"])
def test_dashboard_html_is_modern_offline_and_query_compatible(tmp_path: Path, route: str):
    with ForgeDashboardServer(transcript_dir=tmp_path, port=0) as server:
        with urllib.request.urlopen(server.url + route, timeout=5) as response:
            html = response.read().decode("utf-8")

    assert "FORGE Observability" in html
    assert 'id="refresh-button"' in html
    assert 'id="error-banner"' in html
    assert 'id="cards"' in html
    assert "function fmtFixed(value, digits = 2)" in html
    assert "Number.isFinite(numeric) ? numeric : 0" in html
    assert "function escapeHtml(value)" in html
    assert "font-variant-numeric: tabular-nums" in html
    assert "#0b0f17" in html
    assert "cdn" not in html.lower()
    assert not re.search(r"<script[^>]+src=|<link[^>]+href=", html)


@pytest.mark.parametrize("route", ["/api/state?refresh=1", "/api/state?session=missing"])
def test_dashboard_api_ignores_query_parameters(tmp_path: Path, route: str):
    with ForgeDashboardServer(transcript_dir=tmp_path, port=0) as server:
        with urllib.request.urlopen(server.url + route, timeout=5) as response:
            state = json.load(response)

    assert state["usage"]["total_tokens"] == 0
    assert state["spans"] == []


def test_dashboard_api_serves_malformed_transcript_without_refresh_error(tmp_path: Path):
    transcript_path = tmp_path / "partial.jsonl"
    _write_events(transcript_path, [
        {"event_type": "otel_span", "data": None},
        {"event_type": "model_call", "data": {"input_tokens": None, "cost_usd": None}},
        {"event_type": "loop_result", "data": None},
        {"session_id": "dry-run", "timestamp_ns": None},
    ])
    transcript_path.write_text(
        transcript_path.read_text(encoding="utf-8") + "{not json}\n",
        encoding="utf-8",
    )

    with ForgeDashboardServer(transcript_path=transcript_path, port=0) as server:
        with urllib.request.urlopen(server.url + "/api/state", timeout=5) as response:
            state = json.load(response)

    assert state["session_id"] == "dry-run"
    assert state["usage"]["total_tokens"] == 0
    assert state["spans"] == []


_SCRIPT_HARNESS = r"""
const assert = require('node:assert/strict');
const fileSystem = require('node:fs');
const vm = require('node:vm');
const script = fileSystem.readFileSync(process.argv[2], 'utf8');

class Element {
  constructor() {
    this.children = [];
    this.dataset = {};
    this.style = { setProperty() {} };
    this.listeners = {};
    this.hidden = false;
    this.textContent = '';
    this.innerHTML = '';
  }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = items; }
  addEventListener(name, listener) { this.listeners[name] = listener; }
  setAttribute(name, value) { this[name] = value; }
  allText() { return (this.textContent + this.children.map(child => child.allText()).join(' ')).trim(); }
}

const elements = new Map();
for (const id of [
  'cards', 'tree', 'activity', 'session', 'session-id', 'transcript-path',
  'status', 'status-label', 'last-updated', 'span-count', 'activity-count',
  'error-banner', 'error-message', 'refresh-button', 'poll-toggle',
]) elements.set(id, new Element());

global.document = {
  hidden: false,
  getElementById: id => elements.get(id),
  createElement: () => new Element(),
  addEventListener() {},
};
global.setInterval = () => 0;
const timers = new Map();
global.setTimeout = (callback, delay) => { timers.set(delay, callback); return delay; };
global.clearTimeout = delay => timers.delete(delay);
let queued = [];
global.fetch = async () => {
  const outcome = queued.shift() || { payload: {} };
  if (outcome.error) throw outcome.error;
  return {
    ok: outcome.status === undefined || outcome.status === 200,
    status: outcome.status || 200,
    json: async () => outcome.payload,
  };
};

let complete;
const finished = new Promise(resolve => { complete = resolve; });
global.__finish = complete;
global.__timer = delay => timers.get(delay);
global.__queue = outcome => queued.push(outcome);
global.__element = id => elements.get(id);
globalThis.__dashboardTest = vm.runInThisContext(`(function() { ${script}\n;return { fmtFixed, fmtNumber, escapeHtml, refresh }; })`)();
global.__assertFormatting = () => {
  const { fmtFixed, fmtNumber, escapeHtml } = __dashboardTest;
  assert.equal(fmtFixed(undefined, 4), '0.0000');
  assert.equal(fmtFixed(null, 4), '0.0000');
  assert.equal(fmtFixed(NaN, 4), '0.0000');
  assert.equal(fmtFixed('bad', 4), '0.0000');
  assert.equal(fmtFixed(0, 4), '0.0000');
  assert.equal(fmtFixed(0.03, 4), '0.0300');
  assert.equal(fmtNumber(null), '0');
  assert.equal(fmtNumber('bad'), '0');
  assert.equal(fmtNumber('12'), '12');
  assert.equal(escapeHtml('<img src=x onerror="alert(1)">'), '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;');
};

(async () => {
  await new Promise(resolve => setImmediate(resolve));
  __assertFormatting();
  assert.equal(__element('cards').children.length, 6);
  assert.equal(__element('cards').children[2].allText().includes('$0.0000'), true);
  assert.equal(__element('error-banner').hidden, true);

  const partialPayloads = [
    {},
    null,
    { usage: null, totals: null, spans: null },
    { usage: {}, totals: {}, spans: [] },
    { usage: { input_tokens: null, output_tokens: undefined, cost_usd: NaN, hard_cap_usd: null } },
    { usage: { input_tokens: 'bad', output_tokens: Infinity, cost_usd: {}, hard_cap_usd: 'bad' }, totals: {} },
    { spans: [null, {}, { duration_ms: null, children: null, attributes: null, status: null, start_time_ns: 'bad' }] },
  ];
  const { refresh } = __dashboardTest;
  for (const payload of partialPayloads) {
    __queue({ payload });
    await refresh(true);
    assert.equal(__element('cards').children.length, 6);
    assert.equal(__element('cards').children[2].allText().includes('$0.0000'), true);
    assert.equal(__element('error-banner').hidden, true);
    assert.equal(__element('status').dataset.state, 'live');
  }

  __queue({ error: new Error('network unavailable') });
  await refresh(true);
  assert.equal(__element('error-banner').hidden, false);
  assert.match(__element('error-message').textContent, /network unavailable/);
  assert.equal(__element('status').dataset.state, 'warning');

  __queue({ payload: {
    session_id: '<img src=x onerror="alert(1)">',
    transcript_path: 'C:\\sessions\\<unsafe>&.jsonl',
    usage: { input_tokens: 1200, output_tokens: 8, cost_usd: 0.03, hard_cap_usd: 0.6 },
    totals: { turns: 1, tool_calls: 1, subagents: 0 },
    spans: [{ name: 'agent.turn', duration_ms: 2.5, status: 'OK', start_time_ns: 1e18, attributes: { agent: 'planner' } }],
    updated_at_ns: 1e18,
  } });
  await refresh(true);
  assert.equal(__element('error-banner').hidden, true);
  assert.equal(__element('error-message').textContent, '');
  assert.equal(__element('status').dataset.state, 'live');
  assert.equal(__element('session-id').innerHTML.includes('<img'), false);
  assert.equal(__element('transcript-path').innerHTML.includes('<unsafe>'), false);
  assert.equal(__element('cards').children[0].allText().includes('1,200'), true);
  assert.equal(__element('cards').children[2].allText().includes('$0.0300'), true);
  assert.equal(__element('tree').children.length, 1);
  assert.equal(__element('activity').children.length, 1);
  console.log('dashboard frontend checks passed');
  __finish();
})().catch(error => { console.error(error); process.exitCode = 1; __finish(); });
"""


def test_dashboard_frontend_handles_partial_payloads_and_recovers(tmp_path: Path):
    node = shutil.which("node") or shutil.which("node.exe")
    if node is None:
        pytest.skip("Node.js is unavailable for dashboard JavaScript regression checks")

    source_path = tmp_path / "dashboard-script.js"
    source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "forge"
        / "state"
        / "dashboard.py"
    ).read_text(encoding="utf-8")
    script_match = re.search(r"<script>(.*?)</script>", source, re.DOTALL)
    assert script_match is not None
    source_path.write_text(script_match.group(1), encoding="utf-8")
    harness_path = tmp_path / "dashboard-harness.cjs"
    harness_path.write_text(_SCRIPT_HARNESS, encoding="utf-8")
    result = subprocess.run(
        [node, str(harness_path), str(source_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "dashboard frontend checks passed" in result.stdout
