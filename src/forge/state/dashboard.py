import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark">
  <title>FORGE Observability</title>
  <style>
    :root {
      color-scheme: dark;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --bg: #0b0f17;
      --surface: #111827;
      --surface-raised: #151e2f;
      --border: rgba(148, 163, 184, 0.16);
      --border-bright: rgba(148, 163, 184, 0.28);
      --text: #f8fafc;
      --muted: #94a3b8;
      --faint: #64748b;
      --cyan: #67e8f9;
      --violet: #a78bfa;
      --green: #34d399;
      --amber: #fbbf24;
      --red: #fb7185;
    }
    * { box-sizing: border-box; }
    html { min-height: 100%; background: var(--bg); }
    body {
      margin: 0;
      min-height: 100vh;
      color: var(--text);
      background:
        radial-gradient(circle at 12% -10%, rgba(103, 232, 249, 0.10), transparent 34rem),
        radial-gradient(circle at 92% 0%, rgba(167, 139, 250, 0.11), transparent 32rem),
        linear-gradient(180deg, #0b0f17 0%, #0d1320 100%);
      font-variant-numeric: tabular-nums;
    }
    body::before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      opacity: 0.22;
      background-image: linear-gradient(rgba(148, 163, 184, 0.035) 1px, transparent 1px), linear-gradient(90deg, rgba(148, 163, 184, 0.035) 1px, transparent 1px);
      background-size: 32px 32px;
      mask-image: linear-gradient(to bottom, black, transparent 78%);
    }
    button { font: inherit; }
    .topbar {
      position: sticky;
      top: 0;
      z-index: 20;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
      min-height: 76px;
      padding: 14px clamp(18px, 3vw, 40px);
      border-bottom: 1px solid var(--border);
      background: rgba(11, 15, 23, 0.86);
      backdrop-filter: blur(18px);
    }
    .brand { display: flex; align-items: center; gap: 12px; min-width: max-content; }
    .brand-mark {
      display: grid;
      place-items: center;
      width: 42px;
      height: 42px;
      border: 1px solid rgba(103, 232, 249, 0.35);
      border-radius: 13px;
      color: #081118;
      background: linear-gradient(135deg, var(--cyan), #818cf8);
      box-shadow: 0 0 28px rgba(103, 232, 249, 0.18);
      font-size: 19px;
      font-weight: 900;
      letter-spacing: -0.06em;
    }
    .brand h1 { margin: 0; font-size: 17px; line-height: 1.1; letter-spacing: 0.16em; }
    .brand p { margin: 5px 0 0; color: var(--muted); font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; }
    .header-actions { display: flex; align-items: center; justify-content: flex-end; gap: 10px; min-width: 0; }
    .session-pill, .status, .updated {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      min-height: 34px;
      padding: 7px 11px;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: rgba(17, 24, 39, 0.72);
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }
    .session-pill { max-width: min(34vw, 360px); }
    .session-pill span { color: var(--faint); font-size: 10px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; }
    .session-pill strong { overflow: hidden; color: #dbeafe; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11px; text-overflow: ellipsis; }
    .status-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--amber); box-shadow: 0 0 0 4px rgba(251, 191, 36, 0.10); }
    .status[data-state="live"] .status-dot { background: var(--green); box-shadow: 0 0 0 4px rgba(52, 211, 153, 0.10), 0 0 12px rgba(52, 211, 153, 0.45); }
    .status[data-state="refreshing"] .status-dot { background: var(--cyan); animation: pulse 1s ease-in-out infinite; }
    .status[data-state="paused"] .status-dot { background: var(--faint); box-shadow: none; }
    .status[data-state="warning"] { color: #fecdd3; border-color: rgba(251, 113, 133, 0.28); }
    .status[data-state="warning"] .status-dot { background: var(--red); box-shadow: 0 0 0 4px rgba(251, 113, 133, 0.10); }
    .updated { border-color: transparent; background: transparent; color: var(--faint); }
    .button {
      min-height: 34px;
      padding: 7px 13px;
      border: 1px solid var(--border-bright);
      border-radius: 9px;
      color: #e2e8f0;
      background: linear-gradient(180deg, rgba(30, 41, 59, 0.92), rgba(17, 24, 39, 0.92));
      cursor: pointer;
      transition: border-color 150ms ease, transform 150ms ease, background 150ms ease;
    }
    .button:hover { border-color: rgba(103, 232, 249, 0.42); background: #1b2940; transform: translateY(-1px); }
    .button:focus-visible, summary:focus-visible { outline: 2px solid var(--cyan); outline-offset: 3px; }
    .button.primary { color: #071219; border-color: rgba(103, 232, 249, 0.5); background: linear-gradient(135deg, #67e8f9, #a78bfa); font-weight: 750; }
    main { position: relative; z-index: 1; width: min(1560px, 100%); margin: 0 auto; padding: 30px clamp(18px, 3vw, 40px) 40px; }
    .section-heading { display: flex; align-items: end; justify-content: space-between; gap: 16px; margin: 0 0 15px; }
    .section-heading h2 { margin: 0; font-size: 13px; letter-spacing: 0.13em; text-transform: uppercase; }
    .section-heading p { margin: 0; color: var(--faint); font-size: 12px; }
    .metrics-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; }
    .card {
      position: relative;
      min-width: 0;
      overflow: hidden;
      padding: 17px 18px 16px;
      border: 1px solid var(--border);
      border-radius: 15px;
      background: linear-gradient(145deg, rgba(21, 30, 47, 0.96), rgba(17, 24, 39, 0.96));
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.14);
      transition: transform 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
    }
    .card::after { content: ""; position: absolute; inset: auto 16px 0; height: 2px; border-radius: 2px; background: var(--accent, var(--cyan)); opacity: 0.72; }
    .card:hover { transform: translateY(-3px); border-color: var(--border-bright); box-shadow: 0 18px 42px rgba(0, 0, 0, 0.24); }
    .card-label { display: flex; align-items: center; gap: 7px; color: var(--muted); font-size: 11px; font-weight: 650; letter-spacing: 0.045em; text-transform: uppercase; }
    .card-label::before { content: ""; width: 6px; height: 6px; border-radius: 2px; background: var(--accent, var(--cyan)); }
    .card strong { display: block; margin-top: 11px; overflow: hidden; color: var(--text); font-size: clamp(20px, 2vw, 27px); font-weight: 720; letter-spacing: -0.045em; text-overflow: ellipsis; }
    .card small { display: block; margin-top: 7px; color: var(--faint); font-size: 11px; }
    .content-grid { display: grid; grid-template-columns: minmax(0, 1.65fr) minmax(300px, 0.75fr); gap: 16px; margin-top: 18px; }
    .panel { min-width: 0; border: 1px solid var(--border); border-radius: 17px; background: rgba(17, 24, 39, 0.88); box-shadow: 0 16px 44px rgba(0, 0, 0, 0.16); }
    .panel-header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; padding: 17px 19px; border-bottom: 1px solid var(--border); }
    .panel-title { display: flex; align-items: center; gap: 9px; }
    .panel-title h2 { margin: 0; font-size: 14px; font-weight: 680; }
    .panel-title p { margin: 4px 0 0; color: var(--faint); font-size: 11px; }
    .count-badge { padding: 4px 8px; border: 1px solid var(--border); border-radius: 999px; color: var(--muted); background: rgba(148, 163, 184, 0.06); font-size: 11px; }
    .span-filters { display: flex; flex-wrap: wrap; gap: 6px; margin-left: auto; }
    .filter-pill { padding: 5px 9px; border: 1px solid var(--border); border-radius: 999px; color: var(--muted); background: rgba(148, 163, 184, 0.05); font-size: 10px; cursor: pointer; }
    .filter-pill[aria-pressed="true"] { border-color: rgba(103, 232, 249, 0.42); color: #a5f3fc; background: rgba(103, 232, 249, 0.09); }
    .filter-pill:focus-visible { outline: 2px solid var(--cyan); outline-offset: 2px; }
    #tree, #activity { min-height: 310px; padding: 12px; }
    .span-node { margin: 5px 0; border: 1px solid transparent; border-radius: 11px; }
    .span-node[open] { border-color: rgba(148, 163, 184, 0.10); background: rgba(15, 23, 42, 0.44); }
    .span-summary { display: flex; align-items: center; gap: 9px; min-height: 43px; padding: 9px 11px; border-radius: 10px; cursor: pointer; list-style: none; }
    .span-summary::-webkit-details-marker { display: none; }
    .span-summary::before { content: "›"; color: var(--faint); font-size: 18px; transition: transform 140ms ease; }
    .span-node[open] > .span-summary::before { transform: rotate(90deg); }
    .span-name { min-width: 0; overflow: hidden; color: #e2e8f0; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; font-weight: 650; text-overflow: ellipsis; white-space: nowrap; }
    .span-badges { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 6px; margin-left: auto; }
    .badge { padding: 3px 7px; border: 1px solid var(--border); border-radius: 999px; color: var(--muted); background: rgba(148, 163, 184, 0.06); font-size: 10px; white-space: nowrap; }
    .badge.duration { color: #a5f3fc; border-color: rgba(103, 232, 249, 0.16); background: rgba(103, 232, 249, 0.06); }
    .badge.status-ok, .badge.status-completed, .badge.status-success { color: #a7f3d0; border-color: rgba(52, 211, 153, 0.20); background: rgba(52, 211, 153, 0.07); }
    .badge.status-error, .badge.status-failed { color: #fecdd3; border-color: rgba(251, 113, 133, 0.24); background: rgba(251, 113, 133, 0.07); }
    .badge.token-delta-up { color: #fde68a; border-color: rgba(251, 191, 36, 0.32); background: rgba(251, 191, 36, 0.10); font-weight: 750; }
    .badge.token-delta-down { color: #a7f3d0; border-color: rgba(52, 211, 153, 0.20); background: rgba(52, 211, 153, 0.07); }
    .span-copy { padding: 3px 7px; border: 1px solid var(--border-bright); border-radius: 7px; color: #cbd5e1; background: rgba(30, 41, 59, 0.65); font-size: 10px; cursor: pointer; }
    .span-copy:hover { border-color: rgba(103, 232, 249, 0.42); color: #a5f3fc; }
    .span-copy:focus-visible { outline: 2px solid var(--cyan); outline-offset: 2px; }
    .span-body { padding: 0 13px 11px 29px; }
    .attributes { max-height: 210px; overflow: auto; padding: 10px 11px; border: 1px solid rgba(148, 163, 184, 0.09); border-radius: 8px; color: #94a3b8; background: rgba(2, 6, 23, 0.38); font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 10px; line-height: 1.55; white-space: pre-wrap; word-break: break-word; }
    .span-children { margin-left: 17px; padding-left: 12px; border-left: 1px solid rgba(148, 163, 184, 0.16); }
    .activity-list { display: grid; gap: 7px; }
    .activity-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 10px; align-items: center; padding: 10px 11px; border: 1px solid rgba(148, 163, 184, 0.09); border-radius: 10px; background: rgba(15, 23, 42, 0.36); }
    .activity-name { overflow: hidden; color: #cbd5e1; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11px; text-overflow: ellipsis; white-space: nowrap; }
    .activity-meta { margin-top: 5px; color: var(--faint); font-size: 10px; }
    .activity-row .badge { justify-self: end; }
    .provider-list { display: grid; gap: 7px; margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); }
    .provider-row { display: flex; justify-content: space-between; gap: 12px; color: var(--muted); font-size: 11px; }
    .provider-row strong { color: #e2e8f0; font-weight: 650; }
    .empty-state { display: grid; place-items: center; min-height: 270px; padding: 28px; color: var(--faint); text-align: center; }
    .empty-state strong { display: block; margin-bottom: 7px; color: #cbd5e1; font-size: 13px; }
    .empty-state span { max-width: 340px; font-size: 11px; line-height: 1.6; }
    .error-banner { display: flex; align-items: center; gap: 10px; margin-bottom: 16px; padding: 12px 14px; border: 1px solid rgba(251, 113, 133, 0.30); border-radius: 12px; color: #fecdd3; background: rgba(136, 19, 55, 0.16); font-size: 12px; }
    .error-banner[hidden] { display: none; }
    .error-icon { display: grid; place-items: center; width: 22px; height: 22px; border-radius: 50%; color: #fff1f2; background: rgba(251, 113, 133, 0.24); font-weight: 800; }
    .page-footer { display: flex; justify-content: space-between; gap: 18px; margin-top: 17px; color: var(--faint); font-size: 10px; }
    .page-footer code { overflow-wrap: anywhere; color: #7dd3fc; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
    @keyframes pulse { 0%, 100% { opacity: 0.45; transform: scale(0.86); } 50% { opacity: 1; transform: scale(1.12); } }
    @media (max-width: 1180px) {
      .metrics-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .updated { display: none; }
      .content-grid { grid-template-columns: minmax(0, 1.4fr) minmax(280px, 0.8fr); }
    }
    @media (max-width: 860px) {
      .topbar { align-items: flex-start; flex-direction: column; }
      .header-actions { width: 100%; justify-content: flex-start; flex-wrap: wrap; }
      .session-pill { max-width: 100%; }
      .content-grid { grid-template-columns: 1fr; }
      .page-footer { flex-direction: column; }
    }
    @media (max-width: 560px) {
      .metrics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .section-heading { align-items: flex-start; flex-direction: column; }
      .span-summary { align-items: flex-start; flex-wrap: wrap; }
      .span-badges { width: 100%; justify-content: flex-start; margin-left: 0; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { scroll-behavior: auto !important; animation: none !important; transition: none !important; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">F</div>
      <div><h1>FORGE</h1><p>Observability console</p></div>
    </div>
    <div class="header-actions">
      <div class="session-pill" id="session" title="Active transcript"><span>Session</span><strong id="session-id">Waiting…</strong></div>
      <div class="status" id="status" data-state="refreshing" role="status"><span class="status-dot" aria-hidden="true"></span><span id="status-label">Connecting</span></div>
      <span class="updated" id="last-updated">Updated —</span>
      <button class="button" id="poll-toggle" type="button" aria-pressed="false">Pause</button>
      <button class="button primary" id="refresh-button" type="button">Refresh</button>
    </div>
  </header>

  <main>
    <div class="error-banner" id="error-banner" role="alert" hidden>
      <span class="error-icon" aria-hidden="true">!</span>
      <span id="error-message"></span>
    </div>

    <section aria-labelledby="metrics-heading">
      <div class="section-heading">
        <div><h2 id="metrics-heading">Runtime signals</h2><p>Live usage and orchestration totals</p></div>
        <p>Auto-refresh · 1s</p>
      </div>
      <div class="metrics-grid" id="cards"></div>
    </section>

    <div class="content-grid">
      <section class="panel" aria-labelledby="tree-heading">
        <div class="panel-header">
          <div class="panel-title"><div><h2 id="tree-heading">Span tree</h2><p>Nested turns, tools, and subagents</p></div></div>
          <div class="span-filters" role="group" aria-label="Filter spans">
            <button class="filter-pill" id="span-filter-all" data-filter="all" type="button" aria-pressed="true">All</button>
            <button class="filter-pill" id="span-filter-errors" data-filter="errors" type="button" aria-pressed="false">Errors</button>
            <button class="filter-pill" id="span-filter-balancer" data-filter="balancer-pacing" type="button" aria-pressed="false">Balancer/Pacing</button>
          </div>
          <span class="count-badge" id="span-count">0 spans</span>
        </div>
        <div id="tree"><div class="empty-state"><div><strong>Waiting for telemetry</strong><span>Completed spans appear here as FORGE runs.</span></div></div></div>
      </section>

      <aside class="panel" aria-labelledby="activity-heading">
        <div class="panel-header">
          <div class="panel-title"><div><h2 id="activity-heading">Session activity</h2><p>Latest observed spans</p></div></div>
          <span class="count-badge" id="activity-count">Idle</span>
        </div>
        <div id="activity"><div class="empty-state"><div><strong>No activity yet</strong><span>Run a FORGE task or resume a session to populate this view.</span></div></div></div>
      </aside>
    </div>

    <footer class="page-footer">
      <span>Local-first telemetry · no external assets</span>
      <code id="transcript-path">No transcript selected</code>
    </footer>
  </main>

  <script>
    const cards = document.getElementById('cards');
    const tree = document.getElementById('tree');
    const activity = document.getElementById('activity');
    const session = document.getElementById('session');
    const sessionId = document.getElementById('session-id');
    const transcriptPath = document.getElementById('transcript-path');
    const status = document.getElementById('status');
    const statusLabel = document.getElementById('status-label');
    const lastUpdated = document.getElementById('last-updated');
    const spanCount = document.getElementById('span-count');
    const activityCount = document.getElementById('activity-count');
    const errorBanner = document.getElementById('error-banner');
    const errorMessage = document.getElementById('error-message');
    const refreshButton = document.getElementById('refresh-button');
    const pollToggle = document.getElementById('poll-toggle');
    const spanFilterButtons = [
      document.getElementById('span-filter-all'),
      document.getElementById('span-filter-errors'),
      document.getElementById('span-filter-balancer'),
    ];
    let refreshInFlight = false;
    let pollingPaused = false;
    let activeSpanFilter = 'all';
    let latestPayload = null;
    let renderedStateFingerprint = null;
    const expandedSpanIds = new Set();

    function fmtFixed(value, digits = 2) {
      const numeric = Number(value);
      return (Number.isFinite(numeric) ? numeric : 0).toFixed(digits);
    }

    function fmtDuration(value) {
      const numeric = Number(value);
      const durationMs = Number.isFinite(numeric) && numeric >= 0 ? numeric : 0;
      return durationMs >= 1000
        ? `${fmtFixed(durationMs / 1000, 2)} s`
        : `${fmtFixed(durationMs, 1)} ms`;
    }

    function fmtNumber(value) {
      const numeric = Number(value);
      return Number.isFinite(numeric) ? numeric.toLocaleString() : '0';
    }

    function fmtTimestamp(value) {
      const numeric = Number(value);
      if (!Number.isFinite(numeric) || numeric <= 0) return '—';
      const milliseconds = numeric > 1e14 ? numeric / 1e6 : numeric > 1e11 ? numeric / 1000 : numeric;
      const date = new Date(milliseconds);
      return Number.isFinite(date.getTime()) ? date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '—';
    }

    function escapeHtml(value) {
      const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
      return String(value ?? '').replace(/[&<>"']/g, character => entities[character]);
    }

    function setEscapedText(element, value) {
      element.textContent = value ?? '';
    }

    function setStatus(state, label) {
      status.dataset.state = state;
      statusLabel.textContent = label;
    }

    function isPaused() {
      return pollingPaused || document.hidden;
    }

    function clearError() {
      errorBanner.hidden = true;
      errorMessage.textContent = '';
    }

    function showError(error) {
      const message = error && error.message ? error.message : String(error ?? 'Unknown error');
      errorMessage.textContent = `Dashboard refresh failed: ${message}`;
      errorBanner.hidden = false;
      setStatus('warning', 'Warning');
    }

    function card(label, value, detail, accent) {
      const box = document.createElement('div');
      box.className = 'card';
      box.style.setProperty('--accent', accent);
      const name = document.createElement('span');
      name.className = 'card-label';
      name.textContent = label;
      const amount = document.createElement('strong');
      amount.textContent = value;
      const note = document.createElement('small');
      note.textContent = detail;
      box.append(name, amount, note);
      return box;
    }

    function badge(label, className = '') {
      const node = document.createElement('span');
      node.className = `badge ${className}`.trim();
      node.textContent = label;
      return node;
    }

    function spanParts(span) {
      const data = span && typeof span === 'object' ? span : {};
      const attributes = data.attributes && typeof data.attributes === 'object' ? data.attributes : {};
      const statusName = String(data.status ?? 'UNSET');
      const safeStatus = statusName.toLowerCase().replace(/[^a-z0-9_-]/g, '') || 'unset';
      return {
        data,
        attributes,
        children: Array.isArray(data.children) ? data.children : [],
        spanId: String(data.span_id ?? ''),
        name: String(data.name ?? 'Unnamed span'),
        statusName,
        statusClass: `status-${safeStatus}`,
        duration: fmtDuration(data.duration_ms),
        tool: attributes.tool ?? attributes.tool_name ?? null,
        agent: attributes.agent ?? attributes.agent_name ?? attributes.subagent ?? null,
        provider: attributes.provider ?? attributes['gen_ai.provider.name'] ?? null,
        model: attributes.model ?? attributes['gen_ai.request.model'] ?? null,
        inputTokens: attributes.input_tokens ?? attributes['gen_ai.usage.input_tokens'] ?? null,
        outputTokens: attributes.output_tokens ?? attributes['gen_ai.usage.output_tokens'] ?? null,
        category: attributes.category ?? null,
      };
    }

    function spanNode(span, tokenDeltas) {
      const parts = spanParts(span);
      const node = document.createElement('details');
      node.className = 'span-node';
      node.open = expandedSpanIds.has(parts.spanId);
      node.addEventListener('toggle', () => {
        if (!parts.spanId) return;
        if (node.open) expandedSpanIds.add(parts.spanId);
        else expandedSpanIds.delete(parts.spanId);
      });
      const summary = document.createElement('summary');
      summary.className = 'span-summary';
      const name = document.createElement('span');
      name.className = 'span-name';
      name.textContent = parts.name;
      const badges = document.createElement('span');
      badges.className = 'span-badges';
      badges.append(badge(parts.duration, 'duration'), badge(parts.statusName, parts.statusClass));
      if (parts.tool !== null) badges.append(badge(`tool · ${parts.tool}`));
      if (parts.agent !== null) badges.append(badge(`agent · ${parts.agent}`));
      if (parts.provider !== null) badges.append(badge(`provider · ${parts.provider}`));
      if (parts.model !== null) badges.append(badge(`model · ${parts.model}`));
      if (parts.inputTokens !== null) badges.append(badge(`in · ${fmtNumber(parts.inputTokens)}`));
      if (parts.outputTokens !== null) badges.append(badge(`out · ${fmtNumber(parts.outputTokens)}`));
      if (tokenDeltas.has(parts.spanId)) {
        const delta = tokenDeltas.get(parts.spanId);
        const deltaClass = delta > 0 ? 'token-delta-up' : delta < 0 ? 'token-delta-down' : '';
        const sign = delta > 0 ? '+' : '';
        badges.append(badge(`Δ input ${sign}${fmtNumber(delta)}`, deltaClass));
      }
      if (parts.category !== null) badges.append(badge(String(parts.category)));
      const copyButton = document.createElement('button');
      copyButton.className = 'span-copy';
      copyButton.type = 'button';
      copyButton.textContent = 'Copy JSON';
      copyButton.setAttribute('aria-label', `Copy JSON for ${parts.name}`);
      copyButton.addEventListener('click', event => {
        event.preventDefault();
        event.stopPropagation();
        void copySpanJson(span, copyButton);
      });
      badges.append(copyButton);
      summary.append(name, badges);
      node.append(summary);

      const attributeKeys = Object.keys(parts.attributes);
      if (attributeKeys.length > 0) {
        const body = document.createElement('div');
        body.className = 'span-body';
        const attributes = document.createElement('div');
        attributes.className = 'attributes';
        attributes.textContent = JSON.stringify(parts.attributes, null, 2) ?? '{}';
        body.append(attributes);
        node.append(body);
      }

      if (parts.children.length > 0) {
        const children = document.createElement('div');
        children.className = 'span-children';
        for (const child of parts.children) children.append(spanNode(child, tokenDeltas));
        node.append(children);
      }
      return node;
    }

    async function copySpanJson(span, button) {
      const json = JSON.stringify(span, null, 2);
      try {
        if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
          await navigator.clipboard.writeText(json);
        } else {
          const field = document.createElement('textarea');
          field.value = json;
          field.setAttribute('readonly', '');
          field.style.position = 'fixed';
          field.style.opacity = '0';
          document.body.append(field);
          field.select();
          const copied = document.execCommand('copy');
          field.remove();
          if (!copied) throw new Error('Clipboard access is unavailable.');
        }
        button.textContent = 'Copied';
      } catch (error) {
        button.textContent = 'Copy failed';
        button.title = error instanceof Error ? error.message : String(error);
      }
    }

    function flattenSpans(spans) {
      const flattened = [];
      const visit = items => {
        for (const item of Array.isArray(items) ? items : []) {
          const parts = spanParts(item);
          flattened.push(parts);
          visit(parts.children);
        }
      };
      visit(spans);
      return flattened;
    }

    function inputTokenDeltas(spans) {
      const turns = flattenSpans(spans)
        .filter(parts => parts.name === 'agent.turn' && parts.spanId)
        .map(parts => ({
          spanId: parts.spanId,
          inputTokens: Number(parts.inputTokens),
          startTime: Number(parts.data.start_time_ns),
        }))
        .filter(turn => Number.isFinite(turn.inputTokens) && Number.isFinite(turn.startTime))
        .sort((left, right) => left.startTime - right.startTime);
      const deltas = new Map();
      for (let index = 1; index < turns.length; index += 1) {
        deltas.set(turns[index].spanId, turns[index].inputTokens - turns[index - 1].inputTokens);
      }
      return deltas;
    }

    function filterSpanTree(spans, filter) {
      if (filter === 'all') return spans;
      const matches = span => {
        const parts = spanParts(span);
        if (filter === 'errors') {
          return ['error', 'failed'].includes(parts.statusName.toLowerCase())
            || Boolean(parts.data.error_message);
        }
        return ['balancer', 'pacing'].includes(String(parts.category).toLowerCase())
          || parts.name.startsWith('router.');
      };
      const visit = items => {
        const filtered = [];
        for (const item of Array.isArray(items) ? items : []) {
          const parts = spanParts(item);
          const children = visit(parts.children);
          if (matches(item) || children.length > 0) filtered.push({ ...item, children });
        }
        return filtered;
      };
      return visit(spans);
    }

    function emptyState(title, message) {
      const node = document.createElement('div');
      node.className = 'empty-state';
      const content = document.createElement('div');
      const heading = document.createElement('strong');
      heading.textContent = title;
      const detail = document.createElement('span');
      detail.textContent = message;
      content.append(heading, detail);
      node.append(content);
      return node;
    }

    function renderActivity(spans, usage) {
      const flattened = flattenSpans(spans);
      const startTime = value => {
        const numeric = Number(value);
        return Number.isFinite(numeric) ? numeric : 0;
      };
      flattened.sort(
        (left, right) => startTime(right.data.start_time_ns) - startTime(left.data.start_time_ns),
      );
      const recent = flattened.slice(0, 12);
      activity.replaceChildren();
      activityCount.textContent = recent.length ? `${recent.length} recent` : 'Idle';
      if (recent.length === 0) {
        activity.append(emptyState('No activity yet', 'Run a FORGE task or resume a session to populate this view.'));
        return;
      }
      const list = document.createElement('div');
      list.className = 'activity-list';
      for (const parts of recent) {
        const row = document.createElement('div');
        row.className = 'activity-row';
        const content = document.createElement('div');
        const name = document.createElement('div');
        name.className = 'activity-name';
        name.textContent = parts.name;
        const meta = document.createElement('div');
        meta.className = 'activity-meta';
        meta.textContent = `${fmtTimestamp(parts.data.start_time_ns)} · ${parts.duration}`;
        content.append(name, meta);
        row.append(content, badge(parts.statusName, parts.statusClass));
        list.append(row);
      }
      activity.append(list);

      const providers = usage.by_provider && typeof usage.by_provider === 'object' ? usage.by_provider : {};
      const providerEntries = Object.entries(providers);
      if (providerEntries.length > 0) {
        const providerList = document.createElement('div');
        providerList.className = 'provider-list';
        for (const [provider, cost] of providerEntries) {
          const row = document.createElement('div');
          row.className = 'provider-row';
          const name = document.createElement('span');
          name.textContent = provider;
          const amount = document.createElement('strong');
          amount.textContent = `$${fmtFixed(cost, 4)}`;
          row.append(name, amount);
          providerList.append(row);
        }
        activity.append(providerList);
      }
    }

    function stateFingerprint(payload) {
      if (!payload || typeof payload !== 'object') return JSON.stringify(payload);
      const state = { ...payload };
      delete state.updated_at_ns;
      return JSON.stringify(state);
    }

    function renderState(payload, force = false) {
      latestPayload = payload;
      const fingerprint = stateFingerprint(payload);
      if (!force && fingerprint === renderedStateFingerprint) {
        clearError();
        return;
      }
      const state = payload && typeof payload === 'object' ? payload : {};
      const usage = state.usage && typeof state.usage === 'object' ? state.usage : {};
      const totals = state.totals && typeof state.totals === 'object' ? state.totals : {};
      const spans = Array.isArray(state.spans) ? state.spans : [];
      const activeSession = state.session_id ?? 'No active session';
      const activeTranscript = state.transcript_path ?? 'No transcript selected';
      setEscapedText(sessionId, activeSession);
      sessionId.innerHTML = escapeHtml(activeSession);
      setEscapedText(transcriptPath, activeTranscript);
      transcriptPath.innerHTML = escapeHtml(activeTranscript);
      session.title = activeTranscript;
      const hardCap = Number(usage.hard_cap_usd);
      const hasHardCap = Number.isFinite(hardCap) && hardCap > 0;

      cards.replaceChildren(
        card('Input tokens', fmtNumber(usage.input_tokens), 'Prompt and context', '#67e8f9'),
        card('Output tokens', fmtNumber(usage.output_tokens), 'Generated tokens', '#a78bfa'),
        card('USD cost', `$${fmtFixed(usage.cost_usd, 4)}`, hasHardCap ? `Cap $${fmtFixed(usage.hard_cap_usd, 4)}` : 'Local budget', '#34d399'),
        card('Turns', fmtNumber(totals.turns), 'Agent iterations', '#fbbf24'),
        card('Tool calls', fmtNumber(totals.tool_calls), 'Executed tools', '#fb7185'),
        card('Subagents', fmtNumber(totals.subagents), 'Delegated tasks', '#818cf8'),
      );

      const visibleSpans = filterSpanTree(spans, activeSpanFilter);
      const tokenDeltas = inputTokenDeltas(spans);
      tree.replaceChildren();
      const totalSpanCount = flattenSpans(spans).length;
      const visibleSpanCount = flattenSpans(visibleSpans).length;
      spanCount.textContent = activeSpanFilter === 'all'
        ? `${totalSpanCount} spans`
        : `${visibleSpanCount} of ${totalSpanCount} spans`;
      if (visibleSpans.length === 0 && spans.length === 0) {
        tree.append(emptyState('No completed spans yet', 'Telemetry appears after a turn, tool call, or subagent finishes.'));
      } else if (visibleSpans.length === 0) {
        tree.append(emptyState('No matching spans', 'Try another span filter to see more activity.'));
      } else {
        for (const span of visibleSpans) tree.append(spanNode(span, tokenDeltas));
      }
      renderActivity(visibleSpans, usage);
      lastUpdated.textContent = `Updated ${fmtTimestamp(state.updated_at_ns)}`;
      clearError();
      renderedStateFingerprint = fingerprint;
    }

    async function refresh(force = false) {
      if (refreshInFlight || (isPaused() && !force)) {
        if (isPaused()) setStatus('paused', 'Paused');
        return;
      }
      refreshInFlight = true;
      setStatus('refreshing', 'Refreshing');
      try {
        const response = await fetch('/api/state', { cache: 'no-store' });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const payload = await response.json();
        renderState(payload);
        setStatus(isPaused() ? 'paused' : 'live', isPaused() ? 'Paused' : 'Live');
      } catch (error) {
        showError(error);
      } finally {
        refreshInFlight = false;
      }
    }

    refreshButton.addEventListener('click', () => refresh(true));
    for (const button of spanFilterButtons) {
      button.addEventListener('click', () => {
        activeSpanFilter = button.dataset.filter ?? 'all';
        for (const filterButton of spanFilterButtons) {
          filterButton.setAttribute(
            'aria-pressed',
            String(filterButton === button),
          );
        }
        if (latestPayload !== null) renderState(latestPayload, true);
      });
    }
    pollToggle.addEventListener('click', () => {
      pollingPaused = !pollingPaused;
      pollToggle.textContent = pollingPaused ? 'Resume' : 'Pause';
      pollToggle.setAttribute('aria-pressed', String(pollingPaused));
      if (pollingPaused) setStatus('paused', 'Paused');
      else refresh(true);
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) setStatus('paused', 'Paused');
      else if (!pollingPaused) refresh(true);
    });

    refresh(true);
    setInterval(() => refresh(), 1000);
  </script>
</body>
</html>
"""


def _read_events(transcript_path: Optional[Path]) -> list[dict[str, Any]]:
    if transcript_path is None or not transcript_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    try:
        lines = transcript_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return events
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def build_dashboard_state(
    events: list[dict[str, Any]],
    transcript_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Build a JSON-safe span tree and session usage summary from transcript events."""

    def finite_number(value: Any, default: float = 0.0) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            return default
        return numeric if math.isfinite(numeric) else default

    def timestamp_ns(value: Any, default: int = 0) -> int:
        if isinstance(value, bool):
            return default
        if isinstance(value, int):
            return value
        numeric = finite_number(value, float(default))
        return int(numeric)

    def parsed_timestamp_ns(value: Any) -> Optional[int]:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return int(numeric) if math.isfinite(numeric) else None

    span_data = [
        event.get("data")
        for event in events
        if event.get("event_type") == "otel_span"
    ]
    spans: list[dict[str, Any]] = [
        span for span in span_data if isinstance(span, dict) and span.get("span_id")
    ]
    nodes: dict[str, dict[str, Any]] = {}
    for span in spans:
        start_time_ns = parsed_timestamp_ns(span.get("start_time_ns"))
        end_time_ns = parsed_timestamp_ns(span.get("end_time_ns"))
        duration_ms = finite_number(span.get("duration_ms"))
        if (
            start_time_ns is not None
            and end_time_ns is not None
            and end_time_ns >= start_time_ns
        ):
            duration_ms = (end_time_ns - start_time_ns) / 1_000_000.0
        nodes[str(span["span_id"])] = {
            **span,
            "attributes": (
                span.get("attributes")
                if isinstance(span.get("attributes"), dict)
                else {}
            ),
            "children": [],
            "duration_ms": duration_ms,
            "start_time_ns": start_time_ns if start_time_ns is not None else 0,
            "end_time_ns": end_time_ns if end_time_ns is not None else 0,
        }
    roots: list[dict[str, Any]] = []
    for span in spans:
        node = nodes[str(span["span_id"])]
        parent = nodes.get(str(span.get("parent_span_id") or ""))
        if parent is None:
            roots.append(node)
        else:
            parent["children"].append(node)
    roots.sort(key=lambda span: span["start_time_ns"])

    model_events = [
        event["data"]
        for event in events
        if event.get("event_type") == "model_call"
        and isinstance(event.get("data"), dict)
        and any(
            key in event["data"]
            for key in ("input_tokens", "output_tokens", "cost_usd", "hard_cap_usd")
        )
    ]
    if model_events:
        input_tokens = sum(
            int(finite_number(event.get("input_tokens"))) for event in model_events
        )
        output_tokens = sum(
            int(finite_number(event.get("output_tokens"))) for event in model_events
        )
        cost_usd = sum(finite_number(event.get("cost_usd")) for event in model_events)
        hard_cap_usd = next(
            (
                finite_number(event["hard_cap_usd"])
                for event in reversed(model_events)
                if event.get("hard_cap_usd") is not None
            ),
            0.0,
        )
    else:
        latest_result = next(
            (
                event["data"]
                for event in reversed(events)
                if event.get("event_type") == "loop_result"
                and isinstance(event.get("data"), dict)
            ),
            {},
        )
        cost_usd = finite_number(latest_result.get("total_cost_usd"))
        hard_cap_usd = finite_number(latest_result.get("hard_cap_usd"))
        input_tokens = int(finite_number(latest_result.get("input_tokens")))
        reported_output_tokens = int(finite_number(latest_result.get("output_tokens")))
        if "total_tokens" in latest_result:
            output_tokens = int(finite_number(latest_result.get("total_tokens")))
            input_tokens = max(0, output_tokens - reported_output_tokens)
        else:
            input_tokens = int(finite_number(latest_result.get("input_tokens")))
            output_tokens = input_tokens + reported_output_tokens
        total_tokens = output_tokens
        cost_usd = finite_number(latest_result.get("total_cost_usd"))
        hard_cap_usd = finite_number(latest_result.get("hard_cap_usd"))

    usage_events = [
        event["data"]
        for event in events
        if event.get("event_type") in {"model_call", "loop_result"}
        and isinstance(event.get("data"), dict)
    ]
    reported_total = next(
        (
            int(finite_number(event.get("total_tokens")))
            for event in reversed(usage_events)
            if event.get("total_tokens") is not None
        ),
        None,
    )
    if model_events:
        reported_total = input_tokens + output_tokens
    by_provider: dict[str, float] = {}
    for event in model_events:
        provider = str(event.get("provider") or "unknown")
        by_provider[provider] = (
            by_provider.get(provider, 0.0) + finite_number(event.get("cost_usd"))
        )

    return {
        "session_id": events[-1].get("session_id") if events else None,
        "trace_id": spans[0].get("trace_id") if spans else None,
        "transcript_path": str(transcript_path) if transcript_path is not None else None,
        "updated_at_ns": (
            timestamp_ns(events[-1].get("timestamp_ns"), time.time_ns()) if events else time.time_ns()
        ),
        "spans": roots,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": (
                total_tokens if not model_events else input_tokens + output_tokens
            ),
            "cost_usd": cost_usd,
            "hard_cap_usd": hard_cap_usd,
            "by_provider": by_provider,
        },
        "totals": {
            "turns": sum(1 for span in spans if span.get("name") == "agent.turn"),
            "tool_calls": sum(1 for span in spans if span.get("name") == "tool.execute"),
            "subagents": sum(1 for span in spans if span.get("name") == "subagent.run"),
        },
    }


class _DashboardHandler(BaseHTTPRequestHandler):
    server: "ForgeDashboardServer"

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/state":
            dashboard = getattr(self.server, "dashboard")
            payload = json.dumps(dashboard.state(), ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", payload)
            return
        if path in {"/", "/index.html"}:
            self._send(200, "text/html; charset=utf-8", _DASHBOARD_HTML.encode("utf-8"))
            return
        self._send(404, "text/plain; charset=utf-8", b"Not found")

    def _send(self, status: int, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        return


class ForgeDashboardServer:
    """Zero-dependency local HTTP dashboard backed by a live FORGE JSONL transcript."""

    def __init__(
        self,
        transcript_path: Optional[Path | str] = None,
        transcript_dir: Optional[Path | str] = None,
        host: str = "127.0.0.1",
        port: int = 8765,
    ) -> None:
        if transcript_path is not None and transcript_dir is not None:
            raise ValueError("Specify either transcript_path or transcript_dir, not both.")
        if not isinstance(port, int) or isinstance(port, bool) or not 0 <= port <= 65535:
            raise ValueError("Dashboard port must be between 0 and 65535.")
        self.transcript_path = Path(transcript_path).resolve() if transcript_path is not None else None
        self.transcript_dir = (
            Path(transcript_dir).resolve()
            if transcript_dir is not None
            else Path.cwd() / ".forge" / "transcripts"
        )
        self.host = host
        self._server = ThreadingHTTPServer((host, port), _DashboardHandler)
        self._server.dashboard = self
        self._server.daemon_threads = True
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        rendered_host = f"[{self.host}]" if ":" in self.host and not self.host.startswith("[") else self.host
        return f"http://{rendered_host}:{self.port}"

    def _active_transcript(self) -> Optional[Path]:
        if self.transcript_path is not None:
            return self.transcript_path
        if not self.transcript_dir.is_dir():
            return None
        candidates = list(self.transcript_dir.glob("*.jsonl"))
        if not candidates:
            return None
        return max(candidates, key=lambda path: path.stat().st_mtime_ns)

    def state(self) -> dict[str, Any]:
        transcript_path = self._active_transcript()
        return build_dashboard_state(_read_events(transcript_path), transcript_path)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self.serve_forever, name="forge-dashboard", daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def stop(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._server.shutdown()
            self._thread.join(timeout=5)
        self._server.server_close()

    def server_close(self) -> None:
        self._server.server_close()

    def __enter__(self) -> "ForgeDashboardServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.stop()
