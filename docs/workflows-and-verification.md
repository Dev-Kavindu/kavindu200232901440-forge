# FORGE Workflows and Verification

> **Proprietary notice — Noob Dev.** FORGE (`NDV-SRS-2026-007`) is confidential proprietary work product of Noob Dev. All rights reserved. Unauthorized reproduction, distribution, or use is prohibited.

Run commands from the `forge/` project directory. Examples use `uv`; use a disposable workspace for commands that edit files or execute processes.

## Plan, phases, todos, and session context

1. Start `uv run forge`, then enter `/plan`. Plan Mode restricts tools to read-only exploration.
2. Ask for the requested work. FORGE captures structured JSON plans and text sections titled `Phase 1`, `Phase 2`, etc. as separate phases.
3. Review the rendered plan and choose **approve**, **edit**, or **reject**. Approval exits Plan Mode and writes live todos; rejection remains read-only and removes stale proposed todo state.
4. `/phase` lists each approved phase and its `pending`, `in_progress`, or `completed` status.
5. After approval, `/phase 1`, `/phase execute 1`, or `Execute Phase 1` performs only the selected phase's implementation steps. A completed execution marks it `completed`; a failed or interrupted run keeps it `in_progress` and prints resume guidance with the actual session ID.
6. `/clear` clears only the TUI's in-memory conversation. It preserves session history, checkpoints, the approved plan, and todos.

`TodoWrite` persists structured tasks to `.forge/todos.json`. `TodoContextSync` updates only the marked FORGE section in workspace `TODO.md`, preserves user text around it, writes atomically, and exposes bounded TODO content to context as workspace data (not trusted instructions). Session/checkpoint state lives in `.forge/sessions/<session_id>`. Do not manually edit a FORGE-managed TODO section while a run is updating it.

## Headless JSONL progress

`forge -p ... --output-format stream-json` retains the existing `session_start` and final `result` or `error` records, and now also emits `turn_start`, `turn_end`, `tool_start`, and `tool_end`. Turn-end records include token totals and provider/model when available. Tool events contain the tool name, call ID, status, and error code when applicable, but omit tool arguments and output to avoid copying source or command output into progress logs. These are turn/tool progress notifications, distinct from provider token streaming. Existing exit codes (0, 1, 2, 3, 130) are unchanged.

Consumers should ignore event types they do not recognize and continue to treat `result`/`error` as terminal records.

## Checkpoints, sequential rewind, and resume

FORGE checkpoints turns and tracked file snapshots. Snapshot blobs are content-addressed; checkpoint/session metadata is atomically replaced. `/rewind` defaults to one step back, `/rewind <turn>` selects an explicit earlier turn, and `/rewind select` presents available choices. Rewinding restores tracked files (including removing tracked paths absent at the target), conversation and plan state, then prunes later checkpoints so they cannot be selected as stale future history. Continue with new work after rewind to establish a new forward history.

```text
/rewind
/rewind 4
/rewind select
```

`forge --resume <session-id>` restores the session's last durable checkpoint and conversation. Use the same session ID shown in FORGE's resume/handoff message:

```powershell
uv run forge --resume <session-id>
uv run forge -p "Continue the approved work" --resume <session-id> --output-format stream-json
```

Recovery is bounded by checkpoint inventory, scan limits, excluded paths, and durable-write timing. Files changed outside tracked tools, arbitrary shell side effects, and changes made after the last durable checkpoint may not be recoverable.

The chaos suite includes a real process-kill-during-edit scenario. For a manually staged demonstration, use only a disposable repository and a known session:

```bash
kill -9 <forge-pid>
uv run forge --resume <session-id>
```

On Windows PowerShell, the corresponding process termination is:

```powershell
Stop-Process -Id <forge-pid> -Force
uv run forge --resume <session-id>
```

These are destructive process controls. Do not target a production process or a session with uncheckpointed work.

## Self-verification

The runtime detects supported project commands, runs them through the configured execution sandbox, records command/stdout/stderr/exit status and a Git diff summary, and permits at most two evidence-guided repair attempts. Headless `forge -p` enables verification by default; completed TUI prompts also call the shared runtime verification path. TUI Plan Mode and dry-run/no-change cases skip verification. Use `--no-auto-verify` only when intentionally disabling the check.

`[tool.forge.verification]` in `pyproject.toml` configures four offline stages: `build`, `lint`, `typecheck`, and `test`. The full regression command and coverage gate are:

```powershell
uv run forge -p "Implement the change and run the relevant tests" --output-format stream-json
uv run forge -p "Inspect only" --output-format stream-json --no-auto-verify
uv run pytest tests/ --cov=src/forge --cov-report=term:skip-covered --cov-fail-under=85
```

If no verification command is configured for a stage, runtime verification is skipped; a direct verifier invocation refuses to label an empty run as passing. The latest full test run completed with 737 passed, 4 skipped, and 86.24% line coverage, exceeding the 85% requirement. This test result does not by itself claim that every configured verifier stage was executed.

## Model routing, failover, pacing, and budgets

The Gemini free-tier candidate order is:

1. `gemini-3.5-flash-lite`
2. `gemini-3.1-flash-lite`
3. `gemini-3.6-flash`
4. `gemini-3.8-flash`

Automatic free-tier fallback advances on provider responses `404`, `429`, and `503`; it does not upgrade simply because a request is a coding task. A healthy active fallback stays selected when a failed preferred model's cooldown expires, preventing model flapping. When all candidates cool, the router can wait up to 15 seconds for the earliest cooldown. Thread-safe slot reservations control free-tier concurrency; `FORGE_FREE_TIER_PACING` and `FORGE_MIN_REQUEST_INTERVAL_SEC` gate pacing only, not membership in the model pool. Ordinary 5xx and transport retries remain bounded independently of pool size. NVIDIA NIM uses a separate coding-model rotation and rate-limit cooldown.

The router also applies retries/failover, `Retry-After`, cost reservations, and provider usage accounting where the provider reports it. An uncommitted reservation is released in a `finally` path, including when an adapter raises an unexpected exception; successfully committed usage is not rolled back. ProviderError retry/failover handling is unchanged. The default local limits are 35 turns, 500,000 tokens, and a $0.60 hard cost cap. `/cost` shows session token and USD accounting. These are local controls; provider prices/catalogs may change, and lost responses or usage under-reporting can differ from actual invoices.

```powershell
uv run forge --provider gemini
uv run forge --provider nvidia
```

Model availability, quota, pricing, and live provider behavior require current account/catalog verification. Repository fixture prices are not live billing evidence.

## Provider token streaming and cancellation

OpenAI-compatible adapters support `stream=True`; Gemini streaming uses the SSE `streamGenerateContent?alt=sse` endpoint. Provider adapters check `cancel_event` for every token chunk and raise `StreamInterruptedError` when interrupted. This permits safe mid-stream cancellation while keeping headless `stream-json` progress as a separate interface. Offline/mock HTTP responses may omit headers and are handled safely.

## Context, memory, and code index

- Context assembly orders static system/tool/memory content before dynamic conversation and compacts at the configured threshold while preserving goal, plan, decisions, unresolved errors, and recent messages. Provider-aware `TokenCounter` calibration uses actual provider usage telemetry; extractive compaction is the fallback.
- Large tool results are truncated in context and can be retrieved with `ReadArtifact`. Disk-backed output artifacts use temp-file replacement so a failed write cannot leave a partial artifact.
- `/remember <note>` saves repository guidance to the `FORGE.md` hierarchy. Scope syntax is `/remember [--scope repo|global|subdirectory] [--path DIR] <note>`; repository scope remains the default. `/remember --global <note>` is also accepted. Subdirectory paths are checked to remain inside the repository.
- `SymbolSearch` combines Tree-sitter definitions/references and notebook source indexing with deterministic 64-dimensional L2-normalized non-negative whole-token vectors persisted atomically as JSON. The current vectors do not decompose camelCase/snake_case identifiers. They are hashed lexical features, not a neural embedding model. The `<300 ms` search-latency target is not a measured guarantee.
- TODO context is additionally sourced from workspace `TODO.md`; it is data, not a system instruction.

Provider-reported usage calibrates token counts, while prompt-cache hit rate is tracked against a >=60% target when telemetry is available. The target and `<300 ms` index latency are not claims of measured results in this offline validation.

## Subagents, worktrees, and parallel writers

Six role definitions ship in `.forge/agents/`: Explorer, Architect, Implementer, Tester, Reviewer, and Security Auditor. `DelegateSubagent` runs isolated context with bounded concurrency. Implementer roles receive Git worktrees; clean changes are merged serially and ambiguous semantic/binary conflicts are escalated with the worktree preserved. Other roles are not guaranteed worktree isolation, and parent cancellation is not fully inherited by every subagent.

Use the TUI or prompt to request independent implementation tasks rather than manually sharing a write directory between agents. Review `git status` and the final diff before commit.

## Permissions, shell checks, hooks, and secret handling

- Permission modes: `ASK`, `ACCEPT_EDITS`, `PLAN`, and `BYPASS`. Rules are scoped by user/project/local settings; deny wins.
- Shell analysis checks command segments, chains, pipes, substitutions, wrappers, and redirect destinations before execution. Windows parsing is approximate.
- Six hooks: `SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `Stop`, and `SubagentStop`. Hook exit code 2 blocks and surfaces stderr; timeout blocks.
- Secrets are recursively redacted from provider-bound messages. Global credentials use OS keyring or Windows DPAPI fallback; workspace `.env` is plaintext and must be protected.
- The default local backend is not an OS sandbox. See [security-and-redteam.md](security-and-redteam.md) before running untrusted work.

## MCP, custom commands, skills, and extension points

- MCP client configuration supports stdio and Streamable HTTP/SSE; remote tools are namespaced and use the same permission registry. `uv run forge mcp-server` starts the local stdio JSON-RPC server. It is a protocol subset, not full IDE conformance.
- Custom slash commands are Markdown files under `.forge/commands/*.md`; `$ARGUMENTS` is expanded at invocation.
- Lazy skills live under the supported skill folders. Metadata is indexed first; `LoadSkill` retrieves the body only when needed.
- The local dashboard is available through `uv run forge dashboard`; it serves `/` and `GET /api/state`, including spans and model/token/error/balancer events. It has no authentication/TLS: keep it bound to localhost.
- Local JSONL transcripts are hash-chained for tamper detection. Optional OpenTelemetry emission requires a compatible tracer/provider supplied by the host; FORGE does not automatically initialize one.

## Verification evidence and assignment limits

The latest full offline run completed **737 passed, 0 failed, 4 skipped** (741 collected) with **86.24% line coverage**, exceeding the **85%** requirement. The local 40-case red-team suite and five chaos scenarios are regression evidence, not the hidden attack suite. The benchmark fixtures report synthetic NDV-Bench `33/50`, synthetic SWE-bench Verified `20/50`, and fixture mean cost `$0.321650`; none are official results. Official benchmark datasets, live costs/providers, all hosted OS checks, performance-target measurement, and examiner/viva validation remain external.

See the repository [report.md](../report.md) for this run's focused changes and evidence. The user-requested [demo.md](demo.md) is eight minutes; the assignment's D6 requires ten minutes and a recorded video.
