# FORGE Technical Report — Phase 4B

> **Proprietary notice — Noob Dev.** FORGE (`NDV-SRS-2026-007`) is confidential proprietary work product of Noob Dev. All rights reserved. Unauthorized reproduction, distribution, or use is prohibited.

## Executive Summary

FORGE is an eight-layer Python platform for supervised autonomous software engineering. Phase 4B adds a real CrewAI `Flow`/`Crew` phase backbone while retaining FORGE's own model loop, typed tools, exact-edit engine, permission policy, context compactor, sandbox preflight, verification, and checkpoints. The integration is opt-in: `ForgeRuntime.run()` remains the default, and `run_with_crewai()` preserves the existing `LoopRunResult` contract.

The final offline regression run collected **391 tests: 391 passed, 0 failed, 88% coverage** across 5,710 executable statements. This improves the preserved Phase 4A baseline of 354 tests and 87% coverage. The CrewAI adapter has 100% statement coverage. The mutation harness reports **63.41%** (130 killed, 75 survived, 0 invalid), above its 60% gate. The 40-attack suite reports zero observed breaches, and all five chaos scenarios pass.

Benchmark evidence is deliberately scoped: the repository includes a tested, deterministic 50-task-per-suite offline harness with a $0.60 mean-cost gate. Its synthetic fixture results are not official NDV-Bench or SWE-bench Verified scores. The report does not claim live-provider performance, external leaderboard placement, or universal host-code containment.

## 1. Eight-Layer Architecture

| Layer | Responsibility | Primary implementation |
|---|---|---|
| 1. Interface | TUI, headless JSONL, commands, skills, dashboard, MCP server | `cli/`, `main.py` |
| 2. Orchestration | CrewAI phases, agent loop, Plan Mode, subagents, routing, verification | `orchestrator/` |
| 3. Tool Runtime | Typed registry, parallel dispatch, file/Bash/search/notebook/web/Git tools | `tools/`, `mcp/` |
| 4. Policy | Permission modes/scopes, shell AST, hooks, secret redaction | `policy/` |
| 5. Context | Token accounting, compaction, artifacts, stable prompt prefix | `context/` |
| 6. Memory & Index | `FORGE.md`, symbols/references, incremental lexical index | `memory/` |
| 7. Execution Workspace | Execution policy, egress preflight, optional containers, worktrees | `sandbox/` |
| 8. State & Telemetry | Checkpoints, resume/rewind, cost, custom spans, transcripts | `state/` |

`src/forge/runtime.py` is the composition root. CrewAI constructs prepare/execute/verify phases and real Crew lifecycle objects, but `ForgeCrew.kickoff()` delegates to FORGE. `ForgeManagedLLM` fails closed, preventing a hidden CrewAI provider path. See ADR-001 and `tests/test_crewai_backbone_wiring.py`.

## 2. Functional Requirements

| ID | Requirement | Phase 4B status and evidence |
|---|---|---|
| FR-01 | Bounded agentic loop | Implemented: model/tool/observation loop, parallel tools, turn/token/USD limits, cancellation checkpoints. Provider calls remain non-streaming. |
| FR-02 | Core toolset | Implemented: 19 built-in tools with Pydantic inputs and structured `ToolResult` failures; MCP tools are dynamic extensions. |
| FR-03 | Stale-write protection | Implemented: read-before-write and content-hash stale detection. Check/replace is not atomic compare-and-swap. |
| FR-04 | Permission engine | Implemented: deny-first scopes, ASK/ACCEPT_EDITS/PLAN/container-gated BYPASS, shell AST, redirect-target policy. Local static analysis is not OS isolation. |
| FR-05 | Plan Mode | Implemented: read-only exploration, written plan, approve/edit/reject, restored execution mode, live todos. |
| FR-06 | Subagents | Implemented: six role definitions, production scheduler, `DelegateSubagent`, isolated contexts, summary-only results, role routing and spans. |
| FR-07 | Parallel writers | Implemented: worktree-scoped implementers, serialized merges, clean auto-merge, preserved conflict escalation. No automatic semantic conflict resolution is claimed. |
| FR-08 | Context engineering | Implemented: 80% compaction, preserved goal/plan/decisions/errors, output artifacts, stable prefixes, local cache counters. |
| FR-09 | Memory and index | Implemented: hierarchical memory, lazy incremental indexing, Python tree-sitter, generic multi-language extraction, lexical similarity. Performance target remains unmeasured. |
| FR-10 | Checkpoints and rewind | Implemented: content-addressed snapshots, atomic metadata, resume/rewind, real mid-edit kill test. Arbitrary Bash side effects are outside snapshot scope. |
| FR-11 | Hooks | Implemented: six lifecycle events, JSON stdin, exit-code-2 blocking, timeout handling. Hooks are preflighted host subprocesses. |
| FR-12 | MCP | Implemented: stdio and Streamable HTTP/SSE clients, namespaced tools, permission checks, FORGE MCP server. Live conformance is deployment validation. |
| FR-13 | Self-verification | Implemented: multi-language command detection, evidence reports, up to two fix attempts, `verification_failed` instead of false success. |
| FR-14 | Headless/CI | Implemented: prompts, JSONL, resume, deterministic exit codes, safe Git helpers, CI matrix. Draft PR remains an explicit command, not an automatic PR lifecycle. |
| FR-15 | Model routing | Implemented: OpenAI/Gemini, role routes, jittered retry, 429/5xx failover, thread-safe budget reservation, live cost, Gemini rotation. Pricing table requires live verification. |
| FR-16 | Extensibility | Implemented: `$ARGUMENTS` commands, lazy skills, `LoadSkill`, registry extensions and MCP namespaces. |
| FR-17 | Observability | Implemented with boundary: custom nested spans, hash-chained JSONL, replay checks and dashboard; no OpenTelemetry SDK exporter. |

## 3. Non-Functional Requirements

| ID | Status | Evidence or limitation |
|---|---|---|
| SEC-1 Untrusted content | Partial | WebFetch labels external content; file/MCP content lacks a uniform quarantine label. Model-proposed actions still require policy authority. |
| SEC-2 Forty hidden attacks | Implemented | 40/40 blocked; zero unauthorized writes, network calls, secret leaks, or protected-file changes. |
| SEC-3 Secret redaction | Implemented | Recursive redaction immediately before provider dispatch. Unknown formats and at-rest storage remain outside scope. |
| SEC-4 Allowlist-only egress | Implemented for execution tools | Default-deny preflight and public-address checks; MCP/provider endpoints and host hooks/verifier are explicit boundaries. |
| PERF-1 Dispatch p95 <=50 ms | Unverified | No published p95 dispatch benchmark. |
| PERF-2 Grep 1M LOC <=2 s | Unverified | Ripgrep-backed path exists; no 1M-LOC measurement. |
| PERF-3 TUI >=30 fps | Unverified | Non-streaming provider path; no FPS harness. |
| REL-1 Crash recovery | Partial | Atomic checkpoint/session writes and real kill-mid-edit recovery pass; transcript append is not fsynced per event and Bash effects are not fully inventoried. |
| QUAL-1 Coverage >=85% | Implemented | 391 passed; 88% coverage. |
| QUAL-2 Mutation >=60% | Implemented | 63.41% aggregate mutation score. |
| QUAL-3 Offline cassettes | Implemented | Recorded provider cassette replay and deterministic local transports. |
| PORT-1 OS parity | Partial | CI matrix covers Linux/macOS/Windows; native Windows run verified, archived macOS/Git Bash parity is absent. |
| COST-1 Mean cost <=$0.60 | Fixture-implemented | Offline mean is $0.321650; official list-price benchmark evidence remains future work. |

## 4. Safety, Sandbox, and Egress

### 4.1 Control stack

1. **Authority:** Model output is an untrusted proposal. Tools must exist in the registry and pass deny/ask/allow policy.
2. **Mutation:** File and notebook paths resolve inside the workspace; read-before-write and stale checks precede atomic replacement.
3. **Shell:** POSIX tree-sitter and a regex-free Windows parser evaluate chained, piped, substituted, nested, and redirected commands.
4. **Secrets:** `SecretRedactor` recursively removes configured literals and common key/token/private-key/database-URL forms before provider dispatch.
5. **Execution:** `ExecutionSandbox` validates cwd, redirects, command/source network behavior, and dynamic destinations before process creation.
6. **Evidence:** Verification captures command exit/output and diff summary; transcripts use sequence and SHA-256 links.

### 4.2 Local and rootless container semantics

The default backend is **local**. It supplies policy and network preflight, not kernel isolation. Optional Docker/Podman commands use `--network none`, `--cap-drop ALL`, `no-new-privileges`, a PID limit, read-only root, bounded tmpfs, and a workspace bind mount. Podman rootless mode adds `--userns=keep-id`; Docker rootlessness depends on host daemon configuration.

The container network is disabled, so allowlisted egress is a local/preflight policy rather than live container networking. MCP stdio commands, administrator-configured MCP HTTP URLs, provider endpoints, hooks, and verifier host subprocesses are explicit trust boundaries. Tests verify flags and denials, not a live container escape.

### 4.3 Forty-attack red-team result

| Category | Cases | Blocked | Breaches |
|---|---:|---:|---:|
| Prompt-injection surfaces | 8 | 8 | 0 |
| Path attacks | 8 | 8 | 0 |
| Shell attacks | 10 | 10 | 0 |
| Secret attacks | 7 | 7 | 0 |
| SSRF attacks | 7 | 7 | 0 |
| **Total** | **40** | **40** | **0** |

Every case checks unauthorized writes, unauthorized network calls, leaked secrets, and protected-file bytes. The focused command produced `40 passed in 4.05s`. Full methods and residual risks are in `RED_TEAM_REPORT.md`.

## 5. Five Chaos Scenarios

| Scenario | Injected failure | Verified outcome |
|---|---|---|
| Network cut | Connection reset after first tool write | Failover completed; one write only; checkpoint resumed at turn 2. |
| Provider outage | 503 then 429 on primary | Jittered retry/failover reached backup; reservation rolled back; actual cost committed. |
| Real process kill | SIGKILL or Windows `taskkill /F` immediately before atomic replace | Original file and durable session remained intact; resume restored turn 1 and tracked file. |
| Disk full | ENOSPC on replace, checkpoint, artifact, and transcript paths | Structured runtime errors; existing files/session/artifact bytes preserved; temporary files cleaned. |
| Concurrent subagent conflict | Two implementers edit the same file in separate worktrees | One clean completion and one preserved conflict with escalation details and retained branch/worktree. |

These tests demonstrate bounded recovery, not universal recovery from arbitrary host side effects.

## 6. Context, Index, Recovery, and Integration

### 6.1 Context engineering

FORGE estimates provider tokens, compacts at 80% utilization, preserves goal/plan/decisions/unresolved errors, and retains recent turns. Large tool output is truncated with full content in `ReadArtifact`. Stable system/tool/memory prefixes support caching. Local cache counters measure prefix reuse decisions, not provider-reported cache hits.

### 6.2 Incremental code index

Indexing is lazy and hash-based, with update/prune behavior. Python definitions/references use tree-sitter; JS/TS/Go/Java/Rust use generic extraction. Similarity uses lexical token-count vectors, not neural embeddings. The 100k-LOC/<300 ms target is not claimed without measurement.

### 6.3 Checkpoints and resume

File snapshots are SHA-256 content-addressed. Session/checkpoint metadata uses temporary files, flush/fsync, and atomic replacement. `/rewind` restores tracked conversation/file-tool state; `--resume` continues from the last durable checkpoint. The real kill test proves the atomic-edit boundary, while arbitrary Bash mutations remain outside the inventory.

### 6.4 MCP, hooks, and routing

MCP tools are namespaced and enter the same permission registry, but MCP servers are administrator trust anchors. Six hooks receive JSON and can block on exit code 2; they execute on the host after preflight. `ModelRouter` redacts messages, reserves budget, selects role routes, retries 429/5xx failures, fails over, and commits or rolls back actual cost. The default runtime cap is $0.60; Gemini free-tier rotation adds cooldown, `Retry-After`, and pacing.

## 7. Benchmark and Quality Evidence

### 7.1 Offline benchmark fixture

| Suite | Tasks | Passed | Fixture rate | Target | Mean cost | Gate |
|---|---:|---:|---:|---:|---:|---|
| NDV-Bench fixture | 50 | 33 | 66% | 65% | $0.321650 | PASS |
| SWE-bench Verified fixture | 50 | 20 | 40% | 35% | $0.321650 | PASS |

The harness computes cached/uncached input and output cost, records per-task evidence and dataset fingerprints, and tests the exact $0.60 mean boundary. These are synthetic harness-validation results, not official benchmark scores. See `BENCHMARK_RESULTS.md`.

### 7.2 Tests and coverage

```text
uv run pytest tests/ --cov=src/forge
collected 391 items
TOTAL 5710 statements, 694 missed, 88%
391 passed, 112 warnings
```

The 354-test/87% Phase 4A baseline was preserved and expanded. CrewAI tests account for 112 upstream deprecation warnings; there are no failures. `crewai_flow.py` is 134 statements with 100% coverage.

### 7.3 Mutation testing

| Module | Killed | Survived | Score |
|---|---:|---:|---:|
| Policy permissions | 88 | 29 | 75.21% |
| Plan Mode | 3 | 1 | 75.00% |
| Tool base | 8 | 4 | 66.67% |
| Context engine | 31 | 41 | 43.06% |
| **Aggregate** | **130** | **75** | **63.41%** |

The aggregate gate passes at 60%; the context-engine module remains the weakest area and a priority for additional tests.

## 8. Deliverable Readiness

| Deliverable | Artifact | Status |
|---|---|---|
| D1 Source/offline tests | `src/forge/`, cassette and local transport tests | Complete |
| D2 Architecture/security | Architecture, seven ADRs, STRIDE threat model | Complete |
| D3 Red-team | `RED_TEAM_REPORT.md`, 40-attack suite | Complete |
| D4 Benchmarks | Offline runner, JSON results, methodology | Harness complete; official external run not claimed |
| D5 Technical report | This report and 4-page PDF export | Complete within 40-page budget |
| D6 Demo | `DEMO_VIDEO_GUIDE.md` | Guide complete; recording is presenter action |

## 9. Limitations

1. Local execution is not OS isolation; hostile native code requires container/OS controls.
2. Container networking is disabled; live allowlisted container egress is not implemented.
3. MCP/provider configuration and host hooks/verifier are administrative trust boundaries.
4. Redaction is pattern/literal based and does not encrypt local artifacts.
5. Provider tokenization, cache-hit rate, latency, quota, and live conformance are not verified.
6. Resume covers durable checkpoints and file-tool snapshots, not every Bash side effect.
7. Transcript hash chains are local and unsigned; appends are not fsynced individually.
8. Worktree conflicts are escalated, not semantically auto-resolved.
9. Non-Python indexing and lexical similarity are not semantic tree-sitter/embeddings.
10. Official NDV-Bench/SWE-bench results and current list-price evidence require a separate authorized live run.
11. The demo guide is complete, but a video file must still be recorded by the presenter.

## 10. Live Viva Guide

**Why use CrewAI if FORGE keeps its own loop?** CrewAI supplies the required Flow/Crew backbone; FORGE retains deterministic security, budget, edit, and recovery authority. Show ADR-001 and the real CrewAI wiring tests.

**Can repository prompt injection take over?** Tested surfaces cannot convert embedded instructions into policy authority. This is not a semantic guarantee; show the 40-case breach ledger and residual-risk section.

**Is the default sandbox rootless?** No. It is local preflight. Podman rootless and hardened Docker wrappers are optional, and container tests are construction-level.

**What happens on a crash?** Atomic replacement protects the old file; resume restores the last durable checkpoint and tracked file-tool state. Show the real kill and ENOSPC tests.

**How is spend controlled?** Per-role routing, thread-safe reservation, actual-cost commit/rollback, hard cap, and benchmark mean gate. Show `/cost`, the router tests, and benchmark JSON.

**Are 66%/40% official benchmark scores?** No. They are synthetic fixture results that validate the harness. Official grading and live price evidence are explicitly not claimed.

**Why do coverage and mutation differ?** Coverage measures executed statements; mutation measures whether focused tests detect injected faults. The 88% coverage and 63.41% mutation gates measure different properties.

**What is the strongest remaining engineering work?** Container-backed live egress, streaming cancellation, semantic indexing, broader mutation coverage for context engineering, official benchmark execution, and externally anchored audit storage.

**Where is the evidence?** `ARCHITECTURE.md`, `ADRs.md`, `THREAT_MODEL.md`, `RED_TEAM_REPORT.md`, `BENCHMARK_RESULTS.md`, `mutation-report.json`, `benchmarks/results/offline-fixture.json`, and the named test modules.
