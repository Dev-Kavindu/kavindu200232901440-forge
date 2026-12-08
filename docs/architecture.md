# FORGE — System Architecture

> **Proprietary notice — Noob Dev.** FORGE (`NDV-SRS-2026-007`) is confidential proprietary work product of Noob Dev. All rights reserved. Unauthorized reproduction, distribution, or use is prohibited.

FORGE is an autonomous software-engineering platform organized into **eight layers**. `src/forge/runtime.py` is the composition root. The default execution path remains `ForgeRuntime.run()`; the opt-in CrewAI path adds a phase backbone without transferring FORGE's policy or execution authority.

## 8-Layer Architecture Overview

```text
+-----------------------------------------------------------------------+
| Layer 1: CLI & Interaction Surface (src/forge/cli/, main.py)          |
|   TUI, headless stream-json, safe Git ops, commands, skills, dashboard |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| Layer 2: Orchestrator (src/forge/orchestrator/)                       |
|   CrewAI Flow/Crew adapter, AgenticLoop, Plan Mode, Subagents,         |
|   ModelRouter, streaming cancellation, ContextCompaction, verifier    |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| Layer 3: Tool Registry & MCP Bridge (src/forge/tools/, mcp/)          |
|   Typed tools, parallel dispatch, JSON-RPC 2.0 MCP client/server      |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| Layer 4: Policy & Security Engine (src/forge/policy/)                 |
|   PermissionEngine, Shell-AST analysis, lifecycle hooks, redaction    |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| Layer 5: Context Engine (src/forge/context/)                          |
|   Token estimates, compaction, output artifacts, stable prompt prefix |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| Layer 6: Memory & Code Index (src/forge/memory/)                      |
|   Hierarchical FORGE.md, Tree-sitter symbols, persisted dense vectors |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| Layer 7: Sandbox & Workspace Isolation (src/forge/sandbox/)           |
|   ExecutionSandbox, egress preflight, optional containers, worktrees  |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| Layer 8: State, Recovery & Telemetry (src/forge/state/)               |
|   Atomic checkpoints, resume/rewind, hash-chained JSONL, custom spans |
+-----------------------------------------------------------------------+
```

The diagram shows dependency direction, not a claim that every request traverses every layer. For example, read-only tools do not invoke the checkpoint mutation path, and provider/MCP connections have distinct administrator-configured network boundaries.

## Layer Responsibilities

| Layer | Module Path | Implemented Capabilities | Requirements |
|---|---|---|---|
| **1. CLI & Interaction** | `src/forge/cli/`, `src/forge/main.py` | Interactive TUI; headless `stream-json` session, turn, tool, and terminal records; deterministic exit codes; safe Git helpers; slash commands; lazy skills; local dashboard; MCP server entry point. Progress records omit tool arguments and output and are separate from provider token streaming. TUI and headless completed runs call the runtime verifier when enabled and configured. | FR-13, FR-14, FR-16, FR-17 |
| **2. Orchestrator** | `src/forge/orchestrator/` | Bounded model → parallel-tool → observation loop; cancellation checkpoints and mid-stream token cancellation; Plan Mode and per-phase execution; production subagent scheduler; CrewAI phase Flow; sticky free-tier fallback, bounded retries, role routing, budget reservation, and thread-safe request pacing; evidence-backed verification and bounded fix attempts. Uncommitted call reservations are released on unexpected exceptions. | FR-01, FR-05, FR-06, FR-13, FR-15 |
| **3. Tools & MCP** | `src/forge/tools/`, `src/forge/mcp/` | Typed registry; atomic file/notebook edits; persistent Bash and background jobs; search/todo/artifact tools; allowlisted WebFetch; Git tools; MCP client over stdio and Streamable HTTP/SSE; MCP server. | FR-02, FR-03, FR-12 |
| **4. Policy Engine** | `src/forge/policy/` | User/project/local rule scopes; deny-first decisions; ASK/ACCEPT_EDITS/PLAN/BYPASS modes; shell AST evaluation of chained commands and redirect targets; six lifecycle hooks; recursive secret redaction before provider dispatch. | FR-04, FR-11, SEC NFRs |
| **5. Context Engine** | `src/forge/context/` | Provider-aware `TokenCounter` calibration from actual usage telemetry; prompt-cache hit-rate tracking against a >=60% target; 80% compaction threshold with extractive fallback; preservation of goal, plan, decisions, and unresolved errors; bounded tool output with artifact retrieval; atomic temp-file replacement; stable static prompt prefix. | FR-08 |
| **6. Memory & Index** | `src/forge/memory/` | Global → repository → subdirectory `FORGE.md`; `/remember`; Tree-sitter symbols/references; incremental hash-based updates; deterministic 64-dimensional L2-normalized non-negative whole-token vectors with atomic JSON persistence. CamelCase/snake_case sub-token decomposition is not present. The `<300 ms` search latency is a target, not a measured guarantee. | FR-09 |
| **7. Sandbox** | `src/forge/sandbox/` | Shared execution-policy object; workspace confinement; static path/network preflight; default-deny egress with exact/wildcard host allowlists and public-address checks; optional Docker/Podman command hardening; Git worktree isolation and conflict escalation. | FR-07, SEC/REL NFRs |
| **8. State & Telemetry** | `src/forge/state/` | SHA-256 content-addressed snapshots; atomic metadata replacement; `/rewind` and `--resume`; per-session plans/todos; custom nested spans; append-only sequence- and hash-chained JSONL transcripts; replay/integrity checks; dashboard. | FR-10, FR-17 |

## CrewAI Backbone Contract

`src/forge/orchestrator/crewai_flow.py` is activated lazily by `ForgeRuntime.crewai`, `build_crewai_flow()`, or `run_with_crewai()`.

1. A real CrewAI `Flow` sequences **prepare → execute → verify**.
2. Each phase constructs a real CrewAI `Crew` with two declarative agents and two tasks. CrewAI memory, planning, cache, tracing, tools, and delegation are disabled for these metadata crews.
3. `ForgeCrew.kickoff()` delegates to a FORGE phase executor and returns a CrewAI `CrewOutput`; it does not invoke CrewAI's default agent executor.
4. `ForgeManagedLLM.call()` and `acall()` raise a hard error. Every real model request still goes through `ForgeRuntime.build_model_callable()` and `ModelRouter`.
5. The execute phase calls the existing `ForgeRuntime.run()`. The verify phase renders `last_verification_report` as evidence. Limits, resume session, auto-verify selection, and initial messages are forwarded to FORGE.
6. `run_with_crewai()` reconstructs the existing `LoopRunResult` contract. Direct `run()` remains available and unchanged.

Consequently, FORGE retains authority over edits, tool calls, permission decisions, shell/notebook execution, sandbox validation, budgets, compaction, checkpoints, hooks, subagents, and verification. See ADR-001 and `tests/test_crewai_backbone_wiring.py`.

## End-to-End Request Flow

1. **Ingress:** A TUI, headless, MCP-server, or CrewAI-backed request enters through Layer 1 or the runtime API.
2. **Context assembly:** Layer 6 loads `FORGE.md`; Layer 5 orders the stable system/tool/memory prefix before dynamic conversation and compacts when its threshold is reached.
3. **Redaction and routing:** `ModelRouter.call()` recursively redacts messages, reserves estimated budget, selects the configured role route, retries/fails over according to provider status, and uses thread-safe Gemini free-tier slot reservations. The fallback order is `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-3.6-flash` → `gemini-3.8-flash`; a healthy active fallback remains selected when a failed model's cooldown expires. Pool expansion does not increase ordinary 5xx/transport retry limits. NVIDIA NIM uses its own coding-model rotation and rate-limit cooldown. Actual token cost is committed or the uncommitted reservation is rolled back, including on unexpected adapter exceptions.
4. **Provider streaming:** OpenAI-compatible adapters support `stream=True`; Gemini uses SSE `streamGenerateContent?alt=sse`. Adapters check `cancel_event` for each token chunk and raise `StreamInterruptedError` for safe mid-stream interruption. HTTP response handling tolerates mock/offline responses without headers. This provider-token stream is distinct from headless JSONL progress.
5. **Policy-gated tools:** `ToolRegistry` validates arguments, evaluates deny/ask/allow policy, obtains approval when required, and runs `PreToolUse` hooks before dispatching the handler. Independent calls may execute in parallel.
6. **Execution preflight:** File/notebook paths are workspace-contained. Bash and notebook tools validate commands/source through the shared `ExecutionSandbox`; WebFetch independently validates every URL and redirect against its allowlist and public-DNS policy.
7. **Verification:** When enabled and applicable, `SelfVerificationEngine` runs the configured four stages (`build`, `lint`, `typecheck`, `test`), captures command evidence and diff summary, and allows up to two fix attempts. TUI Plan Mode is read-only and skips the verifier. Runtime verification is skipped when no commands are configured; a direct verifier invocation reports failure rather than a pass when no command ran.
8. **Persistence and audit:** Mutating turns checkpoint before the next model call. Layer 8 records custom spans and hash-chained JSONL events. The CrewAI path adds `crewai.crew` phase spans and a `crewai_phase` prepare event.

## Execution and Network Boundaries

| Surface | Enforcement | Important boundary |
|---|---|---|
| File/notebook mutation | Resolved-path workspace containment, read-before-write/stale checks, atomic replacement, permission policy | Freshness check and replacement are not a single filesystem compare-and-swap operation. |
| Bash / notebook execution | Shared command/source preflight, workspace cwd/target checks, default-deny network policy, timeouts and process cleanup | Default backend is `local`; static preflight is not an OS security boundary for arbitrary native or dynamically generated code. |
| WebFetch | Exact/wildcard host allowlist, HTTP/HTTPS and ports 80/443 only, public-address validation, DNS pinning, redirect revalidation, 2 MB response cap | Administrator configuration is required to allow any host; live responses remain untrusted content. |
| Optional Docker/Podman | `--network none`, dropped capabilities, `no-new-privileges`, PID limit, read-only root, tmpfs, workspace bind mount; Podman rootless mode adds `--userns=keep-id` | Container execution is optional and not the default. Docker rootlessness depends on the host daemon configuration. |
| Provider calls | Administrator-configured OpenAI/Gemini adapters; message redaction; budget and retry controls | Provider endpoints are not governed by the execution-tool egress allowlist. |
| MCP | Namespaced tools enter the same permission registry; stdio and HTTP transports supported | MCP server commands and administrator-configured HTTP URLs are trusted configuration and do not use `ExecutionSandbox` egress enforcement. |
| Hooks / verifier | Commands are preflighted by `ExecutionSandbox`; hooks have timeout/exit-code blocking; verifier records structured failures | After preflight these paths invoke host subprocesses directly; they do not automatically adopt the optional container command wrapper. |

## State and Telemetry Semantics

- Checkpoint blobs are content-addressed by SHA-256. Metadata uses a temporary file, flush/fsync, and atomic replacement.
- Transcripts are append-only JSONL with monotonic sequence numbers and SHA-256 hash links. Replay can detect sequence or chain modification; it is not a digitally signed audit log.
- `TelemetryTracer` emits FORGE custom span dictionaries under the `otel_span` event name. An optional OpenTelemetry bridge can emit spans through a compatible tracer/provider supplied by the host; FORGE does not initialize an SDK/provider automatically.
- Resume restores the last durable checkpoint. Arbitrary host-side Bash mutations are outside the file-tool snapshot inventory.
- Structured todos live in `.forge/todos.json`; session plans/checkpoints live under `.forge/sessions/<session_id>`. `TodoContextSync` maintains a bounded FORGE-managed section in `TODO.md`, preserves content outside those markers, and injects its content as workspace data (not instructions). `/clear` clears only the in-memory conversation and preserves session history, checkpoints, plan, and todos.

## Credential Storage

Provider lookup precedence is process environment → workspace `.env` → user-wide config. `/login` and first-run setup persist credentials through the OS credential manager (keyring). If that is unavailable on Windows, FORGE stores DPAPI-protected current-user data in the atomic global config; on other platforms it fails closed and directs the user to environment or workspace `.env` configuration. The global JSON contains no plaintext API key values, and POSIX writes set mode `0600`. The workspace `.env` remains user-managed plaintext and must be permission-protected; no storage mechanism prevents an authorized local process from reading an environment variable or workspace file.

## Verified Properties and Explicit Limits

The offline suite covers real CrewAI Flow/Crew construction and execution, 40 adversarial attacks, five chaos scenarios, recorded-provider cassette replay, sandbox/egress behavior, and mutation testing. See `RED_TEAM_REPORT.md`, `BENCHMARK_RESULTS.md`, and `TECHNICAL_REPORT.md` for evidence and methodology.

FORGE is designed for supervised repository work. Local static analysis cannot prove containment of arbitrary native code, dynamic shell generation, or every possible network library. Optional container isolation, administrator-controlled MCP/provider endpoints, OS permissions, and external review remain part of the deployment boundary. The index's `<300 ms` latency and provider cache-hit target are not claims of measured results from the offline suite. See [security-and-redteam.md](security-and-redteam.md), [workflows-and-verification.md](workflows-and-verification.md), and the repository [report.md](../report.md) for updated evidence and assignment status.
