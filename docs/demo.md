# FORGE Eight-Minute Demo Script

> **Timing note:** This is the requested approximately eight-minute spoken script. The assignment's D6 deliverable requires a ten-minute demo video, so this script alone is two minutes short of the formal requirement. Add a two-minute live walkthrough and record the video before submission. No video is included here.

> **Recording safety:** Use a disposable repository and a dry-run or preconfigured demo account. Never display `.env`, API keys, tokens, private config, or real user paths. Replace `<SESSION_ID>` and `<FORGE_PID>` only with values visible in the isolated demo session.

## [00:00] Introduction and architecture

**[SHOW: FORGE title slide, then the eight-layer diagram in `docs/architecture.md`. Keep provider credentials and personal paths off screen.]**

**[RUN: `uv run forge --help`]**

**Narration:**  
Hello, and welcome to this demonstration of FORGE, project specification NDV-SRS-2026-007. FORGE is a Python command-line software-engineering agent designed to explore a repository, make scoped changes, verify them, and preserve evidence about its work. Its architecture has eight layers: the CLI and interaction surface; orchestration; typed tools and MCP; policy and security; context engineering; memory and code indexing; sandbox and worktree isolation; and durable state with telemetry. The runtime composes these layers rather than hiding them behind one opaque agent. CrewAI Flow and Crew provide a real prepare, execute, and verify orchestration backbone. FORGE deliberately owns the actual model calls, edit engine, permission checks, shell analysis, compaction, budgets, and checkpoints. This boundary is documented in seven architecture decision records. 
That separation lets the orchestration framework coordinate work while the repository retains direct control over side effects. I will distinguish what is verified locally from what still needs live deployment or examiner evidence.

## [01:00] TUI, planning, phases, and stale-write protection

**[RUN: `uv run forge`]**  
**[TYPE: `/plan`, then ask for a small two-phase change in the disposable repository.]**  
**[SHOW: separate phase titles, approve/edit/reject controls, and the TodoWrite list. After approval, show `/phase` and execute `/phase 1`.]**  
**[CHECK: In a second editor, change a file already read by FORGE; show the stale-write refusal instead of overwriting the newer content.]**

**Narration:**  
I start with Plan Mode, which is read-only. Here the model has proposed two phases; FORGE captures them as separate units instead of flattening them into one generic task. I can approve the plan, edit it, or reject it. Approval creates persistent todos, and the phase table reports pending, in-progress, or completed status. I will run only Phase One. FORGE now performs that phase’s implementation steps with workspace tools, rather than merely repeating the plan. Before the edit, I will make a competing change in the editor. The file tool checks the hash observed during its earlier read and refuses to replace content that has changed. That stale-write protection protects the developer’s newer work and asks the agent to read the current file before trying again.

## [02:00] Permissions, shell AST, hooks, and secret redaction

**[SHOW: a sanitized demo permission rule and hook configuration; do not display user settings or `.env`.]**  
**[RUN: `uv run pytest tests/test_phase2_safety.py tests/test_red_team_40_attacks.py -q`]**  
**[CHECK: Show a denied shell redirect and an exit-code-2 hook block, then show that provider-bound messages are redacted.]**

**Narration:**  
Next is the policy boundary. FORGE supports ask, accept-edits, plan, and bypass modes, with user, project, and local rules. Deny rules take precedence. Shell safety is not a short list of suspicious words: on POSIX, the parser examines command chains, pipes, substitutions, wrappers, and redirect destinations so a hidden second command is not ignored. Lifecycle hooks cover session start, prompt submission, before and after tools, stop, and subagent stop. A hook can block with exit code two, and a timeout also blocks. Before a model provider receives messages, FORGE recursively redacts configured secrets and common credential patterns. Global login credentials use the operating-system store, with current-user DPAPI encryption as a Windows fallback. A workspace `.env` remains plaintext, so I never open it or include it in this recording.

## [03:00] Subagents, worktrees, context, and index

**[SHOW: names only from `.forge/agents/`; do not open credential-bearing configuration.]**  
**[TYPE: Ask FORGE to delegate two independent implementation tasks.]**  
**[RUN: `git worktree list`]**  
**[TYPE: `/remember Keep public API behavior backward compatible` and request a `SymbolSearch` for a known symbol.]**

**Narration:**  
FORGE ships six role definitions: Explorer, Architect, Implementer, Tester, Reviewer, and Security Auditor. Implementer roles can use separate Git worktrees, reducing write collisions between parallel contributors. FORGE merges clean changes serially and preserves a conflicted worktree for inspection when it cannot prove the merge is safe. Context management calibrates provider-aware token counts from actual usage telemetry, tracks prompt-cache hit rate against a 60 percent target, preserves goal/plan/decisions/unresolved errors during compaction, and provides an extractive fallback. Large tool outputs can be stored as artifacts and retrieved only when needed. The memory system loads hierarchical FORGE instructions, and `/remember` records reusable repository guidance. The code index combines Tree-sitter symbols and references with deterministic 64-dimensional L2-normalized non-negative whole-token vectors persisted atomically as JSON; it does not currently decompose camelCase/snake_case identifiers. The `<300 ms` search latency is a target, not a measured guarantee; these hashed token vectors are not a neural embedding model.

## [04:00] Checkpoints, rewind, crash recovery, and verification

**[SHOW: checkpoint status in the disposable session.]**  
**[TYPE: `/rewind`, then show `/rewind select` and `/phase` state.]**  
**[RUN in a disposable Linux demo only: `kill -9 <FORGE_PID>`; then `uv run forge --resume <SESSION_ID>`.]**  
**[RUN: `uv run pytest tests/test_chaos_scenarios.py tests/test_checkpoints.py -q`]**

**Narration:**  
 FORGE stores content-addressed snapshots and atomically replaces checkpoint metadata. Running `/rewind` steps back once; an explicit turn or the selection view can target an earlier point. A rewind restores tracked files and conversation and plan state, then prunes checkpoints from later turns so stale future history cannot reappear. This demo uses a disposable workspace for the crash test. I terminate the isolated process, then resume with the session ID shown by FORGE. Recovery is limited to the last durable checkpoint and tracked files; arbitrary shell side effects cannot be promised back. After implementation, the shared verifier runs configured project checks, records output and a diff summary, and may make up to two evidence-guided repair attempts. TUI Plan Mode stays read-only and does not run that verification pass. Here the test command exercises checkpoint and real process-failure scenarios without risking a user repository.

## [05:00] Headless mode, routing, cost, and extensibility

**[RUN: `uv run forge -p "Summarize this disposable repository" --output-format stream-json`]**  
**[SHOW: the session-start/result records, `/model`, `/cost`, and the four Gemini candidate names.]**  
**[SHOW: a sanitized `.forge/commands/` filename and lazy skill metadata; do not print secrets.]**

**Narration:**  
FORGE also supports unattended execution. This headless command accepts a prompt and emits structured JSON lines for session, turn, tool, and final progress; that progress stream is separate from provider token streaming. OpenAI-compatible adapters support `stream=True`, while Gemini uses SSE `streamGenerateContent?alt=sse`; each token chunk checks `cancel_event` and raises `StreamInterruptedError` for safe mid-stream interruption. The model router follows the Gemini free-tier fallback order and stays on a healthy active fallback after a failed preferred model's cooldown expires. Thread-safe slot reservations pace free-tier requests, while ordinary 5xx and transport retries remain independently bounded. NVIDIA NIM uses a separate model rotation. The cost panel shows local token and dollar estimates, bounded by configured limits; these numbers are not a guarantee of the eventual provider invoice. Custom slash commands expand their arguments, while lazy skills load their full instructions only when requested. This keeps reusable workflows available without placing every skill’s text into every prompt.

## [06:00] Observability and local evidence

**[RUN: `uv run forge dashboard`]**  
**[SHOW: `http://127.0.0.1:8765/`, span summaries, duration, model/provider, tokens, and error/balancer events.]**  
**[CHECK: Keep dashboard bound to localhost; do not expose session payloads publicly.]**

**Narration:**  
 It displays session state, token and cost totals, tool calls, subagents, and spans. Span payloads remain collapsed until opened, and each span can copy its JSON. Model-call spans surface the resolved provider and model with input and output tokens when those values exist. Durations use recorded timestamps rather than a hardcoded zero. The quick filters make it easier to isolate errors or balancer and pacing events. FORGE also writes a hash-chained local JSONL transcript for replay and integrity checking. An optional OpenTelemetry bridge can use a host-supplied tracer; automatic SDK setup and live collector conformance are not claimed. The dashboard has no authentication or TLS, so it belongs on localhost. These are engineering diagnostics, and transcript or artifact files may contain sensitive operational data even when provider-bound messages are redacted.

## [07:00] Results, limitations, and close

**[RUN: `uv run pytest tests/ --cov=src/forge --cov-report=term:skip-covered --cov-fail-under=85`]**
**[SHOW: `report.md`, `docs/architecture.md`, `docs/security-and-redteam.md`, and `docs/workflows-and-verification.md`.]**  
**[CHECK: State clearly that the local suite is evidence, not official benchmark or hidden red-team results.]**

**Narration:**  
The latest offline regression run completed with 737 tests passing, four skips, no failures, and 86.24 percent line coverage, exceeding the 85 percent requirement. The targeted regression suite passed 102 tests. The configured offline verification pipeline has build, lint, typecheck, and test stages. The local red-team corpus contains 40 cases, and the chaos tests exercise five recovery scenarios. Synthetic benchmark fixtures validate scoring and accounting, but they are not official NDV-Bench or SWE-bench results. External evidence is still needed for official benchmark runs, hidden attacks, live provider behavior, full platform validation, and measured performance targets. The documentation records those limitations instead of claiming universal compliance. One final point about timing: this script is intentionally about eight minutes because that was the requested script length. The assignment brief calls for a ten-minute D6 video, so I will add a two-minute focused test or feature walkthrough before the final recording. Thank you for watching this overview of FORGE’s architecture, safeguards, recovery, and verification workflow.

## [08:00] End

**[SHOW: FORGE title card and the repository `report.md` link. Stop recording.]**
