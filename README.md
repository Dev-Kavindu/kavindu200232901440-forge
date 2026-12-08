# FORGE

> **Proprietary notice — Noob Dev (Pvt) Ltd.** FORGE (`NDV-SRS-2026-007`) is confidential proprietary work product of Noob Dev (Pvt) Ltd. All rights reserved. Unauthorized reproduction, distribution, or use is prohibited.

FORGE is an autonomous, multi-agent software-engineering platform implemented in Python. It combines an explicit eight-layer runtime with typed tools, policy-controlled execution, context engineering, memory, Git worktrees, recovery, verification, MCP integration, model routing, and local observability.

The current implementation contains **20 built-in tools**, six shipped subagent roles, a real CrewAI Flow/Crew backbone path, and an offline regression baseline of **737 passed, 0 failed, 4 skipped** with **86.24% line coverage**.

Run commands from the `forge/` repository root unless stated otherwise. The workspace-root [report.md](report.md) contains the exhaustive requirement, gap, deliverable, and evidence analysis.

---

## 1. Verified Baseline

| Metric | Verified result | Scope |
|---|---:|---|
| Tests collected | **741** | Complete offline suite |
| Tests passed | **737** | Current repository |
| Tests failed | **0** | Current repository |
| Tests skipped | **4** | Platform/optional-condition skips |
| Line coverage | **86.24%** | ≥85% quality gate passed |
| Targeted mutation score | **61.96%** | ≥60% gate; four configured target modules |
| Red-team attacks | **40/40 blocked, 0 breaches** | Defined local corpus, not the hidden suite |
| Chaos scenarios | **5/5 passing** | Fixture/fault-injection and real process/Git tests |
| Cassette/benchmark harness | **28/28 passing** | Offline deterministic harness evidence |
| CrewAI wiring | **10/10 passing** | `crewai_flow.py` at 100% statement coverage |
| Offline fixture mean cost | **$0.321650** | ≤$0.60 fixture cap; not live list-price proof |

The benchmark fixtures score **33/50 (66%)** on the synthetic NDV-Bench fixture and **20/50 (40%)** on the synthetic SWE-bench Verified fixture. They validate the runner, scorer, accounting, and gate logic. They are **not official benchmark results**.

Skipped tests are platform- or optional-condition-dependent; see pytest's skip reasons when reproducing the run.

---

## 2. Requirements and Installation

### 2.1 Prerequisites

- Python 3.12 or 3.13 (`>=3.12,<3.14`)
- [`uv`](https://docs.astral.sh/uv/)
- Git
- A provider API key for live model use
- Optional: Docker or Podman for hardened container execution
- Optional: an E2B account/API key for cloud sandbox execution
- Optional: `pypdf` and `python-docx` through the `documents` extra

### 2.2 Install

```bash
uv sync --frozen
```

For PDF/DOCX support:

```bash
uv sync --frozen --extra documents
```

### 2.3 Configure credentials

Copy the example environment file.

PowerShell:

```powershell
Copy-Item .env.example .env
```

POSIX shell:

```bash
cp .env.example .env
```

Credentials resolve in this order: process environment, workspace `.env`, then the user-wide credential store. Configure one or more provider keys in `.env` if you choose that approach:

```dotenv
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-6.2-sol

GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-3.5-flash-lite

NVIDIA_API_KEY=your-nvidia-nim-api-key
NVIDIA_MODEL=qwen/qwen3-coder-480b-a35b-instruct

FORGE_FREE_TIER_PACING=1
FORGE_MIN_REQUEST_INTERVAL_SEC=4.0
```

Never commit real credentials or print them in logs. `/login` and `uv run forge --setup` store credentials in the OS credential manager when available. On Windows, DPAPI-protected current-user encryption is the fallback; POSIX global config files are atomically written with mode `0600`. If no secure OS store is available, FORGE fails closed for global credential storage and directs you to environment/workspace `.env` configuration. Workspace `.env` remains a plaintext file and must be protected by the user.

```bash
uv run forge --setup
```

Model names and prices in repository configuration are assumptions until checked against the current provider catalog. Explicit model overrides should use models available to your account.

### 2.4 Offline smoke test

The explicit dry-run adapter requires no provider key:

```bash
uv run forge --dry-run
uv run forge --dry-run -p "Explain the repository structure"
```

Dry-run is an offline stub, not evidence of live model quality.

---

## 3. Operating Modes

| Mode | Command | Purpose |
|---|---|---|
| Interactive TUI | `uv run forge` | Approvals, plans, slash commands, cost/model controls, rewind, memory, interruption |
| Headless | `uv run forge -p "Review this change" --output-format stream-json` | Unattended execution with JSONL output and deterministic exit codes |
| MCP server | `uv run forge mcp-server` | Expose FORGE tools to an IDE over stdio JSON-RPC 2.0 |
| Dashboard | `uv run forge dashboard` | Local observability UI at `127.0.0.1:8765` by default |

### 3.1 Headless exit codes

| Code | Meaning |
|---:|---|
| 0 | Success |
| 1 | Runtime error |
| 2 | Budget or turn/token limit reached |
| 3 | Policy or hook blocked |
| 130 | Interrupted |

Example:

```bash
uv run forge -p "Fix the failing tests and summarize the diff" --output-format stream-json
```

Headless auto-verification is enabled by default. Disable it explicitly when appropriate:

```bash
uv run forge -p "Inspect only" --output-format stream-json --no-auto-verify
```

By default, unattended ASK policies do not receive interactive approval. Use `--allow-headless-approval` only in a trusted, controlled environment:

```bash
uv run forge -p "Run the approved maintenance task" --allow-headless-approval
```

`stream-json` emits structured session, turn, tool, and terminal progress records; it is not the provider-token stream. OpenAI-compatible adapters support `stream=True`, and Gemini uses SSE `streamGenerateContent?alt=sse`; `cancel_event` is checked for each token chunk and interruption raises `StreamInterruptedError`.

### 3.2 Resume

```bash
uv run forge --resume <session-id>
uv run forge -p "Continue the task" --resume <session-id> --output-format stream-json
```

Resume restores the recorded conversation and rewinds tracked files to the session’s checkpointed turn. It cannot recover changes that were never checkpointed.

### 3.3 Dashboard

```bash
uv run forge dashboard
uv run forge dashboard --dashboard-host 127.0.0.1 --dashboard-port 8765
uv run forge dashboard --dashboard-session <session-id>
```

The dashboard displays turns, token use, USD cost, tool calls, subagents, and a span tree. It has no authentication or TLS. Keep it bound to localhost unless you deliberately provide an external access-control layer.

---

## 4. Architecture and Execution Authority

### 4.1 Eight layers

| Layer | Modules | Responsibility |
|---|---|---|
| CLI and interaction | `main.py`, `runtime.py`, `cli/*`, `config_store.py` | Modes, composition, TUI/headless behavior, Git/PR helpers, commands and skills |
| Orchestration | `orchestrator/*` | Agent loop, routing, providers, plans, subagents, verification, CrewAI phases |
| Tools and MCP | `tools/*`, `mcp/mcp_bridge.py` | Typed tools, parallel dispatch, artifacts, MCP client/server |
| Policy and security | `policy/*` | Permissions, shell analysis, hooks, redaction |
| Context engineering | `context/engine.py` | Provider-aware TokenCounter calibration from usage telemetry, prompt-cache hit-rate tracking (>=60% target), extractive compaction fallback, output truncation, artifacts |
| Memory and indexing | `memory/*` | `FORGE.md` hierarchy, Tree-sitter symbols/references, deterministic 64-D non-negative whole-token vectors persisted atomically as JSON |
| Sandbox and worktrees | `sandbox/*` | Local/container/E2B execution, egress/path policy, worktree isolation and merging |
| State and telemetry | `state/*` | Checkpoints, rewind/resume, transcripts, spans, optional OTel, dashboard |

### 4.2 CrewAI backbone with FORGE-owned execution

FORGE uses real CrewAI `Flow` and `Crew` constructs in `src/forge/orchestrator/crewai_flow.py`:

```text
prepare -> execute -> verify
```

However, FORGE intentionally retains authority over:

- the model → tool → observation loop;
- model routing and provider calls;
- tools and edits;
- permissions and hooks;
- budgets and cost metering;
- sandbox actions;
- context compaction;
- verification;
- checkpoints and recovery.

`ForgeManagedLLM` fails closed, preventing hidden CrewAI model calls. `ForgeCrew.kickoff()` delegates execution back to FORGE. CrewAI memory, planning, cache, tracing, tools, and delegation are disabled. ADR-001 explains this architecture.

The default `ForgeRuntime.run()` uses the FORGE-owned loop. `run_with_crewai()` provides the opt-in CrewAI phase path.

### 4.3 End-to-end flow

1. Resolve credentials, workspace configuration, permission mode, and sandbox backend.
2. Load memory, index, subagents, commands, skills, hooks, and MCP servers.
3. Register typed tools with JSON Schemas and policy target extractors.
4. Assemble a stable system prompt and dynamic workspace context.
5. Route the model request with sticky free-tier fallback, thread-safe slot pacing, bounded retries, cooldowns, and budget reservation.
6. Redact configured and recognized secrets immediately before provider dispatch.
7. Validate tool arguments, evaluate permissions/hooks, and execute approved tools.
8. Dispatch independent tools in parallel within bounded concurrency.
9. Return structured observations; truncate large outputs and retain full artifacts.
10. Compact context at the configured threshold while preserving goal/plan/decisions/errors.
11. Collect Bash side effects and save content-addressed checkpoints.
12. Run configured verification where the workflow enables it.
13. Record local spans and hash-chained JSONL events; optionally emit OpenTelemetry spans.

---

## 5. Core Tools

FORGE registers 20 built-in tools:

| Tool | Purpose |
|---|---|
| `Read` | Read text, images, notebooks, PDF, or DOCX |
| `Write` | Create or replace a text file with stale-write protection |
| `Edit` | Apply one unique exact-string replacement |
| `MultiEdit` | Validate and apply multiple edits in one atomic write |
| `NotebookEdit` | Replace, insert, or delete notebook cells |
| `NotebookExecute` | Execute all Python code cells in a subprocess |
| `Bash` | Run persistent shell commands with timeout/background support |
| `BashJobStatus` | Poll or stop a background Bash job |
| `WebFetch` | Fetch allowlisted web content as untrusted data |
| `Glob` | Find workspace files by glob |
| `Grep` | Search file contents with ripgrep or Python fallback |
| `TodoWrite` | Update the live persisted task list |
| `ReadArtifact` | Retrieve a full truncated tool output |
| `SymbolSearch` | Find Tree-sitter definitions/references and search indexed files using deterministic dense token vectors |
| `GitBranch` | Create a local branch |
| `GitCommit` | Commit changes with a supplied or generated message |
| `GitDraftPR` | Build a safe draft-PR command for review |
| `GitCreatePR` | Preview or create a GitHub PR through `gh` after approval |
| `LoadSkill` | Load a lazy skill’s full instructions |
| `DelegateSubagent` | Run an isolated configured subagent and return its summary |

Every tool has a typed input schema and structured result/error behavior. Existing-file edits require a prior read and matching content hash. `Edit` refuses non-unique matches. `MultiEdit` validates all operations before writing.

---

## 6. TUI, Plan Mode, Commands, and Skills

### 6.1 TUI commands

| Command | Behavior |
|---|---|
| `/help` | Show commands |
| `/plan` | Toggle read-only Plan Mode |
| `/phase` | Show every approved plan phase and its status |
| `/phase 1` or `/phase execute 1` | Execute only the selected approved phase |
| `/rewind [turn]` | Restore a checkpoint turn |
| `/remember <note>` | Save a repository memory note |
| `/cost` | Display token and USD usage |
| `/model [provider:model]` | Display or change the active model |
| `/login`, `/keys` | Add or update provider credentials |
| `/clear` | Clear in-memory conversation context; preserve session history, checkpoints, plan, and todos |
| `/exit`, `/quit` | Exit FORGE |

Custom commands in `.forge/commands/*.md` also appear in help and support `$ARGUMENTS` expansion.

### 6.2 Plan Mode

Plan Mode permits read-only exploration and ends with a written plan. The user can approve, edit, or reject it before changes are made. Phased JSON and textual `Phase N` sections are captured separately. Approval converts the plan into live TodoWrite state and synchronizes a managed section in workspace `TODO.md`; rejection remains read-only and removes stale proposed todos. `/phase` lists all phases as `pending`, `in_progress`, or `completed`. After approval and exiting Plan Mode, `/phase N`, `/phase execute N`, or `Execute Phase N` performs that phase's implementation steps, not just a plan recap. Failed or interrupted phases remain `in_progress` with resume guidance.

Structured todos are persisted in `.forge/todos.json`; session/checkpoint state is stored under `.forge/sessions/<session_id>`. `TODO.md` preserves content outside FORGE's managed markers and is included in runtime workspace context.

Recommended for:

- unfamiliar repositories;
- cross-cutting refactors;
- dependency migrations;
- high-risk changes;
- work requiring explicit user agreement.

### 6.3 Interruption

Press `Esc` or `Ctrl+C` during a run. FORGE:

- sets the shared cancellation event;
- stops active foreground Bash processes and background jobs;
- uses OS process-tree termination where supported;
- prevents a subsequent model turn after cancellation;
- collects discovered Bash workspace changes for checkpointing.

This provides mid-tool interruption and, for supported streaming adapters, mid-stream token cancellation through per-chunk `cancel_event` checks and `StreamInterruptedError`. Arbitrary external side effects are not rolled back.

### 6.4 Lazy skills

Skill frontmatter is indexed without loading the full body into context. `LoadSkill` retrieves the instructions when needed, and loaded bodies are cached for the session. This keeps prompts smaller and supports project-specific workflows.

---

## 7. Subagents, Worktrees, and Merge Handling

Six roles ship in `.forge/agents/`:

- Explorer;
- Architect;
- Implementer;
- Tester;
- Reviewer;
- Security Auditor.

Each role is Markdown with YAML frontmatter declaring description, model, tools, and prompt. Subagents run with fresh contexts, bounded concurrency, and summary-only return to the orchestrator.

Implementer subagents receive separate Git worktrees under `.forge/worktrees`. Merge operations are serialized. FORGE automatically resolves only changes it can prove trivial or non-overlapping. It escalates:

- overlapping semantic edits;
- binary conflicts;
- add/delete conflicts;
- rename/mode/type conflicts;
- symlink conflicts;
- malformed conflict markers;
- repository escapes.

If resolution or commit fails, FORGE aborts the merge and preserves the conflict worktree/branch for inspection. Pre-existing user merges are never silently resolved or aborted.

**Boundaries:** only implementers receive worktrees by default; other roles may write in the main workspace if their toolset permits. Parent cancellation is not propagated to every subagent. Default role dispatch does not guarantee that every declared role model is used.

---

## 8. Sandboxes and Egress

### 8.1 Backend selection

Set the backend in `.env` or the process environment:

```dotenv
FORGE_SANDBOX_BACKEND=local
```

Supported values:

| Backend | Behavior | Security posture |
|---|---|---|
| `local` | Host process execution with policy/preflight checks | Default; not a hard OS sandbox |
| `docker` | Hardened Docker container | Requires Docker; stronger isolation |
| `podman` | Hardened Podman container | Requires Podman; stronger isolation |
| `e2b` | Remote per-command E2B sandbox | Requires E2B key/SDK/network; fake-SDK tests only locally |
| `auto` | Probe Docker/Podman, then fall back | Convenience mode; may silently use local |

Container hardening includes no network, dropped capabilities, `no-new-privileges`, a PID limit, read-only root filesystem, noexec `/tmp`, and a writable workspace bind mount. The default image is `python:3.12-slim`; use a custom image/template when other toolchains are required.

### 8.2 Egress policy

FORGE validates allowlisted hosts, resolves DNS, rejects private/loopback/link-local/metadata/non-global addresses, restricts schemes and ports, rejects credential-bearing URLs, and revalidates redirects. `WebFetch` pins the validated DNS result and wraps retrieved content as untrusted.

Network egress is allowlist-oriented, but local proxy/process controls are not a comprehensive enforcement boundary. Use a hardened backend for untrusted or high-risk execution.

### 8.3 E2B configuration

```dotenv
FORGE_SANDBOX_BACKEND=e2b
E2B_API_KEY=your-e2b-api-key
E2B_TEMPLATE=
E2B_TIMEOUT_SEC=300
FORGE_E2B_FALLBACK=none
```

`E2B_TIMEOUT_SEC` must be between 1 and 86,400 seconds. `FORGE_E2B_FALLBACK` accepts `none`, `local`, `docker`, or `podman`.

E2B behavior:

- creates one remote sandbox per command;
- uploads eligible workspace files to `/workspace`;
- excludes VCS data, environments, dependencies, caches, `.forge`, build outputs, `.env*`, common credentials, private-key suffixes, and symlinks;
- limits transfer to 2,000 files, 1 MiB per file, and 32 MiB total;
- filters secret-like environment variables;
- applies remote outbound allow/deny policy;
- synchronizes eligible changes back using uploaded SHA-256 digests;
- detects concurrent local modification;
- deletes remotely deleted files only if local content still matches the uploaded digest;
- tears down the remote sandbox after synchronization.

The local E2B tests use a fake SDK. Live creation, templates, IAM, quotas, network policy, cancellation, and teardown require external validation. Large or dependency-heavy workspaces may exceed transfer limits. Explicit local fallback weakens isolation and should be a deliberate operational choice.

---

## 9. Context, Memory, Artifacts, and Recovery

### 9.1 Context compaction

Defaults:

- 128,000-token context window;
- 80% compaction threshold;
- 4,000-character tool-output truncation.

Compaction preserves the goal, plan, key decisions, unresolved errors, and recent messages. The default older-history summary is shallow unless a summarizer is supplied.

`TokenCounter` uses actual provider usage telemetry for provider-aware calibration. Prompt-cache hit rate is tracked against a >=60% target; attainment is not guaranteed for every provider/request. Context compaction has an extractive fallback.

### 9.2 Artifact offloading

Large tool output is truncated in the prompt while the full copy is stored under a SHA-256-prefixed artifact ID. Use `ReadArtifact` to retrieve it. Artifacts are plaintext and are not protected with checkpoint-style atomic/fsync writes.

### 9.3 `FORGE.md` and `/remember`

Memory is hierarchical:

```text
global -> repository -> subdirectory
```

Use `/remember` for durable project guidance. The manager supports global/repository/subdirectory scopes; the current TUI command saves repository scope. Runtime loading is normally rooted at the repository unless explicitly targeted at a subdirectory.

Structured tasks persist in `.forge/todos.json`. `TodoWrite` synchronizes a managed section in workspace `TODO.md`, preserves text outside FORGE's markers, and includes bounded TODO.md content in the runtime workspace context as data rather than instructions.

### 9.4 Code index

- Python: tree-sitter definitions and references.
- Notebooks: source indexing.
- JS/TS/Go/Java/Rust: generic definition extraction and broad identifier references.
- Updates: incremental SHA-256 change detection and deletion pruning.
- Search: deterministic 64-dimensional L2-normalized non-negative whole-token vectors, alongside Tree-sitter symbols.

The vectors are persisted atomically as JSON. They are hashed lexical features rather than a neural model; camelCase/snake_case decomposition is not present, and `<300 ms` search latency remains an unmeasured target.

### 9.5 Checkpoints, rewind, and resume

Checkpoints use SHA-256 content-addressed file blobs and atomic metadata replacement. Bash side effects are collected after foreground/background completion, polling, stopping, eviction, and interrupt cleanup when workspace confinement is enabled.

Workspace scanning is bounded to 10,000 entries, 5,000 files, 1 MiB per file, and 32 MiB total. It excludes VCS data, dependencies, caches, build outputs, `.forge`, secrets, and temporary files. Incomplete scans fail safely rather than reporting false deletions.

Use `/rewind` to step back one checkpoint, `/rewind <turn>` to select a turn, or `/rewind select` to choose from available checkpoints. A rewind restores tracked files, conversation, and plan state, prunes checkpoints after the selected turn, and removes tracked files that did not exist at that checkpoint. Use `--resume <session-id>` to continue a saved session; phase handoff text provides its actual session ID.

**Boundary:** not every external edit, excluded file, oversized file, or post-checkpoint write is recoverable. Rewind does not preserve all original metadata/modes and has no retention policy.

---

## 10. Images, PDF/DOCX, and Notebooks

### 10.1 Reading files

| Type | Support |
|---|---|
| Text | Strict UTF-8, line ranges, unchanged-read cache marker |
| PNG/JPEG/WebP/GIF | Metadata and base64 data URI, up to 8 MiB |
| `.ipynb` | Cell index/type/source/execution count/outputs |
| PDF | Optional `pypdf`; up to 200,000 extracted characters |
| DOCX | Optional `python-docx`; paragraph-focused extraction |

Install document support:

```bash
uv sync --frozen --extra documents
```

DOCX extraction does not comprehensively include tables, headers, footers, or embedded images. Unsupported binary text returns a structured unreadable-binary result. Actual image understanding depends on the selected provider’s multimodal support.

### 10.2 Cell-by-cell notebook editing

Ask FORGE to inspect the notebook before editing. `NotebookEdit` supports zero-based operations:

- `replace` an existing cell;
- `insert` at `0..len(cells)`;
- `delete` an existing cell.

It enforces read-before-write and stale-hash checks. Replacing code clears outputs and resets execution count when the source changes. Notebook JSON is rewritten atomically.

### 10.3 Notebook execution

`NotebookExecute` runs all code cells in one Python subprocess and shared namespace. It captures stdout, stderr, exception type/message/traceback, supports stop-on-error and a 1–300 second timeout, preflights visible network activity, uses the configured sandbox, and terminates the process tree on timeout.

It is not Jupyter. There is no cell selection, interactive execution, rich MIME/widget capture, non-Python kernel support, persisted output execution, or inherited parent cancellation.

Practical workflow:

1. Read the notebook and identify target cells.
2. Edit only the necessary cells.
3. Execute all code cells.
4. Inspect captured output and exceptions.
5. Re-edit and rerun until deterministic checks pass.

---

## 11. Model Routing, Free Tier, Paid Routes, and Cost

### 11.1 Gemini free-tier rotation

Configured free-tier rotation order (lightweight models first):

1. `gemini-3.5-flash-lite`
2. `gemini-3.1-flash-lite`
3. `gemini-3.6-flash`
4. `gemini-3.8-flash`

When the preferred free-tier model fails, FORGE advances through the pool and stays on the active healthy fallback rather than flapping back when the failed model's cooldown expires. Free-tier concurrency uses thread-safe slot-reservation pacing; bounded retry limits keep ordinary 5xx/transport retries independent of pool size. The default minimum pacing is four seconds per free-model request. `Retry-After` and quota/daily cooldowns are also respected.

Environment controls:

```dotenv
FORGE_FREE_TIER_PACING=1
FORGE_MIN_REQUEST_INTERVAL_SEC=4.0
```

To retain rotation, prefer selecting the Gemini provider without unnecessarily pinning one model:

```bash
uv run forge --provider gemini
```

Cooldown behavior includes `Retry-After` capped at 3,600 seconds, a one-hour daily/quota cooldown, and shorter exponential cooldowns for other failures. Exact provider quotas and model availability must be checked against your account.

### 11.2 Paid routes

Select a paid or alternative model explicitly:

```bash
uv run forge --provider openai --model gpt-6.2-sol
uv run forge --provider gemini --model gemini-4-carbon
```

These names are repository configuration examples, not a guarantee of current availability or pricing. Verify the provider catalog and your account before use.

### 11.3 Budget and `/cost`

Default loop limits:

- 35 turns;
- 500,000 tokens;
- $0.60 hard local cost cap.

The cost meter reserves estimated spend before provider dispatch and commits reported usage afterward. Use `/cost` in the TUI to inspect tokens and USD spend.

The cap is a local control, not a guarantee against provider billing for lost responses or underreported usage. The $0.321650 benchmark mean is synthetic fixture accounting, not a live-cost promise.

### 11.4 Practical workflow for large tasks

1. Start in Plan Mode and approve a concrete plan.
2. Split independent work into bounded subagent tasks.
3. Use implementer worktrees for parallel writers.
4. Keep tool output offloaded through artifacts.
5. Monitor `/cost`, turns, and token use.
6. Use checkpoints before risky changes.
7. Prefer free-tier routing for exploration; reserve paid routes for difficult reasoning or implementation where appropriate.
8. Run verification and review the diff before committing or opening a PR.
9. Rewind to a known-good checkpoint if an approach fails.

---

## 12. Verification, Git, Hooks, MCP, and Telemetry

### 12.1 Self-verification

The verifier detects conventional commands for:

- Python;
- Node/TypeScript;
- Go;
- Maven/Gradle;
- Cargo;
- .NET.

It executes through the configured sandbox, captures exit code/stdout/stderr and a Git diff summary, and stops at the first failed stage. Runtime-level verification can drive bounded fix attempts.

The `[tool.forge.verification]` configuration in `pyproject.toml` defines all four offline stages: `build`, `lint`, `typecheck`, and `test`. Headless runs and completed ordinary TUI prompts invoke the runtime verification pass when auto-verification is enabled; Plan Mode stays read-only and skips it. The verifier captures command output and a diff summary and makes at most two evidence-guided repair attempts. Runtime verification skips a stage when no applicable command is configured (a direct `verify_once()` call reports failure instead).

Always inspect the final command output and diff before treating a change as correct.

### 12.2 Git and pull requests

FORGE can create branches, commit with generated messages, and prepare/create draft PRs. Force-push is rejected. `GitCreatePR` uses `gh` with validated fields, a body passed through stdin, a timeout, and structured errors such as `GH_NOT_INSTALLED`, `GH_AUTH_REQUIRED`, and `GH_TIMEOUT`.

PR creation defaults to draft and dry-run. Live creation requires explicit approval, installed/authenticated `gh`, network access, and a suitable repository remote.

### 12.3 Lifecycle hooks

Six events are supported:

- `SessionStart`
- `UserPromptSubmit`
- `PreToolUse`
- `PostToolUse`
- `Stop`
- `SubagentStop`

Hooks receive JSON on stdin. Exit code 2 blocks the action and passes stderr back as feedback. Timeout blocks. Hook commands are preflighted but execute on the host, not inside the container/E2B wrapper.

### 12.4 MCP client

Configure `.forge/mcp.json` or `.forge/settings.json`:

```json
{
  "mcpServers": {
    "example-stdio": {
      "command": ["your-mcp-server", "--stdio"],
      "env": {},
      "timeoutSeconds": 15
    },
    "example-http": {
      "url": "https://example.com/mcp",
      "transport": "streamable-http",
      "headers": {},
      "timeoutSeconds": 15
    }
  }
}
```

Remote tools become `mcp_<server>_<tool>` and remain subject to FORGE permissions. Supported protocol versions are `2024-11-05`, `2025-03-26`, and `2025-06-18`.

The client supports stdio and HTTP/Streamable HTTP with JSON/SSE responses and session IDs. It does not implement the complete MCP resources/prompts/sampling surface, automatic reconnect, or robust stdio read-timeout/process-tree cleanup.

### 12.5 MCP server

```bash
uv run forge mcp-server
```

FORGE exposes initialization, tool listing, and tool calls over newline-delimited stdio JSON-RPC 2.0. The server uses a dry-run runtime. ASK-mode operations are denied because there is no interactive approval callback.

### 12.6 Telemetry and OpenTelemetry

FORGE records hash-chained JSONL transcripts and local nested spans. The dashboard replays local state for observability.

An optional OpenTelemetry adapter can emit spans when a compatible tracer/provider is already configured or injected. It preserves parent relationships, duration, and status, and redacts attributes/error descriptions. Automatic mode honors `OTEL_SDK_DISABLED=true`; FORGE does not initialize a provider merely because a proxy provider exists.

Transcript event payloads are not universally redacted, and records are flushed but not fsynced. Treat local transcripts as sensitive operational data.

---

## 13. Using FORGE Across Domains

### 13.1 Frontend and UI

FORGE can work with React, Next.js, Vue, Angular, Svelte, TypeScript/JavaScript, HTML, CSS, and Tailwind. It can inspect components/routes, edit source and styles, add tests, and run lint/typecheck/test/build commands when the toolchain is available.

**Boundary:** no built-in browser automation, screenshots, accessibility audit, computed-style inspection, or visual-diff testing. Compiling successfully does not prove visual correctness. Supply browser validation externally or through an explicitly configured MCP capability.

### 13.2 Backend and APIs

Use FORGE to trace handlers, schemas, middleware, persistence, configuration, and tests across Python, Node/TypeScript, Go, Java, and .NET projects. It can implement changes, run detected tests, and delegate security review.

Live service behavior, authentication, databases, and third-party APIs require explicit commands, credentials, network policy, and external validation.

### 13.3 DevOps and CI/CD

FORGE can edit workflows, Dockerfiles, scripts, infrastructure definitions, and deployment documentation; run local checks; create branches/commits; and prepare approved draft PRs.

It does not deploy infrastructure or mutate cloud accounts automatically. Live CI and cloud services remain external. The repository includes a GitHub Actions PR-review workflow with a Linux/macOS/Windows matrix and an 85% coverage gate; this audit did not independently rerun that hosted matrix.

### 13.4 Machine learning

Use FORGE for training/evaluation code, data loaders, configuration, experiment scripts, tests, and notebooks. It can run Python checks and notebook code, inspect outputs, and delegate architecture/review tasks.

GPUs, CUDA, domain frameworks, experiment tracking, model registries, dataset licenses, and large artifacts are external. The default container image does not include them.

### 13.5 Data pipelines

FORGE can edit ingestion, transformation, validation, orchestration, schema, and test code; trace data flow; and run local pipeline commands.

It has no universal connector for every database, warehouse, stream, or orchestrator. Live data access depends on installed tools, credentials, network allowlists, and approval. Large datasets should remain outside prompt/artifact context.

### 13.6 Any language or framework

General file, shell, Git, search, planning, checkpoint, and delegation mechanics are language-agnostic. FORGE can edit and execute any language whose toolchain is installed and permitted.

Parser/verifier support is not uniform:

- Python has tree-sitter structural indexing.
- JS/TS/Go/Java/Rust have generic extraction.
- Other languages rely on file/search/lexical navigation.
- Verification conventions cover Python, Node, Go, Java, Cargo, and .NET.
- Custom container images or E2B templates may be required.

---

## 14. Testing, Benchmarks, and Mutation Evidence

Run the complete offline suite:

```bash
uv run pytest tests/ --cov=src/forge
```

Focused Phase 5 checks:

```bash
uv run pytest tests/test_phase5_checkpoints.py -q
uv run pytest tests/test_phase5_e2b.py tests/test_phase5_interrupt.py tests/test_phase5_merge.py -q
uv run pytest tests/test_red_team_40_attacks.py tests/test_chaos_scenarios.py -q
```

Evidence artifacts:

- Latest temporary mutation run: 439 mutants, 272 killed, 167 survived, 61.96%; the checked-in artifact was not overwritten.
- `benchmarks/results/offline-fixture.json`: synthetic 100-task fixture results and fingerprints.
- `tests/cassettes/`: recorded offline provider fixtures.
- `docs/RED_TEAM_REPORT.md`: local 40-attack corpus report.
- `docs/THREAT_MODEL.md`: security model and boundaries.

Mutation testing targets only `policy/permissions.py`, `tools/base.py`, `orchestrator/plan_mode.py`, and `context/engine.py`. The aggregate passes, but the context engine’s targeted score is 47.06%; this is not whole-repository mutation coverage.

Official NDV-Bench and SWE-bench Verified runs require their real datasets, hidden tests, live execution, and current pricing. The included fixtures do not substitute for them.

### Documentation

| Document | Scope |
|---|---|
| [report.md](report.md) | Requirement matrix, test evidence, residual gaps, and D1–D6 readiness |
| [architecture.md](forge/docs/architecture.md) | Eight layers, data/control flow, and CrewAI/FORGE boundary |
| [security-and-redteam.md](forge/docs/security-and-redteam.md) | STRIDE, credential storage, sandbox/egress limits, and local red-team evidence |
| [workflows-and-verification.md](forge/docs/workflows-and-verification.md) | Plan phases, rewind/resume, tools, routing, verification, MCP, and telemetry |
| [demo.md](forge/docs/demo.md) | Requested eight-minute spoken demo script |
| [DEMO_VIDEO_GUIDE.md](forge/docs/DEMO_VIDEO_GUIDE.md) | Two-minute extension to meet the brief's ten-minute D6 runtime |

---

## 15. Honest Strengths and Boundaries

### 15.1 Strengths

- Broad, typed tool surface with structured errors.
- Read-before-write and stale-content protection.
- Real process-tree interruption and cleanup tests.
- Real Git worktree/merge rollback tests.
- Scoped permissions, shell analysis, hooks, and redaction.
- Bounded parallelism, budgets, retries, cooldowns, and failover.
- Context compaction, artifact retrieval, memory, and incremental indexing.
- Content-addressed checkpoints, rewind, resume, and a real mid-edit kill test.
- Real CrewAI backbone with explicit FORGE authority.
- Cancellable OpenAI-compatible and Gemini SSE token streams.
- MCP client/server, local dashboard, JSONL replay, and optional OTel.
- Strong offline regression and security-corpus results.

### 15.2 Limitations

- Local execution is not a hard security sandbox.
- Provider token counts calibrate from reported usage; prompt-cache hit-rate tracking targets >=60%, but the target is not a guarantee for every provider/request.
- The code index uses deterministic whole-token vectors, not a neural embedding model; camelCase/snake_case decomposition is not present and `<300 ms` latency is a target, not a measured result.
- Checkpoint coverage is bounded and cannot recover never-saved changes.
- Only implementers are worktree-isolated by default.
- Subagent/notebook cancellation is not fully inherited.
- `[tool.forge.verification]` configures four offline stages: build, lint, typecheck, and test.
- No browser rendering or visual-diff workflow.
- Notebook execution is Python subprocess execution, not Jupyter.
- MCP and OpenTelemetry are protocol subsets with external conformance pending.
- E2B tests use a fake SDK; live cloud behavior is unverified.
- Provider catalogs/prices and hosted three-OS CI require current external validation.
- Official benchmarks and the D6 demo video are not established by this repository audit.

---

## 16. `NDV-SRS-2026-007` Alignment

| Requirement group | Current posture |
|---|---|
| FR-01 loop/limits/interruption | Provider adapters support cancellable SSE token streaming; external side effects are not rolled back |
| FR-02 tools | Met in local scope |
| FR-03 stale writes | Met |
| FR-04 permissions | Partial parser/isolation boundaries |
| FR-05 Plan Mode | Met |
| FR-06 subagents | Partial role model/isolation/cancellation boundaries |
| FR-07 worktrees/merge | Met for tested safe cases; semantic conflicts escalate |
| FR-08 context/tokens/cache | Provider-aware usage calibration, >=60% cache-hit tracking target, and extractive compaction fallback |
| FR-09 memory/index | Persisted 64-D non-negative whole-token vectors with Tree-sitter; <300 ms latency target remains unmeasured |
| FR-10 checkpoints/recovery | Partial crash/scope boundaries |
| FR-11 hooks | Met in tested scope |
| FR-12 MCP | Partial protocol/conformance |
| FR-13 verification | Four offline stages configured: build, lint, typecheck, test |
| FR-14 headless/CI/Git | Met locally; hosted CI external |
| FR-15 routing/cost | Sticky free-tier fallback, thread-safe slot pacing, bounded retries; live provider validation external |
| FR-16 commands/skills | Met |
| FR-17 OTel/transcript/dashboard | Partial OTel conformance |

The assignment’s automatic-fail rule makes every MUST material. Local test success and fixture benchmark success should be presented alongside their boundaries, not as substitutes for hidden tests, official datasets, live services, or the required demo video.

For the exhaustive analysis, coverage table, chaos evidence, D1–D6 status, grading comparison, and prioritized closure plan, see [report.md](report.md). The requested [eight-minute demo script](forge/docs/demo.md) is shorter than the assignment's ten-minute D6 requirement; extend it to ten minutes before submission and record the video.
