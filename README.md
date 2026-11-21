# FORGE

[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)](https://www.python.org/)
[![Package Manager: uv](https://img.shields.io/badge/package%20manager-uv-purple.svg)](https://docs.astral.sh/uv/)
[![Tests](https://img.shields.io/badge/tests-131%20passed-brightgreen.svg)](#testing-and-quality-gates)
[![Coverage](https://img.shields.io/badge/coverage-88%25-brightgreen.svg)](#testing-and-quality-gates)
[![Architecture](https://img.shields.io/badge/architecture-8--layer-orange.svg)](#8-layer-architecture)
[![Status](https://img.shields.io/badge/status-production--hardening-blue.svg)](#known-boundaries)

**FORGE is an autonomous, security-hardened software engineering agent platform implemented in pure Python.** It replaces high-level agent-framework orchestration with a purpose-built 8-layer runtime that makes model calls, tool dispatch, policy decisions, context handling, memory, isolation, recovery, and observability explicit.

FORGE can inspect repositories, plan changes, invoke typed tools, execute policy-gated shell/file operations, run subagents in isolated Git worktrees, verify changes, create crash-safe checkpoints, resume sessions, expose tools through MCP, and emit replayable JSONL telemetry.

---

## Key Capabilities

### Orchestration and Multi-Agent Execution

- **Bounded `AgenticLoop`**: model → tool call → observation turns with configurable turn, token, and USD limits.
- **Parallel tool dispatch**: concurrent tool execution with cancellation and structured `ToolResult` responses.
- **User interruption**: cancel events stop model/tool execution and terminate Bash work tracked by the loop.
- **Plan mode**: read-only exploration followed by `approve`, `edit`, or `reject`, with approved plans converted to live todos.
- **Six specialized subagents**: `explorer`, `architect`, `implementer`, `tester`, `reviewer`, and `security_auditor` are defined in [`.forge/agents/`](.forge/agents/).
- **Multi-provider `ModelRouter`**:
  - OpenAI and Gemini HTTP adapters
  - One-provider or multi-provider failover chains
  - Jittered retries and `Retry-After` handling
  - Role-based routing
- **Dynamic model selection**: `--provider`, `--model`, and live `/model` switching without editing `.env`.
- **Gemini free-tier balancer**: per-model cooldowns, ordered rotation across four separate free quotas, RPM pacing, and injectable clock/sleep behavior for offline tests.
- **Thread-safe `CostMeter`**: reserve/commit/rollback accounting prevents concurrent subagent calls from exceeding the hard USD cap.

### Security and Policy

- Scoped permission rules with **`ASK`**, **`ACCEPT_EDITS`**, **`PLAN`**, and container-gated **`BYPASS`** modes.
- **Deny always wins** across combined user/project/local rule scopes.
- Strict canonical workspace-path containment for file tools.
- Tree-sitter Bash AST analysis for chained and nested commands.
- Windows fallback command segmentation for `cmd.exe` and PowerShell-style chains.
- `PreToolUse` and `PostToolUse` lifecycle hooks with exit-code-2 blocking and timeout handling.
- Recursive `SecretRedactor` for nested dict/list payloads, API keys, Bearer tokens, private-key PEM blocks, database URLs, and custom literals.
- Safe Git helpers reject force-push flags and provide branch/commit/draft-PR operations.

### Tools and MCP

- Typed Pydantic tool schemas exported as JSON Schema.
- Atomic file operations:
  - `Read`
  - `Write`
  - `Edit`
  - `MultiEdit`
- Stale-write protection requires a prior read and rejects files changed since the last read.
- Persistent Bash session with retained cwd/environment, timeouts, background jobs, and POSIX/Windows process-tree cleanup.
- `Glob`, ripgrep/Python fallback `Grep`, and persisted `TodoWrite` state.
- MCP server exposing the local registry over newline-delimited JSON-RPC 2.0 stdio.
- MCP client supporting stdio and HTTP, bearer authentication, timeout handling, stderr draining, namespaced tool registration, and JSON-RPC ID validation.

### Context, Memory, and Code Index

- Provider-aware token counting with tiktoken and a character-based fallback.
- 80% context-window compaction threshold.
- Compaction preserves the goal, plan, decisions, unresolved errors, and recent turns.
- Large tool output is truncated and retained as a retrievable artifact.
- Stable static prompt prefixes improve cache reuse.
- Hierarchical `FORGE.md` memory:
  - global
  - repository
  - subdirectory
- `/remember`-style memory writes use locking and atomic replacement.
- Incremental Tree-sitter Python symbol graph plus generic indexing for JavaScript, TypeScript, Go, Java, and Rust.

### Isolation, Recovery, and Observability

- Implementer subagents can run in dedicated Git branches/worktrees.
- Merge operations are serialized by a process-thread lock.
- Text conflicts are detected and conflicted merges are aborted.
- SHA-256 content-addressed checkpoints and atomic file writes support `/rewind`.
- `--resume <session_id>` restores conversation state and tracked file state.
- OpenTelemetry-compatible nested spans capture turn/tool/provider operations.
- JSONL transcripts provide sequence replay and SHA-256 previous-entry hash-chain verification.

### Extensibility and CI/CD

- Explicit runtime composition root in [`src/forge/runtime.py`](src/forge/runtime.py).
- Headless CI mode with `text` or `stream-json` output.
- Deterministic exit codes for success, runtime, budget, policy, and interruption outcomes.
- Custom slash-command Markdown templates and lazy skill metadata/bodies.
- GitHub Actions matrix PR review workflow for Ubuntu and Windows.

---

## 8-Layer Architecture

```text
+-----------------------------------------------------------------------+
| 1. CLI & Interaction                                                  |
| src/forge/cli/, src/forge/main.py                                     |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| 2. Orchestrator                                                       |
| src/forge/orchestrator/                                               |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| 3. Tools & MCP                                                        |
| src/forge/tools/, src/forge/mcp/                                      |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| 4. Policy & Security                                                  |
| src/forge/policy/                                                     |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| 5. Context Engine                                                     |
| src/forge/context/                                                    |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| 6. Memory & Code Index                                                |
| src/forge/memory/                                                     |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| 7. Sandbox & Workspace Isolation                                      |
| src/forge/sandbox/                                                    |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| 8. State, Recovery & Telemetry                                        |
| src/forge/state/                                                      |
+-----------------------------------------------------------------------+
```

| Layer | Responsibility | Module | Requirements |
|---|---|---|---|
| 1. CLI & Interaction | Headless execution, resume, slash commands, skills, safe Git operations | `src/forge/cli/`, `src/forge/main.py` | FR-14, FR-16 |
| 2. Orchestrator | Agent loop, plan mode, subagents, provider routing, verification | `src/forge/orchestrator/` | FR-01, FR-05, FR-06, FR-13, FR-15 |
| 3. Tools & MCP | Typed tools, parallel dispatch, persistent shell, MCP server/client | `src/forge/tools/`, `src/forge/mcp/` | FR-02, FR-03, FR-12 |
| 4. Policy & Security | Permission scopes, Shell-AST, hooks, secret redaction | `src/forge/policy/` | FR-04, FR-11 |
| 5. Context Engine | Token budgets, compaction, artifact storage, prompt cache layout | `src/forge/context/` | FR-08 |
| 6. Memory & Index | Hierarchical memory, symbol graph, incremental indexing | `src/forge/memory/` | FR-09 |
| 7. Sandbox & Isolation | Git worktrees, branches, merge locking, conflict handling | `src/forge/sandbox/` | FR-07 |
| 8. State & Telemetry | Atomic checkpoints, rewind/resume, spans, replayable JSONL | `src/forge/state/` | FR-10, FR-17 |

### Request Flow

1. **Ingress**: prompt, slash command, or headless CI request.
2. **Context assembly**: hierarchical memory plus cache-friendly prompt prefix.
3. **Policy and routing**: recursive redaction, role routing, budget checks, and provider failover.
4. **Tool execution**: permission, shell analysis, approval callback, hooks, and parallel dispatch.
5. **Verification and persistence**: command evidence, checkpoint state, and telemetry recording.

---

## Repository Structure

```text
forge/
├── src/forge/
│   ├── main.py                 # CLI composition entry point
│   ├── runtime.py              # 8-layer composition root
│   ├── cli/                    # Headless, Git, slash commands, skills
│   ├── orchestrator/           # Loop, router, providers, plan, subagents, verifier
│   ├── tools/                  # Files, Bash, search, TodoWrite, registry
│   ├── mcp/                    # JSON-RPC MCP client/server
│   ├── policy/                 # Permissions, Shell-AST, hooks, redaction
│   ├── context/                # Token counting, compaction, artifacts
│   ├── memory/                 # FORGE.md memory and code index
│   ├── sandbox/                # Git worktree isolation
│   └── state/                  # Checkpoints and telemetry
├── .forge/
│   ├── agents/                 # Six specialized subagent definitions
│   └── commands/               # Optional project slash commands
├── tests/                      # 18 offline pytest modules
├── docs/
│   ├── ARCHITECTURE.md
│   ├── ADRs.md
│   └── THREAT_MODEL.md
├── .github/workflows/
│   └── forge-pr-review.yml
├── sandbox/                    # FastAPI + SQLite expense-tracker demo
├── pyproject.toml
├── uv.lock
├── .env.example
└── README.md
```

---

## Quick Start

### Prerequisites

- Python 3.10–3.13
- [`uv`](https://docs.astral.sh/uv/)
- Git

### 1. Clone and enter the repository

```bash
git clone <repository-url>
cd forge
```

### 2. Synchronize dependencies

```bash
uv sync
```

### 3. Configure provider credentials

Copy the placeholder-only template:

```bash
cp .env.example .env
```

Set one or both provider keys in `.env`:

```dotenv
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-6.2-sol

GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-3.8-flash

FORGE_FREE_TIER_PACING=1
FORGE_MIN_REQUEST_INTERVAL_SEC=4.0
```

Do not commit real credentials. `.env` is excluded by repository Git rules.

---

## CLI Usage

### Run a prompt

```bash
uv run forge -p "Inspect the repository and fix the failing tests"
```

### Run explicitly in offline dry-run mode

```bash
uv run forge -p "Test the runtime" --dry-run
```

Dry-run mode uses an explicit stub model. It is intended for local/offline validation and unit-level CLI behavior.

### Stream JSON for headless CI

```bash
uv run forge -p "Review this change for bugs and missing tests" \
  --output-format stream-json
```

### Resume a checkpoint

```bash
uv run forge -p "Continue the implementation" --resume <session_id>
```

### Allow ASK approval in unattended mode

By default, headless `ASK` decisions fail closed:

```bash
uv run forge -p "Apply the proposed fix" \
  --allow-headless-approval
```

Use `--allow-headless-approval` only in a trusted, isolated environment. Permission rules can still deny operations, and `PLAN`/`BYPASS` behavior is governed by `PermissionEngine`.

### Text output

```bash
uv run forge -p "Summarize the repository" --output-format text
```

### Select a provider or model

```bash
uv run forge -p "Implement the migration" --provider openai --model gpt-6.2-sol
uv run forge -p "Review the architecture" --provider gemini --model gemini-3.8-flash
uv run forge -p "Debug the failing test" --model gemini-3.6-flash
```

Provider inference accepts `gpt-*` for OpenAI and `gemini-*` for Gemini. An explicit `--provider` is not required when the model prefix is unambiguous.

### Interactive model switching

With no `-p`/`--prompt`, FORGE opens the interactive TUI:

```bash
uv run forge
```

Inside the TUI:

```text
/model
/model gemini-3.6-flash
/model openai:gpt-6.2-astra
```

`/model` lists active and available provider/model selections. Gemini free-tier models are labeled `[free-tier]`.

### Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Completed successfully |
| `1` | Runtime error |
| `2` | Turn, token, or USD limit reached |
| `3` | Policy blocked |
| `130` | Interrupted by user |

---

## Testing and Quality Gates

Run the complete offline suite:

```bash
uv run pytest --cov=src/forge
```

Generate missing-line detail:

```bash
uv run pytest --cov=src/forge --cov-report=term-missing
```

### Current verified baseline

- **131 tests passed**
- **0 skipped**
- **88% statement coverage**
- **18 test modules**
- **2,774 executable statements**
- **351 missed statements**

Tests do not require live provider network calls.

### Available Models

#### Gemini

| Model | Intended use | Quota label |
|---|---|---|
| `gemini-3.8-flash` | Default free-tier coding and agentic model | `[free-tier]` |
| `gemini-3.6-flash` | Balanced general agentic fallback | `[free-tier]` |
| `gemini-3.5-flash-lite` | Fast high-throughput fallback | `[free-tier]` |
| `gemini-3.1-flash-lite` | Lightweight fallback | `[free-tier]` |
| `gemini-4-hydrogen` | Paid coding and agents | standard |
| `gemini-4-carbon` | Paid flagship reasoning and coding | standard |
| `gemini-4-neon` | Paid frontier complex engineering | standard |
| `gemini-4-argon` | Paid deep-work frontier model | standard |
| `gemini-3.1-pro-preview` | Gemini 3 Pro preview | standard |
| `gemini-3-flash-preview` | Gemini 3 Flash preview | standard |

#### OpenAI

| Model | Intended use |
|---|---|
| `gpt-6.2-sol` | Default coding and agent model |
| `gpt-6.2-astra` | Flagship frontier reasoning and coding |
| `gpt-6.1-terra` | Fast mid-tier reasoning and writing |
| `gpt-6-luna` | Ultra-cheap high-volume model |
| `gpt-6.1-sol` | Previous-generation Sol |
| `gpt-6-sol` | Previous-generation Sol |
| `gpt-6-astra` | Previous-generation Astra |

### Gemini Free-Tier Rotation

FORGE tracks cooldown separately for each of the four free-tier Gemini models. A Gemini HTTP 429 or `RESOURCE_EXHAUSTED` response:

1. Cools down only the model that returned 429.
2. Honors `Retry-After` when provided.
3. Uses 15s → 30s → 60s-style exponential backoff for short cooldowns.
4. Applies a longer cooldown for retry-after values over 300 seconds or daily/quota-exceeded messages.
5. Rotates to the next non-cooled-down free-tier model.
6. If every free-tier model is cooling down, waits up to a safe 65-second cap for the shortest remaining cooldown.

Proactive pacing is enabled by default:

```dotenv
FORGE_FREE_TIER_PACING=1
FORGE_MIN_REQUEST_INTERVAL_SEC=4.0
```

Set `FORGE_FREE_TIER_PACING=0` for paid Gemini accounts or when client-side pacing is not desired.

---

## Sample Application

The [`sandbox/`](sandbox/) directory contains a Personal Expense Tracker built with:

- FastAPI
- SQLAlchemy
- SQLite
- HTML, CSS, and vanilla JavaScript
- pytest
- Docker and Docker Compose

Security-related sample configuration includes:

- `ALLOWED_ORIGINS` environment-variable CORS configuration
- Default origin `http://localhost:8000`
- Credentials disabled in CORS middleware
- Non-root Docker user `forge`
- Health check for `/api/summary`

Run locally from `sandbox/`:

```bash
cd sandbox
python -m pip install -r requirements.txt
pytest -v
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

Run with Docker Compose:

```bash
cd sandbox
docker compose up --build
```

The demo is suitable for local validation and architecture demonstration, not as an internet-facing production service without authentication, authorization, TLS, rate limiting, migration, and backup hardening.

---

## Documentation

- [System architecture](docs/ARCHITECTURE.md)
- [Architecture decision records](docs/ADRs.md)
- [STRIDE threat model](docs/THREAT_MODEL.md)
- [Maintainer and coding-agent guide](AGENTS.md)
- [GitHub Actions PR review workflow](.github/workflows/forge-pr-review.yml)
- [Runtime composition root](src/forge/runtime.py)

---

## Known Boundaries

FORGE provides policy enforcement and workspace containment, but it does not by itself provide an OS/container sandbox for the host. Shell execution remains a security-sensitive boundary and should be isolated in a container or restricted worker for production use.

Live provider and MCP behavior should be validated against the target provider/server before operational deployment.
