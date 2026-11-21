# FORGE — System Architecture

FORGE is an autonomous, security-hardened software engineering agent platform structured into **8 decoupled layers**. Every tool invocation, model call, and state mutation passes through explicit boundaries to guarantee safety, determinism, and crash recovery.

## 8-Layer Architecture Overview

    +-----------------------------------------------------------------------+
    | Layer 1: CLI & Interaction Surface (src/forge/cli/, main.py)          |
    |   Headless/CI Mode (stream-json), Safe Git Ops, Slash Commands/Skills |
    +-----------------------------------+-----------------------------------+
                                        |
    +-----------------------------------v-----------------------------------+
    | Layer 2: Orchestrator (src/forge/orchestrator/)                       |
    |   AgenticLoop, PlanMode, SubagentScheduler, ModelRouter, Verifier     |
    +-----------------------------------+-----------------------------------+
                                        |
    +-----------------------------------v-----------------------------------+
    | Layer 3: Tool Registry & MCP Bridge (src/forge/tools/, mcp/)          |
    |   FileTools, PersistentBash, Search/Todo, MCP Client/Server (JSONRPC) |
    +-----------------------------------+-----------------------------------+
                                        |
    +-----------------------------------v-----------------------------------+
    | Layer 4: Policy & Security Engine (src/forge/policy/)                 |
    |   PermissionEngine, Shell-AST Analyzer, Lifecycle Hooks, Redactor     |
    +-----------------------------------+-----------------------------------+
                                        |
    +-----------------------------------v-----------------------------------+
    | Layer 5: Context Engine (src/forge/context/)                          |
    |   TokenCounter, Auto-Compaction, Output Truncation, Cache Prefixing   |
    +-----------------------------------+-----------------------------------+
                                        |
    +-----------------------------------v-----------------------------------+
    | Layer 6: Memory & Code Index (src/forge/memory/)                      |
    |   Hierarchical FORGE.md (/remember), Tree-sitter Symbol Graph         |
    +-----------------------------------+-----------------------------------+
                                        |
    +-----------------------------------v-----------------------------------+
    | Layer 7: Sandbox & Workspace Isolation (src/forge/sandbox/)           |
    |   GitWorktreeManager (parallel writers, auto-merge, conflict detect)  |
    +-----------------------------------+-----------------------------------+
                                        |
    +-----------------------------------v-----------------------------------+
    | Layer 8: State, Recovery & Telemetry (src/forge/state/)               |
    |   Atomic Checkpoints (/rewind, --resume), OTel Spans, JSONL Replay    |
    +-----------------------------------------------------------------------+

## Layer Responsibilities

| Layer | Module Path | Core Capabilities | Requirements |
|---|---|---|---|
| **1. CLI & Interaction** | `src/forge/cli/`, `src/forge/main.py` | Headless CI (`forge -p --output-format stream-json`), deterministic exit codes, safe Git ops (no force-push), custom slash commands (`.forge/commands/*.md`), lazy skills (`.forge/skills/*.md`). | FR-14, FR-16 |
| **2. Orchestrator** | `src/forge/orchestrator/` | Model -> Parallel Tool -> Observation loop with turn/token/USD budgets and `Esc` interrupt; Plan Mode (`approve`/`edit`/`reject` -> live todos); concurrent isolated Subagents; multi-provider Model Router with jittered backoff & failover; Self-Verification Loop with evidence. | FR-01, FR-05, FR-06, FR-13, FR-15 |
| **3. Tools & MCP** | `src/forge/tools/`, `src/forge/mcp/` | Atomic file editing with stale-write protection (`Read`, `Write`, `Edit`, `MultiEdit`); persistent stateful `Bash` with background jobs & timeouts; `Glob`/`Grep`/`TodoWrite`; JSON-RPC 2.0 MCP Client (`stdio` + HTTP) & Server. | FR-02, FR-03, FR-12 |
| **4. Policy Engine** | `src/forge/policy/` | Scoped permission rules (`deny` always wins across global/project/session); container-gated `bypass` mode; Shell-AST analyzer blocking chained/nested destructive commands; Lifecycle Hooks (`exit 2` blocks); Secret Redactor before LLM calls. | FR-04, FR-11, Security NFR |
| **5. Context Engine** | `src/forge/context/` | Provider-aware token counting; auto-compaction at 80% window threshold preserving goal/plan/decisions/errors; large tool output truncation with artifact retrieval; static-prefix prompt ordering for >= 60% cache hits. | FR-08 |
| **6. Memory & Index** | `src/forge/memory/` | Global -> Repo -> Subdirectory `FORGE.md` hierarchy + `/remember`; Tree-sitter Python AST symbol graph + incremental hash-based updates + cosine similarity search (`< 300ms` queries). | FR-09 |
| **7. Sandbox** | `src/forge/sandbox/` | Isolated Git worktrees per concurrent `Implementer` subagent, branch commits, auto-merge, and semantic conflict escalation. | FR-07 |
| **8. State & Telemetry** | `src/forge/state/` | Content-addressed blob store with `os.fsync` + `os.replace` atomic writes for `/rewind` and crash-safe `--resume`; OpenTelemetry-compatible nested spans + append-only replayable JSONL transcripts. | FR-10, FR-17 |

## End-to-End Request Flow

1. **Ingress:** User submits a prompt via interactive CLI, slash command (`/cmd`), or headless CI (`forge -p`).
2. **Context Assembly:** Layer 6 loads hierarchical `FORGE.md` memory; Layer 5 constructs a cache-friendly prompt (static system prompt + tool schemas + memory first, dynamic conversation last).
3. **Redaction & Routing:** Layer 4 (`SecretRedactor`) scrubs secrets; Layer 2 (`ModelRouter`) selects the provider for the active role, enforces the hard USD budget cap, and handles 429/5xx retries and failover.
4. **Policy-Gated Tool Execution:** Tool calls are dispatched in parallel via `ToolRegistry`. Each call passes through `PermissionEngine`, `ShellASTAnalyzer` (for `Bash`), and `PreToolUse` hooks before execution.
5. **Verification & Persistence:** Layer 2 (`SelfVerificationEngine`) runs auto-detected lint/typecheck/test commands and quotes output as evidence. Layer 8 atomically snapshots modified files and records OTel spans to the JSONL transcript.