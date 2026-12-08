# Architecture Decision Records (ADRs)

> **Proprietary notice — Noob Dev.** FORGE (`NDV-SRS-2026-007`) is confidential proprietary work product of Noob Dev. All rights reserved. Unauthorized reproduction, distribution, or use is prohibited.

## ADR-001: CrewAI Phase Backbone with a FORGE-Owned Execution Engine
- **Status:** Accepted (supersedes the Phase 4A decision to remove CrewAI)
- **Context:** FORGE requires CrewAI Flow/Crew orchestration while retaining deterministic parallel tool dispatch, fine-grained cancellation, per-turn USD/token hard caps, Plan Mode read-only locking, crash-safe state, and provider prompt-cache control. CrewAI's default agent executor would duplicate or bypass these controls.
- **Decision:** Add `crewai>=1.15.45` and implement `src/forge/orchestrator/crewai_flow.py`. A CrewAI `Flow` sequences `prepare -> execute -> verify`; each phase constructs and kicks off a CrewAI `Crew` with two declarative agents/tasks. `ForgeCrew.kickoff()` delegates to a FORGE phase executor, and `ForgeManagedLLM` fails closed. `ForgeRuntime.run_with_crewai()` returns the existing `LoopRunResult`; `ForgeRuntime.run()` remains unchanged and available.
- **Consequences:** CrewAI supplies real Flow/Crew lifecycle constructs without owning model calls, tools, edits, permissions, sandboxing, budgeting, compaction, or checkpoints. The adapter imports CrewAI lazily, disables CrewAI tracing/memory/planning/cache, forwards resume and limits to FORGE, and records `crewai.crew` spans. Version compatibility is covered by `tests/test_crewai_backbone_wiring.py`; direct CrewAI model execution is a hard error rather than a hidden provider path.

## ADR-002: Shell-AST Command Analysis Instead of Regex Blacklists
- **Status:** Accepted
- **Context:** Simple regex filters on shell commands are trivially bypassed via command chaining (`;`, `&&`, `||`), pipes (`|`), subshells (`$(...)`), or quoting.
- **Decision:** Parse shell commands into structured command segments in `src/forge/policy/shell_ast.py` and evaluate every chained or nested command against the `PermissionEngine`.
- **Consequences:** The tested chained, piped, quoted, substituted, and redirected command forms are evaluated before execution, while safe read-only chains remain usable. Static analysis is not a complete containment boundary for arbitrary native or dynamically generated code.

## ADR-003: Content-Addressed Atomic Checkpoints for Crash-Safe Recovery
- **Status:** Accepted
- **Context:** Unclean process termination (`kill -9`) during file writes or session updates can corrupt workspace state and session logs.
- **Decision:** Store file snapshots as SHA-256 content-addressed blobs and persist checkpoint/session metadata using `tempfile.mkstemp` + `os.fsync` + `os.replace` (`src/forge/state/checkpoints.py`).
- **Consequences:** Snapshots are deduplicated and `/rewind` restores tracked conversation and file-tool state atomically. `forge --resume` continues from the last durable checkpoint when one exists; arbitrary Bash side effects and transcript appends are outside that complete-recovery guarantee.

## ADR-004: Git Worktrees for Concurrent Write Isolation
- **Status:** Accepted
- **Context:** Running multiple `Implementer` subagents concurrently against a single working directory causes race conditions and corrupted diffs.
- **Decision:** Provision a dedicated Git branch and worktree per parallel writer via `GitWorktreeManager` (`src/forge/sandbox/worktrees.py`), auto-merging clean branches and aborting/escalating semantic conflicts.
- **Consequences:** Parallel writers normally operate in separate worktrees. Clean branches merge automatically; textual or semantic conflicts are preserved and escalated instead of being silently overwritten. Worktrees isolate writers but are not an OS security sandbox.

## ADR-005: Static-Prefix Prompt Ordering & Auto-Compaction
- **Status:** Accepted
- **Context:** Long autonomous sessions quickly exhaust context windows and incur high input token costs.
- **Decision:** Place immutable blocks (system prompt, sorted tool schemas, `FORGE.md` memory) at index 0 of every request (`build_cache_friendly_messages`) and trigger auto-compaction at 80% window utilization while preserving goal, plan, decisions, and unresolved errors. Calibrate provider-aware token counts from actual usage telemetry and use extractive compaction as a fallback.
- **Consequences:** Stable prefixes and compaction bound context growth while preserving the recorded engineering state. Provider-reported prompt-cache hits are tracked against a >=60% target; the target is not a measured guarantee for every provider or request.

## ADR-006: Namespaced MCP Tools Under Unified Permission Engine
- **Status:** Accepted
- **Context:** External MCP servers (`stdio` and streamable HTTP) expose arbitrary tools that could bypass local security controls if invoked directly.
- **Decision:** Namespace all remote MCP tools as `mcp_<server>_<tool>` and register them into `ToolRegistry` (`src/forge/mcp/mcp_bridge.py`) so tool invocation uses the same `PermissionEngine` rules and `deny`-wins precedence as built-in tools.
- **Consequences:** MCP tools gain uniform invocation policy and audit events. Administrator-configured MCP stdio processes and HTTP endpoints remain trusted deployment inputs outside `ExecutionSandbox` egress enforcement; registry policy does not make an untrusted MCP server safe.

## ADR-007: Local-First Execution Policy with Optional Rootless Containers
- **Status:** Accepted
- **Context:** FORGE must constrain workspace mutation and network destinations without assuming a container daemon on every supported host. Local execution cannot provide kernel-level isolation, while a container with networking enabled would weaken the egress policy.
- **Decision:** `ExecutionSandbox` (`src/forge/sandbox/container.py`) applies common cwd, workspace, redirect-target, and default-deny network preflight to execution commands. The default backend is `local`; Docker/Podman are opt-in hardened wrappers. Container execution uses `--network none`, drops capabilities, sets `no-new-privileges`, limits PIDs, mounts a read-only root with bounded tmpfs, and bind-mounts only the workspace. Podman rootless mode uses `--userns=keep-id`.
- **Consequences:** Local mode is policy-aware but is not an OS sandbox. Container mode reduces host exposure but does not provide live allowlisted network access in the current wrapper. MCP processes/endpoints, provider endpoints, hooks, and verifier host subprocesses are explicit trust boundaries outside execution-tool egress enforcement. Tests verify denial paths and command construction; they do not claim a live container escape assessment.