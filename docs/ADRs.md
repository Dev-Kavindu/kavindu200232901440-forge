# Architecture Decision Records (ADRs)

## ADR-001: Custom 8-Layer Orchestrator Over High-Level Agent Frameworks (CrewAI)
- **Status:** Accepted
- **Context:** Early prototyping used CrewAI for multi-agent orchestration. However, FORGE requires deterministic parallel tool dispatch, fine-grained `Esc` cancellation, per-turn USD/token hard caps, Plan Mode read-only locking, and crash-safe state serialization.
- **Decision:** Replace CrewAI with a purpose-built `AgenticLoop`, `SubagentScheduler`, and `ModelRouter` in `src/forge/orchestrator/`.
- **Consequences:** Full control over execution lifecycle, zero hidden LLM calls, deterministic offline unit testing, and exact prompt-cache prefix control. Coverage and cache/index performance must be verified from measured test output rather than assumed.

## ADR-002: Shell-AST Command Analysis Instead of Regex Blacklists
- **Status:** Accepted
- **Context:** Simple regex filters on shell commands are trivially bypassed via command chaining (`;`, `&&`, `||`), pipes (`|`), subshells (`$(...)`), or quoting.
- **Decision:** Parse shell commands into structured command segments in `src/forge/policy/shell_ast.py` and evaluate every chained or nested command against the `PermissionEngine`.
- **Consequences:** Catches obfuscated destructive commands (e.g., `echo ok && rm -rf /`) before execution while allowing safe read-only chains.

## ADR-003: Content-Addressed Atomic Checkpoints for Crash-Safe Recovery
- **Status:** Accepted
- **Context:** Unclean process termination (`kill -9`) during file writes or session updates can corrupt workspace state and session logs.
- **Decision:** Store file snapshots as SHA-256 content-addressed blobs and persist all metadata using `tempfile.mkstemp` + `os.fsync` + `os.replace` (`src/forge/state/checkpoints.py`).
- **Consequences:** Deduplicated storage across turns, atomic `/rewind` of both conversation and workspace files, and guaranteed recovery via `forge --resume`.

## ADR-004: Git Worktrees for Concurrent Write Isolation
- **Status:** Accepted
- **Context:** Running multiple `Implementer` subagents concurrently against a single working directory causes race conditions and corrupted diffs.
- **Decision:** Provision a dedicated Git branch and worktree per parallel writer via `GitWorktreeManager` (`src/forge/sandbox/worktrees.py`), auto-merging clean branches and aborting/escalating semantic conflicts.
- **Consequences:** Safe parallel code generation with standard Git conflict detection and zero cross-agent file clobbering.

## ADR-005: Static-Prefix Prompt Ordering & Auto-Compaction
- **Status:** Accepted
- **Context:** Long autonomous sessions quickly exhaust context windows and incur high input token costs.
- **Decision:** Place immutable blocks (system prompt, sorted tool schemas, `FORGE.md` memory) at index 0 of every request (`build_cache_friendly_messages`) and trigger auto-compaction at 80% window utilization while preserving goal, plan, decisions, and unresolved errors.
- **Consequences:** Maximizes provider prompt-cache hit rates (>= 60%) and prevents context overflow without losing critical engineering state.

## ADR-006: Namespaced MCP Tools Under Unified Permission Engine
- **Status:** Accepted
- **Context:** External MCP servers (`stdio` and streamable HTTP) expose arbitrary tools that could bypass local security controls if invoked directly.
- **Decision:** Namespace all remote MCP tools as `mcp_<server>_<tool>` and register them into `ToolRegistry` (`src/forge/mcp/mcp_bridge.py`) so they are governed by the exact same `PermissionEngine` rules and `deny`-wins precedence as built-in tools.
- **Consequences:** Uniform security posture across local and remote tools with zero special-case policy bypasses.