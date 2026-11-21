# FORGE — STRIDE Threat Model

## Trust Boundaries
1. **User / CI Input Boundary:** Untrusted prompts, PR diffs, and repository files entering Layer 1 & Layer 2.
2. **LLM Provider Boundary:** Outbound prompts and inbound tool-call payloads crossing external APIs (`ModelRouter`).
3. **Execution Boundary:** Local filesystem mutations, persistent shell execution, Git operations, and external MCP servers.

## STRIDE Analysis & Mitigations

| Threat Category | Specific Attack Vector | Impact | Implemented Mitigation in FORGE |
|---|---|---|---|
| **S — Spoofing** | Malicious repository file or MCP server impersonates a trusted tool or overrides system instructions via prompt injection. | Unauthorized code execution or policy bypass. | MCP tools are strictly namespaced (`mcp_<server>_<tool>`) and routed through `PermissionEngine`. `PlanMode` locks all write/bash tools until explicit user approval. |
| **T — Tampering** | Stale or concurrent edits overwrite user changes; subagents corrupt shared files; `git push --force` rewrites remote history. | Data loss or corrupted repository state. | `FileToolSet` enforces read-before-write and mtime/hash stale-write protection. `GitWorktreeManager` isolates parallel writers. `SafeGitIntegration` raises `PermissionError` on any force-push flag. |
| **R — Repudiation** | Agent claims tests passed without running them, or user cannot audit why a file was modified. | Unverified buggy code merged into production. | `SelfVerificationEngine` refuses to report success without command evidence and quotes stdout + `git diff --stat`. `TelemetryTracer` & `TranscriptRecorder` write append-only, sequence-verified JSONL audit logs. |
| **I — Information Disclosure** | API keys, `.env` secrets, or Bearer tokens in repo files or tool outputs leak to external LLM providers. | Credential compromise. | `SecretRedactor` (`src/forge/policy/redactor.py`) scrubs OpenAI/Gemini/GitHub/AWS keys, Bearer tokens, and `.env` secrets from all messages before `ModelRouter` dispatches any LLM call. |
| **D — Denial of Service** | Infinite agent loops, runaway API spend, hanging shell commands, or oversized tool outputs exhausting context. | High financial cost or hung CI pipelines. | `LoopLimits` enforces max turns, max tokens, and max USD. `CostMeter` enforces a hard dollar cap (`BudgetExceededError`). `PersistentBashTool` enforces command timeouts and cleans up background jobs on `Esc` interrupt. `ToolOutputStore` truncates oversized outputs. |
| **E — Elevation of Privilege** | Prompt injection tricks agent into running chained destructive shell commands (`ls && rm -rf /`) or enabling `bypass` mode on a host machine. | Host system compromise. | `ShellASTAnalyzer` inspects all chained/nested commands. `PermissionEngine` enforces `deny`-always-wins across scopes and refuses `BYPASS` mode outside a detected container (`/.dockerenv` / cgroup). `HookRunner` allows custom `PreToolUse` policies to block execution via exit code `2`. |