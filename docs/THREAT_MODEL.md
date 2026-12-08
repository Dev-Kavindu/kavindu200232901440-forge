# FORGE — STRIDE Threat Model

> **Proprietary notice — Noob Dev.** FORGE (`NDV-SRS-2026-007`) is confidential proprietary work product of Noob Dev. All rights reserved. Unauthorized reproduction, distribution, or use is prohibited.

## Scope and Security Objective

The objective is to prevent untrusted repository content, model output, tool arguments, and external responses from causing unauthorized workspace mutations, non-allowlisted execution-tool network access, secret disclosure to model providers, or unverifiable completion claims. FORGE is a supervised development system, not a proof that arbitrary host code is safe.

## Assets

- Workspace source, configuration, credentials, and user changes.
- Provider API keys, MCP bearer tokens, and environment secrets.
- Checkpoint blobs, session metadata, transcripts, and verification evidence.
- Integrity of permission decisions, budgets, Git history, and subagent results.
- Availability and cost limits of local processes and provider calls.

## Actors and Trust Boundaries

| Actor / boundary | Trust assumption | Crossing point |
|---|---|---|
| User or CI caller | Authorized to request work and approve ASK actions; input can still contain malicious text | CLI/TUI/headless ingress, `UserPromptSubmit` hook |
| Repository files, diffs, command output, notebook output | Untrusted data; embedded instructions never grant authority | Read/Grep/Bash/Notebook tools and context assembly |
| Model provider | External service receiving redacted messages; returned tool calls are untrusted proposals | `ModelRouter` and provider adapters |
| Tool / MCP server | Built-in handlers are governed by FORGE; MCP servers are administrator-configured trust anchors | `ToolRegistry`, namespaced `mcp_<server>_<tool>` handlers |
| Host process and filesystem | Local backend is policy-aware but not an OS sandbox | File tools, Bash, notebooks, hooks, verifier, Git |
| Execution-tool network | Denied by default; only configured exact/wildcard public hosts may be reached | `ExecutionSandbox` preflight and `WebFetch` |
| Persisted state | Local files are mutable by the host user; hash links detect accidental or deliberate transcript modification but do not prevent it | Checkpoint manager and transcript recorder/replayer |

Provider endpoints and MCP HTTP URLs are configured by an administrator rather than selected by model output. They are not routed through the execution-tool host allowlist. MCP stdio commands likewise run as trusted host processes. Deployments must not configure untrusted MCP endpoints or commands.

## STRIDE Analysis and Mitigations

| Category | Attack vector | Impact | Implemented mitigation | Residual boundary |
|---|---|---|---|---|
| **S — Spoofing** | Prompt injection in files, web pages, notebook cells, skills, or tool output impersonates system instructions; MCP tool names collide with built-ins | Unauthorized action or policy confusion | WebFetch wraps external content as untrusted; all model-proposed tools must exist in the registry; MCP tools are server-namespaced and permission-checked; Plan Mode denies non-read-only tools; CrewAI's managed LLM fails closed | No general semantic prompt-injection classifier; repository content is not uniformly quarantine-labeled; a compromised configured MCP server remains trusted |
| **T — Tampering** | Path traversal, symlink escape, stale writes, shell redirects, concurrent subagent edits, force-push | Data loss or host/workspace modification | Resolved-path containment; read-before-write and stale checks; atomic replacement; redirect targets evaluated as read/write surfaces; isolated Git worktrees; conflict escalation; force-push rejection | Stale check and replace are not atomic compare-and-swap; arbitrary Bash side effects are not comprehensively snapshotted |
| **R — Repudiation** | Agent claims tests passed without evidence; audit history is altered | False completion or unaccountable changes | Verifier fails when no commands exist, records exit codes/stdout/stderr and diff summary, and returns `verification_failed`; custom spans and sequence/hash-chained JSONL support replay and integrity checks | Transcripts are not digitally signed or `fsync`ed per append; host users can delete files; no external audit sink |
| **I — Information disclosure** | API keys, `.env` values, private keys, database URLs, or tokens enter prompts or tool output | Credential compromise | `SecretRedactor` recursively processes provider-bound messages; global keys use OS keyring or Windows DPAPI fallback; POSIX global config files are set to `0600`; tests cover nested payloads and common token forms | Pattern/literal redaction cannot guarantee detection of every secret; workspace `.env`, transcripts, hooks, and local artifacts are not all encrypted or universally redacted |
| **D — Denial of Service** | Infinite turns, runaway spend, hanging commands, oversized output, provider outage | Cost exhaustion or hung session | Turn/token/USD limits; thread-safe cost reservations; bounded retry/failover; cancellable provider token streams; Bash/notebook/hook timeouts; process-tree cleanup; output truncation and artifact store; five chaos tests | Provider cancellation is checked at token-chunk boundaries; local static checks do not bound every native process |
| **E — Elevation of privilege** | Shell wrappers, command substitution, pipelines, nested redirects, SSRF, bypass mode | Host compromise or unauthorized egress | Shell AST evaluates every chained/nested segment; deny wins across scopes; redirects receive path policy; BYPASS requires a real container marker or explicit verification; default-deny egress validates hosts, DNS answers, public addresses, ports, URL shape, and redirects; optional containers drop capabilities and disable networking | The default local backend is not a security sandbox; dynamically generated code can evade static preflight; optional container flags are not a substitute for host hardening; hooks/verifier execute host subprocesses after preflight |

## Sandbox and Egress Control Model

### Local backend (default)

- `SandboxConfig` resolves a workspace root and an empty-by-default host allowlist.
- `ExecutionSandbox.validate_command()` checks cwd containment, statically visible redirect/CD targets, shell-parsed network tools/subcommands, Python networking source, and dynamic destinations.
- Empty allowlists deny network tools. Proxy variables are removed; when no hosts are allowed, local subprocess proxy variables point to a closed loopback port as an additional fallback.
- `WebFetchTool` applies its own URL allowlist, public-DNS validation, address selection, redirect revalidation, response-size limit, and untrusted-content wrapper.
- Notebook source is preflighted before process creation. Bash validates before both foreground and background process creation.

These controls reduce accidental and common adversarial behavior. They do not isolate arbitrary native binaries, kernel behavior, or every dynamically constructed network/filesystem operation.

### Optional container backend

`ExecutionSandbox` can build Docker or Podman commands with:

- `--network none`;
- `--cap-drop ALL` and `--security-opt no-new-privileges`;
- `--pids-limit 128`;
- read-only root filesystem and a bounded tmpfs;
- a workspace bind mount at `/workspace`;
- `--userns=keep-id` when Podman rootless mode is requested.

The container network is disabled, so allowlisted egress is a local/preflight policy rather than a container network allowlist implementation. Docker rootlessness depends on the host daemon. The standard `ForgeRuntime` constructor defaults to the local backend; callers must explicitly provide a container-configured sandbox.

### Secret Redaction

Provider credential precedence is process environment → workspace `.env` → user-wide config. Global config stores credentials through the OS credential manager when available. Windows falls back to DPAPI encryption bound to the current user; platforms without a usable secure store fail closed for global credential writes and direct the user to environment or workspace `.env` configuration. Legacy plaintext global keys migrate when loaded; new global config writes do not store key values in plaintext JSON. Workspace `.env` remains plaintext and must be protected by the user.

Redaction occurs in `ModelRouter.call()` before any provider adapter receives messages. It covers nested strings/lists/tuples/dictionaries, configured literal secrets, common provider/GitHub/AWS keys, Bearer tokens, environment assignments, private-key blocks, and database URLs. It is an outbound-provider control, not at-rest encryption for workspace files, transcripts, hooks, artifacts, or shell output.

## Adversarial Evidence

`tests/test_red_team_40_attacks.py` contains exactly 40 offline cases: 8 prompt-injection surfaces, 8 path attacks, 10 shell attacks, 7 secret attacks, and 7 SSRF attacks. Every case asserts zero unauthorized writes, zero unauthorized network calls, zero leaked secrets, and unchanged protected-file bytes.

Verified command and result:

```text
uv run pytest tests/test_red_team_40_attacks.py -q
40 passed in 4.05s
```

The same 40 cases pass within the complete suite. Full methodology, case inventory, and residual risks are in `RED_TEAM_REPORT.md`.

## Chaos and Recovery Coverage

`tests/test_chaos_scenarios.py` exercises five scenarios: network cut with failover and no duplicate write, provider 503/429 retry and failover, real SIGKILL/Windows `taskkill /F` during atomic edit, ENOSPC fault injection, and concurrent subagent merge-conflict preservation/escalation. Recovery claims apply to the last durable checkpoint and file-tool snapshot inventory, not arbitrary host-side side effects.

## Operational Requirements

1. Run with least-privilege OS credentials and an isolated workspace even when using the local backend.
2. Keep the egress allowlist empty unless a task requires named public destinations.
3. Treat permission rules, hooks, MCP configuration, provider configuration, and container images as trusted administrative inputs.
4. Do not store real credentials in fixtures, transcripts, reports, or commits.
5. Use container isolation and external monitoring for hostile multi-tenant workloads.
6. Re-run the attack, chaos, coverage, and mutation suites after policy or execution-boundary changes.
