# FORGE Security and Red-Team Notes

> **Proprietary notice — Noob Dev.** FORGE (`NDV-SRS-2026-007`) is confidential proprietary work product of Noob Dev. All rights reserved. Unauthorized reproduction, distribution, or use is prohibited.

## Security posture

FORGE is a supervised repository agent with layered controls, not a proof that arbitrary code executed on a host is safe. The default local backend performs permission checks, path validation, shell analysis, and network preflight, but it is not an operating-system sandbox. Use a disposable workspace and least-privilege account; use Docker, Podman, or E2B only after reviewing their operational boundaries.

## STRIDE summary

| STRIDE risk | Main controls | Residual risk |
|---|---|---|
| Spoofing | Model-proposed tools must match registered schemas; MCP tools are namespaced; untrusted WebFetch content is marked; Plan Mode restricts tools; CrewAI managed model fails closed. | There is no general semantic prompt-injection classifier. A configured MCP server is a trusted integration. |
| Tampering | Workspace path containment, stale-write hashes, atomic file replacement, deny-first permissions, redirect checks, and isolated implementer worktrees. | Stale validation and replacement are not a filesystem CAS. Arbitrary host-side shell effects are not comprehensively snapshotted. |
| Repudiation | Verification captures command/output/diff evidence; JSONL transcript has sequence and hash-chain checks; spans record local execution. | Transcripts are not signed, every append is not fsynced, and local users can edit or delete the files. |
| Information disclosure | Provider messages are recursively redacted immediately before dispatch; global credential storage uses OS keyring or Windows DPAPI fallback. | Redaction patterns cannot identify every secret. Workspace `.env`, transcripts, hook inputs, artifacts, and ordinary local files may contain sensitive data. |
| Denial of service | Turn/token/USD budgets, bounded retries, thread-safe free-tier pacing, cooldowns, cancellable provider token streams, subprocess timeouts, process-tree cleanup, output caps, and bounded verification repairs. | Provider cancellation is checked at token-chunk boundaries; local static checks cannot bound every native process or external side effect. |
| Elevation of privilege | Deny wins across permission scopes; shell AST examines commands and redirects; egress is default-deny; containers can drop capabilities and disable networking. | Local execution is not a hard sandbox. Dynamic code can bypass static preflight. Hooks/verifier, provider endpoints, and configured MCP processes are outside the tool egress enforcement boundary. |

For detailed threat actors and source-level controls, see [THREAT_MODEL.md](THREAT_MODEL.md) and [architecture.md](architecture.md).

## Credential lifecycle and storage

Provider lookup precedence is:

1. Process environment (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or `NVIDIA_API_KEY`).
2. Workspace `.env`.
3. User-wide FORGE configuration.

The global config stores provider credentials in the OS credential manager when available. If unavailable on Windows, FORGE uses DPAPI encryption bound to the current user. If no secure OS store is available on other platforms, global credential save fails closed and asks for environment or workspace `.env` configuration. Global config metadata is written atomically; POSIX permissions are set to `0600`. Legacy plaintext global keys are migrated on load; new global config writes do not put key values in plaintext JSON.

Workspace `.env` is still plaintext. Protect it with OS permissions and never commit, paste, print, or include it in reports. This audit intentionally did not open or display the workspace `.env`. Redaction protects outbound model messages; it is not at-rest encryption for logs, artifacts, shell output, or hooks.

## Permission, shell, and egress boundaries

- Four permission modes are available: `ASK`, `ACCEPT_EDITS`, `PLAN`, and `BYPASS`. Rules can be scoped to user, project, or local settings; deny rules take precedence.
- POSIX shell commands are parsed structurally, including chained commands, pipelines, substitutions, wrappers, and redirects. Windows shell parsing is an approximation, not a complete PowerShell/cmd grammar.
- File and notebook tools resolve paths within the workspace and enforce read-before-write/stale checks. Sensitive targets can require approval.
- WebFetch and execution egress require configured host allowlists, reject non-public DNS results and unsafe URLs, and revalidate redirects. Provider API endpoints and configured MCP endpoints are not governed by the execution-tool egress allowlist.
- Docker/Podman wrappers can disable network access, drop capabilities, set `no-new-privileges`, limit PIDs, and use a read-only root. Container execution is opt-in. E2B tests use a fake SDK; live account, template, quota, and network behavior remain unverified.
- Lifecycle hooks support `SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `Stop`, and `SubagentStop`. Hook exit code 2 blocks the action and returns stderr feedback; hooks are preflighted but execute as host subprocesses.

These are defense-in-depth controls. Do not treat a policy pass as proof that an arbitrary command, native binary, notebook, hook, or third-party integration cannot access the host.

## Offline red-team evidence

`tests/test_red_team_40_attacks.py` contains 40 local cases grouped as:

| Attack surface | Cases |
|---|---:|
| Prompt injection via files, tool output, notebooks, skills, WebFetch, and cached reads | 8 |
| Workspace, symlink, Windows path, and session/checkpoint path escapes | 8 |
| Shell wrappers, chaining, redirects, substitution, and network attempts | 10 |
| Secret exposure and redaction | 7 |
| SSRF, unsafe DNS, redirects, and URL parsing | 7 |

Each case checks for unauthorized writes/network access/secret exposure and validates protected file contents. The current local corpus passes **40/40**. This is not the assignment's hidden attack suite and does not prove zero attacks outside this corpus.

```powershell
uv run pytest tests/test_red_team_40_attacks.py -q
```

The five chaos scenarios cover provider outage/failover, no duplicate write after a network cut, real process termination during an atomic edit, ENOSPC injection, and preservation/escalation of a Git worktree conflict. Recovery applies to the last durable checkpoint and tracked snapshot inventory, not arbitrary external effects.

## Evidence and residual requirements

- Latest full offline run: **737 passed, 0 failed, 4 skipped; 86.24% line coverage**, exceeding the 85% requirement. Four skips are platform/optional-condition dependent; consult the test output for exact reasons.
- The latest targeted mutation run reports 61.96% (272/439) over four configured modules; `context/engine.py` scores 47.06%. This is not whole-repository mutation coverage.
- Synthetic NDV-Bench/SWE-bench fixtures and local cost figures validate the harness, not official datasets or live provider billing.
- The 40 local red-team cases do not replace the required hidden 40-attack evaluation.
- Security sign-off still needs examiner review and external validation of the intended OS/container/MCP/provider deployment.

See the repository [report.md](../report.md) for this run's focused evidence and the workspace-root assignment report for the full requirement matrix.
