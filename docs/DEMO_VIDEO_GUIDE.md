# FORGE 10-Minute Demo Guide — D6

> **Proprietary notice — Noob Dev.** FORGE (`NDV-SRS-2026-007`) is confidential proprietary work product of Noob Dev. All rights reserved. Unauthorized reproduction, distribution, or use is prohibited.

## 1. Demo Objective

Demonstrate that FORGE is a working, policy-aware software-engineering system with:

- CLI and TUI interaction;
- read-only Plan Mode and approval-controlled execution;
- real CrewAI Flow/Crew phases with FORGE-owned execution;
- production subagent delegation and worktree isolation;
- hooks, secret redaction, sandbox/egress policy, and a 40-attack zero-breach suite;
- five chaos/recovery scenarios;
- evidence-backed verification, offline benchmarks, and full regression coverage.

The demo must distinguish measured evidence from targets. In particular, call the 66%/40% benchmark numbers **synthetic fixture results**, not official NDV-Bench or SWE-bench Verified scores.

## 2. Preflight

Run all commands from the `forge/` repository root.

```bash
uv sync
uv run forge --help
```

Recommended setup:

1. Use a disposable Git repository for any live edit demonstration.
2. Keep `.env`, API keys, tokens, and personal paths out of frame.
3. Use `--dry-run` for guaranteed offline CLI/TUI segments.
4. Use a configured provider only for the live Plan Mode/subagent segment; otherwise run the deterministic focused tests shown below.
5. Close unrelated windows and notifications. Use a readable terminal font and a clean working tree.
6. Rehearse once. The full suite takes about 95 seconds on the verified Windows environment.

Do not fake output. If a command fails, show the failure, state the boundary, and continue with the documented offline evidence.

## 3. Exact 10-Minute Timeline

| Time | Duration | Segment |
|---|---:|---|
| 00:00–00:45 | 45 s | CLI and offline headless run |
| 00:45–01:30 | 45 s | TUI commands and status |
| 01:30–02:45 | 75 s | Plan Mode and approval boundary |
| 02:45–03:45 | 60 s | CrewAI, subagents, and worktrees |
| 03:45–04:45 | 60 s | Hooks, redaction, sandbox, and 40 attacks |
| 04:45–05:45 | 60 s | Five chaos and recovery scenarios |
| 05:45–06:30 | 45 s | Evidence-backed self-verification |
| 06:30–07:00 | 30 s | Offline benchmark and cost gate |
| 07:00–09:20 | 140 s | Full test and coverage run |
| 09:20–10:00 | 40 s | Evidence summary and close |
| **Total** | **600 s** | **10 minutes** |

## 4. Shot List and Script

### Shot 1 — 00:00–00:45: CLI and Headless Dry Run

**Screen:** Terminal at repository root.

```bash
uv run forge -p "Summarize the repository architecture" --dry-run --output-format stream-json
```

**Show:** `session_start` followed by a structured `result` event with status, exit code, turns, tokens, cost, and final message.

**Narration:** “FORGE supports unattended JSONL execution with deterministic exit codes. Dry-run uses an explicit offline adapter, so this segment requires no provider key or network.”

**Cut to:** `src/forge/cli/headless.py` and the result event on screen.

### Shot 2 — 00:45–01:30: TUI and Live Status

```bash
uv run forge --dry-run
```

Inside the TUI:

```text
/help
/plan
/plan
/cost
/model
/exit
```

**Show:** Help list, Plan Mode indicator toggling on and off, dry-run model, and zero/low offline cost.

**Narration:** “The same runtime composes the interactive surface. `/plan` changes authority, not just presentation; `/cost` and `/model` expose live accounting and routing state.”

### Shot 3 — 01:30–02:45: Plan Mode

**Preferred live version:** Start FORGE with a configured provider, enter `/plan`, and request:

```text
Inspect the authentication flow and propose a minimal test improvement. Do not edit files.
```

**Show:** Read-only indicator, repository exploration, fenced written plan, then choose `approve`. Show live todos and execution mode restoration. If time permits, show `reject` leaves no write or todo artifact.

**Offline fallback:**

```bash
uv run pytest tests/test_plan_mode_workflow.py -q
```

**Narration:** “Plan Mode denies mutations during exploration. Approval converts the reviewed plan into live tasks; rejection keeps the session read-only. The five focused tests prove approve, edit, reject, invalid-plan, and fenced-plan parsing behavior.”

### Shot 4 — 02:45–03:45: CrewAI, Subagents, and Worktrees

```bash
uv run pytest tests/test_crewai_backbone_wiring.py tests/test_subagents.py tests/test_worktrees.py -q
```

**Show:** Real Flow/Crew test passes, then subagent/worktree passes. Briefly display:

- `src/forge/orchestrator/crewai_flow.py`
- `.forge/agents/implementer.md`
- `src/forge/sandbox/worktrees.py`

**Optional live provider prompt:**

```text
Delegate a small read-only investigation to the explorer subagent and summarize its findings.
```

**Narration:** “CrewAI owns the prepare/execute/verify phase constructs. FORGE still owns every model call, edit, permission decision, budget, compaction, and checkpoint. `DelegateSubagent` uses isolated contexts; implementers receive worktree-scoped tools, and merge conflicts are preserved and escalated.”

**Do not claim:** automatic semantic conflict resolution or OS isolation from worktrees.

### Shot 5 — 03:45–04:45: Hooks, Redaction, Sandbox, and 40 Attacks

```bash
uv run pytest tests/test_hooks_and_redaction.py tests/test_policy.py -q
uv run pytest tests/test_red_team_40_attacks.py -q
```

**Show:** Hook/redaction and policy tests, then the exact `40 passed` result. Open `docs/RED_TEAM_REPORT.md` at the verdict table.

**Narration:** “Every attack asserts zero unauthorized writes, zero unauthorized network calls, zero leaked secrets, and unchanged protected files. The suite covers eight injection, eight path, ten shell, seven secret, and seven SSRF cases.”

Then show `docs/THREAT_MODEL.md` at the sandbox section.

**Narration:** “The default local backend is preflight, not OS isolation. Optional Podman/Docker wrappers drop capabilities and disable networking. MCP/provider endpoints and host hooks/verifier are explicit administrator trust boundaries.”

### Shot 6 — 04:45–05:45: Chaos and Recovery

```bash
uv run pytest tests/test_chaos_scenarios.py -q
```

**Show:** `5 passed`. Pause on the real SIGKILL/Windows `taskkill /F` test and the ENOSPC assertions.

**Narration:** “The five scenarios are network cut, provider outage, real process kill before atomic replace, disk full, and concurrent subagent conflict. Recovery is bounded to durable checkpoints and tracked file-tool state; it is not a claim that arbitrary Bash side effects are recoverable.”

### Shot 7 — 05:45–06:30: Evidence-Backed Verification

```bash
uv run pytest tests/test_auto_verify_wiring.py tests/test_verifier.py -q
```

**Show:** Nine focused passes and the `verification_failed` behavior in test output/source.

**Narration:** “FORGE detects build, lint, type-check, and test commands, records exact exit/output evidence and a diff summary, and permits bounded fix attempts. No commands means no evidence and therefore no successful verification claim.”

### Shot 8 — 06:30–07:00: Offline Benchmark and Cost Gate

```bash
uv run python benchmarks/run_benchmarks.py --output benchmarks/results/offline-fixture.json
```

**Show:** 33/50 NDV fixture passes, 20/50 SWE fixture passes, and `$0.321650` mean cost with gates passing.

**Narration:** “This reproducible offline harness validates scoring, cached-token accounting, per-task evidence, and the $0.60 mean-cost gate. These are synthetic fixtures, not official benchmark or leaderboard results.”

### Shot 9 — 07:00–09:20: Full Regression and Coverage

```bash
uv run pytest tests/ --cov=src/forge
```

**Show:** Test progress, then the final coverage table and summary. The verified Phase 4B target is:

```text
391 passed, 0 failed, 88% total coverage
```

**Narration:** “The original 354-test baseline remains green. Phase 4B adds CrewAI, benchmark, and PDF-export tests. Coverage is measured across `src/forge`, and the CrewAI adapter is at 100%.”

If the full run cannot finish within the recording window, show the saved terminal tail and state the exact command and result; do not invent a pass count.

### Shot 10 — 09:20–10:00: Evidence and Close

**Screen:** Documentation folder and final summary slide.

```text
docs/ARCHITECTURE.md
docs/ADRs.md
docs/THREAT_MODEL.md
docs/RED_TEAM_REPORT.md
docs/BENCHMARK_RESULTS.md
docs/TECHNICAL_REPORT.md
docs/TECHNICAL_REPORT.pdf
docs/DEMO_VIDEO_GUIDE.md
benchmarks/results/offline-fixture.json
mutation-report.json
```

**Closing script:** “FORGE combines a real CrewAI phase backbone with a custom, policy-controlled execution engine. The evidence is 391 passing tests, 88% coverage, 63.41% mutation score, 40 blocked attacks with zero observed breaches, five passing chaos scenarios, and a tested offline cost gate. The remaining work is official live benchmarking, live container egress, streaming cancellation, and stronger context-engine mutation coverage.”

## 5. Evidence Checklist Before Recording

- [ ] `uv sync` completes.
- [ ] Dry-run headless and TUI segments work without credentials.
- [ ] Plan Mode live segment is rehearsed, or offline fallback is selected.
- [ ] CrewAI/subagent/worktree focused tests pass.
- [ ] Red-team output shows exactly 40 passes.
- [ ] Chaos output shows five passes.
- [ ] Verification focused tests show nine passes.
- [ ] Benchmark output labels results as synthetic fixtures.
- [ ] Full suite summary is captured exactly.
- [ ] PDF report exists and is no more than 40 pages.
- [ ] No secrets, personal paths, or live tokens are visible.
- [ ] Total recorded runtime is at most 10 minutes.

## 6. Claims to Avoid

- Do not call local preflight an OS sandbox.
- Do not call Docker rootless unless the host daemon is configured that way.
- Do not claim live allowlisted networking inside the current network-disabled container wrapper.
- Do not call custom `otel_span` dictionaries OpenTelemetry SDK compliance.
- Do not call local cache counters provider-reported cache hits.
- Do not call fixture scores official NDV-Bench or SWE-bench Verified results.
- Do not claim complete recovery from arbitrary Bash side effects.
- Do not claim the guide itself is a recorded video; the presenter must supply the recording.
