# FORGE Maintainer and Agent Guide

FORGE is a custom Python autonomous software engineering agent platform. It uses eight decoupled layers and an opt-in CrewAI `Flow`/`Crew` phase backbone; the existing `ForgeRuntime.run()` execution path remains the default.

## Setup

From the repository root:

```bash
uv sync
```

Use `.env.example` as the credential template. Do not read or commit real secret values from `.env`.

## Repository Layout

The implementation follows the architecture in `docs/ARCHITECTURE.md`:

1. **CLI & Interaction** - `src/forge/main.py` and `src/forge/cli/`
2. **Orchestrator** - `src/forge/orchestrator/`
3. **Tools & MCP** - `src/forge/tools/` and `src/forge/mcp/`
4. **Policy & Security** - `src/forge/policy/`
5. **Context Engine** - `src/forge/context/`
6. **Memory & Index** - `src/forge/memory/`
7. **Sandbox & Worktrees** - `src/forge/sandbox/`
8. **State & Telemetry** - `src/forge/state/`

Runtime composition is implemented in `src/forge/runtime.py`. Changes should preserve the layer boundaries and use the existing Pydantic models and `ToolResult` structures. CrewAI constructs phases only: real model calls, tools, edits, permissions, budgets, compaction, verification, and checkpoints remain FORGE-owned (`docs/ADRs.md`, ADR-001).

## Working Rules

- Keep changes focused and type-safe.
- Enforce workspace containment and policy checks for file and shell operations.
- Keep provider and MCP network calls out of unit tests.
- Preserve offline test behavior and structured error results.
- Add focused tests for behavior changes.
- Do not add real credentials to source, documentation, fixtures, or commits.
- Preserve fail-closed behavior for local sandbox preflight and outbound secret redaction. Do not describe local preflight as OS isolation or MCP/provider endpoints as sandbox-allowlisted.

## Validation

Run the complete offline suite and coverage report:

```bash
uv run pytest tests/ --cov=src/forge
```

For missing-line detail:

```bash
uv run pytest --cov=src/forge --cov-report=term-missing
```

The required quality baseline is every collected test passing, zero failures, and statement coverage above 85%. Run `uv run pytest tests/test_red_team_40_attacks.py -q` after security-boundary changes. See `docs/RED_TEAM_REPORT.md`, `docs/BENCHMARK_RESULTS.md`, and `docs/TECHNICAL_REPORT.md` for Phase 4B evidence.
