# FORGE Maintainer and Agent Guide

FORGE is a custom Python autonomous software engineering agent platform. It uses eight decoupled layers and does not require the legacy CrewAI runtime.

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

Runtime composition is implemented in `src/forge/runtime.py`. Changes should preserve the layer boundaries and use the existing Pydantic models and `ToolResult` structures.

## Working Rules

- Keep changes focused and type-safe.
- Enforce workspace containment and policy checks for file and shell operations.
- Keep provider and MCP network calls out of unit tests.
- Preserve offline test behavior and structured error results.
- Add focused tests for behavior changes.
- Do not add real credentials to source, documentation, fixtures, or commits.

## Validation

Run the complete offline suite and coverage report:

```bash
uv run pytest --cov=src/forge
```

For missing-line detail:

```bash
uv run pytest --cov=src/forge --cov-report=term-missing
```

The required quality baseline is 85 tests passing and at least 88% statement coverage.
