# FORGE

FORGE is an autonomous, security-hardened software engineering agent platform. It uses a purpose-built 8-layer architecture with policy-gated tools, provider routing, context management, code memory, isolated workspaces, checkpoints, and replayable telemetry.

## Architecture

1. **CLI & Interaction:** `forge -p`, stream JSON, resume, slash commands, and skills.
2. **Orchestrator:** Agent loop, plan mode, subagents, model routing, budgets, and verification.
3. **Tools & MCP:** Pydantic tool schemas, parallel dispatch, file/Bash/search tools, and MCP.
4. **Policy & Security:** Permission scopes, Shell-AST analysis, hooks, and secret redaction.
5. **Context:** Token counting, compaction, output artifacts, and cache-friendly prompts.
6. **Memory & Index:** Hierarchical `FORGE.md` memory and Python symbol indexing.
7. **Sandbox:** Git worktrees, branch commits, merge locking, and conflict detection.
8. **State & Telemetry:** Atomic checkpoints, rewind/resume, OTel spans, and hash-chained JSONL transcripts.

## Installation

Requirements: Python 3.10–3.13 and `uv`.

```bash
uv sync
```

Configure one or more providers using environment variables:

```bash
OPENAI_API_KEY=...
GEMINI_API_KEY=...
```

Use `.env.example` as a placeholder-only template. Never commit real credentials.

## CLI Usage

Run a prompt in headless mode:

```bash
uv run forge -p "Fix the failing tests" --output-format stream-json
```

Resume a checkpoint:

```bash
uv run forge -p "Continue the implementation" --resume <session-id>
```

Use the offline adapter only for explicit testing or development:

```bash
uv run forge -p "Test FORGE" --dry-run
```

## Tests

Run the complete offline test suite:

```bash
uv run pytest --cov=src/forge --cov-report=term-missing
```

The suite does not require live LLM providers or network access.
