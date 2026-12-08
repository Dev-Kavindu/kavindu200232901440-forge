# FORGE Focused Verification Report

**Specification:** NDV-SRS-2026-007  
**Scope:** Current architecture and validation status for model routing, provider streaming/cancellation, context accounting, semantic code indexing, verification, and the previously delivered workflow features.

## Results

| Evidence | Result |
|---|---:|
| Full offline test suite | **737 passed, 4 skipped, 0 failed** |
| Tests collected | **741** |
| Line coverage | **86.24%** |
| Coverage requirement | **85%** |
| Targeted regression suite | **102 passed** |
| Configured verifier | Four offline stages: build, lint, typecheck, and test |

The full-suite command was `uv run pytest tests/ --cov=src/forge --cov-report=term:skip-covered --cov-fail-under=85`, executed from the FORGE repository root on Windows with Python 3.12.10. The four skips are platform/optional-condition skips.

## Changes and evidence

| Area | Behavior now verified | Focused evidence |
|---|---|---|
| Model routing | Gemini free-tier fallback follows `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-3.6-flash` → `gemini-3.8-flash`, stays on a healthy active fallback when cooldowns expire, and uses thread-safe request-slot pacing. Pool expansion does not increase ordinary 5xx/transport retries. | `tests/test_model_router.py` |
| Provider streaming | OpenAI-compatible streaming and Gemini SSE streaming support token-chunk cancellation through `cancel_event` and `StreamInterruptedError`; HTTP response headers are handled safely when absent in mocks. | `tests/test_runtime_integration.py`, `tests/test_chaos_scenarios.py` |
| Context and code index | Provider-aware token counters calibrate against actual usage telemetry; cache hit-rate tracking targets at least 60%; extractive compaction is available. The index combines Tree-sitter symbols with deterministic 64-dimensional L2-normalized non-negative whole-token vectors and atomic JSON persistence. It does not currently decompose camelCase/snake_case identifiers. | Context, memory, and provider regression coverage |
| TUI `/remember` | Repository remains the default. `--scope global`, `--scope subdirectory --path DIR`, and `--global` are supported; invalid and outside-repository paths are rejected. | `tests/test_tui.py` |
| Headless JSONL | Adds turn start/end and tool start/end progress records. Progress identifies tool and outcome but intentionally omits arguments and output. Session, final result/error records, and exit-code mapping remain intact. Headless progress is distinct from provider token streaming. | `tests/test_headless_and_git.py` |
| Tool-output artifacts | Disk-backed artifacts use the shared atomic temp-file replacement helper; a failed replacement preserves the previous complete file and removes its temporary file. | `tests/test_context_engine.py`, `tests/test_chaos_scenarios.py` |
| Verification config | `[tool.forge.verification]` defines all four offline stages: build, lint, typecheck, and test. Full-suite coverage is above the 85% gate. | `pyproject.toml`; full-suite result above |

## Boundaries and remaining work

- Provider token streaming and mid-stream cancellation are implemented for the supported adapters; provider availability and live-account behavior still require external verification.
- The code index uses deterministic hashed token vectors, not a neural embedding model. Its `<300 ms` search latency is a target, not a measured guarantee.
- Provider-reported cache-hit telemetry is tracked against the `>=60%` target; the target is not asserted as a result of this offline test run.
- This run does not produce official NDV-Bench or SWE-bench results. Synthetic fixture scores are not official evaluations.
- The existing `docs/TECHNICAL_REPORT.pdf` is a prior snapshot; refresh it if it must reflect this latest validation run.

See [README.md](README.md), [docs/workflows-and-verification.md](docs/workflows-and-verification.md), and [docs/architecture.md](docs/architecture.md) for user-facing behavior and implementation boundaries.
