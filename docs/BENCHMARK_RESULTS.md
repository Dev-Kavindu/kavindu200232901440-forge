# FORGE Benchmark Methodology and Results — D4

> **Proprietary notice — Noob Dev.** FORGE (`NDV-SRS-2026-007`) is confidential proprietary work product of Noob Dev. All rights reserved. Unauthorized reproduction, distribution, or use is prohibited.

## 1. Scope and Interpretation

`benchmarks/run_benchmarks.py` provides a reproducible, network-free evaluation harness for:

- **NDV-Bench fixture sample:** 50 deterministic tasks with a 65% quality threshold.
- **SWE-bench Verified fixture sample:** 50 deterministic tasks with a 35% quality threshold.
- **Cost evaluation:** token-based USD accounting and a mean cost-per-task gate of **$0.60**.

The included datasets are **synthetic regression fixtures**, not official NDV-Bench or SWE-bench Verified instances. Their scores validate the runner, scorer, accounting, and gate logic. They are not external leaderboard results and do not establish FORGE's performance on the official benchmarks. No live model, provider account, dataset download, or network connection is used.

## 2. Harness Design

The runner is standard-library Python and exposes importable functions plus a CLI:

- `builtin_dataset()` creates deterministic 50-task samples.
- `dataset_from_mapping()` validates custom versioned JSON datasets.
- `run_dataset()` executes recorded fixture outputs or a caller-supplied task executor.
- `score_output()` enforces exact, required-fragment, and forbidden-fragment criteria.
- `estimate_cost_usd()` computes cost from uncached input, cached input, and output tokens.
- `summarize_results()` evaluates quality, sample-size, and unrounded mean-cost gates.
- `build_report()` emits dataset fingerprints, aggregate metrics, and per-task evidence.

Each built-in suite contains ten requirement-oriented task patterns repeated across 50 unique IDs. Outputs are deterministic. Failed fixture cases deliberately omit a required marker or include a forbidden marker, exercising both rejection paths. A task passes only when every required fragment is present, no forbidden fragment is present, and an exact criterion matches when supplied.

## 3. Cost Model

For each task:

\[
cost = \frac{(input - cached\_input) \times input\_price + cached\_input \times cached\_price + output \times output\_price}{1{,}000{,}000}
\]

The fixture pricing table is illustrative and explicitly stored in the report:

| Token class | USD per million tokens |
|---|---:|
| Uncached input | $2.50 |
| Cached input | $0.50 |
| Output | $10.00 |

The mean-cost gate is evaluated before display rounding:

\[
mean\_cost = \frac{\sum task\_cost}{task\_count} \leq \$0.60
\]

A small floating-point tolerance prevents binary representation noise from rejecting an exact boundary. The report also shows maximum task cost and whether every task is within the runtime cap. The benchmark gate is a **mean**; one task above $0.60 does not fail it when the mean remains within budget.

## 4. Verified Fixture Results

Command:

```bash
uv run python benchmarks/run_benchmarks.py --output benchmarks/results/offline-fixture.json
```

Exact summary:

```text
Synthetic offline fixture results; not official NDV-Bench or SWE-bench
Verified instances and not an external leaderboard claim.
ndv-bench: 33/50 passed (66.00%, target 65%); mean cost $0.321650; cost gate PASS
swe-bench-verified: 20/50 passed (40.00%, target 35%); mean cost $0.321650; cost gate PASS
Overall: 53/100 passed; mean cost $0.321650; gates PASS
```

| Metric | NDV-Bench fixture | SWE-bench Verified fixture |
|---|---:|---:|
| Tasks | 50 | 50 |
| Passed | 33 | 20 |
| Failed | 17 | 30 |
| Fixture pass rate | 66.00% | 40.00% |
| Quality threshold | 65.00% | 35.00% |
| Quality gate | PASS | PASS |
| Input tokens | 4,740,000 | 4,740,000 |
| Cached input tokens | 383,750 | 383,750 |
| Output tokens | 500,000 | 500,000 |
| Total fixture cost | $16.082500 | $16.082500 |
| Mean cost per task | **$0.321650** | **$0.321650** |
| Maximum task cost | $0.395000 | $0.395000 |
| Mean-cost gate | **PASS** | **PASS** |
| Evaluator errors | 0 | 0 |

Dataset fingerprints in `benchmarks/results/offline-fixture.json`:

- NDV-Bench fixture: `2b61d4511db38801292574c76c0545575e27f276698cd0455fe1610f6bfb5827`
- SWE-bench Verified fixture: `bc12c8afbd013dc78ca64fb6a5e2ecd94cc2f7d36b69ee465977f6e87ca5f644`

The JSON artifact contains all 100 task results, token usage, computed cost, pass/fail status, and any evaluator error.

## 5. Offline Tests

```bash
uv run pytest tests/test_benchmarks_harness.py -q
24 passed
```

The tests verify:

- Deterministic 50-task dataset construction and fingerprints.
- Fixture scoring and the 65%/35% quality thresholds.
- Cached/uncached input and output cost accounting.
- Rejection of negative, non-finite, and inconsistent token data.
- Exact, required-fragment, and forbidden-fragment scoring.
- External executor result normalization and error recording.
- The exact $0.60 mean-cost boundary and above-boundary failure.
- Fifty-task sample-size enforcement for known suites.
- CLI report generation, exit codes, and invalid-dataset handling.

## 6. Custom Dataset Contract

A custom dataset uses this shape:

```json
{
  "schema_version": 1,
  "suite": "custom-suite",
  "notice": "Recorded offline evaluation",
  "pricing": {
    "input_usd_per_million": 2.5,
    "output_usd_per_million": 10.0,
    "cached_input_usd_per_million": 0.5
  },
  "tasks": [
    {
      "id": "task-001",
      "prompt": "Task prompt",
      "exact": "expected output",
      "forbidden": [],
      "fixture_output": "expected output",
      "usage": {
        "input_tokens": 1000,
        "output_tokens": 200,
        "cached_input_tokens": 0
      }
    }
  ]
}
```

Run it with:

```bash
uv run python benchmarks/run_benchmarks.py --dataset path/to/dataset.json --output results.json
```

For programmatic evaluation, `run_dataset(dataset, executor)` accepts an executor returning `TaskExecution` or a mapping with `output` and `usage`. Known suite names receive the 50-task and quality gates; custom suite names receive cost reporting without an invented quality threshold.

## 7. Limitations and Required Next Evidence

1. Fixture pass rates are harness-validation results, not official benchmark scores.
2. Token counts and prices are synthetic; they are not provider invoices or verified current list prices.
3. The harness does not execute repository patches, official graders, containers, or live models.
4. A credible external claim requires licensed/official task data, isolated execution, official grading, recorded provider usage, current price verification, and publication of the complete run artifact.
5. Until that evidence exists, FORGE claims only that the offline evaluation and cost-gate machinery is reproducible and tested.
