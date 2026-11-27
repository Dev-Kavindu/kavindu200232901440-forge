"""Offline contracts for benchmark scoring, accounting, and acceptance gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.run_benchmarks import (
    DEFAULT_MAX_MEAN_COST_USD,
    QUALITY_THRESHOLDS,
    BenchmarkTask,
    Pricing,
    TaskExecution,
    TaskResult,
    TokenUsage,
    build_report,
    builtin_dataset,
    dataset_fingerprint,
    dataset_from_mapping,
    estimate_cost_usd,
    main,
    run_dataset,
    score_output,
    summarize_results,
)


def _result(cost: float, *, passed: bool = True, task_id: str = "task") -> TaskResult:
    return TaskResult(
        suite="ndv-bench",
        task_id=task_id,
        passed=passed,
        cost_usd=cost,
        usage=TokenUsage(),
    )


def test_builtin_samples_are_deterministic_fifty_task_fixtures():
    first = builtin_dataset("ndv-bench")
    second = builtin_dataset("ndv-bench")

    assert len(first.tasks) == 50
    assert len({task.task_id for task in first.tasks}) == 50
    assert first == second
    assert dataset_fingerprint(first) == dataset_fingerprint(second)
    assert "not official" in first.notice


def test_builtin_runner_meets_quality_and_mean_cost_gates_offline():
    datasets = [builtin_dataset(suite) for suite in QUALITY_THRESHOLDS]
    results = [result for dataset in datasets for result in run_dataset(dataset)]
    report = build_report(datasets, results)

    assert report["mode"] == "offline-fixture"
    assert report["overall"]["task_count"] == 100
    assert report["overall"]["passed"] == 53
    assert report["overall"]["all_gates_passed"] is True
    assert report["suites"]["ndv-bench"]["passed"] == 33
    assert report["suites"]["ndv-bench"]["pass_rate"] == 0.66
    assert report["suites"]["swe-bench-verified"]["passed"] == 20
    assert report["suites"]["swe-bench-verified"]["pass_rate"] == 0.4
    for summary in report["suites"].values():
        assert summary["quality_gate_passed"] is True
        assert summary["sample_size_gate_passed"] is True
        assert summary["cost_gate_passed"] is True
        assert summary["all_tasks_within_runtime_cap"] is True
        assert summary["errors"] == 0
        assert summary["mean_cost_usd"] <= DEFAULT_MAX_MEAN_COST_USD


def test_cost_accounting_separates_cached_input_and_output_tokens():
    usage = TokenUsage(input_tokens=1_000, output_tokens=200, cached_input_tokens=400)
    pricing = Pricing(
        input_usd_per_million=2.0,
        output_usd_per_million=10.0,
        cached_input_usd_per_million=0.5,
    )

    assert estimate_cost_usd(usage, pricing) == pytest.approx(0.0034)


@pytest.mark.parametrize(
    "usage",
    [
        TokenUsage(input_tokens=-1),
        TokenUsage(output_tokens=-1),
        TokenUsage(input_tokens=10, cached_input_tokens=11),
        TokenUsage(input_tokens=True),
    ],
)
def test_cost_accounting_rejects_invalid_usage(usage: TokenUsage):
    with pytest.raises(ValueError):
        estimate_cost_usd(usage, Pricing())


@pytest.mark.parametrize(
    "pricing",
    [
        Pricing(input_usd_per_million=-1),
        Pricing(output_usd_per_million=float("nan")),
        Pricing(cached_input_usd_per_million=float("inf")),
    ],
)
def test_cost_accounting_rejects_invalid_prices(pricing: Pricing):
    with pytest.raises(ValueError):
        estimate_cost_usd(TokenUsage(input_tokens=1), pricing)


def test_cost_accounting_rejects_non_numeric_and_boolean_prices():
    for value in ("not-a-price", True):
        with pytest.raises(ValueError, match="finite, numeric"):
            estimate_cost_usd(
                TokenUsage(input_tokens=1),
                Pricing(input_usd_per_million=value),
            )


@pytest.mark.parametrize(
    ("task", "output", "expected"),
    [
        (BenchmarkTask("custom", "exact", "p", exact="ok"), "ok", True),
        (BenchmarkTask("custom", "exact", "p", exact="ok"), "ok\n", False),
        (
            BenchmarkTask("custom", "required", "p", expected_all=("alpha", "beta")),
            "beta then alpha",
            True,
        ),
        (
            BenchmarkTask("custom", "required", "p", expected_all=("alpha", "beta")),
            "alpha only",
            False,
        ),
        (
            BenchmarkTask("custom", "forbidden", "p", expected_all=("safe",), forbidden=("unsafe",)),
            "safe but unsafe",
            False,
        ),
    ],
)
def test_output_scoring_enforces_exact_required_and_forbidden_criteria(
    task: BenchmarkTask, output: str, expected: bool
):
    assert score_output(task, output) is expected


def test_dataset_validation_rejects_duplicate_ids_and_incomplete_fixture_costs():
    duplicate = {
        "schema_version": 1,
        "suite": "custom",
        "tasks": [
            {"id": "same", "prompt": "one", "exact": "ok"},
            {"id": "same", "prompt": "two", "exact": "ok"},
        ],
    }
    with pytest.raises(ValueError, match="Duplicate task id"):
        dataset_from_mapping(duplicate)

    missing_usage = {
        "schema_version": 1,
        "suite": "custom",
        "tasks": [{"id": "one", "prompt": "one", "exact": "ok", "fixture_output": "ok"}],
    }
    with pytest.raises(ValueError, match="needs usage"):
        dataset_from_mapping(missing_usage)


def test_external_executor_results_are_scored_and_costed():
    dataset = dataset_from_mapping(
        {
            "schema_version": 1,
            "suite": "custom",
            "pricing": {
                "input_usd_per_million": 1.0,
                "output_usd_per_million": 2.0,
                "cached_input_usd_per_million": 0.25,
            },
            "tasks": [
                {"id": "one", "prompt": "return ok", "exact": "ok"},
                {"id": "two", "prompt": "return bad", "exact": "ok"},
            ],
        }
    )

    def executor(task: BenchmarkTask) -> dict[str, object]:
        return {
            "output": "ok" if task.task_id == "one" else "not ok",
            "usage": {"input_tokens": 1_000, "output_tokens": 500},
        }

    results = run_dataset(dataset, executor)

    assert [result.passed for result in results] == [True, False]
    assert results[0].cost_usd == pytest.approx(0.002)
    assert results[1].cost_usd == pytest.approx(0.002)


def test_executor_failure_is_recorded_as_a_failed_task():
    dataset = dataset_from_mapping(
        {
            "schema_version": 1,
            "suite": "custom",
            "tasks": [{"id": "one", "prompt": "fail", "exact": "ok"}],
        }
    )

    def executor(task: BenchmarkTask) -> TaskExecution:
        raise RuntimeError("offline evaluator failure")

    result = run_dataset(dataset, executor)[0]

    assert result.passed is False
    assert result.cost_usd == 0.0
    assert "RuntimeError: offline evaluator failure" in result.error


def test_mean_cost_gate_uses_unrounded_mean_and_allows_one_above_cap_task():
    boundary = summarize_results([_result(0.40, task_id="one"), _result(0.80, task_id="two")])
    above = summarize_results(
        [_result(0.40, task_id="one"), _result(0.800001, task_id="two")]
    )

    assert boundary["suites"]["ndv-bench"]["mean_cost_usd"] == 0.6
    assert boundary["suites"]["ndv-bench"]["cost_gate_passed"] is True
    assert boundary["suites"]["ndv-bench"]["all_tasks_within_runtime_cap"] is False
    assert above["suites"]["ndv-bench"]["cost_gate_passed"] is False


def test_summary_enforces_fifty_task_sample_size_for_known_suites():
    summary = summarize_results([_result(0.10)])

    assert summary["suites"]["ndv-bench"]["sample_size_gate_passed"] is False
    assert summary["overall"]["all_gates_passed"] is False


def test_cli_writes_complete_json_report_and_passes(tmp_path: Path, capsys):
    output = tmp_path / "benchmark-report.json"

    exit_code = main(["--output", str(output)])
    captured = capsys.readouterr()
    report = json.loads(output.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert "Synthetic offline fixture results" in captured.out
    assert report["overall"]["task_count"] == 100
    assert report["overall"]["passed"] == 53
    assert report["overall"]["all_gates_passed"] is True
    assert set(report["datasets"]) == set(QUALITY_THRESHOLDS)
    assert all(len(dataset["fingerprint"]) == 64 for dataset in report["datasets"].values())
    assert len(report["tasks"]) == 100


def test_cli_returns_failure_when_cost_gate_is_not_met(tmp_path: Path):
    output = tmp_path / "expensive-report.json"

    exit_code = main(["--suite", "ndv-bench", "--max-mean-cost", "0", "--output", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))

    assert exit_code == 1
    assert report["overall"]["all_gates_passed"] is False
    assert report["suites"]["ndv-bench"]["cost_gate_passed"] is False


def test_cli_rejects_invalid_dataset_with_structured_error(tmp_path: Path, capsys):
    dataset = tmp_path / "invalid.json"
    dataset.write_text(json.dumps({"schema_version": 99, "suite": "custom", "tasks": []}))

    exit_code = main(["--dataset", str(dataset)])

    assert exit_code == 2
    assert "schema_version must be 1" in capsys.readouterr().err
