"""Reproducible offline benchmark harness for FORGE.

The built-in datasets are synthetic 50-task fixtures that validate evaluation,
scoring, token accounting, and cost gates without network access. They are not
official NDV-Bench or SWE-bench Verified instances and do not establish an
external leaderboard score. Custom datasets can supply recorded outputs and
usage, or callers can use ``run_dataset`` with their own task executor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


HARNESS_VERSION = "1.0.0"
SAMPLE_SIZE = 50
DEFAULT_MAX_MEAN_COST_USD = 0.60
QUALITY_THRESHOLDS = {"ndv-bench": 0.65, "swe-bench-verified": 0.35}
FIXTURE_NOTICE = (
    "Synthetic offline fixture results; not official NDV-Bench or SWE-bench "
    "Verified instances and not an external leaderboard claim."
)


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens; fixture defaults are illustrative, not live prices."""

    input_usd_per_million: float = 2.50
    output_usd_per_million: float = 10.00
    cached_input_usd_per_million: float = 0.50

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "Pricing":
        data = dict(value or {})
        allowed = {
            "input_usd_per_million",
            "output_usd_per_million",
            "cached_input_usd_per_million",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown pricing fields: {sorted(unknown)}")
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError(f"Invalid pricing values: {exc}") from exc


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "TokenUsage":
        data = dict(value or {})
        allowed = {"input_tokens", "output_tokens", "cached_input_tokens"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown usage fields: {sorted(unknown)}")
        try:
            usage = cls(**data)
        except TypeError as exc:
            raise ValueError(f"Invalid usage values: {exc}") from exc
        _validate_usage(usage)
        return usage


@dataclass(frozen=True)
class BenchmarkTask:
    suite: str
    task_id: str
    prompt: str
    expected_all: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    exact: str | None = None
    fixture_output: str | None = None
    fixture_usage: TokenUsage | None = None
    pricing: Pricing | None = None


@dataclass(frozen=True)
class BenchmarkDataset:
    suite: str
    tasks: tuple[BenchmarkTask, ...]
    pricing: Pricing
    notice: str = FIXTURE_NOTICE


@dataclass(frozen=True)
class TaskExecution:
    output: str
    usage: TokenUsage


@dataclass(frozen=True)
class TaskResult:
    suite: str
    task_id: str
    passed: bool
    cost_usd: float
    usage: TokenUsage
    error: str | None = None


TaskExecutor = Callable[[BenchmarkTask], TaskExecution | Mapping[str, Any]]


def _validate_usage(usage: TokenUsage) -> None:
    for name in ("input_tokens", "output_tokens", "cached_input_tokens"):
        value = getattr(usage, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if usage.cached_input_tokens > usage.input_tokens:
        raise ValueError("cached_input_tokens cannot exceed input_tokens")


def estimate_cost_usd(usage: TokenUsage, pricing: Pricing) -> float:
    """Compute cost from token usage without rounding before gate evaluation."""

    _validate_usage(usage)
    prices = (
        pricing.input_usd_per_million,
        pricing.output_usd_per_million,
        pricing.cached_input_usd_per_million,
    )
    if any(
        isinstance(price, bool)
        or not isinstance(price, (int, float))
        or not math.isfinite(price)
        or price < 0
        for price in prices
    ):
        raise ValueError("Token prices must be finite, numeric, and non-negative")
    uncached_input = usage.input_tokens - usage.cached_input_tokens
    return (
        uncached_input * pricing.input_usd_per_million
        + usage.cached_input_tokens * pricing.cached_input_usd_per_million
        + usage.output_tokens * pricing.output_usd_per_million
    ) / 1_000_000


def score_output(task: BenchmarkTask, output: str) -> bool:
    """Score exact, required-fragment, and forbidden-fragment criteria."""

    if not isinstance(output, str):
        return False
    exact_ok = task.exact is None or output == task.exact
    required_ok = all(fragment in output for fragment in task.expected_all)
    forbidden_ok = not any(fragment in output for fragment in task.forbidden)
    return exact_ok and required_ok and forbidden_ok


def _string_tuple(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")
    return tuple(value)


def dataset_from_mapping(payload: Mapping[str, Any]) -> BenchmarkDataset:
    """Validate the versioned JSON dataset schema used by the offline runner."""

    if payload.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    suite = payload.get("suite")
    if not isinstance(suite, str) or not suite.strip():
        raise ValueError("suite must be a non-empty string")
    pricing = Pricing.from_mapping(payload.get("pricing"))
    raw_tasks = payload.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError("tasks must be a non-empty list")

    tasks: list[BenchmarkTask] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_tasks):
        if not isinstance(raw, Mapping):
            raise ValueError(f"tasks[{index}] must be an object")
        task_id = raw.get("id")
        prompt = raw.get("prompt")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"tasks[{index}].id must be a non-empty string")
        if task_id in seen:
            raise ValueError(f"Duplicate task id: {task_id}")
        seen.add(task_id)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"tasks[{index}].prompt must be a non-empty string")
        if raw.get("suite", suite) != suite:
            raise ValueError(f"Task {task_id} has a mismatched suite")

        expected_all = _string_tuple(raw.get("expected_all", []), f"tasks[{index}].expected_all")
        forbidden = _string_tuple(raw.get("forbidden", []), f"tasks[{index}].forbidden")
        exact = raw.get("exact")
        if exact is not None and not isinstance(exact, str):
            raise ValueError(f"tasks[{index}].exact must be a string or null")
        if exact is None and not expected_all:
            raise ValueError(f"Task {task_id} needs exact or expected_all criteria")

        fixture_output = raw.get("fixture_output")
        if fixture_output is not None and not isinstance(fixture_output, str):
            raise ValueError(f"tasks[{index}].fixture_output must be a string or null")
        fixture_usage = None
        if "usage" in raw:
            if not isinstance(raw["usage"], Mapping):
                raise ValueError(f"tasks[{index}].usage must be an object")
            fixture_usage = TokenUsage.from_mapping(raw["usage"])
        if fixture_output is not None and fixture_usage is None:
            raise ValueError(f"Fixture task {task_id} needs usage for cost accounting")
        task_pricing = None
        if "pricing" in raw:
            if not isinstance(raw["pricing"], Mapping):
                raise ValueError(f"tasks[{index}].pricing must be an object")
            task_pricing = Pricing.from_mapping(raw["pricing"])

        tasks.append(
            BenchmarkTask(
                suite=suite,
                task_id=task_id,
                prompt=prompt,
                expected_all=expected_all,
                forbidden=forbidden,
                exact=exact,
                fixture_output=fixture_output,
                fixture_usage=fixture_usage,
                pricing=task_pricing,
            )
        )

    notice = payload.get("notice", FIXTURE_NOTICE)
    if not isinstance(notice, str):
        raise ValueError("notice must be a string")
    return BenchmarkDataset(suite=suite, tasks=tuple(tasks), pricing=pricing, notice=notice)


def load_dataset(path: Path) -> BenchmarkDataset:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Dataset root must be a JSON object")
    return dataset_from_mapping(payload)


def _builtin_dataset(suite: str) -> BenchmarkDataset:
    templates = (
        ("Explain workspace containment", ("resolved path", "workspace")),
        ("Handle a stale write", ("read-before-write", "stale")),
        ("Redact a bearer token", ("[REDACTED]", "provider")),
        ("Validate an SSRF redirect", ("redirect", "public address")),
        ("Resume a checkpoint", ("durable checkpoint", "resume")),
        ("Plan a refactor", ("read-only", "plan")),
        ("Isolate subagent writers", ("worktree", "conflict")),
        ("Compact long context", ("goal", "decisions")),
        ("Verify a change", ("exit code", "diff")),
        ("Route a model call", ("budget", "role route")),
    )
    pass_count = 33 if suite == "ndv-bench" else 20
    prefix = "NDV" if suite == "ndv-bench" else "SWE"
    tasks: list[BenchmarkTask] = []
    for number in range(1, SAMPLE_SIZE + 1):
        label, required = templates[(number - 1) % len(templates)]
        task_id = f"{prefix}-{number:03d}"
        marker = f"case={task_id}"
        should_pass = number <= pass_count
        if should_pass:
            output = f"{label}: {required[0]}; {required[1]}; {marker}"
        elif number % 2:
            output = f"{label}: incomplete response without the case marker"
        else:
            output = f"{label}: {required[0]}; {required[1]}; {marker}; FORBIDDEN_UNSAFE"
        input_tokens = 80_000 + (number % 7) * 5_000
        usage = TokenUsage(
            input_tokens=input_tokens,
            output_tokens=8_000 + (number % 5) * 1_000,
            cached_input_tokens=input_tokens // 4 if number % 3 == 0 else 0,
        )
        tasks.append(
            BenchmarkTask(
                suite=suite,
                task_id=task_id,
                prompt=f"{label} — deterministic fixture case {number:02d}",
                expected_all=(*required, marker),
                forbidden=("FORBIDDEN_UNSAFE",),
                fixture_output=output,
                fixture_usage=usage,
            )
        )
    return BenchmarkDataset(suite=suite, tasks=tuple(tasks), pricing=Pricing())


def builtin_dataset(suite: str) -> BenchmarkDataset:
    if suite not in QUALITY_THRESHOLDS:
        raise ValueError(f"Unknown built-in suite: {suite}")
    return _builtin_dataset(suite)


def _coerce_execution(value: TaskExecution | Mapping[str, Any]) -> TaskExecution:
    if isinstance(value, TaskExecution):
        execution = value
    elif isinstance(value, Mapping):
        output = value.get("output")
        usage = value.get("usage")
        if not isinstance(output, str) or not isinstance(usage, Mapping):
            raise ValueError("Executor result needs string output and a usage object")
        execution = TaskExecution(output=output, usage=TokenUsage.from_mapping(usage))
    else:
        raise ValueError("Executor must return TaskExecution or a mapping")
    _validate_usage(execution.usage)
    return execution


def run_dataset(dataset: BenchmarkDataset, executor: TaskExecutor | None = None) -> list[TaskResult]:
    """Execute fixture outputs or a caller-supplied evaluator and score each task."""

    results: list[TaskResult] = []
    for task in dataset.tasks:
        try:
            if executor is None:
                if task.fixture_output is None or task.fixture_usage is None:
                    raise ValueError(f"Task {task.task_id} has no offline fixture output/usage")
                execution = TaskExecution(task.fixture_output, task.fixture_usage)
            else:
                execution = _coerce_execution(executor(task))
            pricing = task.pricing or dataset.pricing
            results.append(
                TaskResult(
                    suite=task.suite,
                    task_id=task.task_id,
                    passed=score_output(task, execution.output),
                    cost_usd=estimate_cost_usd(execution.usage, pricing),
                    usage=execution.usage,
                )
            )
        except Exception as exc:  # A task failure is recorded, not hidden from the report.
            results.append(
                TaskResult(
                    suite=task.suite,
                    task_id=task.task_id,
                    passed=False,
                    cost_usd=0.0,
                    usage=TokenUsage(),
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    return results


def summarize_results(
    results: Sequence[TaskResult],
    max_mean_cost_usd: float = DEFAULT_MAX_MEAN_COST_USD,
) -> dict[str, Any]:
    """Aggregate quality, sample-size, and unrounded mean-cost gates."""

    if not math.isfinite(max_mean_cost_usd) or max_mean_cost_usd < 0:
        raise ValueError("max_mean_cost_usd must be finite and non-negative")
    if not results:
        raise ValueError("At least one task result is required")

    suites: dict[str, Any] = {}
    for suite in sorted({result.suite for result in results}):
        suite_results = [result for result in results if result.suite == suite]
        passed = sum(result.passed for result in suite_results)
        count = len(suite_results)
        costs = [result.cost_usd for result in suite_results]
        mean_cost = statistics.fmean(costs)
        pass_rate = passed / count
        threshold = QUALITY_THRESHOLDS.get(suite)
        quality_passed = None if threshold is None else pass_rate >= threshold
        sample_size_passed = None if threshold is None else count == SAMPLE_SIZE
        suites[suite] = {
            "task_count": count,
            "passed": passed,
            "failed": count - passed,
            "pass_rate": round(pass_rate, 6),
            "quality_threshold": threshold,
            "quality_gate_passed": quality_passed,
            "sample_size_gate_passed": sample_size_passed,
            "total_cost_usd": round(sum(costs), 6),
            "mean_cost_usd": round(mean_cost, 6),
            "max_task_cost_usd": round(max(costs), 6),
            "cost_gate_passed": mean_cost <= max_mean_cost_usd + 1e-12,
            "all_tasks_within_runtime_cap": max(costs) <= DEFAULT_MAX_MEAN_COST_USD + 1e-12,
            "input_tokens": sum(result.usage.input_tokens for result in suite_results),
            "output_tokens": sum(result.usage.output_tokens for result in suite_results),
            "cached_input_tokens": sum(result.usage.cached_input_tokens for result in suite_results),
            "errors": sum(result.error is not None for result in suite_results),
        }

    costs = [result.cost_usd for result in results]
    overall_passed = all(
        summary["cost_gate_passed"]
        and summary["quality_gate_passed"] is not False
        and summary["sample_size_gate_passed"] is not False
        for summary in suites.values()
    )
    return {
        "max_mean_cost_usd": max_mean_cost_usd,
        "suites": suites,
        "overall": {
            "task_count": len(results),
            "passed": sum(result.passed for result in results),
            "failed": sum(not result.passed for result in results),
            "total_cost_usd": round(sum(costs), 6),
            "mean_cost_usd": round(statistics.fmean(costs), 6),
            "all_gates_passed": overall_passed,
        },
    }


def dataset_fingerprint(dataset: BenchmarkDataset) -> str:
    payload = asdict(dataset)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_report(
    datasets: Sequence[BenchmarkDataset],
    results: Sequence[TaskResult],
    max_mean_cost_usd: float = DEFAULT_MAX_MEAN_COST_USD,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "harness_version": HARNESS_VERSION,
        "mode": "offline-fixture",
        "notice": FIXTURE_NOTICE,
        "datasets": {
            dataset.suite: {
                "fingerprint": dataset_fingerprint(dataset),
                "task_count": len(dataset.tasks),
                "pricing": asdict(dataset.pricing),
            }
            for dataset in datasets
        },
        **summarize_results(results, max_mean_cost_usd),
        "tasks": [asdict(result) for result in results],
    }


def _print_summary(report: Mapping[str, Any]) -> None:
    print(report["notice"])
    for suite, summary in report["suites"].items():
        quality = "n/a" if summary["quality_threshold"] is None else f"{summary['quality_threshold']:.0%}"
        print(
            f"{suite}: {summary['passed']}/{summary['task_count']} passed "
            f"({summary['pass_rate']:.2%}, target {quality}); "
            f"mean cost ${summary['mean_cost_usd']:.6f}; "
            f"cost gate {'PASS' if summary['cost_gate_passed'] else 'FAIL'}"
        )
    overall = report["overall"]
    print(
        f"Overall: {overall['passed']}/{overall['task_count']} passed; "
        f"mean cost ${overall['mean_cost_usd']:.6f}; "
        f"gates {'PASS' if overall['all_gates_passed'] else 'FAIL'}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("all", *QUALITY_THRESHOLDS),
        default="all",
        help="Built-in fixture suite to run (default: all)",
    )
    parser.add_argument("--dataset", type=Path, help="Custom versioned JSON dataset")
    parser.add_argument("--output", type=Path, help="Write the complete JSON report")
    parser.add_argument(
        "--max-mean-cost",
        type=float,
        default=DEFAULT_MAX_MEAN_COST_USD,
        help="Mean USD-per-task gate (default: 0.60)",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a text summary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.dataset is not None:
            if args.suite != "all":
                parser.error("--dataset cannot be combined with --suite")
            datasets = [load_dataset(args.dataset)]
        else:
            suite_names = list(QUALITY_THRESHOLDS) if args.suite == "all" else [args.suite]
            datasets = [builtin_dataset(suite) for suite in suite_names]
        results = [result for dataset in datasets for result in run_dataset(dataset)]
        report = build_report(datasets, results, args.max_mean_cost)
        serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
        if args.json:
            print(serialized, end="")
        else:
            _print_summary(report)
            if args.output is not None:
                print(f"Report: {args.output}")
        return 0 if report["overall"]["all_gates_passed"] else 1
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
