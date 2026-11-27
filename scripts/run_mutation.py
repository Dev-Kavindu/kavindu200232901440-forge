"""Run deterministic AST mutants against focused offline pytest suites."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGETS = [
    {
        "module": "src/forge/policy/permissions.py",
        "tests": ["tests/test_policy.py"],
    },
    {
        "module": "src/forge/tools/base.py",
        "tests": ["tests/test_file_tools.py"],
    },
    {
        "module": "src/forge/orchestrator/plan_mode.py",
        "tests": ["tests/test_orchestrator.py::test_plan_mode_approve_and_reject", "tests/test_plan_mode_workflow.py"],
    },
    {
        "module": "src/forge/context/engine.py",
        "tests": ["tests/test_context_engine.py"],
    },
]
COMPARE_REPLACEMENTS = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}
BINOP_REPLACEMENTS = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Div,
    ast.Div: ast.Mult,
}


@dataclass(frozen=True)
class Candidate:
    line: int
    column: int
    kind: str
    index: int
    operator: str


@dataclass(frozen=True)
class Mutant:
    module: str
    candidate: Candidate
    source: str
    tests: tuple[str, ...]

    @property
    def identifier(self) -> str:
        module = Path(self.module).stem
        return f"{module}:{self.candidate.line}:{self.candidate.column}:{self.candidate.kind}:{self.candidate.index}:{self.candidate.operator}"


class CandidateVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.function_depth = 0
        self.candidates: list[Candidate] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.function_depth += 1
        self.generic_visit(node)
        self.function_depth -= 1

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.function_depth += 1
        self.generic_visit(node)
        self.function_depth -= 1

    def _add(self, node: ast.AST, kind: str, operator: str, index: int = 0) -> None:
        if self.function_depth:
            self.candidates.append(Candidate(node.lineno, node.col_offset, kind, index, operator))

    def visit_Compare(self, node: ast.Compare) -> None:
        for index, operator in enumerate(node.ops):
            replacement = COMPARE_REPLACEMENTS.get(type(operator))
            if replacement is not None:
                self._add(node, "compare", f"{type(operator).__name__}_to_{replacement.__name__}", index)
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if isinstance(node.op, (ast.And, ast.Or)):
            replacement = "Or" if isinstance(node.op, ast.And) else "And"
            self._add(node, "boolop", f"{type(node.op).__name__}_to_{replacement}")
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if isinstance(node.op, ast.Not):
            self._add(node, "unary", "remove_not")
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        replacement = BINOP_REPLACEMENTS.get(type(node.op))
        if replacement is not None:
            self._add(node, "binop", f"{type(node.op).__name__}_to_{replacement.__name__}")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, bool):
            self._add(node, "constant", f"bool_{str(node.value).lower()}_flip")
        elif isinstance(node.value, (int, float)):
            replacement = 0 if node.value == 1 else 1 if node.value == 0 else node.value + 1
            self._add(node, "constant", f"number_{node.value}_to_{replacement}")
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        if not isinstance(node.test, ast.UnaryOp) or not isinstance(node.test.op, ast.Not):
            self._add(node, "if", "negate_condition")
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        if isinstance(node.value, ast.Constant) and node.value.value is None:
            self._add(node, "return", "none_to_false")
        self.generic_visit(node)


class SingleMutantTransformer(ast.NodeTransformer):
    def __init__(self, candidate: Candidate) -> None:
        self.candidate = candidate
        self.applied = False

    def _matches(self, node: ast.AST, kind: str, index: int = 0) -> bool:
        return (
            not self.applied
            and kind == self.candidate.kind
            and index == self.candidate.index
            and getattr(node, "lineno", None) == self.candidate.line
            and getattr(node, "col_offset", None) == self.candidate.column
        )

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        if self._matches(node, "compare", self.candidate.index):
            replacement = COMPARE_REPLACEMENTS[type(node.ops[self.candidate.index])]
            node.ops[self.candidate.index] = replacement()
            self.applied = True
            return node
        return self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        if self._matches(node, "boolop"):
            node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
            self.applied = True
            return node
        return self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        if self._matches(node, "unary"):
            self.applied = True
            return node.operand
        return self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        if self._matches(node, "binop"):
            node.op = BINOP_REPLACEMENTS[type(node.op)]()
            self.applied = True
            return node
        return self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if self._matches(node, "constant"):
            if isinstance(node.value, bool):
                node.value = not node.value
            else:
                node.value = 0 if node.value == 1 else 1 if node.value == 0 else node.value + 1
            self.applied = True
            return node
        return node

    def visit_If(self, node: ast.If) -> ast.AST:
        if self._matches(node, "if"):
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
            self.applied = True
            return node
        return self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> ast.AST:
        if self._matches(node, "return"):
            node.value = ast.Constant(value=False)
            self.applied = True
            return node
        return self.generic_visit(node)


def load_config() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)
    settings = project.get("tool", {}).get("mutmut", {})
    targets = settings.get("targets", DEFAULT_TARGETS)
    if not isinstance(targets, list) or not targets:
        raise ValueError("tool.mutmut.targets must be a non-empty list")
    for target in targets:
        if not isinstance(target.get("module"), str) or not isinstance(target.get("tests"), list):
            raise ValueError("Each mutation target needs a module and tests list")
    return targets, settings


def generate_mutants(targets: Iterable[dict[str, Any]]) -> list[Mutant]:
    mutants: list[Mutant] = []
    for target in targets:
        module = str(target["module"])
        source = (ROOT / module).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=module)
        visitor = CandidateVisitor()
        visitor.visit(tree)
        for candidate in visitor.candidates:
            mutated_tree = copy.deepcopy(tree)
            transformer = SingleMutantTransformer(candidate)
            mutated_tree = transformer.visit(mutated_tree)
            if not transformer.applied:
                raise RuntimeError(f"Could not apply mutant {candidate}")
            ast.fix_missing_locations(mutated_tree)
            mutated_source = ast.unparse(mutated_tree) + "\n"
            compile(mutated_source, module, "exec")
            mutants.append(Mutant(module, candidate, mutated_source, tuple(target["tests"])))
    return mutants


def _test_environment(mutated_src: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    paths = [str(mutated_src)] if mutated_src is not None else []
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTEST_ADDOPTS"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_tests(tests: Iterable[str], timeout: float, mutated_src: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytest", *tests, "-q", "-p", "no:cacheprovider"],
        cwd=ROOT,
        env=_test_environment(mutated_src),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def run_mutant(mutant: Mutant, timeout: float) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="forge-mutant-") as temporary:
        temp_root = Path(temporary)
        shutil.copytree(ROOT / "src" / "forge", temp_root / "src" / "forge")
        mutated_path = temp_root / mutant.module
        mutated_path.write_text(mutant.source, encoding="utf-8")
        try:
            result = run_tests(mutant.tests, timeout, temp_root / "src")
        except subprocess.TimeoutExpired:
            return {"id": mutant.identifier, "module": mutant.module, "status": "invalid", "reason": "timeout"}
        if result.returncode == 0:
            status = "survived"
        elif result.returncode == 1:
            status = "killed"
        else:
            status = "invalid"
        output = (result.stdout + "\n" + result.stderr).strip()
        return {
            "id": mutant.identifier,
            "module": mutant.module,
            "line": mutant.candidate.line,
            "operator": mutant.candidate.operator,
            "status": status,
            "returncode": result.returncode,
            "output_tail": output[-2000:],
        }


def build_report(results: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    killed = sum(result["status"] == "killed" for result in results)
    survived = sum(result["status"] == "survived" for result in results)
    invalid = sum(result["status"] == "invalid" for result in results)
    valid = killed + survived
    score = round(100.0 * killed / valid, 2) if valid else 0.0
    by_module: dict[str, dict[str, Any]] = {}
    for module in sorted({result["module"] for result in results}):
        module_results = [result for result in results if result["module"] == module]
        module_killed = sum(result["status"] == "killed" for result in module_results)
        module_survived = sum(result["status"] == "survived" for result in module_results)
        module_invalid = sum(result["status"] == "invalid" for result in module_results)
        module_valid = module_killed + module_survived
        by_module[module] = {
            "killed": module_killed,
            "survived": module_survived,
            "invalid": module_invalid,
            "score": round(100.0 * module_killed / module_valid, 2) if module_valid else 0.0,
        }
    return {
        "score": score,
        "threshold": threshold,
        "passed": score >= threshold,
        "total": len(results),
        "killed": killed,
        "survived": survived,
        "invalid": invalid,
        "by_module": by_module,
        "mutants": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=None, help="Per-mutant pytest timeout in seconds")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--max-mutants", type=int, default=None, help="Optional smoke-test limit")
    args = parser.parse_args()

    targets, settings = load_config()
    mutants = generate_mutants(targets)
    if args.max_mutants is not None:
        mutants = mutants[: args.max_mutants]
    if not mutants:
        print("No mutants generated.", file=sys.stderr)
        return 2

    jobs = args.jobs if args.jobs is not None else int(settings.get("jobs", 4))
    timeout = args.timeout if args.timeout is not None else float(settings.get("timeout_seconds", 30))
    threshold = float(settings.get("min_score", 60.0))
    report_path = args.report or ROOT / str(settings.get("report", "mutation-report.json"))
    baseline_tests = list(dict.fromkeys(test for target in targets for test in target["tests"]))
    try:
        baseline = run_tests(baseline_tests, timeout)
    except subprocess.TimeoutExpired:
        print("Baseline mutation tests timed out.", file=sys.stderr)
        return 2
    if baseline.returncode != 0:
        print("Baseline mutation tests failed; fix them before running mutants.\n" + baseline.stdout + baseline.stderr)
        return 2

    print(f"Running {len(mutants)} mutants with {jobs} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        results = list(pool.map(lambda mutant: run_mutant(mutant, timeout), mutants))
    report = build_report(results, threshold)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Mutation score: {report['score']:.2f}% (threshold {threshold:.2f}%)")
    print(f"Killed: {report['killed']} | Survived: {report['survived']} | Invalid: {report['invalid']} | Total: {report['total']}")
    for module, summary in report["by_module"].items():
        print(f"  {module}: {summary['score']:.2f}% ({summary['killed']} killed, {summary['survived']} survived, {summary['invalid']} invalid)")
    print(f"Report: {report_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
