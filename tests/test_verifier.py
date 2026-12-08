import json
import sys
from pathlib import Path
from forge.orchestrator.verifier import (
    SelfVerificationEngine,
    VerificationCommand,
    detect_project_commands,
)


def test_detect_project_commands_for_python_and_node(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text("[tool.ruff]\n[tool.mypy]\n[tool.pytest.ini_options]\n", encoding="utf-8")
    (tmp_path / "package.json").write_text(
        json.dumps({"scripts": {"build": "tsc", "lint": "eslint .", "test": "vitest"}}),
        encoding="utf-8",
    )

    cmds = detect_project_commands(tmp_path)
    stages_and_cmds = {(c.stage, c.command) for c in cmds}

    assert ("lint", "ruff check .") in stages_and_cmds
    assert ("typecheck", "mypy .") in stages_and_cmds
    assert ("test", "pytest -v") in stages_and_cmds
    assert ("build", "npm run build") in stages_and_cmds
    assert ("test", "npm test") in stages_and_cmds


def test_detect_project_commands_uses_explicit_forge_verification_config(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text(
        "[tool.forge.verification]\n"
        "build = 'uv run python -m compileall -q src/forge'\n"
        "test = 'uv run pytest tests/test_context_engine.py -q'\n"
        "[tool.pytest.ini_options]\n"
        "testpaths = ['tests']\n",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()

    commands = detect_project_commands(tmp_path)

    assert [(command.stage, command.command) for command in commands] == [
        ("build", "uv run python -m compileall -q src/forge"),
        ("test", "uv run pytest tests/test_context_engine.py -q"),
    ]


def test_detect_project_commands_falls_back_when_pyproject_toml_is_invalid(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text(
        "[tool.forge.verification\n",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()

    commands = detect_project_commands(tmp_path)

    assert [(command.stage, command.command) for command in commands] == [
        ("test", "pytest -v")
    ]


def test_verifier_never_reports_success_without_evidence(tmp_path: Path):
    engine = SelfVerificationEngine(tmp_path, commands=[])
    report = engine.verify_once()

    assert report.passed is False
    assert "evidence required" in report.format_evidence_report().lower()


def test_verifier_iterates_until_green_and_quotes_output(tmp_path: Path):
    flag_file = tmp_path / "fixed.flag"

    # Command fails until fixed.flag is created by fix_callback
    check_cmd = (
        f'"{sys.executable}" -c '
        f'"import pathlib, sys; '
        f'ok = pathlib.Path(\'fixed.flag\').exists(); '
        f'print(\'ALL GREEN\' if ok else \'BROKEN BUILD\'); '
        f'sys.exit(0 if ok else 1)"'
    )

    def apply_fix(failed_outcomes):
        assert failed_outcomes[-1].ok is False
        assert "BROKEN BUILD" in failed_outcomes[-1].stdout
        flag_file.write_text("fixed", encoding="utf-8")
        return True

    engine = SelfVerificationEngine(
        tmp_path,
        commands=[VerificationCommand(stage="test", command=check_cmd)],
    )
    report = engine.verify_and_iterate(fix_callback=apply_fix, max_iterations=3)

    assert report.passed is True
    assert report.iterations == 2
    evidence = report.format_evidence_report()
    assert "PASSED" in evidence
    assert "ALL GREEN" in evidence