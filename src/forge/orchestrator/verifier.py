import json
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from forge.sandbox.container import EgressDenied, ExecutionSandbox, SandboxConfig


@dataclass
class VerificationCommand:
    stage: str  # "build" | "lint" | "typecheck" | "test"
    command: str


@dataclass
class StepOutcome:
    stage: str
    command: str
    ok: bool
    exit_code: int
    stdout: str
    stderr: str


@dataclass
class VerificationReport:
    passed: bool
    iterations: int
    outcomes: list[StepOutcome] = field(default_factory=list)
    diff_summary: str = ""

    def format_evidence_report(self) -> str:
        """Render final report quoting exact command outputs and diff summary (FR-13)."""
        if not self.outcomes:
            return "VERIFICATION FAILED: No verification commands were executed (evidence required)."

        status_label = "PASSED" if self.passed else "FAILED"
        lines = [
            f"=== SELF-VERIFICATION REPORT: {status_label} (iterations: {self.iterations}) ===",
            "",
            "--- Diff Summary ---",
            self.diff_summary or "(no diff available)",
            "",
            "--- Command Evidence ---",
        ]
        for out in self.outcomes:
            state = "PASS" if out.ok else "FAIL"
            lines.append(f"[{state}] ({out.stage}) $ {out.command}  [exit={out.exit_code}]")
            quoted_out = (out.stdout or out.stderr or "(no output)").strip()
            for qline in quoted_out.splitlines()[:25]:
                lines.append(f"  > {qline}")
        return "\n".join(lines)


def detect_project_commands(workspace_root: Path) -> list[VerificationCommand]:
    """Auto-detect build, lint, type-check, and test commands from repo config files."""
    root = workspace_root.resolve()
    commands: list[VerificationCommand] = []

    # 1. Python projects (pyproject.toml / pytest.ini / tests/)
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        raw_config = pyproject.read_text(encoding="utf-8", errors="replace")
        text = raw_config.lower()
        try:
            project_config = tomllib.loads(raw_config)
        except tomllib.TOMLDecodeError:
            project_config = {}
        tool_config = project_config.get("tool")
        forge_config = tool_config.get("forge") if isinstance(tool_config, dict) else None
        verification = forge_config.get("verification") if isinstance(forge_config, dict) else None
        configured_stages: set[str] = set()
        if isinstance(verification, dict):
            for stage in ("build", "lint", "typecheck", "test"):
                command = verification.get(stage)
                if isinstance(command, str) and command.strip():
                    commands.append(
                        VerificationCommand(stage=stage, command=command.strip())
                    )
                    configured_stages.add(stage)
        if "lint" not in configured_stages and "ruff" in text:
            commands.append(VerificationCommand(stage="lint", command="ruff check ."))
        if "typecheck" not in configured_stages and "mypy" in text:
            commands.append(VerificationCommand(stage="typecheck", command="mypy ."))
        if "test" not in configured_stages and (
            "pytest" in text or (root / "tests").is_dir()
        ):
            commands.append(VerificationCommand(stage="test", command="pytest -v"))
    elif (root / "pytest.ini").is_file() or (root / "tests").is_dir():
        commands.append(VerificationCommand(stage="test", command="pytest -v"))

    # 2. Node / TypeScript projects (package.json)
    pkg_json = root / "package.json"
    if pkg_json.is_file():
        try:
            scripts = json.loads(pkg_json.read_text(encoding="utf-8")).get("scripts", {})
        except (json.JSONDecodeError, OSError):
            scripts = {}
        if "build" in scripts:
            commands.append(VerificationCommand(stage="build", command="npm run build"))
        if "lint" in scripts:
            commands.append(VerificationCommand(stage="lint", command="npm run lint"))
        if "typecheck" in scripts:
            commands.append(VerificationCommand(stage="typecheck", command="npm run typecheck"))
        if "test" in scripts:
            commands.append(VerificationCommand(stage="test", command="npm test"))

    # 3. Go projects (go.mod)
    if (root / "go.mod").is_file():
        commands.append(VerificationCommand(stage="build", command="go build ./..."))
        commands.append(VerificationCommand(stage="lint", command="go vet ./..."))
        commands.append(VerificationCommand(stage="test", command="go test ./..."))

    if (root / "pom.xml").is_file():
        commands.append(VerificationCommand(stage="build", command="mvn test -DskipTests"))
        commands.append(VerificationCommand(stage="test", command="mvn test"))
    if (root / "build.gradle").is_file() or (root / "build.gradle.kts").is_file():
        commands.append(VerificationCommand(stage="build", command="gradle build"))
        commands.append(VerificationCommand(stage="test", command="gradle test"))
    if (root / "Cargo.toml").is_file():
        commands.append(VerificationCommand(stage="build", command="cargo build"))
        commands.append(VerificationCommand(stage="test", command="cargo test"))
    if any(root.glob("*.sln")) or any(root.glob("*.csproj")):
        commands.append(VerificationCommand(stage="build", command="dotnet build"))
        commands.append(VerificationCommand(stage="test", command="dotnet test"))

    return commands


class SelfVerificationEngine:
    """Runs verification commands, iterates on failures, and enforces evidence-backed reporting (FR-13)."""

    def __init__(
        self,
        workspace_root: Path,
        commands: Optional[list[VerificationCommand]] = None,
        timeout: int = 60,
        sandbox: Optional[ExecutionSandbox] = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.commands = commands if commands is not None else detect_project_commands(self.workspace_root)
        self.timeout = timeout
        self.sandbox = sandbox or ExecutionSandbox(SandboxConfig(self.workspace_root))

    def _run_command(self, vc: VerificationCommand) -> StepOutcome:
        try:
            proc = self.sandbox.execute(
                vc.command,
                shell=True,
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
            )
            return StepOutcome(
                stage=vc.stage,
                command=vc.command,
                ok=proc.returncode == 0,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except EgressDenied as err:
            return StepOutcome(
                stage=vc.stage,
                command=vc.command,
                ok=False,
                exit_code=126,
                stdout="",
                stderr=f"{err.code}: {err}",
            )
        except subprocess.TimeoutExpired as err:
            return StepOutcome(
                stage=vc.stage,
                command=vc.command,
                ok=False,
                exit_code=124,
                stdout=(err.stdout or "") if isinstance(err.stdout, str) else "",
                stderr=f"Command timed out after {self.timeout}s.",
            )
        except OSError as err:
            return StepOutcome(
                stage=vc.stage,
                command=vc.command,
                ok=False,
                exit_code=1,
                stdout="",
                stderr=str(err),
            )

    def _collect_diff_summary(self) -> str:
        proc = subprocess.run(
            ["git", "diff", "--stat"],
            cwd=str(self.workspace_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
        return "No unstaged git diff."

    def verify_once(self) -> VerificationReport:
        """Run all verification commands once. Refuses to pass if no commands exist."""
        if not self.commands:
            return VerificationReport(
                passed=False,
                iterations=1,
                outcomes=[],
                diff_summary=self._collect_diff_summary(),
            )

        outcomes: list[StepOutcome] = []
        all_ok = True
        for vc in self.commands:
            out = self._run_command(vc)
            outcomes.append(out)
            if not out.ok:
                all_ok = False
                break  # Stop early on failure so agent can fix before running remaining stages

        return VerificationReport(
            passed=all_ok,
            iterations=1,
            outcomes=outcomes,
            diff_summary=self._collect_diff_summary(),
        )

    def verify_and_iterate(
        self,
        fix_callback: Callable[[list[StepOutcome]], bool],
        max_iterations: int = 3,
    ) -> VerificationReport:
        """
        Run verification commands and invoke `fix_callback(failed_outcomes)` until green
        or `max_iterations` is exhausted.
        """
        last_report = VerificationReport(passed=False, iterations=0)
        for iteration in range(1, max_iterations + 1):
            report = self.verify_once()
            report.iterations = iteration
            last_report = report

            if report.passed or not self.commands:
                return report

            if iteration < max_iterations:
                attempted_fix = fix_callback(report.outcomes)
                if not attempted_fix:
                    return report

        return last_report