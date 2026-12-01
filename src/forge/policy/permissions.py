import fnmatch
import json
import os
from enum import Enum
from pathlib import Path, PureWindowsPath
from typing import Literal, Optional
from pydantic import BaseModel, Field
from .shell_ast import ParsedCommand, detect_shell, extract_shell_commands
from forge.workspace import WorkspaceExclusionPolicy

READ_ONLY_TOOLS = {"Read", "ReadArtifact", "LoadSkill", "Glob", "Grep", "WebFetch", "SymbolSearch"}
EDIT_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
SAFE_ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template"}
PACKAGE_MANAGER_TOOLS = {"npx"}
PACKAGE_MANAGER_SUBCOMMANDS = {
    "npm": {"install", "i", "ci", "update"},
    "pip": {"install"},
    "pip3": {"install"},
    "uv": {"sync", "add"},
    "yarn": {"install", "add", "upgrade", "update"},
    "pnpm": {"install", "add", "update"},
}


def is_package_manager_command(parsed: ParsedCommand) -> bool:
    """Identify approved package operations without treating arbitrary network commands as package management."""
    executable = parsed.executable.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in (".exe", ".cmd", ".bat"):
        if executable.endswith(suffix):
            executable = executable[: -len(suffix)]
            break
    args = parsed.args
    if executable in {"python", "python3", "py", "pythonw"} and len(args) >= 2 and args[0].lower() == "-m":
        executable = args[1].replace("\\", "/").rsplit("/", 1)[-1].lower()
        args = args[2:]
    if executable in PACKAGE_MANAGER_TOOLS:
        return True
    subcommands = PACKAGE_MANAGER_SUBCOMMANDS.get(executable)
    if subcommands is None:
        return False
    if not args:
        return executable in {"yarn", "pnpm"}
    if executable == "uv" and args[0].lower() == "pip":
        return len(args) > 1 and args[1].lower() == "install"
    return args[0].lower() in subcommands


class PermissionMode(str, Enum):
    ASK = "ask"
    ACCEPT_EDITS = "accept-edits"
    PLAN = "plan"
    BYPASS = "bypass"


class Decision(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class PolicyDecision(BaseModel):
    decision: Decision
    reason: str
    matched_rule: Optional[str] = None


class PermissionRuleSet(BaseModel):
    allow: list[str] = Field(default_factory=list)
    ask: list[str] = Field(default_factory=list)
    deny: list[str] = Field(default_factory=list)


def is_inside_container(marker_root: Optional[Path | str] = None) -> bool:
    """Detect real container markers; ambient environment variables are not trusted."""
    root = Path(marker_root).resolve() if marker_root is not None else Path("/")
    return (root / ".dockerenv").exists() or (root / "run" / ".containerenv").exists()


def _load_rules_file(path: Path) -> Optional[PermissionRuleSet]:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"Could not load permission settings from {path}: {err}") from err
    if not isinstance(payload, dict):
        raise ValueError(f"Permission settings in {path} must be a JSON object.")
    rules = payload.get("permissions", payload)
    if not isinstance(rules, dict):
        raise ValueError(f"The permissions section in {path} must be a JSON object.")
    try:
        return PermissionRuleSet.model_validate({kind: rules.get(kind, []) for kind in ("allow", "ask", "deny")})
    except ValueError as err:
        raise ValueError(f"Invalid permission rules in {path}: {err}") from err


def load_permission_rule_scopes(
    workspace_root: Optional[Path | str] = None,
    user_home: Optional[Path | str] = None,
) -> tuple[Optional[PermissionRuleSet], Optional[PermissionRuleSet], Optional[PermissionRuleSet]]:
    """Load user, project, and local permission scopes in precedence order."""
    workspace = Path(workspace_root or Path.cwd()).resolve()
    home = Path(user_home).expanduser().resolve() if user_home is not None else Path.home().resolve()
    return (
        _load_rules_file(home / ".forge" / "settings.json"),
        _load_rules_file(workspace / ".forge" / "settings.json"),
        _load_rules_file(workspace / ".forge" / "settings.local.json"),
    )


def _merge_rules(base: Optional[PermissionRuleSet], extra: Optional[PermissionRuleSet]) -> Optional[PermissionRuleSet]:
    if base is None:
        return extra
    if extra is None:
        return base
    return PermissionRuleSet(
        allow=[*base.allow, *extra.allow],
        ask=[*base.ask, *extra.ask],
        deny=[*base.deny, *extra.deny],
    )


def _is_sensitive_file(target: str) -> bool:
    """Detect secret/credential files that should require explicit approval on edit."""
    name = Path(target.replace("\\", "/")).name.lower()
    if name in SAFE_ENV_TEMPLATES:
        return False
    if name == ".env" or name.startswith(".env."):
        return True
    if name.endswith((".pem", ".key")):
        return True
    return False


def _match_pattern(rule: str, tool_name: str, target: str) -> bool:
    """
    Match rule patterns like:
- 'Bash(git push:*)'
- 'Edit(src/**)'
- 'Bash' (matches any Bash call)
    """
    rule = rule.replace("\\", "/")
    target = target.replace("\\", "/")
    if "(" not in rule:
        return rule == tool_name

    rule_tool, rest = rule.split("(", 1)
    if rule_tool != tool_name or not rest.endswith(")"):
        return False

    pattern = rest[:-1].strip()
    # Support colon-separated prefix syntax like `git push:*` -> `git push*`
    glob_pattern = pattern.replace(":*", "*")
    return fnmatch.fnmatch(target, glob_pattern)


class PermissionEngine:
    """Layered permission engine with 4 modes, scoped rules, and Shell-AST analysis (FR-04)."""

    def __init__(
        self,
        mode: PermissionMode = PermissionMode.ASK,
        user_rules: Optional[PermissionRuleSet] = None,
        project_rules: Optional[PermissionRuleSet] = None,
        local_rules: Optional[PermissionRuleSet] = None,
        workspace_root: Optional[Path | str] = None,
        user_home: Optional[Path | str] = None,
        auto_load: bool = True,
        container_verified: bool = False,
        exclusion_policy: Optional[WorkspaceExclusionPolicy] = None,
    ) -> None:
        if mode == PermissionMode.BYPASS and not (container_verified or is_inside_container()):
            raise PermissionError(
                "Permission mode 'bypass' is refused outside a container environment."
            )
        self.mode = mode
        self.workspace_root = Path(workspace_root or Path.cwd()).resolve()
        self.exclusion_policy = exclusion_policy or WorkspaceExclusionPolicy((self.workspace_root,))
        loaded = load_permission_rule_scopes(workspace_root, user_home) if auto_load else (None, None, None)
        self.scopes = [
            scope for scope in (
                _merge_rules(loaded[0], user_rules),
                _merge_rules(loaded[1], project_rules),
                _merge_rules(loaded[2], local_rules),
            )
            if scope is not None
        ]

    def _all_rules(self, kind: Literal["allow", "ask", "deny"]) -> list[str]:
        combined: list[str] = []
        for scope in self.scopes:
            combined.extend(getattr(scope, kind))
        return combined

    def _evaluate_single(self, tool_name: str, target: str) -> PolicyDecision:
        if self._is_excluded_reference_target(target):
            return PolicyDecision(
                decision=Decision.DENY,
                reason="Reference-tree paths are excluded from FORGE operations.",
            )
        # 1. DENY always wins across all scopes
        for rule in self._all_rules("deny"):
            if _match_pattern(rule, tool_name, target):
                return PolicyDecision(
                    decision=Decision.DENY,
                    reason=f"Blocked by deny rule: {rule}",
                    matched_rule=rule,
                )

        # 2. PLAN mode is strictly read-only
        if self.mode == PermissionMode.PLAN and tool_name not in READ_ONLY_TOOLS:
            return PolicyDecision(
                decision=Decision.DENY,
                reason=f"Tool '{tool_name}' is not permitted in read-only 'plan' mode.",
            )

        # 3. BYPASS mode (only reachable inside a container)
        if self.mode == PermissionMode.BYPASS:
            return PolicyDecision(decision=Decision.ALLOW, reason="Allowed in container bypass mode.")

        # 4. Explicit ASK rules
        for rule in self._all_rules("ask"):
            if _match_pattern(rule, tool_name, target):
                return PolicyDecision(
                    decision=Decision.ASK,
                    reason=f"Requires user approval due to ask rule: {rule}",
                    matched_rule=rule,
                )

        # 5. Explicit ALLOW rules
        for rule in self._all_rules("allow"):
            if _match_pattern(rule, tool_name, target):
                return PolicyDecision(
                    decision=Decision.ALLOW,
                    reason=f"Allowed by rule: {rule}",
                    matched_rule=rule,
                )

        # 6. Mode defaults
        if tool_name in READ_ONLY_TOOLS:
            return PolicyDecision(decision=Decision.ALLOW, reason="Read-only tool allowed by default.")

        if tool_name == "TodoWrite":
            return PolicyDecision(decision=Decision.ALLOW, reason="Live task list updates are allowed outside Plan Mode.")

        if self.mode == PermissionMode.ACCEPT_EDITS and tool_name in EDIT_TOOLS:
            if _is_sensitive_file(target):
                return PolicyDecision(
                    decision=Decision.ASK,
                    reason=f"Sensitive file '{target}' requires explicit approval even in accept-edits mode.",
                )
            return PolicyDecision(decision=Decision.ALLOW, reason="File edit allowed in accept-edits mode.")

        return PolicyDecision(
            decision=Decision.ASK,
            reason=f"Default policy for '{tool_name}' in '{self.mode.value}' mode requires approval.",
        )

    def _is_excluded_reference_target(self, target: str) -> bool:
        normalized = target.replace("\\", "/")
        if "claude code/src new" in normalized.casefold():
            return True
        path = Path(target.strip().strip("'\""))
        candidates = [path] if path.is_absolute() else [
            parent / path for parent in (self.workspace_root, *self.workspace_root.parents)
        ]
        return any(self.exclusion_policy.is_reference_tree(candidate) for candidate in candidates)

    def _evaluate_redirect_target(self, target: str) -> PolicyDecision:
        """Apply scoped file policy and workspace containment to a redirect path."""
        cleaned = target.strip().strip("'\"")
        if not cleaned or cleaned.isdigit() or cleaned.startswith("&"):
            return PolicyDecision(decision=Decision.ALLOW, reason="File-descriptor redirection does not access a path.")

        decisions = [
            self._evaluate_single("Write", cleaned),
            self._evaluate_single("Read", cleaned),
        ]
        denied = next((decision for decision in decisions if decision.decision == Decision.DENY), None)
        if denied is not None:
            return denied
        if self.mode == PermissionMode.BYPASS:
            return max(decisions, key=lambda decision: {
                Decision.ALLOW: 0, Decision.ASK: 1, Decision.DENY: 2,
            }[decision.decision])

        if any(char in cleaned for char in ("$", "`", "*", "?", "%")) or cleaned.startswith("~"):
            return PolicyDecision(
                decision=Decision.ASK,
                reason=f"Dynamic redirect target '{cleaned}' requires explicit approval.",
            )

        path = Path(cleaned)
        windows_absolute = PureWindowsPath(cleaned).is_absolute() or bool(PureWindowsPath(cleaned).drive)
        if not path.is_absolute():
            if os.name != "nt" and (windows_absolute or cleaned.startswith("\\")):
                return PolicyDecision(
                    decision=Decision.DENY,
                    reason=f"Redirect target '{cleaned}' is outside the workspace.",
                )
            path = self.workspace_root / path
        resolved = path.resolve(strict=False)
        try:
            relative = resolved.relative_to(self.workspace_root)
        except ValueError:
            return PolicyDecision(
                decision=Decision.DENY,
                reason=f"Redirect target '{cleaned}' is outside the workspace.",
            )

        normalized = relative.as_posix()
        decisions.extend([
            self._evaluate_single("Write", normalized),
            self._evaluate_single("Read", normalized),
        ])
        return max(decisions, key=lambda decision: {
            Decision.ALLOW: 0, Decision.ASK: 1, Decision.DENY: 2,
        }[decision.decision])

    def check(self, tool_name: str, target: str) -> PolicyDecision:
        """
        Evaluate a tool call. For Bash commands, parse the shell AST and judge
        every sub-command individually (worst decision wins: DENY > ASK > ALLOW).
        """
        if tool_name != "Bash":
            return self._evaluate_single(tool_name, target)

        parsed_commands = extract_shell_commands(target, detect_shell())
        if not parsed_commands:
            return PolicyDecision(
                decision=Decision.DENY,
                reason="Refused empty or unparseable shell command.",
            )

        worst: Optional[PolicyDecision] = None
        priority = {Decision.ALLOW: 0, Decision.ASK: 1, Decision.DENY: 2}

        for cmd in parsed_commands:
            normalized = " ".join([cmd.executable, *cmd.args]).strip()
            if any(
                self._is_excluded_reference_target(argument)
                for argument in [cmd.executable, *cmd.args, *cmd.redirect_targets]
            ):
                return PolicyDecision(
                    decision=Decision.DENY,
                    reason="Reference-tree paths are excluded from FORGE operations.",
                )
            res = self._evaluate_single("Bash", normalized)
            if (
                res.decision == Decision.ASK
                and res.matched_rule is None
                and is_package_manager_command(cmd)
            ):
                res = PolicyDecision(
                    decision=Decision.ASK,
                    reason="Package-manager command requires approval before dynamic network access.",
                )

            # Redirect targets are independent write/read surfaces and must not bypass scoped rules.
            for redirect_target in cmd.redirect_targets:
                redirect_res = self._evaluate_redirect_target(redirect_target)
                if redirect_res.decision == Decision.DENY:
                    return redirect_res
                if worst is None or priority[redirect_res.decision] > priority[worst.decision]:
                    worst = redirect_res

            # Redirects that write to disk are blocked in plan mode
            if cmd.has_redirect and self.mode == PermissionMode.PLAN:
                return PolicyDecision(
                    decision=Decision.DENY,
                    reason="Shell redirection is forbidden in read-only 'plan' mode.",
                )

            if worst is None or priority[res.decision] > priority[worst.decision]:
                worst = res
                if worst.decision == Decision.DENY:
                    return worst

        return worst  # type: ignore[return-value]