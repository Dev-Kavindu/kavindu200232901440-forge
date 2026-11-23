import fnmatch
import os
from enum import Enum
from pathlib import Path
from typing import Literal, Optional
from pydantic import BaseModel, Field
from .shell_ast import detect_shell, extract_shell_commands

READ_ONLY_TOOLS = {"Read", "Glob", "Grep", "WebFetch", "TodoWrite", "SymbolSearch"}
EDIT_TOOLS = {"Write", "Edit", "MultiEdit"}
SAFE_ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template"}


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


def is_inside_container() -> bool:
    """Detect whether FORGE is running inside a container (Docker/Podman/E2B)."""
    if os.getenv("FORGE_IN_CONTAINER") == "1":
        return True
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        return True
    return False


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
    ) -> None:
        if mode == PermissionMode.BYPASS and not is_inside_container():
            raise PermissionError(
                "Permission mode 'bypass' is refused outside a container environment."
            )
        self.mode = mode
        self.scopes = [r for r in (user_rules, project_rules, local_rules) if r is not None]

    def _all_rules(self, kind: Literal["allow", "ask", "deny"]) -> list[str]:
        combined: list[str] = []
        for scope in self.scopes:
            combined.extend(getattr(scope, kind))
        return combined

    def _evaluate_single(self, tool_name: str, target: str) -> PolicyDecision:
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
            res = self._evaluate_single("Bash", normalized)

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