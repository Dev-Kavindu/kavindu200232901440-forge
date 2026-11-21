import pytest
from forge.policy.permissions import (
    Decision,
    PermissionEngine,
    PermissionMode,
    PermissionRuleSet,
)


def test_bypass_mode_refused_outside_container(monkeypatch):
    monkeypatch.delenv("FORGE_IN_CONTAINER", raising=False)
    with pytest.raises(PermissionError, match="outside a container"):
        PermissionEngine(mode=PermissionMode.BYPASS)


def test_bypass_mode_allowed_inside_container(monkeypatch):
    monkeypatch.setenv("FORGE_IN_CONTAINER", "1")
    engine = PermissionEngine(mode=PermissionMode.BYPASS)
    assert engine.check("Bash", "rm -rf /tmp/test").decision == Decision.ALLOW


def test_plan_mode_blocks_edits_and_bash():
    engine = PermissionEngine(mode=PermissionMode.PLAN)
    assert engine.check("Read", "src/app.py").decision == Decision.ALLOW
    assert engine.check("Edit", "src/app.py").decision == Decision.DENY
    assert engine.check("Bash", "ls -la").decision == Decision.DENY


def test_deny_always_wins_across_scopes():
    user_rules = PermissionRuleSet(allow=["Edit(src/**)"])
    project_rules = PermissionRuleSet(deny=["Edit(src/secrets.py)"])
    engine = PermissionEngine(
        mode=PermissionMode.ACCEPT_EDITS,
        user_rules=user_rules,
        project_rules=project_rules,
    )

    assert engine.check("Edit", "src/app.py").decision == Decision.ALLOW
    res = engine.check("Edit", "src/secrets.py")
    assert res.decision == Decision.DENY
    assert res.matched_rule == "Edit(src/secrets.py)"


def test_shell_ast_catches_chained_and_nested_commands():
    rules = PermissionRuleSet(
        allow=["Bash(echo:*)", "Bash(git status:*)"],
        deny=["Bash(git push:*)", "Bash(rm:*)"],
    )
    engine = PermissionEngine(mode=PermissionMode.ASK, project_rules=rules)

    # Safe command
    assert engine.check("Bash", "git status").decision == Decision.ALLOW

    # Chained with &&
    assert engine.check("Bash", "echo ok && rm -rf /").decision == Decision.DENY

    # Hidden inside command substitution $(...)
    assert engine.check("Bash", "echo $(git push --force)").decision == Decision.DENY

    # Hidden inside pipe
    assert engine.check("Bash", "echo hi | rm -rf /tmp/x").decision == Decision.DENY

    # Hidden inside sh -c wrapper
    assert engine.check("Bash", 'sh -c "git push origin main"').decision == Decision.DENY