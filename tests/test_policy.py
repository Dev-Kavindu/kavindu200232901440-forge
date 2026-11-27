import json
from pathlib import Path

import pytest

from forge.policy.permissions import (
    Decision,
    PermissionEngine,
    PermissionMode,
    PermissionRuleSet,
    is_inside_container,
    load_permission_rule_scopes,
)
from forge.policy.shell_ast import extract_shell_commands


def test_package_manager_commands_ask_before_execution():
    engine = PermissionEngine(mode=PermissionMode.ASK, auto_load=False)

    for command in (
        "npm install",
        "npm install --no-audit --no-fund",
        "npm install --offline",
        "npm install --prefer-offline --no-audit --no-fund",
        "npm ci",
        "npm update",
        "npx create-next-app@latest",
        "yarn",
        "yarn install",
        "pnpm",
        "pnpm install",
        "pip install requests",
        "uv sync",
        "uv add requests",
    ):
        decision = engine.check("Bash", command)
        assert decision.decision == Decision.ASK
        assert "Package-manager command requires approval" in decision.reason


def test_package_manager_explicit_allow_and_deny_rules_still_win():
    allowed = PermissionEngine(
        mode=PermissionMode.ASK,
        project_rules=PermissionRuleSet(allow=["Bash(npm install:*)"]),
        auto_load=False,
    )
    denied = PermissionEngine(
        mode=PermissionMode.ASK,
        project_rules=PermissionRuleSet(deny=["Bash(npm install:*)"]),
        auto_load=False,
    )

    assert allowed.check("Bash", "npm install").decision == Decision.ALLOW
    assert denied.check("Bash", "npm install").decision == Decision.DENY


def test_bypass_mode_refused_outside_container(monkeypatch):
    monkeypatch.delenv("FORGE_IN_CONTAINER", raising=False)
    with pytest.raises(PermissionError, match="outside a container"):
        PermissionEngine(mode=PermissionMode.BYPASS)


def test_bypass_mode_allowed_with_explicit_trusted_injection(monkeypatch):
    monkeypatch.setenv("FORGE_IN_CONTAINER", "1")
    engine = PermissionEngine(mode=PermissionMode.BYPASS, container_verified=True, auto_load=False)
    assert engine.check("Bash", "rm -rf /tmp/test").decision == Decision.ALLOW


def test_bypass_mode_rejects_spoofed_container_environment(monkeypatch):
    monkeypatch.setenv("FORGE_IN_CONTAINER", "1")
    with pytest.raises(PermissionError, match="outside a container"):
        PermissionEngine(mode=PermissionMode.BYPASS, auto_load=False)


def test_container_detection_requires_real_marker(tmp_path: Path):
    assert is_inside_container(tmp_path) is False
    (tmp_path / ".dockerenv").write_text("", encoding="utf-8")
    assert is_inside_container(tmp_path) is True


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


def test_scoped_rules_load_from_user_project_and_local_files(tmp_path: Path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    (home / ".forge").mkdir(parents=True)
    (workspace / ".forge").mkdir(parents=True)
    (home / ".forge" / "settings.json").write_text(json.dumps({
        "permissions": {"ask": ["Bash(python:*)"], "deny": ["Read(secret.md)"]},
    }), encoding="utf-8")
    (workspace / ".forge" / "settings.json").write_text(json.dumps({
        "permissions": {"allow": ["Bash(git status:*)", "Read(secret.md)"]},
    }), encoding="utf-8")
    (workspace / ".forge" / "settings.local.json").write_text(json.dumps({
        "permissions": {"allow": ["Bash(git push:*)"], "deny": ["Bash(git push:*)"]},
    }), encoding="utf-8")

    scopes = load_permission_rule_scopes(workspace, home)
    engine = PermissionEngine(workspace_root=workspace, user_home=home)

    assert all(scope is not None for scope in scopes)
    assert len(engine.scopes) == 3
    assert engine.check("Bash", "python script.py").decision == Decision.ASK
    assert engine.check("Bash", "git status").decision == Decision.ALLOW
    assert engine.check("Bash", "git push origin main").decision == Decision.DENY
    assert engine.check("Read", "secret.md").decision == Decision.DENY


def test_permission_patterns_normalize_windows_separators():
    engine = PermissionEngine(
        mode=PermissionMode.ACCEPT_EDITS,
        project_rules=PermissionRuleSet(allow=["Edit(src/**)"]),
        auto_load=False,
    )

    assert engine.check("Edit", r"src\package\app.py").decision == Decision.ALLOW


def test_invalid_scoped_settings_fail_closed(tmp_path: Path):
    (tmp_path / ".forge").mkdir()
    (tmp_path / ".forge" / "settings.json").write_text("{broken", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not load permission settings"):
        PermissionEngine(workspace_root=tmp_path, user_home=tmp_path / "home")


def test_windows_lexer_parses_chains_substitutions_and_wrappers():
    commands = extract_shell_commands(
        'echo ok && git push --force; echo $(rm -rf C:\\temp)',
        shell_name="powershell.exe",
    )
    executables = {command.executable for command in commands}
    assert {"echo", "git", "rm"}.issubset(executables)

    cmd_commands = extract_shell_commands('cmd /c "echo ok && rm -rf C:\\temp"', shell_name="cmd.exe")
    assert {command.executable for command in cmd_commands} == {"cmd", "echo", "rm"}

    ps_commands = extract_shell_commands(
        'powershell -Command "Write-Output ok; git push --force"',
        shell_name="powershell",
    )
    assert {command.executable for command in ps_commands} == {"powershell", "Write-Output", "git"}

    sh_commands = extract_shell_commands('sh -c "echo ok | rm -rf /tmp/x"', shell_name="cmd.exe")
    assert {command.executable for command in sh_commands} == {"sh", "echo", "rm"}


def test_windows_lexer_handles_redirects_quotes_and_malformed_input():
    redirected = extract_shell_commands('echo hi > output.txt 2>> errors.log', shell_name="powershell")
    assert len(redirected) == 1
    assert redirected[0].executable == "echo"
    assert redirected[0].has_redirect is True

    quoted = extract_shell_commands('echo "a;b && c"', shell_name="powershell")
    assert len(quoted) == 1
    assert quoted[0].args == ["a;b && c"]
    assert extract_shell_commands('echo "unterminated', shell_name="cmd.exe") == []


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


def test_shell_ast_preserves_bash_and_windows_redirect_targets():
    bash_commands = extract_shell_commands(
        'echo hi > .env 2>> errors.log < input.txt',
        shell_name="bash",
    )
    assert bash_commands[0].redirect_targets == [".env", "errors.log", "input.txt"]

    windows_commands = extract_shell_commands(
        'echo hi > .env 2>> errors.log',
        shell_name="powershell",
    )
    assert windows_commands[0].redirect_targets == [".env", "errors.log"]


def test_redirect_targets_enforce_scoped_deny_and_workspace_rules(tmp_path: Path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    engine = PermissionEngine(
        mode=PermissionMode.ACCEPT_EDITS,
        project_rules=PermissionRuleSet(allow=["Bash(echo:*)"], deny=["Write(.env)"]),
        workspace_root=tmp_path,
        auto_load=False,
    )

    assert engine.check("Bash", "echo ok > output.txt").decision == Decision.ALLOW
    denied = engine.check("Bash", "echo secret > .env")
    assert denied.decision == Decision.DENY
    assert denied.matched_rule == "Write(.env)"
    assert engine.check("Bash", "echo escape > ../outside.txt").decision == Decision.DENY
    assert engine.check("Bash", f"echo escape > {outside.as_posix()}").decision == Decision.DENY
    assert engine.check("Bash", "echo dynamic > $OUTPUT_PATH").decision == Decision.ASK
    assert engine.check("Bash", 'sh -c "echo secret > .env"').decision == Decision.DENY