import sys
import subprocess
from unittest.mock import patch
from forge.policy.hooks import HookEvent, HookRunner
from forge.policy.redactor import SecretRedactor


def test_hook_receives_json_on_stdin_and_allows_on_exit_0():
    runner = HookRunner()
    cmd = f'"{sys.executable}" -c "import sys, json; d = json.load(sys.stdin); print(d[\'event\'])"'
    runner.register(HookEvent.PRE_TOOL_USE, cmd)

    res = runner.trigger(HookEvent.PRE_TOOL_USE, {"tool": "Read", "path": "app.py"})
    assert res.blocked is False
    assert res.exit_code == 0
    assert res.stdout == "PreToolUse"


def test_hook_exit_code_2_blocks_and_returns_stderr_feedback():
    runner = HookRunner()
    cmd = f'"{sys.executable}" -c "import sys; sys.stderr.write(\'Blocked: dangerous file\'); sys.exit(2)"'
    runner.register(HookEvent.PRE_TOOL_USE, cmd)

    res = runner.trigger(HookEvent.PRE_TOOL_USE, {"tool": "Edit", "path": ".env"})
    assert res.blocked is True
    assert res.exit_code == 2
    assert "Blocked: dangerous file" in res.feedback


def test_secret_redactor_scrubs_keys_and_env_values():
    redactor = SecretRedactor(extra_secrets=["my-custom-prod-secret-999"])
    sample = (
        "OPENAI_API_KEY=sk-proj-1234567890abcdefghijklmnop\n"
        "GOOGLE_API_KEY=AIzaSyD1234567890abcdefghijklmnopqrstuv\n"
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9\n"
        "DB_PASSWORD=supersecretpassword123\n"
        "Token: my-custom-prod-secret-999\n"
    )

    cleaned = redactor.redact_text(sample)
    assert "sk-proj-" not in cleaned
    assert "AIzaSyD" not in cleaned
    assert "eyJhbGci" not in cleaned
    assert "supersecretpassword123" not in cleaned
    assert "my-custom-prod-secret-999" not in cleaned
    assert "[REDACTED:" in cleaned


def test_hook_timeout_is_reported_as_blocked():
    runner = HookRunner(timeout=0.01)
    runner.register(HookEvent.PRE_TOOL_USE, "ignored")
    with patch.object(
        subprocess,
        "run",
        side_effect=subprocess.TimeoutExpired(cmd="ignored", timeout=0.01),
    ):
        result = runner.trigger(HookEvent.PRE_TOOL_USE, {"tool": "Bash"})
    assert result.blocked is True
    assert result.exit_code == 1
    assert "timed out" in result.feedback