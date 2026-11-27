import json
import sys
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from forge.cli.headless import ForgeExitCode, map_result_to_exit_code
from forge.orchestrator.loop import ModelTurnResponse
from forge.orchestrator.model_router import ProviderConfig
from forge.orchestrator.subagents import SubagentScheduler, SubagentSpec, SubagentTask
from forge.policy.hooks import HookEvent, HookRunner, load_hook_runner
from forge.policy.redactor import SecretRedactor
from forge.runtime import ForgeRuntime
from forge.tools.registry import ToolCallRequest, ToolRegistry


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


@pytest.mark.parametrize("expression", [
    "key={link.href}",
    "key={link.name}",
    "key = { link.href }",
    "token={session.token}",
    "SECRET_VALUE={import.meta.env.VITE_SECRET_VALUE}",
    "const key = link.href;",
    "const SECRET_KEY = loadSecret();",
    "function selectToken(token = session.token) {}",
    "const config = { API_KEY: getApiKey() };",
])
def test_secret_redactor_preserves_code_expressions(expression: str):
    assert SecretRedactor().redact_text(expression) == expression


def test_secret_redactor_still_redacts_unquoted_env_assignments():
    secret = "abcdefghijklmnopqrstuvwxyz123456"
    sample = json.dumps({"content": f"SERVICE_TOKEN={secret}"})

    cleaned = SecretRedactor().redact_text(sample)

    assert secret not in cleaned
    assert "SERVICE_TOKEN=[REDACTED:ENV_SECRET]" in cleaned


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ("API_KEY=sk-abcdefghijklmnopqrstuvwxyz", "API_KEY=[REDACTED:ENV_SECRET]"),
        ('SECRET_KEY="actual-secret"', "SECRET_KEY=[REDACTED:ENV_SECRET]"),
        ("export SERVICE_TOKEN='actual-secret'", "export SERVICE_TOKEN=[REDACTED:ENV_SECRET]"),
        ("  DB_PASSWORD=actual-secret", "  DB_PASSWORD=[REDACTED:ENV_SECRET]"),
    ],
)
def test_secret_redactor_still_redacts_env_assignment_boundaries(sample: str, expected: str):
    assert SecretRedactor().redact_text(sample) == expected


def test_secret_redactor_preserves_jsx_key_attribute_and_redacts_api_key():
    sample = "<Row key={item.id} />\nAPI_KEY=secret123"

    cleaned = SecretRedactor().redact_text(sample)

    assert "key={item.id}" in cleaned
    assert "API_KEY=[REDACTED:ENV_SECRET]" in cleaned
    assert "secret123" not in cleaned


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


def _hook_command(workspace: Path, block_event: HookEvent | None = None) -> str:
    script = workspace / "hook_probe.py"
    script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "event = json.load(sys.stdin)\n"
        "with Path('hook-events.jsonl').open('a', encoding='utf-8') as handle:\n"
        "    handle.write(json.dumps(event) + '\\n')\n"
        "if len(sys.argv) > 1 and event['event'] == sys.argv[1]:\n"
        "    sys.stderr.write('blocked by ' + event['event'])\n"
        "    sys.exit(2)\n",
        encoding="utf-8",
    )
    command = f'"{sys.executable}" "{script}"'
    if block_event is not None:
        command += f" {block_event.value}"
    return command


def _configure_hooks(
    workspace: Path,
    events: list[HookEvent],
    block_event: HookEvent | None = None,
    use_settings: bool = False,
) -> None:
    forge_dir = workspace / ".forge"
    forge_dir.mkdir(parents=True, exist_ok=True)
    command = _hook_command(workspace, block_event)
    hooks = {event.value: [command] for event in events}
    if use_settings:
        (forge_dir / "settings.json").write_text(
            json.dumps({"hooks": hooks}),
            encoding="utf-8",
        )
    else:
        (forge_dir / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")


def _recorded_events(workspace: Path) -> list[dict]:
    path = workspace / "hook-events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_all_six_lifecycle_hooks_fire_in_production(tmp_path: Path):
    events = list(HookEvent)
    _configure_hooks(tmp_path, events)
    (tmp_path / "notes.txt").write_text("phase two", encoding="utf-8")

    def adapter(messages, schemas):
        if not any(message.get("role") == "tool" for message in messages):
            return ModelTurnResponse(
                content="Reading notes",
                tool_calls=[
                    ToolCallRequest(call_id="read-notes", tool_name="Read", arguments={"path": "notes.txt"})
                ],
            )
        return ModelTurnResponse(content="Read complete")

    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        dry_run=True,
        providers={"test": ProviderConfig(name="test", model="offline", adapter=adapter)},
    )
    result = runtime.run("Read the notes")
    assert result.status == "completed"

    spec = SubagentSpec(name="helper", description="helper", model="offline", prompt="Summarize.")
    scheduler = SubagentScheduler(
        {"helper": spec},
        lambda model: lambda messages, schemas: ModelTurnResponse(content="Subagent complete"),
        lambda spec: ToolRegistry(runtime.permissions, hook_runner=runtime.hook_runner),
    )
    subagent_result = scheduler.run_one(SubagentTask(agent_name="helper", goal="Summarize"))
    assert subagent_result.status == "completed"

    recorded = _recorded_events(tmp_path)
    assert [item["event"] for item in recorded] == [event.value for event in events]
    assert all(isinstance(item["payload"], dict) for item in recorded)
    assert recorded[2]["payload"]["tool"] == "Read"
    assert recorded[3]["payload"]["result"]["ok"] is True
    assert recorded[5]["payload"]["agent_name"] == "helper"


def test_hook_settings_fallback_and_hooks_json_precedence(tmp_path: Path):
    _configure_hooks(tmp_path, [HookEvent.SESSION_START], use_settings=True)
    runner = load_hook_runner(tmp_path)
    assert runner.hooks[HookEvent.SESSION_START]

    _configure_hooks(tmp_path, [HookEvent.USER_PROMPT_SUBMIT])
    runner = load_hook_runner(tmp_path)
    assert HookEvent.SESSION_START not in runner.hooks
    assert runner.hooks[HookEvent.USER_PROMPT_SUBMIT]


def test_session_start_hook_blocks_runtime_with_stderr_feedback(tmp_path: Path):
    _configure_hooks(tmp_path, [HookEvent.SESSION_START], block_event=HookEvent.SESSION_START)

    with pytest.raises(PermissionError, match="blocked by SessionStart"):
        ForgeRuntime(workspace_root=tmp_path, dry_run=True)

    assert _recorded_events(tmp_path)[0]["event"] == "SessionStart"


def test_user_prompt_hook_blocks_model_and_returns_feedback(tmp_path: Path):
    _configure_hooks(
        tmp_path,
        [HookEvent.USER_PROMPT_SUBMIT, HookEvent.STOP],
        block_event=HookEvent.USER_PROMPT_SUBMIT,
    )
    adapter = Mock(side_effect=AssertionError("model must not run"))
    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        dry_run=True,
        providers={"test": ProviderConfig(name="test", model="offline", adapter=adapter)},
    )

    result = runtime.run("Do not execute this")

    assert result.status == "hook_blocked"
    assert result.stop_reason == "USER_PROMPT_SUBMIT_BLOCKED"
    assert "blocked by UserPromptSubmit" in result.final_message
    assert map_result_to_exit_code(result) == ForgeExitCode.POLICY_BLOCKED
    adapter.assert_not_called()
    assert [item["event"] for item in _recorded_events(tmp_path)] == [
        "UserPromptSubmit",
        "Stop",
    ]


def test_stop_hook_blocks_completion_with_stderr_feedback(tmp_path: Path):
    _configure_hooks(tmp_path, [HookEvent.STOP], block_event=HookEvent.STOP)
    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)

    result = runtime.run("Finish")

    assert result.status == "hook_blocked"
    assert result.stop_reason == "STOP_HOOK_BLOCKED"
    assert "blocked by Stop" in result.final_message


def test_subagent_stop_hook_blocks_without_main_agent_lifecycle_events(tmp_path: Path):
    _configure_hooks(tmp_path, [HookEvent.SUBAGENT_STOP], block_event=HookEvent.SUBAGENT_STOP)
    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)
    spec = SubagentSpec(name="helper", description="helper", model="offline", prompt="Summarize.")
    scheduler = SubagentScheduler(
        {"helper": spec},
        lambda model: lambda messages, schemas: ModelTurnResponse(content="Subagent complete"),
        lambda spec: ToolRegistry(runtime.permissions, hook_runner=runtime.hook_runner),
    )

    result = scheduler.run_one(SubagentTask(agent_name="helper", goal="Summarize"))

    assert result.status == "hook_blocked"
    assert "blocked by SubagentStop" in result.summary
    assert [item["event"] for item in _recorded_events(tmp_path)] == [
        "SubagentStop",
    ]