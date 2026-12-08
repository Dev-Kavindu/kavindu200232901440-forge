import sys
from io import StringIO
from pathlib import Path

from prompt_toolkit import PromptSession
from rich.console import Console

from forge.cli.tui import ForgeInteractiveTUI
from forge.memory.forge_md import ForgeMemoryManager
from forge.orchestrator.loop import LoopRunResult, ModelTurnResponse
from forge.orchestrator.model_router import ProviderConfig
from forge.runtime import ForgeRuntime
from forge.orchestrator.verifier import VerificationCommand
from forge.tools.search_tools import TodoItem, TodoWriteInput


class FakePromptSession:
    def __init__(self, answers):
        self.answers = list(answers)

    def prompt(self, message: str = "") -> str:
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


def make_tui(tmp_path: Path, answers=None):
    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)
    output = StringIO()
    console = Console(file=output, force_terminal=False, color_system=None, width=100)
    tui = ForgeInteractiveTUI(
        runtime=runtime,
        console=console,
        prompt_session=FakePromptSession(answers or []),
        dry_run=True,
    )
    return tui, console, output


def test_tui_help_cost_clear_and_exit(tmp_path: Path):
    tui, console, output = make_tui(tmp_path)

    assert tui.handle_slash_command("/help")[0] is True
    assert tui.handle_slash_command("/cost")[0] is True
    assert tui.handle_slash_command("/clear")[0] is True
    assert tui.messages == []
    assert tui.handle_slash_command("/exit")[0] is False
    assert "FORGE Commands" in output.getvalue()
    assert "Session Cost" in output.getvalue()


def test_clear_preserves_session_checkpoints_and_todos(tmp_path: Path):
    tui, _, output = make_tui(tmp_path)
    tui.messages = [{"role": "user", "content": "Earlier request"}]
    tui.runtime.search_tools.todo_write(
        TodoWriteInput(
            todos=[
                TodoItem(id="task", content="Keep this todo")
            ]
        )
    )
    tui.runtime._save_loop_checkpoint(tui.messages, [])
    checkpoint_turn = tui.runtime.checkpoints.current_turn

    tui.clear()

    assert tui.messages == []
    assert tui.runtime.checkpoints.current_turn == checkpoint_turn
    assert tui.runtime.search_tools.get_todos()[0].content == "Keep this todo"
    assert "preserved" in output.getvalue()


def test_tui_remember_slash_command(tmp_path: Path):
    tui, console, output = make_tui(tmp_path)
    continue_running, submit = tui.handle_slash_command("/remember Always run pytest")
    assert continue_running is True
    assert submit is None
    memory_file = tmp_path / "FORGE.md"
    assert memory_file.is_file()
    assert "Always run pytest" in memory_file.read_text(encoding="utf-8")
    assert "Saved memory note" in output.getvalue()


def test_tui_remember_supports_global_scope_without_touching_user_home(tmp_path: Path):
    tui, _, output = make_tui(tmp_path)
    global_dir = tmp_path / "global-memory"
    tui.runtime.memory = ForgeMemoryManager(tmp_path, global_dir=global_dir)

    tui.handle_slash_command("/remember --scope global Keep the global context concise")
    tui.handle_slash_command("/remember --global Also preserve shared conventions")

    memory_file = global_dir / "FORGE.md"
    assert memory_file.is_file()
    assert "Keep the global context concise" in memory_file.read_text(encoding="utf-8")
    assert "Also preserve shared conventions" in memory_file.read_text(encoding="utf-8")
    assert "Saved memory note" in output.getvalue()


def test_tui_remember_supports_subdirectory_scope(tmp_path: Path):
    tui, _, output = make_tui(tmp_path)
    tui.runtime.memory = ForgeMemoryManager(
        tmp_path,
        global_dir=tmp_path / "global-memory",
    )

    tui.handle_slash_command(
        '/remember --scope subdirectory --path "src/components with spaces" '
        "Keep component tests close to the UI"
    )

    memory_file = tmp_path / "src" / "components with spaces" / "FORGE.md"
    assert memory_file.is_file()
    assert "Keep component tests close to the UI" in memory_file.read_text(encoding="utf-8")
    assert "Saved memory note" in output.getvalue()


def test_tui_remember_rejects_invalid_scope_and_outside_subdirectory(tmp_path: Path):
    tui, _, output = make_tui(tmp_path)
    tui.runtime.memory = ForgeMemoryManager(
        tmp_path,
        global_dir=tmp_path / "global-memory",
    )

    for command in (
        "/remember --scope",
        "/remember --scope invalid Keep this note",
        "/remember --scope subdirectory Keep this note",
        "/remember --scope repo --path src Keep this note",
        "/remember --scope subdirectory --path ../outside Keep this note",
    ):
        tui.handle_slash_command(command)

    assert "Usage: /remember" in output.getvalue()
    assert "outside the repository" in output.getvalue()
    assert not (tmp_path / "FORGE.md").exists()
    assert not (tmp_path.parent / "outside" / "FORGE.md").exists()


def test_tui_interactive_approval_yes_no_always(tmp_path: Path):
    tui, _, _ = make_tui(tmp_path)

    tui.prompt = FakePromptSession(["n"])
    assert tui.approval_callback("Bash", "echo no", "approval") is False

    tui.prompt = FakePromptSession(["y"])
    assert tui.approval_callback("Bash", "echo yes", "approval") is True

    tui.prompt = FakePromptSession(["a"])
    assert tui.approval_callback("Write", "src/app.py", "approval") is True
    assert tui.approval_callback("Write", "src/app.py", "approval") is True


def test_tui_always_allow_package_manager_for_session(tmp_path: Path):
    tui, _, _ = make_tui(tmp_path)
    tui.prompt = FakePromptSession(["a"])

    assert tui.approval_callback("Bash", "npm install", "Package-manager approval") is True
    assert tui.approval_callback("Bash", "npm install", "Package-manager approval") is True
    assert tui.prompt.answers == []
    assert ("Bash", "npm install") in tui.always_allowed


def test_tui_plan_toggle(tmp_path: Path):
    tui, console, output = make_tui(tmp_path)
    tui.prompt = FakePromptSession(["approve"])
    tui.handle_slash_command("/plan")
    assert tui.runtime.permissions.mode.value == "plan"
    tui.handle_slash_command("/plan")
    assert tui.runtime.permissions.mode.value == "ask"
    assert "Plan approved" in output.getvalue()


def test_main_routes_prompt_to_headless(monkeypatch):
    import forge.main as main_module

    calls = []
    class FakeRuntime:
        def create_loop(self):
            return "loop"

    monkeypatch.setattr(main_module, "ForgeRuntime", lambda **kwargs: FakeRuntime())
    monkeypatch.setattr(
        main_module,
        "run_headless",
        lambda loop, prompt, output_format, initial_messages=None: calls.append(
            (loop, prompt, output_format)
        ) or 0,
    )
    assert main_module.run(["-p", "Check status", "--output-format", "stream-json"]) == 0
    assert calls == [("loop", "Check status", "stream-json")]


def test_main_routes_no_prompt_to_interactive(monkeypatch, tmp_path):
    import forge.main as main_module

    calls = []
    class FakeRuntime:
        pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main_module, "ForgeRuntime", lambda **kwargs: FakeRuntime())

    import forge.cli.tui as tui_module
    monkeypatch.setattr(
        tui_module,
        "ForgeInteractiveTUI",
        lambda runtime, dry_run=False: type(
            "FakeTUI",
            (),
            {
                "__init__": lambda self, runtime_arg, dry_run_arg=False: None,
                "run": lambda self: calls.append(("interactive", dry_run)) or 0,
            },
        )(runtime, dry_run),
    )

    assert main_module.run([]) == 0
    assert calls == [("interactive", True)]


def test_tui_run_loop_and_render_result(tmp_path: Path):
    tui, console, output = make_tui(tmp_path)
    result = tui.run_loop("Give a summary")
    assert result.status == "completed"
    tui.render_result(result)
    assert "FORGE received" in output.getvalue() or "offline" in output.getvalue().lower() or result.final_message


def test_tui_run_loop_saves_checkpoint(tmp_path: Path):
    tui, _, _ = make_tui(tmp_path)

    result = tui.run_loop("Give a summary")

    assert result.status == "completed"
    assert tui.runtime.checkpoints.session_file.is_file()
    assert tui.runtime.checkpoints.current_turn == 1


def test_tui_rewind_and_unknown_custom_command(tmp_path: Path):
    tui, console, output = make_tui(tmp_path)
    tui.rewind("")
    assert "No checkpoints" in output.getvalue()

    tui.prompt = FakePromptSession(["reject"])
    continue_running, prompt = tui.handle_slash_command("/unknown")
    assert continue_running is True
    assert prompt is None
    assert "Unknown command" in output.getvalue()


def test_tui_custom_slash_command_and_plan_reject(tmp_path: Path):
    command_dir = tmp_path / ".forge" / "commands"
    command_dir.mkdir(parents=True)
    (command_dir / "review.md").write_text("Review $ARGUMENTS", encoding="utf-8")

    tui, console, output = make_tui(tmp_path)
    continue_running, expanded = tui.handle_slash_command("/review src/app.py")
    assert continue_running is True
    assert expanded == "Review src/app.py"

    tui.prompt = FakePromptSession(["reject"])
    tui.handle_slash_command("/plan")
    tui.handle_slash_command("/plan")
    assert tui.plan_mode is True
    assert "rejected" in output.getvalue()


def test_tui_run_with_offline_prompt_exit(tmp_path: Path):
    tui, console, output = make_tui(tmp_path, [])
    assert tui.run() == 0
    assert "FORGE CLI ready" in output.getvalue()


def test_tui_render_tool_messages(tmp_path: Path):
    tui, console, output = make_tui(tmp_path)
    result = LoopRunResult(
        status="completed",
        final_message="# Done",
        turns_used=1,
        total_tokens=10,
        total_cost_usd=0.01,
        messages=[
            {
                "role": "assistant",
                "tool_calls": [{"name": "Read", "arguments": {"path": "a.py"}}],
            },
            {"role": "tool", "name": "Read", "content": '{"ok":true}'},
        ],
    )
    tui.render_result(result)
    rendered = output.getvalue()
    assert "Read(a.py)" in rendered
    assert "Read: ok" in rendered
    assert "Done" in rendered


def test_tui_banner_cost_rewind_and_run_loop(tmp_path: Path):
    tui, console, output = make_tui(tmp_path)
    tui.show_banner()
    assert "FORGE" in output.getvalue()
    assert "dry-run" in output.getvalue()

    (tmp_path / "app.py").write_text("value = 1\n", encoding="utf-8")
    tui.runtime.checkpoints.save_checkpoint(
        1,
        [{"role": "user", "content": "old"}],
        ["app.py"],
    )
    tui.rewind("bad")
    assert "integer" in output.getvalue()

    tui.prompt = FakePromptSession(["/exit"])
    assert tui.run() == 0


def test_tui_rewind_existing_checkpoint(tmp_path: Path):
    from forge.state.checkpoints import CheckpointManager

    tui, console, output = make_tui(tmp_path)
    manager = tui.runtime.checkpoints
    (tmp_path / "app.py").write_text("value = 1\n", encoding="utf-8")
    manager.save_checkpoint(1, [{"role": "user", "content": "older"}], ["app.py"])
    (tmp_path / "app.py").write_text("value = 2\n", encoding="utf-8")
    manager.save_checkpoint(2, [{"role": "user", "content": "old"}], ["app.py"])

    tui.handle_slash_command("/rewind 1")
    assert "Rewound" in output.getvalue()
    assert tui.messages == [{"role": "user", "content": "older"}]
    assert manager.current_turn == 1
    assert manager.available_turns() == [1]
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "value = 1\n"


def test_tui_rewind_without_argument_steps_back_sequentially(tmp_path: Path):
    tui, _, output = make_tui(tmp_path)
    manager = tui.runtime.checkpoints
    source = tmp_path / "app.py"

    messages = [{"role": "user", "content": "Turn 1"}]
    source.write_text("version = 1\n", encoding="utf-8")
    manager.save_checkpoint(1, messages, ["app.py"])
    source.write_text("version = 2\n", encoding="utf-8")
    messages = [*messages, {"role": "assistant", "content": "Turn 2"}]
    manager.save_checkpoint(2, messages, ["app.py"])
    source.write_text("version = 3\n", encoding="utf-8")
    messages = [*messages, {"role": "assistant", "content": "Turn 3"}]
    manager.save_checkpoint(3, messages, ["app.py"])

    tui.handle_slash_command("/rewind")
    assert manager.current_turn == 2
    assert tui.messages == [
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Turn 2"},
    ]
    assert source.read_text(encoding="utf-8") == "version = 2\n"
    assert manager.available_turns() == [1, 2]

    tui.handle_slash_command("/rewind")
    assert manager.current_turn == 1
    assert tui.messages == [{"role": "user", "content": "Turn 1"}]
    assert source.read_text(encoding="utf-8") == "version = 1\n"
    assert manager.available_turns() == [1]
    assert "Rewound to checkpoint turn 2" in output.getvalue()
    assert "Rewound to checkpoint turn 1" in output.getvalue()

    tui.handle_slash_command("/rewind")
    tui.handle_slash_command("/rewind select")
    assert manager.current_turn == 1
    assert tui.messages == [{"role": "user", "content": "Turn 1"}]
    assert source.read_text(encoding="utf-8") == "version = 1\n"
    assert manager.available_turns() == [1]
    assert output.getvalue().count("No earlier checkpoint is available") == 2


def test_tui_rewind_select_chooses_an_earlier_turn(tmp_path: Path):
    tui, _, _ = make_tui(tmp_path)
    manager = tui.runtime.checkpoints
    source = tmp_path / "app.py"

    source.write_text("version = 1\n", encoding="utf-8")
    manager.save_checkpoint(1, [{"role": "user", "content": "Turn 1"}], ["app.py"])
    source.write_text("version = 2\n", encoding="utf-8")
    manager.save_checkpoint(2, [{"role": "user", "content": "Turn 2"}], ["app.py"])
    tui.prompt = FakePromptSession(["1"])

    tui.handle_slash_command("/rewind select")

    assert manager.current_turn == 1
    assert tui.messages == [{"role": "user", "content": "Turn 1"}]
    assert source.read_text(encoding="utf-8") == "version = 1\n"
    assert manager.available_turns() == [1]


def test_tui_main_loop_slash_sequence(tmp_path: Path):
    tui, console, output = make_tui(
        tmp_path,
        ["/help", "/cost", "/remember Test note", "/clear", "/exit"],
    )
    assert tui.run() == 0
    assert "FORGE Commands" in output.getvalue()
    assert "Session Cost" in output.getvalue()
    assert "Conversation Context Cleared" in output.getvalue()


def test_main_headless_resume(monkeypatch):
    import forge.main as main_module

    class FakeRuntime:
        def resume(self, session_id):
            return object(), type("State", (), {"messages": [{"role": "user", "content": "old"}]})()
        def create_loop(self):
            return "loop"

    monkeypatch.setattr(main_module, "ForgeRuntime", lambda **kwargs: FakeRuntime())
    monkeypatch.setattr(
        main_module,
        "run_headless",
        lambda loop, prompt, output_format, initial_messages=None: 0,
    )
    assert main_module.run(["-p", "Continue", "--resume", "session-1"]) == 0


def test_main_interactive_resume(monkeypatch, tmp_path):
    import forge.main as main_module

    class State:
        messages = [{"role": "user", "content": "old"}]

    class FakeRuntime:
        def resume(self, session_id):
            return object(), State()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main_module, "ForgeRuntime", lambda **kwargs: FakeRuntime())

    import forge.cli.tui as tui_module

    class FakeTUI:
        def __init__(self, runtime, dry_run=False):
            self.messages = []
        def run(self):
            return 0

    monkeypatch.setattr(tui_module, "ForgeInteractiveTUI", FakeTUI)
    assert main_module.run(["--resume", "session-1"]) == 0


def test_main_runtime_error(monkeypatch, capsys):
    import forge.main as main_module

    def raise_error(**kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(main_module, "ForgeRuntime", raise_error)
    assert main_module.run(["-p", "Hello"]) == 1
    assert "provider unavailable" in capsys.readouterr().err


def test_tui_limit_and_interrupted_result_branches(tmp_path: Path):
    from forge.orchestrator.loop import LoopRunResult

    tui, console, output = make_tui(
        tmp_path,
        ["Continue", "/exit"],
    )

    class LimitLoop:
        def __init__(self, approval_callback=None):
            self.approval_callback = approval_callback

        def run(self, user_goal, initial_messages=None, cancel_event=None):
            return LoopRunResult(
                status="limit_reached",
                final_message="Stopped.",
                turns_used=20,
                total_tokens=200,
                total_cost_usd=0.6,
                stop_reason="MAX_TURNS_EXCEEDED",
                messages=[],
            )

    tui.runtime.create_loop = lambda: LimitLoop()
    assert tui.run() == 0
    assert "MAX_TURNS_EXCEEDED" in output.getvalue()


class InterruptPromptSession:
    def __init__(self):
        self.calls = 0

    def prompt(self, message: str = "") -> str:
        self.calls += 1
        if self.calls == 1:
            raise KeyboardInterrupt
        raise EOFError


def test_tui_keyboard_interrupt_and_runtime_error(tmp_path: Path):
    tui, console, output = make_tui(tmp_path)
    tui.prompt = InterruptPromptSession()
    assert tui.run() == 0
    assert "Interrupted" in output.getvalue()

    class PermissionLoop:
        def __init__(self):
            self.approval_callback = None

        def run(self, user_goal, initial_messages=None, cancel_event=None):
            raise PermissionError("blocked")

    tui.prompt = FakePromptSession(["Do work", "/exit"])
    tui.runtime.create_loop = lambda: PermissionLoop()
    assert tui.run() == 0
    assert "Policy Blocked" in output.getvalue()

    class BrokenLoop:
        def __init__(self):
            self.approval_callback = None

        def run(self, user_goal, initial_messages=None, cancel_event=None):
            raise RuntimeError("broken")

    tui.prompt = FakePromptSession(["Do work", "/exit"])
    tui.runtime.create_loop = lambda: BrokenLoop()
    assert tui.run() == 0
    assert "Runtime Error" in output.getvalue()


def test_tui_approval_callback_eof(tmp_path: Path):
    tui, _, _ = make_tui(tmp_path)
    tui.prompt = FakePromptSession([])
    assert tui.approval_callback("Bash", "echo ok", "approval") is False


def test_tui_model_command_displays_and_switches(tmp_path: Path, monkeypatch):
    tui, console, output = make_tui(tmp_path)

    tui.handle_slash_command("/model")
    assert "Active Model" in output.getvalue() or "dry-run" in output.getvalue()

    continue_running, submit = tui.handle_slash_command("/model gemini-3.1-pro-preview")
    assert continue_running is True
    assert submit is None
    assert tui.runtime.active_provider == "dry-run"
    assert tui.runtime.active_model == "gemini-3.1-pro-preview"

    tui.handle_slash_command("/model openai:gpt-6.2-sol")
    assert tui.runtime.active_provider == "dry-run"
    assert tui.runtime.active_model == "gpt-6.2-sol"


def test_tui_model_switch_failure_and_display(tmp_path: Path):
    tui, console, output = make_tui(tmp_path)

    tui.handle_slash_command("/model anthropic:claude")
    assert "Model Switch Failed" in output.getvalue()
    assert "Unknown provider" in output.getvalue()

    tui.handle_slash_command("/model ")
    assert "Active Model" in output.getvalue()


def test_tui_model_without_provider_infers_in_dry_run(tmp_path: Path):
    tui, console, output = make_tui(tmp_path)
    tui.handle_slash_command("/model gpt-6.2-sol")
    assert tui.runtime.active_model == "gpt-6.2-sol"
    assert "Active Model" in output.getvalue()


def test_tui_model_list_labels_free_tier(tmp_path: Path, monkeypatch):
    tui, console, output = make_tui(tmp_path)
    from forge.orchestrator.model_router import ProviderConfig
    tui.dry_run = False
    tui.runtime.model_router.providers = {
        "openai": ProviderConfig(
            name="openai",
            model="gpt-6.2-sol",
            adapter=lambda messages, schemas: LoopRunResult(
                status="completed",
                final_message="ok",
                turns_used=1,
                total_tokens=1,
                total_cost_usd=0,
                messages=[],
            ),
        ),
        "gemini": ProviderConfig(
            name="gemini",
            model="gemini-3.8-flash",
            adapter=lambda messages, schemas: LoopRunResult(
                status="completed",
                final_message="ok",
                turns_used=1,
                total_tokens=1,
                total_cost_usd=0,
                messages=[],
            ),
        ),
    }
    tui.runtime.model_router.role_routes["default"] = ["gemini", "openai"]
    tui.handle_slash_command("/model")
    rendered = output.getvalue()
    assert "gemini-3.8-flash" in rendered
    assert "[free-tier]" in rendered


def test_tui_runs_self_verification_after_completed_prompt(tmp_path: Path):
    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        providers={
            "mock": ProviderConfig(
                name="mock",
                model="mock-1",
                adapter=lambda messages, schemas: ModelTurnResponse(content="Task complete."),
            )
        },
        auto_verify=True,
    )
    runtime.verifier.commands = [
        VerificationCommand(
            stage="test",
            command=f'"{sys.executable}" -c "print(\'verified\')"',
        )
    ]
    output = StringIO()
    console = Console(file=output, force_terminal=False, color_system=None, width=100)
    tui = ForgeInteractiveTUI(
        runtime=runtime,
        console=console,
        prompt_session=FakePromptSession([]),
        dry_run=False,
    )
    tui._start_interrupt_listener = lambda: None
    tui._stop_interrupt_listener = lambda: None

    result = tui.run_loop("Check the project")

    assert result.status == "completed"
    assert runtime.last_verification_report is not None
    assert runtime.last_verification_report.passed is True
    assert "SELF-VERIFICATION REPORT: PASSED" in result.final_message


def test_tui_login_invalid_choice_empty_key_and_number_save(tmp_path: Path):
    tui, console, output = make_tui(tmp_path)
    tui.prompt = FakePromptSession(["4"])
    tui.login()
    assert "Enter 1, 2, or 3" in output.getvalue()

    tui.prompt = FakePromptSession(["1", ""])
    tui.login()
    assert "API key cannot be empty" in output.getvalue()

    tui.prompt = FakePromptSession(["1", "offline-new-key"])
    tui.login()
    assert "Login" in output.getvalue()

    tui.handle_slash_command("/model 99")
    assert "Invalid model number" in output.getvalue()

    from forge.orchestrator.model_router import ProviderConfig
    tui.dry_run = False
    tui.runtime.model_router.providers = {
        "gemini": ProviderConfig(
            name="gemini",
            model="gemini-3.8-flash",
            adapter=lambda messages, schemas: LoopRunResult(
                status="completed",
                final_message="ok",
                turns_used=1,
                total_tokens=1,
                total_cost_usd=0,
                messages=[],
            ),
        )
    }
    tui.runtime.model_router.role_routes["default"] = ["gemini"]
    tui.handle_slash_command("/model 1 --save")
    assert "Saved as the global default" in output.getvalue()