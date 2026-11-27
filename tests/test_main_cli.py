from forge.main import run


def test_main_cli_headless_mode(capsys):
    code = run(["-p", "Check status", "--output-format", "stream-json"])
    assert code == 0
    out = capsys.readouterr().out
    assert "FORGE received: Check status" in out


def test_main_cli_headless_saves_checkpoint(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    code = run(["-p", "Check status", "--dry-run", "--output-format", "text"])

    assert code == 0
    checkpoints = list((tmp_path / ".forge" / "sessions").glob("*/session.json"))
    assert len(checkpoints) == 1


def test_main_cli_default_banner(capsys):
    code = run([])
    assert code == 0
    assert "FORGE CLI ready" in capsys.readouterr().out


def test_main_cli_explicit_dry_run(capsys):
    code = run(["-p", "Offline goal", "--dry-run", "--allow-headless-approval"])
    assert code == 0
    assert "FORGE received: Offline goal" in capsys.readouterr().out


def test_main_cli_missing_resume_session(capsys):
    code = run(["-p", "Continue", "--resume", "missing-session", "--output-format", "text"])
    assert code == 1


def test_cli_model_provider_overrides(monkeypatch):
    import forge.main as main_module

    captured = {}
    class FakeRuntime:
        def create_loop(self):
            return "loop"

    monkeypatch.setattr(
        main_module,
        "ForgeRuntime",
        lambda **kwargs: captured.update(kwargs) or FakeRuntime(),
    )
    monkeypatch.setattr(
        main_module,
        "run_headless",
        lambda loop, prompt, output_format, initial_messages=None: 0,
    )
    assert main_module.run(["-p", "Check", "--provider", "gemini", "--model", "gemini-3.1-pro-preview"]) == 0
    assert captured["provider"] == "gemini"
    assert captured["model"] == "gemini-3.1-pro-preview"


def test_cli_model_auto_infers_openai():
    from forge.cli.headless import infer_provider_from_model
    assert infer_provider_from_model("gpt-6.2-sol") == "openai"
    assert infer_provider_from_model("gpt-6.2-astra") == "openai"
    assert infer_provider_from_model("gemini-3.8-flash") == "gemini"


def test_cli_model_only_override(monkeypatch):
    import forge.main as main_module

    captured = {}
    class FakeRuntime:
        def create_loop(self):
            return "loop"

    monkeypatch.setattr(
        main_module,
        "ForgeRuntime",
        lambda **kwargs: captured.update(kwargs) or FakeRuntime(),
    )
    monkeypatch.setattr(
        main_module,
        "run_headless",
        lambda loop, prompt, output_format, initial_messages=None: 0,
    )
    assert main_module.run(["-p", "Check", "--model", "gemini-3.1-pro-preview"]) == 0
    assert captured["provider"] == "gemini"
    assert captured["model"] == "gemini-3.1-pro-preview"


def test_cli_unknown_model_without_infer(monkeypatch, capsys):
    import forge.main as main_module
    assert main_module.run(["-p", "Check", "--model", "custom-model"]) == 1
    assert "Could not infer provider" in capsys.readouterr().err