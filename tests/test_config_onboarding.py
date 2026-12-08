from pathlib import Path
from io import StringIO

import pytest
from rich.console import Console

from forge.config_store import GlobalConfigStore
from forge.credential_store import CredentialStoreError
from forge.policy.redactor import SecretRedactor
from forge.runtime import ForgeRuntime
from forge.cli.tui import ForgeInteractiveTUI, run_onboarding_wizard


class OfflinePrompt:
    def __init__(self, answers):
        self.answers = list(answers)

    def prompt(self, message: str = "", is_password: bool = False):
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


def test_global_config_atomic_save_permissions_and_repr(tmp_path: Path):
    store = GlobalConfigStore(tmp_path / "forge")
    config = store.load()
    config.api_keys["gemini"] = "offline-secret-key"
    store.save(config)

    loaded = store.load()
    assert loaded.api_keys["gemini"] == "offline-secret-key"
    assert "offline-secret-key" not in repr(loaded)
    assert "offline-secret-key" not in store.config_path.read_text(encoding="utf-8")
    if hasattr(store.config_path.stat().st_mode, "__and__"):
        import os
        if os.name == "posix":
            assert store.config_path.stat().st_mode & 0o777 == 0o600


def test_legacy_plaintext_credentials_are_migrated_to_secure_storage(tmp_path: Path):
    store = GlobalConfigStore(tmp_path / "global")
    store.config_dir.mkdir(parents=True)
    store.config_path.write_text(
        '{"default_provider":"gemini","default_model":"gemini-3.8-flash",'
        '"api_keys":{"gemini":"legacy-test-credential"}}',
        encoding="utf-8",
    )

    loaded = store.load()

    assert loaded.api_keys["gemini"] == "legacy-test-credential"
    assert "legacy-test-credential" not in store.config_path.read_text(encoding="utf-8")


def test_credentials_fail_closed_when_no_secure_storage_is_available(
    tmp_path: Path,
    monkeypatch,
):
    import forge.config_store as config_store_module

    class UnavailableCredentialStore:
        def set_password(self, provider: str, password: str) -> None:
            raise CredentialStoreError("unavailable")

        def get_password(self, provider: str):
            raise CredentialStoreError("unavailable")

        def delete_password(self, provider: str) -> None:
            raise CredentialStoreError("unavailable")

    def fail_dpapi(value: str) -> bytes:
        raise CredentialStoreError("unavailable")

    monkeypatch.setattr(config_store_module, "protect_for_current_user", fail_dpapi)
    store = GlobalConfigStore(
        tmp_path / "global",
        credential_store=UnavailableCredentialStore(),
    )
    config = store.load()
    config.api_keys["gemini"] = "mock-credential"

    with pytest.raises(CredentialStoreError):
        store.save(config)
    assert not store.config_path.exists()


def test_windows_dpapi_credential_round_trip():
    import os

    if os.name != "nt":
        pytest.skip("Windows DPAPI is platform-specific.")
    from forge.credential_store import (
        protect_for_current_user,
        unprotect_for_current_user,
    )

    credential = "mock-dpapi-credential"
    encrypted = protect_for_current_user(credential)

    assert credential.encode("utf-8") not in encrypted
    assert unprotect_for_current_user(encrypted) == credential


def test_env_workspace_and_global_precedence(monkeypatch, tmp_path: Path):
    config_dir = tmp_path / "global"
    monkeypatch.setenv("FORGE_CONFIG_DIR", str(config_dir))
    store = GlobalConfigStore()
    config = store.load()
    config.default_provider = "gemini"
    config.default_model = "gemini-3.8-flash"
    config.api_keys["gemini"] = "global-gemini-key"
    config.api_keys["openai"] = "global-openai-key"
    store.save(config)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".env").write_text(
        "GEMINI_API_KEY=workspace-gemini-key\n"
        "GEMINI_MODEL=gemini-3.6-flash\n",
        encoding="utf-8",
    )

    runtime = ForgeRuntime(workspace_root=workspace, config_store=store)
    assert runtime.active_provider == "gemini"
    assert runtime.active_model == "gemini-3.6-flash"
    assert runtime.model_router.providers["gemini"].adapter.api_key == "workspace-gemini-key"

    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    runtime = ForgeRuntime(workspace_root=workspace, config_store=store)
    assert runtime.active_model == "gemini-3.5-flash-lite"
    assert runtime.model_router.providers["gemini"].adapter.api_key == "env-gemini-key"


def test_global_key_is_registered_for_redaction(monkeypatch, tmp_path: Path):
    store = GlobalConfigStore(tmp_path / "global")
    config = store.load()
    config.api_keys["gemini"] = "global-secret-value"
    store.save(config)

    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        provider="gemini",
        model="gemini-3.8-flash",
        config_store=store,
    )
    cleaned = runtime.redactor.redact_text("Key: global-secret-value")
    assert "global-secret-value" not in cleaned
    assert "[REDACTED:SECRET]" in cleaned


def test_first_run_onboarding_saves_and_enters_runtime(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    store = GlobalConfigStore(tmp_path / "global")
    output = StringIO()
    console = Console(file=output, force_terminal=False, color_system=None, width=100)
    prompt = OfflinePrompt(["1", "offline-masked-key", "2"])

    runtime = run_onboarding_wizard(
        workspace_root=tmp_path,
        config_store=store,
        console=console,
        prompt_session=prompt,
    )
    assert runtime.active_provider == "gemini"
    assert runtime.active_model == "gemini-3.6-flash"
    assert store.load().api_keys["gemini"] == "offline-masked-key"
    assert "offline-masked-key" not in output.getvalue()


def test_nvidia_onboarding_and_login_allow_model_switch(tmp_path: Path, monkeypatch):
    for env_name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "NVIDIA_API_KEY"):
        monkeypatch.delenv(env_name, raising=False)
    store = GlobalConfigStore(tmp_path / "global")
    output = StringIO()
    console = Console(file=output, force_terminal=False, color_system=None, width=100)

    runtime = run_onboarding_wizard(
        workspace_root=tmp_path,
        config_store=store,
        console=console,
        prompt_session=OfflinePrompt(
            ["3", "offline-nvidia-onboarding-key", "1"]
        ),
    )
    assert runtime.active_provider == "nvidia"
    assert runtime.active_model == "qwen/qwen3-coder-480b-a35b-instruct"
    assert store.load().api_keys["nvidia"] == "offline-nvidia-onboarding-key"
    assert "offline-nvidia-onboarding-key" not in output.getvalue()

    tui = ForgeInteractiveTUI(
        runtime=runtime,
        console=console,
        prompt_session=OfflinePrompt(["3", "offline-nvidia-login-key"]),
    )
    tui.login()
    tui.handle_slash_command(
        "/model nvidia:moonshotai/kimi-k3.1-pro --save"
    )
    tui.handle_slash_command("/model")

    assert runtime.active_provider == "nvidia"
    assert runtime.active_model == "moonshotai/kimi-k3.1-pro"
    assert store.load().api_keys["nvidia"] == "offline-nvidia-login-key"
    assert store.load().default_provider == "nvidia"
    assert store.load().default_model == "moonshotai/kimi-k3.1-pro"
    assert "minimaxai/minimax-m3.1-flash" in output.getvalue()


def test_login_updates_key_and_model_number_switches(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    store = GlobalConfigStore(tmp_path / "global")
    config = store.load()
    config.api_keys["gemini"] = "old-gemini-key"
    config.api_keys["openai"] = "old-openai-key"
    config.default_provider = "gemini"
    config.default_model = "gemini-3.8-flash"
    store.save(config)

    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        config_store=store,
    )
    output = StringIO()
    console = Console(file=output, force_terminal=False, color_system=None, width=100)
    tui = ForgeInteractiveTUI(
        runtime=runtime,
        console=console,
        prompt_session=OfflinePrompt(["1", "new-gemini-key"]),
    )
    tui.login()
    assert store.load().api_keys["gemini"] == "new-gemini-key"

    tui.handle_slash_command("/model 2")
    provider, model = tui.active_provider_and_model()
    assert provider in ("gemini", "openai")
    assert model

    tui.handle_slash_command("/model 1 --save")
    saved = store.load()
    assert saved.default_provider in ("gemini", "openai")


def test_headless_missing_key_fails_without_onboarding(monkeypatch, tmp_path: Path, capsys):
    import forge.main as main_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("FORGE_CONFIG_DIR", str(tmp_path / "global"))
    code = main_module.run(["-p", "Check status", "--output-format", "text"])
    assert code == 1
    assert "provider" in capsys.readouterr().err.lower() or "API key" in capsys.readouterr().out


def test_nvidia_cli_provider_inference_and_key_preflight(monkeypatch, tmp_path: Path):
    import forge.main as main_module
    from forge.cli.headless import build_cli_parser, infer_provider_from_model

    parser = build_cli_parser()
    args = parser.parse_args(
        ["--provider", "nvidia", "--model", "qwen/qwen3-coder-480b-a35b-instruct"]
    )
    assert args.provider == "nvidia"
    assert infer_provider_from_model("qwen/qwen3-coder-480b-a35b-instruct") == "nvidia"
    assert infer_provider_from_model("moonshotai/kimi-k3.1-pro") == "nvidia"
    assert infer_provider_from_model("deepseek/deepseek-v4.1-flash") == "nvidia"
    assert infer_provider_from_model("minimaxai/minimax-m3.1-flash") == "nvidia"

    monkeypatch.setenv("NVIDIA_API_KEY", "offline-nvidia-cli-key")
    store = GlobalConfigStore(tmp_path / "global")
    assert main_module._has_valid_configured_key(store, "nvidia", tmp_path)


def test_setup_and_login_flags_are_parsed():
    from forge.cli.headless import build_cli_parser

    parser = build_cli_parser()
    setup = parser.parse_args(["--setup"])
    login = parser.parse_args(["--login"])
    assert setup.setup is True
    assert login.login is True


def test_global_config_invalid_payload_and_mutators(tmp_path: Path):
    store = GlobalConfigStore(tmp_path / "global")
    store.config_dir.mkdir(parents=True)
    store.config_path.write_text("{invalid", encoding="utf-8")
    assert store.load().default_provider == "gemini"

    config = store.set_api_key("openai", "offline-openai-key")
    assert config.api_keys["openai"] == "offline-openai-key"
    config = store.set_default_model("openai", "gpt-6.2-astra")
    assert config.default_provider == "openai"
    assert config.default_model == "gpt-6.2-astra"

    with pytest.raises(ValueError, match="Provider"):
        store.set_api_key("anthropic", "key")
    with pytest.raises(ValueError, match="API key"):
        store.set_api_key("gemini", "")
    with pytest.raises(ValueError, match="Provider"):
        store.set_default_model("anthropic", "model")
    with pytest.raises(ValueError, match="Model"):
        store.set_default_model("gemini", "")


def test_nvidia_config_mutators_save_only_explicit_api_key(tmp_path: Path):
    store = GlobalConfigStore(tmp_path / "global")
    config = store.set_default_model("nvidia", "qwen/qwen3-coder-480b-a35b-instruct")
    assert config.default_provider == "nvidia"
    assert config.default_model == "qwen/qwen3-coder-480b-a35b-instruct"

    config = store.set_api_key("nvidia", "offline-explicit-nvidia-placeholder")
    assert config.api_keys["nvidia"] == "offline-explicit-nvidia-placeholder"
    assert store.get_api_key("nvidia") == "offline-explicit-nvidia-placeholder"

    payload = __import__("json").loads(store.config_path.read_text(encoding="utf-8"))
    assert payload["api_keys"] == {}
    assert payload["credential_keyring_providers"] == ["nvidia"]


def test_interactive_main_missing_key_launches_onboarding(monkeypatch, tmp_path: Path):
    import forge.main as main_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("FORGE_CONFIG_DIR", str(tmp_path / "global"))

    calls = []
    import forge.cli.tui as tui_module

    def fake_wizard(**kwargs):
        calls.append("wizard")
        return ForgeRuntime(
            workspace_root=tmp_path,
            dry_run=True,
            config_store=GlobalConfigStore(tmp_path / "global"),
        )

    class FakeTUI:
        def __init__(self, runtime, dry_run=False):
            calls.append("tui")
        def run(self):
            return 0

    monkeypatch.setattr(tui_module, "run_onboarding_wizard", fake_wizard)
    monkeypatch.setattr(tui_module, "ForgeInteractiveTUI", FakeTUI)
    assert main_module.run([]) == 0
    assert calls == ["wizard", "tui"]


def test_main_always_wizards_when_no_key_outside_test_dry_run(monkeypatch, tmp_path: Path):
    import forge.main as main_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("FORGE_CONFIG_DIR", str(tmp_path / "global"))
    calls = []
    import forge.cli.tui as tui_module

    def fake_wizard(**kwargs):
        calls.append("wizard")
        return ForgeRuntime(
            workspace_root=tmp_path,
            dry_run=True,
            config_store=GlobalConfigStore(tmp_path / "global"),
        )

    class FakeTUI:
        def __init__(self, runtime, dry_run=False):
            calls.append("tui")
        def run(self):
            return 0

    monkeypatch.setattr(tui_module, "run_onboarding_wizard", fake_wizard)
    monkeypatch.setattr(tui_module, "ForgeInteractiveTUI", FakeTUI)
    assert main_module.run([]) == 0
    assert calls == ["wizard", "tui"]


def test_setup_flag_runs_onboarding(monkeypatch, tmp_path: Path):
    import forge.main as main_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FORGE_CONFIG_DIR", str(tmp_path / "global"))
    calls = []
    import forge.cli.tui as tui_module

    def fake_wizard(**kwargs):
        calls.append("wizard")
        return ForgeRuntime(
            workspace_root=tmp_path,
            dry_run=True,
            config_store=GlobalConfigStore(tmp_path / "global"),
        )

    class FakeTUI:
        def __init__(self, runtime, dry_run=False):
            calls.append("tui")
        def run(self):
            return 0

    monkeypatch.setattr(tui_module, "run_onboarding_wizard", fake_wizard)
    monkeypatch.setattr(tui_module, "ForgeInteractiveTUI", FakeTUI)
    assert main_module.run(["--setup"]) == 0
    assert calls == ["wizard", "tui"]


def test_onboarding_openai_defaults_and_invalid_choices(tmp_path: Path):
    store = GlobalConfigStore(tmp_path / "global")
    output = StringIO()
    console = Console(file=output, force_terminal=False, color_system=None, width=100)
    prompt = OfflinePrompt(["4", "2", "offline-openai-key", ""])
    runtime = run_onboarding_wizard(
        workspace_root=tmp_path,
        config_store=store,
        console=console,
        prompt_session=prompt,
    )
    assert runtime.active_provider == "openai"
    assert runtime.active_model == "gpt-6.2-sol"


def test_onboarding_enter_uses_saved_gemini_default(tmp_path: Path):
    store = GlobalConfigStore(tmp_path / "global")
    store.set_default_model("gemini", "gemini-3.5-flash-lite")
    console = Console(file=StringIO(), force_terminal=False, color_system=None, width=100)

    runtime = run_onboarding_wizard(
        workspace_root=tmp_path,
        config_store=store,
        console=console,
        prompt_session=OfflinePrompt(["1", "offline-placeholder", ""]),
    )

    assert runtime.active_model == "gemini-3.5-flash-lite"
    assert store.load().default_model == "gemini-3.5-flash-lite"


def test_onboarding_rejects_empty_key_and_cancel(tmp_path: Path):
    store = GlobalConfigStore(tmp_path / "global")
    output = StringIO()
    console = Console(file=output, force_terminal=False, color_system=None, width=100)
    prompt = OfflinePrompt(["1", "", "offline-key", ""])
    runtime = run_onboarding_wizard(
        workspace_root=tmp_path,
        config_store=store,
        console=console,
        prompt_session=prompt,
    )
    assert runtime.active_provider == "gemini"
    assert runtime.active_model == "gemini-3.8-flash"

    cancel_prompt = OfflinePrompt([])
    with pytest.raises(RuntimeError, match="cancelled"):
        run_onboarding_wizard(
            workspace_root=tmp_path,
            config_store=store,
            console=console,
            prompt_session=cancel_prompt,
        )
