import sys
import os
from pathlib import Path
from typing import Optional
from forge.cli.headless import ForgeExitCode, build_cli_parser, infer_provider_from_model, run_headless
from forge.runtime import ForgeRuntime
from forge.config_store import GlobalConfigStore
from forge.credential_store import CredentialStoreError
from forge.workspace import WorkspaceExclusionPolicy


class _RuntimeRunAdapter:
    """Route headless execution through runtime-level verification when enabled."""

    def __init__(self, runtime: ForgeRuntime) -> None:
        self.runtime = runtime

    def run(self, user_goal: str, initial_messages=None):
        return self.runtime.run(user_goal, initial_messages=initial_messages)


def _is_valid_api_key(value: str | None) -> bool:
    if not value:
        return False
    clean = value.strip()
    if not clean:
        return False
    lower = clean.lower()
    if lower.startswith("your-") or lower.startswith("placeholder") or lower in {"changeme", "replace-me"}:
        return False
    return True


def _workspace_api_keys(workspace_root: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    env_path = workspace_root / ".env"
    exclusions = WorkspaceExclusionPolicy((workspace_root,))
    if not env_path.is_file() or exclusions.is_reference_tree(env_path):
        return values
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("'\"")
    except OSError:
        return {}
    return values


def _has_valid_configured_key(
    config_store: GlobalConfigStore,
    provider: str | None = None,
    workspace_root: Path | None = None,
) -> bool:
    root = (workspace_root or Path.cwd()).resolve()
    workspace = _workspace_api_keys(root)
    global_config = config_store.load()

    providers = (
        [provider]
        if provider in ("gemini", "openai", "nvidia")
        else ["gemini", "openai", "nvidia"]
    )
    env_names = {
        "gemini": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "nvidia": "NVIDIA_API_KEY",
    }
    for candidate in providers:
        env_name = env_names[candidate]
        resolved = os.getenv(env_name)
        if not _is_valid_api_key(resolved):
            resolved = workspace.get(env_name)
        if not _is_valid_api_key(resolved):
            resolved = global_config.api_keys.get(candidate)
        if _is_valid_api_key(resolved):
            return True
    return False


def run_mcp_server(workspace_root: Optional[Path] = None) -> int:
    """Expose FORGE's registry to IDEs over newline-delimited stdio JSON-RPC."""
    try:
        runtime = ForgeRuntime(
            workspace_root=workspace_root or Path.cwd(),
            dry_run=True,
            auto_verify=False,
        )
    except PermissionError as error:
        print(str(error), file=sys.stderr)
        return int(ForgeExitCode.POLICY_BLOCKED)
    except (RuntimeError, OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return int(ForgeExitCode.RUNTIME_ERROR)
    try:
        runtime.mcp_server.serve_stdio(sys.stdin, sys.stdout)
    except KeyboardInterrupt:
        return int(ForgeExitCode.INTERRUPTED)
    finally:
        close_clients = getattr(runtime, "close_mcp_clients", None)
        if close_clients is not None:
            close_clients()
    return int(ForgeExitCode.SUCCESS)


def run_dashboard(
    workspace_root: Optional[Path] = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    session_id: Optional[str] = None,
) -> int:
    """Serve the local, file-backed FORGE observability dashboard."""
    from forge.state.dashboard import ForgeDashboardServer

    root = (workspace_root or Path.cwd()).resolve()
    if session_id and (
        session_id in {".", ".."}
        or any(char in session_id for char in ("/", "\\", "\x00", ":"))
    ):
        print("Dashboard session ID must be a single path component.", file=sys.stderr)
        return int(ForgeExitCode.RUNTIME_ERROR)

    server: Optional[ForgeDashboardServer] = None
    try:
        transcript_root = root / ".forge" / "transcripts"
        if session_id:
            server = ForgeDashboardServer(
                transcript_path=transcript_root / f"{session_id}.jsonl",
                host=host,
                port=port,
            )
        else:
            server = ForgeDashboardServer(transcript_dir=transcript_root, host=host, port=port)
        print(f"FORGE dashboard: {server.url}", file=sys.stderr, flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        return int(ForgeExitCode.INTERRUPTED)
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return int(ForgeExitCode.RUNTIME_ERROR)
    finally:
        if server is not None:
            server.server_close()
    return int(ForgeExitCode.SUCCESS)


def run(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    if args.mcp_server or args.command == "mcp-server":
        return run_mcp_server()
    if args.dashboard or args.command == "dashboard":
        return run_dashboard(
            host=args.dashboard_host,
            port=args.dashboard_port,
            session_id=args.dashboard_session,
        )
    selected_provider = args.provider
    if args.model and selected_provider is None:
        selected_provider = infer_provider_from_model(args.model)
    if args.model and selected_provider is None:
        print(
            "Could not infer provider from model. Use --provider openai, --provider gemini, "
            "or --provider nvidia.",
            file=sys.stderr,
        )
        return int(ForgeExitCode.RUNTIME_ERROR)

    if args.prompt:
        dry_run = bool(args.dry_run or os.getenv("PYTEST_CURRENT_TEST"))
        config_store = GlobalConfigStore()
        approval_callback = None
        if args.allow_headless_approval:
            approval_callback = lambda tool, target, reason: True
        else:
            approval_callback = lambda tool, target, reason: False

        try:
            runtime = ForgeRuntime(
                workspace_root=Path.cwd(),
                dry_run=dry_run,
                approval_callback=approval_callback,
                provider=selected_provider,
                model=args.model,
                config_store=config_store,
                auto_verify=args.auto_verify and not dry_run,
            )
        except (RuntimeError, PermissionError) as err:
            error_code = (
                ForgeExitCode.POLICY_BLOCKED
                if isinstance(err, PermissionError)
                else ForgeExitCode.RUNTIME_ERROR
            )
            if args.output_format == "stream-json":
                print(
                    '{"type":"error","code":"'
                    + error_code.name
                    + '","message":"'
                    + str(err).replace('"', '\\"')
                    + '"}'
                )
            else:
                print(str(err), file=sys.stderr)
            return int(error_code)

        initial_messages = None
        if args.resume:
            try:
                _, state = runtime.resume(args.resume)
                initial_messages = state.messages
            except (FileNotFoundError, OSError, ValueError) as err:
                if args.output_format == "stream-json":
                    print(
                        '{"type":"error","code":"RUNTIME_ERROR","message":"'
                        + str(err).replace('"', '\\"')
                        + '"}'
                    )
                else:
                    print(str(err), file=sys.stderr)
                return int(ForgeExitCode.RUNTIME_ERROR)

        loop = runtime.create_loop()
        if getattr(runtime, "auto_verify", False):
            loop = _RuntimeRunAdapter(runtime)
        headless_options = {
            "prompt": args.prompt,
            "output_format": args.output_format,
            "initial_messages": initial_messages,
        }
        session_id = getattr(runtime, "session_id", None)
        if session_id:
            headless_options["session_id"] = session_id
        return int(run_headless(loop, **headless_options))

    dry_run = bool(args.dry_run or os.getenv("PYTEST_CURRENT_TEST"))
    config_store = GlobalConfigStore()
    if args.setup or args.login:
        from forge.cli.tui import ForgeInteractiveTUI, run_onboarding_wizard

        try:
            runtime = run_onboarding_wizard(
                workspace_root=Path.cwd(),
                config_store=config_store,
                dry_run=dry_run,
                auto_verify=args.auto_verify and not dry_run,
            )
        except CredentialStoreError as err:
            print(str(err), file=sys.stderr)
            return int(ForgeExitCode.RUNTIME_ERROR)
        tui = ForgeInteractiveTUI(runtime=runtime, dry_run=dry_run)
        return tui.run()

    if not dry_run:
        provider_for_check = selected_provider
        if provider_for_check is None and args.model:
            provider_for_check = infer_provider_from_model(args.model)
        try:
            has_key = _has_valid_configured_key(
                config_store,
                provider=provider_for_check,
                workspace_root=Path.cwd(),
            )
        except CredentialStoreError as err:
            print(str(err), file=sys.stderr)
            return int(ForgeExitCode.RUNTIME_ERROR)
        if not has_key:
            from forge.cli.tui import ForgeInteractiveTUI, run_onboarding_wizard

            try:
                runtime = run_onboarding_wizard(
                    workspace_root=Path.cwd(),
                    config_store=config_store,
                    dry_run=False,
                    auto_verify=args.auto_verify,
                )
            except CredentialStoreError as err:
                print(str(err), file=sys.stderr)
                return int(ForgeExitCode.RUNTIME_ERROR)
            if args.resume:
                try:
                    _, state = runtime.resume(args.resume)
                    from forge.cli.tui import ForgeInteractiveTUI
                    tui = ForgeInteractiveTUI(runtime=runtime, dry_run=False)
                    tui.messages = [dict(message) for message in state.messages]
                    return tui.run()
                except (FileNotFoundError, OSError, ValueError) as err:
                    print(str(err), file=sys.stderr)
                    return int(ForgeExitCode.RUNTIME_ERROR)
            tui = ForgeInteractiveTUI(runtime=runtime, dry_run=False)
            return tui.run()

    try:
        runtime = ForgeRuntime(
            workspace_root=Path.cwd(),
            dry_run=dry_run,
            provider=selected_provider,
            model=args.model,
            config_store=config_store,
            auto_verify=args.auto_verify and not dry_run,
        )
        if args.resume:
            _, state = runtime.resume(args.resume)
            from forge.cli.tui import ForgeInteractiveTUI

            tui = ForgeInteractiveTUI(
                runtime=runtime,
                dry_run=dry_run,
            )
            tui.messages = [dict(message) for message in state.messages]
            return tui.run()

        from forge.cli.tui import ForgeInteractiveTUI

        tui = ForgeInteractiveTUI(runtime=runtime, dry_run=dry_run)
        return tui.run()
    except PermissionError as err:
        print(str(err), file=sys.stderr)
        return int(ForgeExitCode.POLICY_BLOCKED)
    except RuntimeError as err:
        if not dry_run and (
            "No model provider configured" in str(err)
            or "Missing API key" in str(err)
        ):
            from forge.cli.tui import ForgeInteractiveTUI, run_onboarding_wizard

            try:
                runtime = run_onboarding_wizard(
                    workspace_root=Path.cwd(),
                    config_store=config_store,
                    dry_run=False,
                    auto_verify=args.auto_verify,
                )
            except CredentialStoreError as storage_error:
                print(str(storage_error), file=sys.stderr)
                return int(ForgeExitCode.RUNTIME_ERROR)
            tui = ForgeInteractiveTUI(runtime=runtime, dry_run=False)
            return tui.run()
        print(str(err), file=sys.stderr)
        return int(ForgeExitCode.RUNTIME_ERROR)
    except (FileNotFoundError, OSError, ValueError) as err:
        print(str(err), file=sys.stderr)
        return int(ForgeExitCode.RUNTIME_ERROR)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run())