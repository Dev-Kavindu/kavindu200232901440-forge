import sys
import os
from pathlib import Path
from forge.cli.headless import ForgeExitCode, build_cli_parser, infer_provider_from_model, run_headless
from forge.runtime import ForgeRuntime
from forge.config_store import GlobalConfigStore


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
    if not env_path.is_file():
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

    providers = [provider] if provider in ("gemini", "openai") else ["gemini", "openai"]
    for candidate in providers:
        env_name = "GEMINI_API_KEY" if candidate == "gemini" else "OPENAI_API_KEY"
        resolved = os.getenv(env_name)
        if not _is_valid_api_key(resolved):
            resolved = workspace.get(env_name)
        if not _is_valid_api_key(resolved):
            resolved = global_config.api_keys.get(candidate)
        if _is_valid_api_key(resolved):
            return True
    return False


def run(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    selected_provider = args.provider
    if args.model and selected_provider is None:
        selected_provider = infer_provider_from_model(args.model)
    if args.model and selected_provider is None:
        print(
            "Could not infer provider from model. Use --provider openai or --provider gemini.",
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
            )
        except RuntimeError as err:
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

        return int(run_headless(
            loop,
            prompt=args.prompt,
            output_format=args.output_format,
            initial_messages=initial_messages,
        ))

    dry_run = bool(args.dry_run or os.getenv("PYTEST_CURRENT_TEST"))
    config_store = GlobalConfigStore()
    if args.setup or args.login:
        from forge.cli.tui import ForgeInteractiveTUI, run_onboarding_wizard

        runtime = run_onboarding_wizard(
            workspace_root=Path.cwd(),
            config_store=config_store,
            dry_run=dry_run,
        )
        tui = ForgeInteractiveTUI(runtime=runtime, dry_run=dry_run)
        return tui.run()

    if not dry_run:
        provider_for_check = selected_provider
        if provider_for_check is None and args.model:
            provider_for_check = infer_provider_from_model(args.model)
        if not _has_valid_configured_key(
            config_store,
            provider=provider_for_check,
            workspace_root=Path.cwd(),
        ):
            from forge.cli.tui import ForgeInteractiveTUI, run_onboarding_wizard

            runtime = run_onboarding_wizard(
                workspace_root=Path.cwd(),
                config_store=config_store,
                dry_run=False,
            )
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
    except RuntimeError as err:
        if not dry_run and (
            "No model provider configured" in str(err)
            or "Missing API key" in str(err)
        ):
            from forge.cli.tui import ForgeInteractiveTUI, run_onboarding_wizard

            runtime = run_onboarding_wizard(
                workspace_root=Path.cwd(),
                config_store=config_store,
                dry_run=False,
            )
            tui = ForgeInteractiveTUI(runtime=runtime, dry_run=False)
            return tui.run()
        print(str(err), file=sys.stderr)
        return int(ForgeExitCode.RUNTIME_ERROR)
    except (FileNotFoundError, OSError, ValueError) as err:
        print(str(err), file=sys.stderr)
        return int(ForgeExitCode.RUNTIME_ERROR)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run())