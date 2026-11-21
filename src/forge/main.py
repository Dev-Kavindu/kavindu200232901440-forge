import sys
import os
from pathlib import Path
from forge.cli.headless import ForgeExitCode, build_cli_parser, run_headless
from forge.runtime import ForgeRuntime


def run(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.prompt:
        dry_run = bool(args.dry_run or os.getenv("PYTEST_CURRENT_TEST"))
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

    print("FORGE CLI ready. Use `forge -p \"<goal>\" --output-format stream-json` for headless mode.")
    return int(ForgeExitCode.SUCCESS)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run())