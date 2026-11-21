import sys
from pathlib import Path
from forge.cli.headless import ForgeExitCode, build_cli_parser, run_headless
from forge.orchestrator.loop import AgenticLoop, ModelTurnResponse
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.tools.registry import ToolRegistry


def run(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.prompt:
        registry = ToolRegistry(PermissionEngine(mode=PermissionMode.ASK))
        # Default offline/stub adapter; real provider router plugs in via env keys
        loop = AgenticLoop(
            model_fn=lambda msgs, schemas: ModelTurnResponse(content=f"FORGE received: {args.prompt}"),
            registry=registry,
        )
        return int(run_headless(loop, prompt=args.prompt, output_format=args.output_format))

    print("FORGE CLI ready. Use `forge -p \"<goal>\" --output-format stream-json` for headless mode.")
    return int(ForgeExitCode.SUCCESS)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run())