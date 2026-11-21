import shlex
import os
import re
from dataclasses import dataclass
import tree_sitter_bash as tsbash
from tree_sitter import Language, Parser

BASH_LANGUAGE = Language(tsbash.language())
_PARSER = Parser(BASH_LANGUAGE)

SHELL_WRAPPERS = {"sh", "bash", "zsh", "dash", "ash"}


def detect_shell() -> str:
    if os.name == "nt":
        return os.getenv("COMSPEC", "").lower() or "powershell"
    return os.getenv("SHELL", "/bin/bash")


@dataclass
class ParsedCommand:
    raw: str
    executable: str
    args: list[str]
    has_redirect: bool = False


def _node_text(node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()


def extract_shell_commands(command_str: str, shell_name: str | None = None) -> list[ParsedCommand]:
    """
    Parse a shell command string using tree-sitter-bash AST and extract every
    individual command, including those inside &&, ||, ;, pipes, $(...),
    redirects, and nested `sh -c` / `bash -c` wrappers.
    """
    selected_shell = (shell_name or detect_shell()).lower()
    if shell_name is not None and (
        "powershell" in selected_shell or "cmd.exe" in selected_shell or "cmd" in selected_shell
    ):
        segments = re.split(r"\s*(?:&&|\|\||\||;)\s*", command_str)
        results: list[ParsedCommand] = []
        for segment in segments:
            segment = segment.strip()
            if not segment:
                continue
            for nested in re.findall(r"\$\(([^)]+)\)", segment):
                results.extend(extract_shell_commands(nested, shell_name="bash"))
            try:
                cleaned = shlex.split(segment, posix=True)
            except ValueError:
                cleaned = segment.strip("'\"").split()
            if cleaned:
                results.append(
                    ParsedCommand(
                        raw=segment,
                        executable=cleaned[0],
                        args=cleaned[1:],
                        has_redirect=any(token in segment for token in ("<", ">")),
                    )
                )
                if cleaned[0] in SHELL_WRAPPERS and "-c" in cleaned:
                    c_index = cleaned.index("-c")
                    if c_index + 1 < len(cleaned):
                        results.extend(
                            extract_shell_commands(cleaned[c_index + 1], shell_name="bash")
                        )
        return results

    source = command_str.encode("utf-8")
    tree = _PARSER.parse(source)
    results: list[ParsedCommand] = []

    def walk(node, inside_redirect: bool = False) -> None:
        ntype = node.type

        if ntype == "redirected_statement":
            for child in node.children:
                walk(child, inside_redirect=True)
            return

        if ntype == "command":
            raw_cmd = _node_text(node, source)
            parts: list[str] = []
            for child in node.children:
                if child.type in ("command_name", "word", "string", "raw_string", "number", "concatenation"):
                    parts.append(_node_text(child, source))
                elif child.type in ("command_substitution", "process_substitution"):
                    # Recurse into $(...) or <(...)
                    walk(child, inside_redirect=False)

            if parts:
                # Strip surrounding quotes from tokens for clean matching
                cleaned = []
                for p in parts:
                    try:
                        cleaned.extend(shlex.split(p))
                    except ValueError:
                        cleaned.append(p.strip("'\""))

                if cleaned:
                    exe = cleaned[0]
                    args = cleaned[1:]
                    results.append(
                        ParsedCommand(
                            raw=raw_cmd,
                            executable=exe,
                            args=args,
                            has_redirect=inside_redirect,
                        )
                    )

                    # Recursively inspect `sh -c "..."` or `bash -c "..."` wrappers
                    if exe in SHELL_WRAPPERS and "-c" in args:
                        c_idx = args.index("-c")
                        if c_idx + 1 < len(args):
                            nested_script = args[c_idx + 1]
                            results.extend(extract_shell_commands(nested_script))
            return

        for child in node.children:
            walk(child, inside_redirect=inside_redirect)

    walk(tree.root_node)
    return results