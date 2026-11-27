import shlex
import os
from dataclasses import dataclass, field
from typing import Optional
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
    redirect_targets: list[str] = field(default_factory=list)


def _node_text(node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()


@dataclass
class _LexToken:
    kind: str
    value: str


class ShellParseError(ValueError):
    pass


def _lex_windows(command_str: str) -> list[_LexToken]:
    """Tokenize cmd/PowerShell syntax without regex-based security splitting."""
    tokens: list[_LexToken] = []
    index = 0
    length = len(command_str)
    separators = set("&|;<>()")
    while index < length:
        char = command_str[index]
        if char.isspace():
            index += 1
            continue
        if char == "$" and index + 1 < length and command_str[index + 1] == "(":
            tokens.append(_LexToken("lparen", "$("))
            index += 2
            continue
        if char in "()":
            tokens.append(_LexToken("lparen" if char == "(" else "rparen", char))
            index += 1
            continue
        if char in "&|;":
            operator = char
            if index + 1 < length and command_str[index + 1] == char and char in "&|":
                operator += char
                index += 1
            tokens.append(_LexToken("operator", operator))
            index += 1
            continue
        if char in "<>":
            operator = char
            if index + 1 < length and command_str[index + 1] == char:
                operator += char
                index += 1
            elif char == ">" and index + 1 < length and command_str[index + 1] == "&":
                operator = ">&"
                index += 1
            tokens.append(_LexToken("redirect", operator))
            index += 1
            continue
        if char.isdigit() and index + 1 < length and command_str[index + 1] in "<>":
            end = index + 1
            while end < length and command_str[end].isdigit():
                end += 1
            if end < length and command_str[end] in "<>":
                operator = command_str[index:end + 1]
                if end + 1 < length and command_str[end + 1] == command_str[end]:
                    operator += command_str[end]
                    end += 1
                tokens.append(_LexToken("redirect", operator))
                index = end + 1
                continue

        word: list[str] = []
        while index < length:
            char = command_str[index]
            if char.isspace() or char in separators:
                break
            if char == "$" and index + 1 < length and command_str[index + 1] == "(":
                break
            if char in "'\"":
                quote = char
                index += 1
                closed = False
                while index < length:
                    char = command_str[index]
                    if char == quote:
                        if quote == "'" and index + 1 < length and command_str[index + 1] == "'":
                            word.append("'")
                            index += 2
                            continue
                        index += 1
                        closed = True
                        break
                    if quote == '"' and char == "`" and index + 1 < length:
                        word.append(command_str[index + 1])
                        index += 2
                        continue
                    word.append(char)
                    index += 1
                if not closed:
                    raise ShellParseError("Unterminated quoted string in shell command.")
                continue
            if char in "^`" and index + 1 < length:
                word.append(command_str[index + 1])
                index += 2
                continue
            if char == "\\" and index + 1 < length and command_str[index + 1] in "'\"":
                word.append(command_str[index + 1])
                index += 2
                continue
            word.append(char)
            index += 1
        if word:
            tokens.append(_LexToken("word", "".join(word)))
        elif index < length and command_str[index] == "$":
            index += 1
        else:
            raise ShellParseError("Could not tokenize shell command.")
    return tokens


def _wrapper_script(command: ParsedCommand) -> Optional[tuple[str, str]]:
    executable = command.executable.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if executable.endswith(".exe"):
        executable = executable[:-4]
    args = command.args
    if executable == "cmd":
        for index, arg in enumerate(args):
            if arg.lower() in {"/c", "/k"}:
                return "cmd.exe", " ".join(args[index + 1:])
    elif executable in {"powershell", "pwsh"}:
        for index, arg in enumerate(args):
            if arg.lower() in {"-command", "-c"}:
                return executable, " ".join(args[index + 1:])
    elif executable in SHELL_WRAPPERS:
        if "-c" in args:
            command_index = args.index("-c")
            if command_index + 1 < len(args):
                return "bash", args[command_index + 1]
    return None


def _extract_windows_commands(command_str: str, shell_name: str, depth: int = 0) -> list[ParsedCommand]:
    if depth > 20:
        return []
    tokens = _lex_windows(command_str)
    position = 0
    results: list[ParsedCommand] = []

    def parse_sequence(stop_at_rparen: bool = False) -> None:
        nonlocal position
        words: list[str] = []
        has_redirect = False
        redirect_target = False
        redirect_targets: list[str] = []

        def flush() -> None:
            nonlocal words, has_redirect, redirect_target, redirect_targets
            if words:
                results.append(ParsedCommand(
                    raw=" ".join(words),
                    executable=words[0],
                    args=words[1:],
                    has_redirect=has_redirect,
                    redirect_targets=redirect_targets,
                ))
            words = []
            has_redirect = False
            redirect_target = False
            redirect_targets = []

        while position < len(tokens):
            token = tokens[position]
            if token.kind == "rparen":
                flush()
                if not stop_at_rparen:
                    raise ShellParseError("Unexpected closing parenthesis in shell command.")
                position += 1
                return
            if token.kind == "lparen":
                position += 1
                parse_sequence(stop_at_rparen=True)
                continue
            if token.kind == "operator":
                flush()
                position += 1
                continue
            if token.kind == "redirect":
                has_redirect = True
                redirect_target = True
                position += 1
                continue
            if redirect_target:
                redirect_targets.append(token.value)
                redirect_target = False
            else:
                words.append(token.value)
            position += 1
        if stop_at_rparen:
            raise ShellParseError("Unclosed parenthesis in shell command.")
        flush()

    parse_sequence()
    for command in list(results):
        nested = _wrapper_script(command)
        if nested is not None:
            nested_shell, script = nested
            if script:
                results.extend(_extract_windows_commands(script, nested_shell, depth + 1))
    return results


def extract_shell_commands(command_str: str, shell_name: str | None = None) -> list[ParsedCommand]:
    """
    Parse a shell command string using tree-sitter-bash AST and extract every
    individual command, including those inside &&, ||, ;, pipes, $(...),
    redirects, and nested `sh -c` / `bash -c` wrappers.
    """
    selected_shell = (shell_name or detect_shell()).lower()
    if "powershell" in selected_shell or "pwsh" in selected_shell or "cmd" in selected_shell:
        try:
            return _extract_windows_commands(command_str, selected_shell)
        except ShellParseError:
            return []

    source = command_str.encode("utf-8")
    tree = _PARSER.parse(source)
    results: list[ParsedCommand] = []

    def redirect_targets(node) -> list[str]:
        parent = node.parent
        if parent is None or parent.type != "redirected_statement":
            return []
        targets: list[str] = []
        for child in parent.children:
            if child.type != "file_redirect":
                continue
            destination = child.child_by_field_name("destination")
            if destination is None:
                continue
            target = _node_text(destination, source)
            try:
                targets.extend(shlex.split(target))
            except ValueError:
                targets.append(target.strip("'\""))
        return targets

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
                    parsed_command = ParsedCommand(
                        raw=raw_cmd,
                        executable=exe,
                        args=args,
                        has_redirect=inside_redirect,
                        redirect_targets=redirect_targets(node),
                    )
                    results.append(parsed_command)

                    # Inspect nested Unix and Windows wrapper scripts on every host platform.
                    nested = _wrapper_script(parsed_command)
                    if nested is not None:
                        nested_shell, nested_script = nested
                        if nested_script:
                            results.extend(extract_shell_commands(nested_script, nested_shell))
            return

        for child in node.children:
            walk(child, inside_redirect=inside_redirect)

    walk(tree.root_node)
    return results