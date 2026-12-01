import ast
import ipaddress
import os
import re
import shlex
import shutil
import socket
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Literal, Optional, Sequence
from urllib.parse import urlsplit

from forge.policy.permissions import is_package_manager_command
from forge.policy.shell_ast import ParsedCommand, detect_shell, extract_shell_commands
from forge.workspace import WorkspaceExclusionPolicy


class EgressDenied(PermissionError):
    """Structured denial for network or workspace escape attempts."""

    def __init__(self, message: str, code: str = "EGRESS_DENIED") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SandboxConfig:
    workspace_root: Path | str
    allowlist: tuple[str, ...] | list[str] | str = ()
    backend: Literal["local", "docker", "podman", "e2b", "auto"] = "local"
    container_runtime: str = "docker"
    image: str = "python:3.12-slim"
    rootless: bool = False
    confine_workspace: bool = True
    e2b_api_key: Optional[str] = field(default=None, repr=False)
    e2b_template: Optional[str] = None
    e2b_timeout_sec: Optional[int] = None
    e2b_fallback_backend: Optional[Literal["none", "local", "docker", "podman"]] = None

    def __post_init__(self) -> None:
        root = Path(self.workspace_root).expanduser().resolve()
        raw_hosts = self.allowlist
        if isinstance(raw_hosts, str):
            raw_hosts = [host.strip() for host in raw_hosts.split(",") if host.strip()]
        object.__setattr__(self, "workspace_root", root)
        object.__setattr__(self, "allowlist", tuple(raw_hosts))
        if self.backend not in {"local", "docker", "podman", "e2b", "auto"}:
            raise ValueError(f"Unsupported sandbox backend: {self.backend}")
        api_key = self.e2b_api_key if self.e2b_api_key is not None else os.getenv("E2B_API_KEY")
        clean_key = api_key.strip() if api_key else ""
        if clean_key.lower().startswith("your-") or clean_key.lower() in {"placeholder", "changeme", "replace-me"}:
            clean_key = ""
        object.__setattr__(self, "e2b_api_key", clean_key or None)
        template = self.e2b_template
        if template is None and self.backend == "e2b":
            template = os.getenv("E2B_TEMPLATE")
        object.__setattr__(self, "e2b_template", (template.strip() or None) if template else None)
        env_timeout = os.getenv("E2B_TIMEOUT_SEC", "300") if self.backend == "e2b" else "300"
        raw_timeout = self.e2b_timeout_sec if self.e2b_timeout_sec is not None else env_timeout
        try:
            timeout = int(raw_timeout)
        except (TypeError, ValueError) as err:
            raise ValueError("E2B_TIMEOUT_SEC must be a positive integer.") from err
        if isinstance(raw_timeout, bool) or timeout <= 0 or timeout > 86_400:
            raise ValueError("E2B_TIMEOUT_SEC must be between 1 and 86400 seconds.")
        object.__setattr__(self, "e2b_timeout_sec", timeout)
        env_fallback = os.getenv("FORGE_E2B_FALLBACK", "none") if self.backend == "e2b" else "none"
        fallback = self.e2b_fallback_backend or env_fallback
        fallback = fallback.strip().lower()
        if fallback not in {"none", "local", "docker", "podman"}:
            raise ValueError("FORGE_E2B_FALLBACK must be none, local, docker, or podman.")
        object.__setattr__(self, "e2b_fallback_backend", fallback)


_URL_PATTERN = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_HOST_PATTERN = re.compile(r"^(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,63}$")
_NETWORK_TOOLS = {
    "curl", "wget", "http", "https", "nc", "ncat", "netcat", "telnet",
    "ssh", "scp", "sftp", "ftp", "invoke-webrequest", "iwr",
    "invoke-restmethod", "irm", "npx",
}
_NETWORK_SUBCOMMANDS = {
    "pip": {"install", "download", "uninstall"},
    "pip3": {"install", "download", "uninstall"},
    "uv": {"add", "sync", "lock", "pip", "tool"},
    "npm": {"install", "i", "ci", "update", "publish"},
    "yarn": {"install", "add", "upgrade", "update", "publish"},
    "pnpm": {"install", "add", "update", "publish"},
    "git": {"clone", "fetch", "pull", "push", "ls-remote"},
}
_NETWORK_MODULES = {
    "socket", "urllib", "http", "requests", "httpx", "aiohttp", "ftplib", "telnetlib",
}
_PROXY_KEYS = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}


class EgressPolicy:
    """Host allowlist with mandatory DNS and public-address validation."""

    def __init__(
        self,
        allowlist: Sequence[str] = (),
        dns_resolver: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.allowlist = tuple(self._normalize_host(host) for host in allowlist if host.strip())
        self.dns_resolver = dns_resolver or socket.getaddrinfo
        self.validated_hosts: list[str] = []
        self.validated_addresses: list[str] = []

    def reset_validated_targets(self) -> None:
        self.validated_hosts.clear()
        self.validated_addresses.clear()

    @staticmethod
    def _normalize_host(host: str) -> str:
        cleaned = host.strip().lower().rstrip(".")
        if "://" in cleaned:
            cleaned = urlsplit(cleaned).hostname or ""
        if cleaned.startswith("[") and cleaned.endswith("]"):
            cleaned = cleaned[1:-1]
        try:
            return cleaned.encode("idna").decode("ascii")
        except UnicodeError as err:
            raise ValueError(f"Invalid egress allowlist host: {host}") from err

    def _host_allowed(self, hostname: str) -> bool:
        for allowed in self.allowlist:
            if allowed.startswith("*."):
                if hostname.endswith(f".{allowed[2:]}"):
                    return True
            elif hostname == allowed:
                return True
        return False

    @staticmethod
    def _is_public_address(address: str) -> bool:
        try:
            parsed = ipaddress.ip_address(address.split("%", 1)[0])
        except ValueError:
            return False
        if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
            parsed = parsed.ipv4_mapped
        return parsed.is_global

    def check_host(self, host: str, port: int = 443) -> str:
        try:
            hostname = self._normalize_host(host)
        except ValueError as err:
            raise EgressDenied(str(err), "INVALID_EGRESS_HOST") from err
        if not hostname or "%" in hostname:
            raise EgressDenied("The egress target must be a valid hostname.", "INVALID_EGRESS_HOST")
        if not self._host_allowed(hostname):
            raise EgressDenied(
                f"Host '{hostname}' is not in the sandbox egress allowlist.",
                "HOST_NOT_ALLOWED",
            )
        try:
            literal_ip = ipaddress.ip_address(hostname)
        except ValueError:
            literal_ip = None
        if literal_ip is not None:
            addresses = [hostname]
        else:
            try:
                records = self.dns_resolver(hostname, port, type=socket.SOCK_STREAM)
                addresses = list(dict.fromkeys(str(record[4][0]) for record in records))
            except OSError as err:
                raise EgressDenied(f"Could not resolve '{hostname}': {err}", "DNS_ERROR") from err
        if not addresses or any(not self._is_public_address(address) for address in addresses):
            raise EgressDenied(
                f"Host '{hostname}' resolves to a private, loopback, link-local, metadata, or non-public address.",
                "SSRF_BLOCKED",
            )
        if hostname not in self.validated_hosts:
            self.validated_hosts.append(hostname)
        for address in addresses:
            if address not in self.validated_addresses:
                self.validated_addresses.append(address)
        return addresses[0]

    def check_url(self, url: str) -> tuple[str, str]:
        try:
            parsed = urlsplit(url)
            port = parsed.port
        except ValueError as err:
            raise EgressDenied(f"Invalid egress URL: {err}", "INVALID_EGRESS_URL") from err
        if parsed.scheme.lower() not in {"http", "https"}:
            raise EgressDenied("Only HTTP and HTTPS egress URLs are allowed.", "INVALID_EGRESS_URL")
        if parsed.username is not None or parsed.password is not None:
            raise EgressDenied("URLs containing credentials are not allowed.", "INVALID_EGRESS_URL")
        if port not in {None, 80, 443}:
            raise EgressDenied("Only ports 80 and 443 are allowed.", "INVALID_EGRESS_URL")
        hostname = parsed.hostname or ""
        address = self.check_host(hostname, port or (443 if parsed.scheme.lower() == "https" else 80))
        return hostname, address

    @staticmethod
    def _urls(text: str) -> list[str]:
        return [match.rstrip(".,;)]}") for match in _URL_PATTERN.findall(text)]

    def _validate_target_args(self, args: Sequence[str]) -> None:
        urls = self._urls(" ".join(args))
        for url in urls:
            self.check_url(url)
        for arg in args:
            cleaned = arg.strip().strip("'\"")
            if not cleaned or cleaned.startswith("-") or "://" in cleaned:
                continue
            if _HOST_PATTERN.fullmatch(cleaned) or self._looks_like_ip(cleaned):
                self.check_host(cleaned)
        if not urls and not any(
            not arg.startswith("-") and (_HOST_PATTERN.fullmatch(arg.strip("'\"")) or self._looks_like_ip(arg))
            for arg in args
        ):
            raise EgressDenied(
                "Network command has a dynamic or unknown destination and is denied by default.",
                "DYNAMIC_EGRESS_DENIED",
            )

    def _validate_package_manager_args(self, args: Sequence[str]) -> None:
        """Validate explicit URLs without mistaking package names for hosts."""
        for url in self._urls(" ".join(args)):
            self.check_url(url)
        for arg in args:
            cleaned = arg.strip().strip("'\"")
            if cleaned and self._looks_like_ip(cleaned):
                self.check_host(cleaned)

    @staticmethod
    def _executable_name(value: str) -> str:
        name = value.replace("\\", "/").rsplit("/", 1)[-1].lower()
        for suffix in (".exe", ".cmd", ".bat"):
            if name.endswith(suffix):
                return name[: -len(suffix)]
        return name

    def _is_network_command(self, parsed: ParsedCommand) -> bool:
        executable = self._executable_name(parsed.executable)
        if executable in _NETWORK_TOOLS:
            return True
        args = parsed.args
        if executable in {"python", "python3", "py", "pythonw"} and len(args) >= 2 and args[0].lower() == "-m":
            executable = self._executable_name(args[1])
            args = args[2:]
        subcommands = _NETWORK_SUBCOMMANDS.get(executable)
        if subcommands is None:
            return False
        if not args and executable in {"yarn", "pnpm"}:
            return True
        return any(arg in subcommands for arg in args)

    def _is_package_manager_command(self, parsed: ParsedCommand) -> bool:
        return is_package_manager_command(parsed)

    def has_package_manager_command(self, command: str) -> bool:
        return any(
            self._is_package_manager_command(parsed)
            for parsed in extract_shell_commands(command, detect_shell())
        )

    def allows_dynamic_network(self, command: str) -> bool:
        """Allow open egress only when every detected network command is approved package management."""
        network_commands = [
            parsed
            for parsed in extract_shell_commands(command, detect_shell())
            if self._is_network_command(parsed)
        ]
        return bool(network_commands) and all(
            self._is_package_manager_command(parsed) for parsed in network_commands
        )

    @staticmethod
    def _looks_like_ip(value: str) -> bool:
        try:
            ipaddress.ip_address(value.split("%", 1)[0])
            return True
        except ValueError:
            return False

    @staticmethod
    def _call_name(node: ast.AST) -> str:
        parts: list[str] = []
        current = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        return ".".join(reversed(parts))

    def validate_source(self, source: str) -> None:
        """Preflight Python notebook/script sources before they can open sockets."""
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return
        network_import = False
        network_call = False
        urls: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                network_import = network_import or any(alias.name.split(".")[0] in _NETWORK_MODULES for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                network_import = network_import or node.module.split(".")[0] in _NETWORK_MODULES
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                urls.extend(self._urls(node.value))
            elif isinstance(node, ast.Call):
                name = self._call_name(node.func)
                network_call = network_call or name.split(".")[0] in _NETWORK_MODULES
                if name in {"os.system", "os.popen"} and node.args and isinstance(node.args[0], ast.Constant):
                    if isinstance(node.args[0].value, str):
                        self.validate_command(node.args[0].value)
                elif name.startswith("subprocess.") and node.args and isinstance(node.args[0], ast.Constant):
                    if isinstance(node.args[0].value, str):
                        self.validate_command(node.args[0].value)
        if network_import or network_call:
            if not urls:
                raise EgressDenied(
                    "Python source uses networking without a statically verifiable allowlisted destination.",
                    "DYNAMIC_EGRESS_DENIED",
                )
            for url in urls:
                self.check_url(url)

    def validate_command(
        self,
        command: str,
        cwd: Optional[Path | str] = None,
        *,
        approved: bool = False,
    ) -> None:
        base_dir = Path(cwd).resolve() if cwd is not None else Path.cwd()
        commands = extract_shell_commands(command, detect_shell())
        if not commands:
            raise EgressDenied("Refused empty or unparseable sandbox command.", "UNPARSEABLE_COMMAND")
        for parsed in commands:
            executable = self._executable_name(parsed.executable)
            if self._is_network_command(parsed):
                if approved and self._is_package_manager_command(parsed):
                    self._validate_package_manager_args(parsed.args)
                else:
                    self._validate_target_args(parsed.args)
            elif executable.startswith("python") or executable in {"py", "pythonw"}:
                if "-c" in parsed.args:
                    index = parsed.args.index("-c")
                    if index + 1 < len(parsed.args):
                        self.validate_source(parsed.args[index + 1])
                else:
                    script = next((arg for arg in parsed.args if not arg.startswith("-")), None)
                    script_path = Path(script) if script else None
                    if script_path is not None and not script_path.is_absolute():
                        script_path = base_dir / script_path
                    if script_path is not None and script_path.is_file():
                        try:
                            self.validate_source(script_path.read_text(encoding="utf-8", errors="replace"))
                        except OSError:
                            pass


class ExecutionSandbox:
    """Shared execution boundary for local, rootless, and container-backed tools."""

    def __init__(self, config: SandboxConfig) -> None:
        self.config = config
        self.egress = EgressPolicy(config.allowlist)
        self.last_backend_error: Optional[Exception] = None
        self.redactor: Any = None
        self._e2b_env_secrets: list[str] = []
        self.backend = self._select_backend()

    def for_workspace(self, workspace_root: Path | str) -> "ExecutionSandbox":
        child = ExecutionSandbox(replace(self.config, workspace_root=Path(workspace_root)))
        child.redactor = self.redactor
        return child

    def _select_backend(self) -> str:
        if self.config.backend != "auto":
            if self.config.backend == "e2b" and not self.config.e2b_api_key and self.config.e2b_fallback_backend != "none":
                from forge.sandbox.e2b import E2BBackendError

                self.last_backend_error = E2BBackendError(
                    "E2B_API_KEY is required; using the configured fallback backend.",
                    "E2B_NOT_CONFIGURED",
                    safe_to_retry=True,
                )
                return str(self.config.e2b_fallback_backend)
            return self.config.backend
        candidates = [self.config.container_runtime, "docker", "podman"]
        for runtime in dict.fromkeys(candidates):
            if shutil.which(runtime) is None:
                continue
            try:
                probe = subprocess.run(
                    [runtime, "info"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                continue
            if probe.returncode == 0:
                return runtime
        return "local"

    @property
    def is_container(self) -> bool:
        return self.backend in {"docker", "podman", "e2b"}

    def _sanitize_error(self, message: str) -> str:
        secrets = [self.config.e2b_api_key, *self._e2b_env_secrets]
        sanitized = message
        for secret in secrets:
            if secret:
                sanitized = sanitized.replace(secret, "[REDACTED:SECRET]")
        if self.redactor is not None:
            sanitized = self.redactor.redact_text(sanitized)
        return sanitized

    def _fallback_from_e2b(self, error: Exception) -> bool:
        fallback = self.config.e2b_fallback_backend
        if not getattr(error, "safe_to_retry", False) or fallback in {None, "none"}:
            return False
        self.last_backend_error = error
        self.backend = str(fallback)
        return True

    def _resolve_cwd(self, cwd: Optional[Path | str]) -> Path:
        candidate = Path(cwd) if cwd is not None else self.config.workspace_root
        if not candidate.is_absolute():
            candidate = self.config.workspace_root / candidate
        resolved = candidate.resolve()
        if self.config.confine_workspace:
            try:
                resolved.relative_to(self.config.workspace_root)
            except ValueError as err:
                raise EgressDenied(
                    f"Execution directory is outside workspace: {resolved}",
                    "PATH_OUTSIDE_WORKSPACE",
                ) from err
        if WorkspaceExclusionPolicy((self.config.workspace_root,)).is_reference_tree(resolved):
            raise EgressDenied(
                "Reference-tree paths are excluded from FORGE execution.",
                "REFERENCE_TREE_EXCLUDED",
            )
        return resolved

    def validate_command(
        self,
        command: str,
        cwd: Optional[Path | str] = None,
        *,
        approved: bool = False,
    ) -> None:
        resolved_cwd = self._resolve_cwd(cwd)
        self.egress.validate_command(command, cwd=resolved_cwd, approved=approved)
        if self.config.confine_workspace:
            self._validate_workspace_targets(command, resolved_cwd)

    def _validate_workspace_targets(self, command: str, cwd: Path) -> None:
        """Reject statically visible filesystem escapes in the local fallback."""
        exclusions = WorkspaceExclusionPolicy((self.config.workspace_root,))
        for parsed in extract_shell_commands(command, detect_shell()):
            targets = list(parsed.redirect_targets)
            targets.extend(parsed.args)
            executable = parsed.executable.replace("\\", "/").rsplit("/", 1)[-1].lower()
            if executable == "cd" and parsed.args:
                targets.append(parsed.args[0])
            for target in targets:
                cleaned = target.strip().strip("'\"")
                if not cleaned or cleaned.isdigit() or cleaned.startswith("&"):
                    continue
                if cleaned.startswith("-"):
                    continue
                candidate = Path(cleaned)
                if (
                    target not in parsed.redirect_targets
                    and not candidate.is_absolute()
                    and "/" not in cleaned
                    and "\\" not in cleaned
                    and not (cwd / candidate).exists()
                ):
                    continue
                if any(char in cleaned for char in ("$", "`", "*", "?")):
                    raise EgressDenied(
                        f"Dynamic filesystem target '{cleaned}' is not verifiable in the local sandbox.",
                        "DYNAMIC_PATH_DENIED",
                    )
                if os.name != "nt" and (PureWindowsPath(cleaned).drive or cleaned.startswith("\\")):
                    raise EgressDenied(
                        f"Filesystem target is outside workspace: {cleaned}",
                        "PATH_OUTSIDE_WORKSPACE",
                    )
                if not candidate.is_absolute():
                    candidate = cwd / candidate
                if exclusions.is_reference_tree(candidate):
                    raise EgressDenied(
                        "Reference-tree paths are excluded from FORGE execution.",
                        "REFERENCE_TREE_EXCLUDED",
                    )
                try:
                    candidate.resolve(strict=False).relative_to(self.config.workspace_root)
                except ValueError as err:
                    raise EgressDenied(
                        f"Filesystem target is outside workspace: {cleaned}",
                        "PATH_OUTSIDE_WORKSPACE",
                    ) from err

    def validate_source(self, source: str) -> None:
        self.egress.validate_source(source)

    def _environment(
        self,
        env: Optional[dict[str, str]],
        *,
        allow_dynamic_network: bool = False,
    ) -> dict[str, str]:
        merged = dict(os.environ if env is None else env)
        for key in list(merged):
            if key.upper() in _PROXY_KEYS:
                merged.pop(key, None)
        if not self.config.allowlist and not allow_dynamic_network:
            blocked_proxy = "http://127.0.0.1:9"
            for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                merged[key] = blocked_proxy
        return merged

    def _container_command(
        self,
        command: str | Sequence[str],
        *,
        shell: bool,
        cwd: Path,
        allow_dynamic_network: bool = False,
    ) -> list[str]:
        runtime = self.backend
        args = [runtime, "run", "--rm"]
        if not allow_dynamic_network:
            args.extend(["--network", "none"])
        args.extend([
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "128", "--read-only",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
            "--mount", f"type=bind,source={self.config.workspace_root},target=/workspace",
        ])
        exclusions = WorkspaceExclusionPolicy((self.config.workspace_root,))
        for reference_path in exclusions.reference_paths_within(self.config.workspace_root):
            if reference_path.is_dir():
                relative = reference_path.relative_to(self.config.workspace_root).as_posix()
                args.extend([
                    "--tmpfs",
                    f"/workspace/{relative}:ro,noexec,nosuid,size=64m",
                ])
        relative_cwd = cwd.relative_to(self.config.workspace_root).as_posix()
        args.extend(["--workdir", "/workspace" if relative_cwd == "." else f"/workspace/{relative_cwd}"])
        if self.config.rootless and runtime == "podman":
            args.append("--userns=keep-id")
        args.append(self.config.image)
        if shell or isinstance(command, str):
            args.extend(["/bin/sh", "-lc", command if isinstance(command, str) else shlex.join(command)])
        else:
            args.extend(command)
        return args

    def execute(
        self,
        command: str | Sequence[str],
        *,
        shell: bool = False,
        cwd: Optional[Path | str] = None,
        env: Optional[dict[str, str]] = None,
        capture_output: bool = True,
        text: bool = True,
        encoding: Optional[str] = "utf-8",
        errors: Optional[str] = "replace",
        timeout: Optional[float] = None,
        input: Optional[str] = None,
        check: bool = False,
        approved: bool = False,
    ) -> subprocess.CompletedProcess:
        resolved_cwd = self._resolve_cwd(cwd)
        command_text = command if isinstance(command, str) else shlex.join(command)
        self.egress.reset_validated_targets()
        self.validate_command(command_text, cwd=resolved_cwd, approved=approved)
        allow_dynamic_network = approved and self.egress.allows_dynamic_network(command_text)
        if self.backend == "e2b":
            from forge.sandbox.e2b import E2BBackend, E2BBackendError

            try:
                return E2BBackend(self).execute(
                    command,
                    cwd=resolved_cwd,
                    env=env,
                    text=text,
                    encoding=encoding or "utf-8",
                    errors=errors or "replace",
                    timeout=timeout,
                    input=input,
                    capture_output=capture_output,
                    check=check,
                    allow_dynamic_network=allow_dynamic_network,
                )
            except E2BBackendError as error:
                if not self._fallback_from_e2b(error):
                    message = self._sanitize_error(str(error))
                    stderr = f"{error.code}: {message}"
                    return subprocess.CompletedProcess(
                        args=command,
                        returncode=126,
                        stdout="" if text else b"",
                        stderr=stderr if text else stderr.encode(encoding or "utf-8", errors=errors or "replace"),
                    )
        actual_command: str | Sequence[str] = command
        if self.is_container:
            actual_command = self._container_command(
                command,
                shell=shell,
                cwd=resolved_cwd,
                allow_dynamic_network=allow_dynamic_network,
            )
        kwargs: dict[str, Any] = {
            "shell": shell if not self.is_container else False,
            "cwd": str(self.config.workspace_root if self.is_container else resolved_cwd),
            "env": self._environment(env, allow_dynamic_network=allow_dynamic_network),
            "capture_output": capture_output,
            "text": text,
            "timeout": timeout,
            "input": input,
            "check": check,
        }
        if text:
            kwargs.update({"encoding": encoding, "errors": errors})
        return subprocess.run(actual_command, **kwargs)

    def popen(
        self,
        command: str | Sequence[str],
        *,
        shell: bool = False,
        cwd: Optional[Path | str] = None,
        env: Optional[dict[str, str]] = None,
        stdin: Any = None,
        stdout: Any = None,
        stderr: Any = None,
        bufsize: int = -1,
        text: bool = False,
        encoding: Optional[str] = None,
        errors: Optional[str] = None,
        approved: bool = False,
        validate: bool = True,
        reset_targets: bool = True,
    ) -> subprocess.Popen:
        resolved_cwd = self._resolve_cwd(cwd)
        command_text = command if isinstance(command, str) else shlex.join(command)
        if reset_targets:
            self.egress.reset_validated_targets()
        if validate:
            self.validate_command(command_text, cwd=resolved_cwd, approved=approved)
        allow_dynamic_network = approved and self.egress.allows_dynamic_network(command_text)
        if self.backend == "e2b":
            from forge.sandbox.e2b import E2BBackend, E2BBackendError

            try:
                return E2BBackend(self).popen(
                    command,
                    cwd=resolved_cwd,
                    env=env,
                    text=text,
                    encoding=encoding or "utf-8",
                    errors=errors or "replace",
                    timeout=None,
                    stdin_enabled=stdin == subprocess.PIPE,
                    allow_dynamic_network=allow_dynamic_network,
                )
            except E2BBackendError as error:
                if not self._fallback_from_e2b(error):
                    raise
        actual_command: str | Sequence[str] = command
        if self.is_container:
            actual_command = self._container_command(
                command,
                shell=shell,
                cwd=resolved_cwd,
                allow_dynamic_network=allow_dynamic_network,
            )
        kwargs: dict[str, Any] = {
            "shell": shell if not self.is_container else False,
            "cwd": str(self.config.workspace_root if self.is_container else resolved_cwd),
            "env": self._environment(env, allow_dynamic_network=allow_dynamic_network),
            "stdin": stdin,
            "stdout": stdout,
            "stderr": stderr,
            "bufsize": bufsize,
            "text": text,
        }
        if text:
            kwargs.update({"encoding": encoding, "errors": errors})
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        return subprocess.Popen(actual_command, **kwargs)
