"""Offline-safe E2B adapter with bounded workspace synchronization."""

import hashlib
import os
import shlex
import subprocess
import tempfile
import threading
from pathlib import Path, PurePosixPath
from typing import Any, Optional
from forge.workspace import WorkspaceExclusionPolicy


_IGNORED_PARTS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".forge", ".cache", ".next",
    "dist", "build", "worktrees",
}
_SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}
_MAX_FILES = 2_000
_MAX_FILE_BYTES = 1_048_576
_MAX_TOTAL_BYTES = 33_554_432
_REMOTE_WORKSPACE = "/workspace"


class E2BBackendError(RuntimeError):
    """Structured E2B setup or transport failure that never contains credentials."""

    def __init__(self, message: str, code: str = "E2B_BACKEND_ERROR", *, safe_to_retry: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.safe_to_retry = safe_to_retry


class _OutputPipe:
    def __init__(self, text: bool, encoding: str, errors: str) -> None:
        self._text = text
        self._encoding = encoding
        self._errors = errors
        self._buffer = bytearray()
        self._closed = False
        self._condition = threading.Condition()

    def write(self, data: Any) -> None:
        if data is None:
            return
        raw = data.encode(self._encoding, errors=self._errors) if isinstance(data, str) else bytes(data)
        with self._condition:
            self._buffer.extend(raw)
            self._condition.notify_all()

    def read(self, size: int = -1) -> str | bytes:
        with self._condition:
            while not self._buffer and not self._closed:
                self._condition.wait()
            data = bytes(self._buffer if size < 0 else self._buffer[:size])
            if size < 0:
                self._buffer.clear()
            else:
                del self._buffer[:size]
        return data.decode(self._encoding, errors=self._errors) if self._text else data

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class E2BProcess:
    """Small Popen-compatible facade over an E2B CommandHandle."""

    remote_process = True

    def __init__(
        self,
        backend: "E2BBackend",
        handle: Any,
        command: str | list[str],
        *,
        text: bool,
        encoding: str,
        errors: str,
        timeout: Optional[float],
        stdin_enabled: bool,
    ) -> None:
        self.args = command
        self.pid = int(handle.pid)
        self.returncode: Optional[int] = None
        self.backend_error: Optional[E2BBackendError] = None
        self._backend = backend
        self._handle = handle
        self._text = text
        self._encoding = encoding
        self._errors = errors
        self._timeout = timeout
        self._stdin_enabled = stdin_enabled
        self._done = threading.Event()
        self._lock = threading.Lock()
        self.stdout = _OutputPipe(text, encoding, errors)
        self.stderr = _OutputPipe(text, encoding, errors)
        self._thread = threading.Thread(target=self._collect, daemon=True)
        self._thread.start()

    def _record_error(self, error: Exception) -> None:
        exit_code = getattr(error, "exit_code", None)
        stdout = getattr(error, "stdout", None)
        stderr = getattr(error, "stderr", None)
        if stdout:
            self.stdout.write(stdout)
        if stderr:
            self.stderr.write(stderr)
        if not isinstance(exit_code, int):
            message = self._backend.sandbox._sanitize_error(str(error))
            self.stderr.write(f"E2B_TRANSPORT_ERROR: {message}\n")
            self.backend_error = E2BBackendError(message, "E2B_TRANSPORT_ERROR")
            exit_code = 126
        self.returncode = exit_code

    def _collect(self) -> None:
        try:
            result = None
            if hasattr(self._handle, "__iter__"):
                for stdout, stderr, _pty in self._handle:
                    self.stdout.write(stdout)
                    self.stderr.write(stderr)
                result = getattr(self._handle, "_result", None)
            if result is None:
                result = self._handle.wait()
                self.stdout.write(getattr(result, "stdout", None))
                self.stderr.write(getattr(result, "stderr", None))
            self.returncode = int(getattr(result, "exit_code", 0))
        except Exception as error:
            self._record_error(error)
        finally:
            try:
                self._backend.finish()
            except Exception as error:
                if self.returncode == 0:
                    self.returncode = 126
                message = self._backend.sandbox._sanitize_error(str(error))
                self.stderr.write(f"{getattr(error, 'code', 'E2B_SYNC_ERROR')}: {message}\n")
                self.backend_error = error if isinstance(error, E2BBackendError) else E2BBackendError(
                    message, getattr(error, "code", "E2B_SYNC_ERROR")
                )
            self.stdout.close()
            self.stderr.close()
            self._done.set()

    def poll(self) -> Optional[int]:
        return self.returncode

    def wait(self, timeout: Optional[float] = None) -> int:
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired(self.args, timeout)
        return int(self.returncode or 0)

    def communicate(self, timeout: Optional[float] = None, input: Any = None) -> tuple[Any, Any]:
        if input is not None:
            if not self._stdin_enabled:
                self.kill()
                raise E2BBackendError(
                    "E2B command stdin was not enabled when the process started.",
                    "E2B_STDIN_UNAVAILABLE",
                )
            self._handle.send_stdin(input)
            close_stdin = getattr(self._handle, "close_stdin", None)
            if close_stdin is not None:
                close_stdin()
        self.wait(timeout)
        return self.stdout.read(), self.stderr.read()

    def kill(self) -> bool:
        try:
            return bool(self._handle.kill())
        except Exception as error:
            self.stderr.write(f"E2B_KILL_ERROR: {self._backend.sandbox._sanitize_error(str(error))}\n")
            return False

    def terminate(self) -> None:
        self.kill()


class E2BBackend:
    """Run one command in an isolated E2B sandbox and synchronize safe files."""

    def __init__(self, sandbox: Any) -> None:
        self.sandbox = sandbox
        self._client: Any = None
        self._uploaded: dict[str, str] = {}

    @staticmethod
    def _eligible(relative_path: str) -> bool:
        path = PurePosixPath(relative_path)
        if path.is_absolute() or ".." in path.parts:
            return False
        lowered_parts = tuple(part.casefold() for part in path.parts)
        if any(part in _IGNORED_PARTS for part in lowered_parts):
            return False
        reference_parts = ("claude code", "src new")
        if any(
            lowered_parts[index:index + len(reference_parts)] == reference_parts
            for index in range(len(lowered_parts) - len(reference_parts) + 1)
        ):
            return False
        name = path.name.lower()
        return not (
            name.startswith(".env")
            or name in {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "credentials"}
            or path.suffix.lower() in _SECRET_SUFFIXES
        )

    @staticmethod
    def _digest(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def _local_files(self) -> dict[str, bytes]:
        root = self.sandbox.config.workspace_root
        exclusions = WorkspaceExclusionPolicy((root,))
        files: dict[str, bytes] = {}
        total = 0
        for directory, dirs, names in os.walk(root, topdown=True, followlinks=False):
            current = Path(directory)
            dirs[:] = sorted(
                name for name in dirs
                if not (current / name).is_symlink()
                and not exclusions.is_excluded(current / name, root=root)
            )
            for name in sorted(names):
                path = current / name
                if path.is_symlink() or exclusions.is_excluded(path, root=root):
                    continue
                relative = path.relative_to(root).as_posix()
                if not self._eligible(relative):
                    continue
                try:
                    if not path.is_file() or path.stat().st_size > _MAX_FILE_BYTES:
                        continue
                    content = path.read_bytes()
                except OSError as error:
                    raise E2BBackendError(
                        f"Could not read workspace file '{relative}': {error}",
                        "E2B_WORKSPACE_READ_ERROR",
                        safe_to_retry=True,
                    ) from error
                total += len(content)
                if len(files) >= _MAX_FILES or total > _MAX_TOTAL_BYTES:
                    raise E2BBackendError(
                        "Workspace exceeds the bounded E2B transfer limit.",
                        "E2B_WORKSPACE_LIMIT",
                        safe_to_retry=True,
                    )
                files[relative] = content
        return files

    def _network_policy(self, *, allow_dynamic_network: bool = False) -> dict[str, Any]:
        if allow_dynamic_network:
            return {"allow_out": ["0.0.0.0/0", "::/0"], "deny_out": []}
        targets = list(dict.fromkeys([
            *self.sandbox.egress.validated_hosts,
            *self.sandbox.egress.validated_addresses,
        ]))
        return {
            "allow_out": targets,
            "deny_out": ["0.0.0.0/0", "::/0"],
        }

    def _create_client(self, *, allow_dynamic_network: bool = False) -> Any:
        config = self.sandbox.config
        if not config.e2b_api_key:
            raise E2BBackendError(
                "E2B_API_KEY is required for the e2b sandbox backend.",
                "E2B_NOT_CONFIGURED",
                safe_to_retry=True,
            )
        try:
            from e2b import Sandbox
        except ImportError as error:
            raise E2BBackendError(
                "The e2b SDK is unavailable; install the optional E2B client or configure a fallback.",
                "E2B_SDK_UNAVAILABLE",
                safe_to_retry=True,
            ) from error
        try:
            client = Sandbox.create(
                template=config.e2b_template,
                timeout=config.e2b_timeout_sec,
                envs={},
                network=self._network_policy(allow_dynamic_network=allow_dynamic_network),
                api_key=config.e2b_api_key,
            )
        except Exception as error:
            raise E2BBackendError(
                f"Could not create the E2B sandbox: {self.sandbox._sanitize_error(str(error))}",
                "E2B_CREATE_FAILED",
                safe_to_retry=True,
            ) from error
        self._client = client
        return client

    def _upload(self, client: Any) -> None:
        try:
            client.files.make_dir(_REMOTE_WORKSPACE)
        except FileExistsError:
            pass
        for relative, content in self._local_files().items():
            client.files.write(f"{_REMOTE_WORKSPACE}/{relative}", content)
            self._uploaded[relative] = self._digest(content)

    @staticmethod
    def _atomic_write(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".forge_e2b_")
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except Exception:
            if os.path.exists(temporary):
                os.unlink(temporary)
            raise

    def _sync_from_remote(self, client: Any) -> None:
        root = self.sandbox.config.workspace_root
        exclusions = WorkspaceExclusionPolicy((root,))
        entries = client.files.list(_REMOTE_WORKSPACE, depth=None)
        remote_paths: set[str] = set()
        remote_files: dict[str, bytes] = {}
        total = 0
        for entry in entries:
            remote_path = str(getattr(entry, "path", ""))
            if not remote_path.startswith(f"{_REMOTE_WORKSPACE}/"):
                continue
            relative = remote_path[len(_REMOTE_WORKSPACE) + 1:]
            remote_paths.add(relative)
            entry_type = getattr(entry, "type", "file")
            type_name = getattr(entry_type, "value", entry_type)
            if type_name != "file":
                continue
            if not self._eligible(relative) or int(getattr(entry, "size", 0)) > _MAX_FILE_BYTES:
                continue
            content = bytes(client.files.read(remote_path, format="bytes"))
            total += len(content)
            if len(remote_files) >= _MAX_FILES or total > _MAX_TOTAL_BYTES:
                raise E2BBackendError(
                    "Remote workspace exceeds the bounded E2B transfer limit.",
                    "E2B_WORKSPACE_LIMIT",
                )
            remote_files[relative] = content

        for relative, content in remote_files.items():
            local = root / relative
            if (
                not self._eligible(relative)
                or exclusions.is_reference_tree(local)
                or exclusions.is_excluded(local, root=root)
            ):
                continue
            try:
                local.resolve(strict=False).relative_to(root)
            except ValueError as error:
                raise E2BBackendError(
                    f"Refused remote workspace escape: {relative}",
                    "PATH_OUTSIDE_WORKSPACE",
                ) from error
            original_digest = self._uploaded.get(relative)
            if local.exists():
                current_digest = self._digest(local.read_bytes())
                if current_digest != original_digest:
                    raise E2BBackendError(
                        f"Workspace file changed concurrently during E2B execution: {relative}",
                        "E2B_WORKSPACE_CONFLICT",
                    )
            self._atomic_write(local, content)

        for relative, original_digest in self._uploaded.items():
            if relative in remote_paths:
                continue
            local = root / relative
            try:
                local.resolve(strict=False).relative_to(root)
            except ValueError as error:
                raise E2BBackendError(
                    f"Refused remote workspace escape: {relative}",
                    "PATH_OUTSIDE_WORKSPACE",
                ) from error
            if local.is_file() and not local.is_symlink() and self._digest(local.read_bytes()) == original_digest:
                local.unlink()

    def finish(self) -> None:
        client, self._client = self._client, None
        if client is None:
            return
        try:
            self._sync_from_remote(client)
        finally:
            try:
                client.kill()
            except Exception:
                pass

    def _remote_environment(
        self,
        env: Optional[dict[str, str]],
        *,
        allow_dynamic_network: bool = False,
    ) -> dict[str, str]:
        source = self.sandbox._environment(env, allow_dynamic_network=allow_dynamic_network)
        secret_values: list[str] = []
        filtered: dict[str, str] = {}
        for key, value in source.items():
            upper = key.upper()
            if any(marker in upper for marker in ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")):
                secret_values.append(value)
                continue
            if upper in {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "HOME", "USERPROFILE", "NO_PROXY"}:
                continue
            if upper.endswith("_PROXY"):
                continue
            filtered[key] = value
        self.sandbox._e2b_env_secrets = secret_values
        return filtered

    def popen(
        self,
        command: str | list[str],
        *,
        cwd: Path,
        env: Optional[dict[str, str]],
        text: bool,
        encoding: str,
        errors: str,
        timeout: Optional[float],
        stdin_enabled: bool = False,
        allow_dynamic_network: bool = False,
    ) -> E2BProcess:
        client = self._create_client(allow_dynamic_network=allow_dynamic_network)
        try:
            self._upload(client)
            remote_cwd = cwd.relative_to(self.sandbox.config.workspace_root).as_posix()
            command_text = command if isinstance(command, str) else shlex.join(command)
            for local_root in {str(self.sandbox.config.workspace_root), self.sandbox.config.workspace_root.as_posix()}:
                command_text = command_text.replace(local_root, _REMOTE_WORKSPACE)
            run_kwargs: dict[str, Any] = {
                "background": True,
                "cwd": _REMOTE_WORKSPACE if remote_cwd == "." else f"{_REMOTE_WORKSPACE}/{remote_cwd}",
                "envs": self._remote_environment(env, allow_dynamic_network=allow_dynamic_network),
                "timeout": 0 if timeout is None else max(1, int(timeout)),
            }
            if stdin_enabled:
                run_kwargs["stdin"] = True
            handle = client.commands.run(command_text, **run_kwargs)
        except Exception as error:
            try:
                client.kill()
            except Exception:
                pass
            if isinstance(error, E2BBackendError):
                raise
            raise E2BBackendError(
                f"Could not start the E2B command: {self.sandbox._sanitize_error(str(error))}",
                "E2B_START_FAILED",
            ) from error
        return E2BProcess(
            self,
            handle,
            command,
            text=text,
            encoding=encoding,
            errors=errors,
            timeout=timeout,
            stdin_enabled=stdin_enabled,
        )

    def execute(
        self,
        command: str | list[str],
        *,
        cwd: Path,
        env: Optional[dict[str, str]],
        text: bool,
        encoding: str,
        errors: str,
        timeout: Optional[float],
        input: Optional[str],
        capture_output: bool,
        check: bool,
        allow_dynamic_network: bool = False,
    ) -> subprocess.CompletedProcess:
        process = self.popen(
            command,
            cwd=cwd,
            env=env,
            text=text,
            encoding=encoding,
            errors=errors,
            timeout=timeout,
            stdin_enabled=input is not None,
            allow_dynamic_network=allow_dynamic_network,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout, input=input)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(5)
            raise
        result = subprocess.CompletedProcess(
            args=command,
            returncode=int(process.returncode or 0),
            stdout=stdout if capture_output else None,
            stderr=stderr if capture_output else None,
        )
        if check:
            result.check_returncode()
        return result
