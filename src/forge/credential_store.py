import ctypes
import os
from ctypes import wintypes
from typing import Optional, Protocol


class CredentialStoreError(RuntimeError):
    """Raised when credentials cannot be stored or retrieved securely."""


class CredentialStore(Protocol):
    def get_password(self, provider: str) -> Optional[str]: ...

    def set_password(self, provider: str, password: str) -> None: ...

    def delete_password(self, provider: str) -> None: ...


class KeyringCredentialStore:
    """Adapter over the operating system credential store selected by keyring."""

    def __init__(self, service_name: str) -> None:
        self.service_name = service_name

    def _keyring(self):
        try:
            import keyring

            backend = keyring.get_keyring()
        except Exception as error:
            raise CredentialStoreError(
                f"OS credential store is unavailable ({type(error).__name__})."
            ) from error
        if getattr(backend, "priority", 0) <= 0:
            raise CredentialStoreError("No usable OS credential store is configured.")
        return keyring

    def get_password(self, provider: str) -> Optional[str]:
        try:
            return self._keyring().get_password(self.service_name, provider)
        except CredentialStoreError:
            raise
        except Exception as error:
            raise CredentialStoreError(
                f"Unable to read the {provider} credential from the OS store "
                f"({type(error).__name__})."
            ) from error

    def set_password(self, provider: str, password: str) -> None:
        try:
            self._keyring().set_password(self.service_name, provider, password)
        except CredentialStoreError:
            raise
        except Exception as error:
            raise CredentialStoreError(
                f"Unable to save the {provider} credential to the OS store "
                f"({type(error).__name__})."
            ) from error

    def delete_password(self, provider: str) -> None:
        try:
            self._keyring().delete_password(self.service_name, provider)
        except CredentialStoreError:
            raise
        except Exception as error:
            error_name = type(error).__name__
            if error_name not in {"PasswordDeleteError", "PasswordNotFoundException"}:
                raise CredentialStoreError(
                    f"Unable to remove the {provider} credential from the OS store "
                    f"({error_name})."
                ) from error


class InMemoryCredentialStore:
    """Non-persistent credential store for isolated tests."""

    def __init__(self) -> None:
        self._passwords: dict[str, str] = {}

    def get_password(self, provider: str) -> Optional[str]:
        return self._passwords.get(provider)

    def set_password(self, provider: str, password: str) -> None:
        self._passwords[provider] = password

    def delete_password(self, provider: str) -> None:
        self._passwords.pop(provider, None)


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
    ]


def protect_for_current_user(value: str) -> bytes:
    """Encrypt a value with Windows DPAPI for the current user as a keyring fallback."""
    if os.name != "nt":
        raise CredentialStoreError("Windows DPAPI is available only on Windows.")

    data = value.encode("utf-8")
    source_buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = _DataBlob(
        len(data),
        ctypes.cast(source_buffer, ctypes.POINTER(ctypes.c_ubyte)),
    )
    encrypted = _DataBlob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    protect = crypt32.CryptProtectData
    protect.argtypes = [
        ctypes.POINTER(_DataBlob),
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    ]
    protect.restype = wintypes.BOOL
    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    if not protect(ctypes.byref(source), None, None, None, None, 0x1, ctypes.byref(encrypted)):
        raise CredentialStoreError("Windows could not encrypt the credential.")
    try:
        return ctypes.string_at(encrypted.pbData, encrypted.cbData)
    finally:
        local_free(encrypted.pbData)


def unprotect_for_current_user(value: bytes) -> str:
    """Decrypt a Windows DPAPI value for the current user."""
    if os.name != "nt":
        raise CredentialStoreError("Windows DPAPI is available only on Windows.")

    source_buffer = (ctypes.c_ubyte * len(value)).from_buffer_copy(value)
    source = _DataBlob(
        len(value),
        ctypes.cast(source_buffer, ctypes.POINTER(ctypes.c_ubyte)),
    )
    decrypted = _DataBlob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    unprotect = crypt32.CryptUnprotectData
    unprotect.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.POINTER(wintypes.LPWSTR),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    ]
    unprotect.restype = wintypes.BOOL
    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    if not unprotect(ctypes.byref(source), None, None, None, None, 0x1, ctypes.byref(decrypted)):
        raise CredentialStoreError("Windows could not decrypt the credential.")
    try:
        return ctypes.string_at(decrypted.pbData, decrypted.cbData).decode("utf-8")
    except UnicodeDecodeError as error:
        raise CredentialStoreError("The encrypted credential is invalid.") from error
    finally:
        local_free(decrypted.pbData)
