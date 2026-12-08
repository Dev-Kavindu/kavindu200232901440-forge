import json
import base64
import hashlib
import os
import stat
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from forge.credential_store import (
    CredentialStore,
    CredentialStoreError,
    KeyringCredentialStore,
    protect_for_current_user,
    unprotect_for_current_user,
)

_SUPPORTED_PROVIDERS = ("gemini", "openai", "nvidia")


@dataclass
class GlobalConfig:
    default_provider: str = "gemini"
    default_model: str = "gemini-3.8-flash"
    api_keys: dict[str, str] = field(default_factory=dict)
    free_tier_pacing: bool = True

    def __repr__(self) -> str:
        return (
            "GlobalConfig(default_provider={!r}, default_model={!r}, "
            "api_keys=<redacted>, free_tier_pacing={!r})"
        ).format(
            self.default_provider,
            self.default_model,
            self.free_tier_pacing,
        )


class GlobalConfigStore:
    """Atomic user-wide config with credentials stored outside plaintext JSON."""

    @staticmethod
    def _default_credential_store(service_name: str) -> CredentialStore:
        return KeyringCredentialStore(service_name=service_name)

    def __init__(
        self,
        config_dir: Optional[Path | str] = None,
        credential_store: Optional[CredentialStore] = None,
    ) -> None:
        override = os.getenv("FORGE_CONFIG_DIR")
        root = config_dir if config_dir is not None else override
        self.config_dir = (
            Path(root).expanduser().resolve()
            if root
            else (Path.home() / ".forge").resolve()
        )
        self.config_path = self.config_dir / "config.json"
        self._lock = threading.Lock()
        service_suffix = hashlib.sha256(
            str(self.config_dir).encode("utf-8")
        ).hexdigest()[:16]
        self.credential_store = (
            credential_store
            if credential_store is not None
            else self._default_credential_store(f"forge:{service_suffix}")
        )

    def _read_payload(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def _load_credentials(self, payload: dict[str, Any]) -> tuple[dict[str, str], bool]:
        credentials: dict[str, str] = {}
        legacy = False
        raw_legacy = payload.get("api_keys") or {}
        if isinstance(raw_legacy, dict):
            for provider, value in raw_legacy.items():
                normalized = str(provider).strip().lower()
                clean = str(value).strip()
                if normalized in _SUPPORTED_PROVIDERS and clean:
                    credentials[normalized] = clean
                    legacy = True

        keyring_providers = payload.get("credential_keyring_providers", [])
        if not isinstance(keyring_providers, list):
            keyring_providers = []
        encrypted = payload.get("encrypted_api_keys", {})
        if not isinstance(encrypted, dict):
            encrypted = {}

        for provider in _SUPPORTED_PROVIDERS:
            if provider in credentials:
                continue
            encoded = encrypted.get(provider)
            if provider in keyring_providers:
                try:
                    key = self.credential_store.get_password(provider)
                except CredentialStoreError:
                    if not encoded:
                        raise
                    key = None
                if key:
                    credentials[provider] = key.strip()
                    continue
            if encoded:
                if os.name != "nt":
                    raise CredentialStoreError(
                        f"The encrypted {provider} credential can only be opened on Windows."
                    )
                try:
                    encrypted_bytes = base64.b64decode(str(encoded), validate=True)
                    credentials[provider] = unprotect_for_current_user(
                        encrypted_bytes
                    ).strip()
                except (ValueError, CredentialStoreError) as error:
                    raise CredentialStoreError(
                        f"Unable to decrypt the stored {provider} credential."
                    ) from error
        return credentials, legacy

    def load(self) -> GlobalConfig:
        if not self.config_path.is_file():
            return GlobalConfig()
        payload = self._read_payload()
        if not payload:
            return GlobalConfig()

        provider = str(payload.get("default_provider") or "gemini").strip().lower()
        if provider not in ("gemini", "openai", "nvidia"):
            provider = "gemini"
        model = str(payload.get("default_model") or "gemini-3.8-flash").strip()
        api_keys, migrate_legacy_keys = self._load_credentials(payload)
        pacing = payload.get("free_tier_pacing")
        config = GlobalConfig(
            default_provider=provider,
            default_model=model,
            api_keys=api_keys,
            free_tier_pacing=bool(pacing) if pacing is not None else True,
        )
        if migrate_legacy_keys:
            self.save(config)
        return config

    def save(self, config: GlobalConfig) -> Path:
        api_keys = {
            provider: str(key).strip()
            for provider, key in config.api_keys.items()
            if provider in _SUPPORTED_PROVIDERS and str(key).strip()
        }
        previous = self._read_payload()
        previous_keyring_providers = previous.get("credential_keyring_providers", [])
        if not isinstance(previous_keyring_providers, list):
            previous_keyring_providers = []

        keyring_providers: list[str] = []
        encrypted_api_keys: dict[str, str] = {}
        for provider, key in api_keys.items():
            try:
                self.credential_store.set_password(provider, key)
                keyring_providers.append(provider)
            except CredentialStoreError:
                if os.name != "nt":
                    raise CredentialStoreError(
                        "No secure credential store is available. Configure an OS keyring "
                        "or provide credentials through the environment/workspace .env."
                    ) from None
                encrypted_api_keys[provider] = base64.b64encode(
                    protect_for_current_user(key)
                ).decode("ascii")

        for provider in previous_keyring_providers:
            if provider in _SUPPORTED_PROVIDERS and provider not in api_keys:
                self.credential_store.delete_password(provider)

        payload = {
            "default_provider": config.default_provider,
            "default_model": config.default_model,
            "api_keys": {},
            "credential_keyring_providers": keyring_providers,
            "encrypted_api_keys": encrypted_api_keys,
            "free_tier_pacing": bool(config.free_tier_pacing),
        }
        raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")

        with self._lock:
            self.config_dir.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(
                dir=self.config_dir,
                prefix=".config.",
                suffix=".tmp",
            )
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
                if os.name == "posix":
                    os.chmod(temp_name, stat.S_IRUSR | stat.S_IWUSR)
                os.replace(temp_name, self.config_path)
            except Exception:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
                raise
        return self.config_path

    def set_api_key(self, provider: str, key: str) -> GlobalConfig:
        config = self.load()
        if provider not in ("gemini", "openai", "nvidia"):
            raise ValueError("Provider must be 'gemini', 'openai', or 'nvidia'.")
        clean_key = key.strip()
        if not clean_key:
            raise ValueError("API key cannot be empty.")
        config.api_keys[provider] = clean_key
        self.save(config)
        return config

    def set_default_model(self, provider: str, model: str) -> GlobalConfig:
        config = self.load()
        if provider not in ("gemini", "openai", "nvidia"):
            raise ValueError("Provider must be 'gemini', 'openai', or 'nvidia'.")
        clean_model = model.strip()
        if not clean_model:
            raise ValueError("Model cannot be empty.")
        config.default_provider = provider
        config.default_model = clean_model
        self.save(config)
        return config

    def get_api_key(self, provider: str) -> Optional[str]:
        if provider not in ("gemini", "openai", "nvidia"):
            return None
        key = self.load().api_keys.get(provider)
        return key.strip() if key and key.strip() else None
