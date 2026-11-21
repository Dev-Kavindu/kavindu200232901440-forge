import json
import os
import stat
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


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
    """Atomic, permission-safe storage for user-wide FORGE configuration."""

    def __init__(self, config_dir: Optional[Path | str] = None) -> None:
        override = os.getenv("FORGE_CONFIG_DIR")
        root = config_dir if config_dir is not None else override
        self.config_dir = (
            Path(root).expanduser().resolve()
            if root
            else (Path.home() / ".forge").resolve()
        )
        self.config_path = self.config_dir / "config.json"
        self._lock = threading.Lock()

    def load(self) -> GlobalConfig:
        if not self.config_path.is_file():
            return GlobalConfig()
        try:
            payload = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return GlobalConfig()
        if not isinstance(payload, dict):
            return GlobalConfig()

        provider = str(payload.get("default_provider") or "gemini").strip().lower()
        if provider not in ("gemini", "openai"):
            provider = "gemini"
        model = str(payload.get("default_model") or "gemini-3.8-flash").strip()
        raw_keys = payload.get("api_keys") or {}
        api_keys = (
            {
                str(key).strip().lower(): str(value).strip()
                for key, value in raw_keys.items()
                if str(key).strip().lower() in ("gemini", "openai")
                and str(value).strip()
            }
            if isinstance(raw_keys, dict)
            else {}
        )
        pacing = payload.get("free_tier_pacing")
        return GlobalConfig(
            default_provider=provider,
            default_model=model,
            api_keys=api_keys,
            free_tier_pacing=bool(pacing) if pacing is not None else True,
        )

    def save(self, config: GlobalConfig) -> Path:
        payload = {
            "default_provider": config.default_provider,
            "default_model": config.default_model,
            "api_keys": {
                provider: key
                for provider, key in config.api_keys.items()
                if provider in ("gemini", "openai") and key
            },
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
        if provider not in ("gemini", "openai"):
            raise ValueError("Provider must be 'gemini' or 'openai'.")
        clean_key = key.strip()
        if not clean_key:
            raise ValueError("API key cannot be empty.")
        config.api_keys[provider] = clean_key
        self.save(config)
        return config

    def set_default_model(self, provider: str, model: str) -> GlobalConfig:
        config = self.load()
        if provider not in ("gemini", "openai"):
            raise ValueError("Provider must be 'gemini' or 'openai'.")
        clean_model = model.strip()
        if not clean_model:
            raise ValueError("Model cannot be empty.")
        config.default_provider = provider
        config.default_model = clean_model
        self.save(config)
        return config

    def get_api_key(self, provider: str) -> Optional[str]:
        if provider not in ("gemini", "openai"):
            return None
        key = self.load().api_keys.get(provider)
        return key.strip() if key and key.strip() else None
