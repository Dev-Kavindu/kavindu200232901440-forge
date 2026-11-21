import re
from typing import Any

SECRET_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GEMINI_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("BEARER_TOKEN", re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]{16,}")),
    ("ENV_SECRET", re.compile(r"(?im)^([A-Z0-9_]*(?:KEY|SECRET|TOKEN|PASSWORD|PASSWD)\s*=\s*)(.+)$")),
]


class SecretRedactor:
    """Redacts API keys, tokens, and .env secrets before any text is sent to an LLM."""

    def __init__(self, extra_secrets: list[str] | None = None) -> None:
        self.extra_secrets = [s for s in (extra_secrets or []) if len(s) >= 6]

    def redact_text(self, text: str) -> str:
        if not text:
            return text

        redacted = text
        for literal in self.extra_secrets:
            redacted = redacted.replace(literal, "[REDACTED:SECRET]")

        for label, pattern in SECRET_PATTERNS:
            if label in ("BEARER_TOKEN", "ENV_SECRET"):
                redacted = pattern.sub(rf"\1[REDACTED:{label}]", redacted)
            else:
                redacted = pattern.sub(f"[REDACTED:{label}]", redacted)

        return redacted

    def redact_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for msg in messages:
            copy = dict(msg)
            if isinstance(copy.get("content"), str):
                copy["content"] = self.redact_text(copy["content"])
            cleaned.append(copy)
        return cleaned