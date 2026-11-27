import re
from typing import Any

SECRET_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GEMINI_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("BEARER_TOKEN", re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]{16,}")),
    # Restrict env assignments to line/string boundaries so code like `SECRET_KEY = loadSecret()` stays intact.
    # JSX `key={...}` attributes are expressions, not environment assignments.
    (
        "ENV_SECRET",
        re.compile(
            r"(?m)(?P<prefix>^[ \t]*(?:export[ \t]+)?|[\"'])"
            r"(?P<assignment>(?!(?i:key)[ \t]*=[ \t]*\{)"
            r"[A-Z_][A-Z0-9_]*(?:KEY|SECRET|TOKEN|PASSWORD|PASSWD)[ \t]*=[ \t]*)"
            r"(?P<value>\"[^\"\n]*\"|'[^'\n]*'|(?!\{)[^\s\"\\]+)"
        ),
    ),
    ("PRIVATE_KEY", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("DATABASE_URL", re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp(?:s)?|sqlserver)://[^\\s]+", re.IGNORECASE)),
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
            if label == "ENV_SECRET":
                redacted = pattern.sub(
                    lambda match: (
                        f"{match.group('prefix')}{match.group('assignment')}"
                        "[REDACTED:ENV_SECRET]"
                    ),
                    redacted,
                )
            elif label == "BEARER_TOKEN":
                redacted = pattern.sub(rf"\1[REDACTED:{label}]", redacted)
            else:
                redacted = pattern.sub(f"[REDACTED:{label}]", redacted)

        return redacted

    def redact_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.redact_value(message) for message in messages]

    def redact_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, list):
            return [self.redact_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(item) for item in value)
        if isinstance(value, dict):
            return {key: self.redact_value(item) for key, item in value.items()}
        return value