import random
import time
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from forge.orchestrator.loop import ModelCallable, ModelTurnResponse
from forge.policy.redactor import SecretRedactor


class ProviderError(Exception):
    """Raised by a provider adapter on HTTP 429 / 5xx or transient failures."""

    def __init__(self, message: str, status_code: int = 500, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after

    @property
    def is_retryable(self) -> bool:
        return self.status_code == 429 or 500 <= self.status_code < 600


class BudgetExceededError(Exception):
    """Raised when the hard dollar budget cap is reached."""


@dataclass
class ProviderConfig:
    name: str  # e.g., "gemini", "openai"
    model: str
    adapter: ModelCallable
    input_cost_per_1m: float = 0.15
    output_cost_per_1m: float = 0.60


@dataclass
class CostMeter:
    """Tracks live token usage and USD spend with a hard budget cap (/cost)."""

    hard_cap_usd: float = 0.60
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    by_provider: dict[str, float] = field(default_factory=dict)
    reserved_usd: float = field(default=0.0)
    _reservations: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def check_budget(self) -> None:
        with self._lock:
            if self.total_cost_usd + self.reserved_usd >= self.hard_cap_usd:
                raise BudgetExceededError(
                    f"Hard budget cap reached: ${self.total_cost_usd + self.reserved_usd:.4f} >= ${self.hard_cap_usd:.4f}"
                )

    def reserve(self, estimated_cost_usd: float) -> str:
        with self._lock:
            if estimated_cost_usd < 0:
                raise ValueError("Estimated cost cannot be negative.")
            if self.total_cost_usd + self.reserved_usd + estimated_cost_usd > self.hard_cap_usd:
                raise BudgetExceededError(
                    f"Hard budget cap would be exceeded: "
                    f"${self.total_cost_usd + self.reserved_usd + estimated_cost_usd:.4f} "
                    f"> ${self.hard_cap_usd:.4f}"
                )
            reservation_id = f"r-{id(self)}-{len(self.by_provider)}-{self.reserved_usd}"
            self.reserved_usd += estimated_cost_usd
            self._reservations[reservation_id] = estimated_cost_usd
            return reservation_id

    def commit_reservation(self, reservation_id: str, provider: str, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        with self._lock:
            if cost_usd < 0:
                raise ValueError("Cost cannot be negative.")
            estimated = self._reservations.pop(reservation_id, 0.0)
            self.reserved_usd = max(0.0, self.reserved_usd - estimated)
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_cost_usd += cost_usd
            self.by_provider[provider] = self.by_provider.get(provider, 0.0) + cost_usd

    def rollback_reservation(self, reservation_id: str, estimated_cost_usd: float) -> None:
        with self._lock:
            estimated = self._reservations.pop(reservation_id, estimated_cost_usd)
            self.reserved_usd = max(0.0, self.reserved_usd - estimated)

    def record(self, provider: str, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        with self._lock:
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_cost_usd += cost_usd
            self.by_provider[provider] = self.by_provider.get(provider, 0.0) + cost_usd

    def format_report(self) -> str:
        with self._lock:
            lines = [
                f"Total Cost: ${self.total_cost_usd:.4f} / ${self.hard_cap_usd:.2f}",
                f"Tokens: {self.total_input_tokens} in / {self.total_output_tokens} out",
            ]
            for prov, cost in sorted(self.by_provider.items()):
                lines.append(f"  - {prov}: ${cost:.4f}")
            return "\n".join(lines)


class ModelRouter:
    """Routes LLM calls across one or more providers with jittered backoff, failover, and cost caps (FR-15)."""

    def __init__(
        self,
        providers: dict[str, ProviderConfig],
        role_routes: dict[str, list[str]],
        cost_meter: Optional[CostMeter] = None,
        redactor: Optional[SecretRedactor] = None,
        max_retries: int = 2,
        base_delay_sec: float = 0.05,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not providers:
            raise ValueError("ModelRouter requires at least 1 configured provider.")
        self.providers = providers
        self.role_routes = role_routes
        self.cost_meter = cost_meter or CostMeter()
        self.redactor = redactor or SecretRedactor()
        self.max_retries = max_retries
        self.base_delay_sec = base_delay_sec
        self.sleep_fn = sleep_fn

    def call(
        self,
        role: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> tuple[str, ModelTurnResponse]:
        """
        Invoke the routed provider chain for `role`.
        Returns (provider_name_used, ModelTurnResponse).
        """
        chain = self.role_routes.get(role) or list(self.providers.keys())
        safe_messages = self.redactor.redact_messages(messages)
        last_error: Optional[Exception] = None

        for provider_name in chain:
            cfg = self.providers[provider_name]
            message_chars = sum(len(str(m.get("content", ""))) for m in safe_messages)
            estimated_input_tokens = max(1, message_chars // 4)
            estimated_cost = (
                (estimated_input_tokens / 1_000_000) * cfg.input_cost_per_1m
                + (1024 / 1_000_000) * cfg.output_cost_per_1m
            )
            reservation_id = self.cost_meter.reserve(estimated_cost)
            for attempt in range(self.max_retries + 1):
                try:
                    resp = cfg.adapter(safe_messages, tool_schemas)
                    cost = resp.cost_usd
                    if cost == 0.0 and (resp.input_tokens or resp.output_tokens):
                        cost = (
                            (resp.input_tokens / 1_000_000) * cfg.input_cost_per_1m
                            + (resp.output_tokens / 1_000_000) * cfg.output_cost_per_1m
                        )
                        resp.cost_usd = cost

                    self.cost_meter.commit_reservation(
                        reservation_id,
                        provider_name,
                        resp.input_tokens,
                        resp.output_tokens,
                        cost,
                    )
                    return provider_name, resp

                except ProviderError as err:
                    last_error = err
                    if err.is_retryable and attempt < self.max_retries:
                        if err.retry_after is not None:
                            delay = max(0.0, err.retry_after)
                        else:
                            jitter = random.uniform(0.0, self.base_delay_sec)
                            delay = self.base_delay_sec * (2**attempt) + jitter
                        self.sleep_fn(delay)
                        continue
                    # Exhausted retries or non-retryable -> fail over to next provider
                    break
            self.cost_meter.rollback_reservation(reservation_id, estimated_cost)

        raise RuntimeError(f"All providers failed for role '{role}'. Last error: {last_error}")