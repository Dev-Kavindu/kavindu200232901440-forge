import random
import time
import threading
import urllib.error
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from forge.orchestrator.loop import BudgetExceededError, ModelCallable, ModelTurnResponse
from forge.policy.redactor import SecretRedactor


GEMINI_FREE_TIER_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
]
GEMINI_TRANSIENT_COOLDOWN_SECONDS = 45.0
GEMINI_COOLDOWN_MAX_WAIT_SECONDS = 15.0
NVIDIA_RATE_LIMIT_COOLDOWN_SECONDS = 60.0
NVIDIA_CODING_MODELS = [
    "qwen/qwen3-coder-480b-a35b-instruct",
    "moonshotai/kimi-k3.1-pro",
    "deepseek/deepseek-v4.1-flash",
    "minimaxai/minimax-m3.1-flash",
]

MODEL_PRICING_USD_PER_1M = {
    "gemini-3.8-flash": (0.10, 0.40),
    "gemini-3.6-flash": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.05, 0.20),
    "gemini-3.1-flash-lite": (0.05, 0.20),
    "gemini-4-hydrogen": (1.25, 5.00),
    "gemini-4-carbon": (2.50, 10.00),
    "gemini-4-neon": (5.00, 20.00),
    "gemini-4-argon": (7.50, 30.00),
    "gemini-3.1-pro-preview": (1.25, 5.00),
    "gemini-3-flash-preview": (0.10, 0.40),
    "gpt-6.2-sol": (1.25, 5.00),
    "gpt-6.2-astra": (5.00, 20.00),
    "gpt-6.1-terra": (0.75, 3.00),
    "gpt-6-luna": (0.10, 0.40),
    "gpt-6.1-sol": (1.25, 5.00),
    "gpt-6-sol": (1.25, 5.00),
    "gpt-6-astra": (5.00, 20.00),
}


TRANSIENT_TRANSPORT_ERRORS = (
    ConnectionResetError,
    TimeoutError,
    OSError,
    urllib.error.URLError,
)


class ProviderError(Exception):
    """Raised by a provider adapter on HTTP 429 / 5xx or transient failures."""

    def __init__(self, message: str, status_code: int = 500, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after

    @property
    def is_retryable(self) -> bool:
        return self.status_code == 429 or 500 <= self.status_code < 600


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
            if self.total_cost_usd > self.hard_cap_usd:
                raise BudgetExceededError(
                    f"Hard budget cap exceeded: ${self.total_cost_usd:.4f} > ${self.hard_cap_usd:.4f}"
                )

    def rollback_reservation(self, reservation_id: str) -> None:
        with self._lock:
            estimated = self._reservations.pop(reservation_id, None)
            if estimated is None:
                return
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

    @staticmethod
    def estimate_for_model(model: str, input_tokens: int, output_tokens: int) -> float:
        input_price, output_price = MODEL_PRICING_USD_PER_1M.get(
            model,
            (0.15, 0.60),
        )
        return (
            (input_tokens / 1_000_000) * input_price
            + (output_tokens / 1_000_000) * output_price
        )


class ModelRouter:
    """Routes LLM calls across one or more providers with sticky fallback, slot pacing, and cost caps (FR-15)."""

    def __init__(
        self,
        providers: dict[str, ProviderConfig],
        role_routes: dict[str, list[str]],
        cost_meter: Optional[CostMeter] = None,
        redactor: Optional[SecretRedactor] = None,
        max_retries: int = 2,
        base_delay_sec: float = 0.05,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        free_tier_pacing: bool = True,
        min_request_interval_sec: float = 4.0,
        status_callback: Optional[Callable[[str], None]] = None,
        random_fn: Callable[[float, float], float] = random.uniform,
        max_retry_delay_sec: float = 2.0,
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
        self.clock = clock
        self.free_tier_pacing = free_tier_pacing
        self.min_request_interval_sec = max(0.0, min_request_interval_sec)
        self.status_callback = status_callback
        self.random_fn = random_fn
        self.max_retry_delay_sec = max(0.0, max_retry_delay_sec)
        self._balancer_lock = threading.Lock()
        self._model_cooldowns: dict[str, float] = {}
        self._model_cooldown_attempts: dict[str, int] = {}
        # Tracks the next allowed dispatch timestamp per model (slot reservation)
        self._model_next_slot: dict[str, float] = {}
        self._explicit_gemini_models: set[str] = set()

        # In free-tier mode, start cleanly with the lightweight 3.5-flash-lite model by default
        if self.free_tier_pacing and "gemini" in self.providers:
            gemini_cfg = self.providers["gemini"]
            if gemini_cfg.model in GEMINI_FREE_TIER_MODELS:
                default_start = GEMINI_FREE_TIER_MODELS[0]  # "gemini-3.5-flash-lite"
                gemini_cfg.model = default_start
                if hasattr(gemini_cfg.adapter, "model"):
                    gemini_cfg.adapter.model = default_start

        self._nvidia_model_pools = {
            name: list(dict.fromkeys([*NVIDIA_CODING_MODELS, config.model]))
            for name, config in providers.items()
            if name == "nvidia"
        }
        self._nvidia_last_model: dict[str, str] = {}

    def _is_gemini_free_tier_pool(self, provider_name: str, model: str) -> bool:
        """Check whether a non-explicit Gemini model belongs to the free-tier rotation pool."""
        return (
            provider_name == "gemini"
            and model in GEMINI_FREE_TIER_MODELS
            and model not in self._explicit_gemini_models
        )

    def _mark_gemini_cooldown(
        self,
        model: str,
        retry_after: Optional[float] = None,
        daily: bool = False,
        minimum_cooldown: float = 0.0,
    ) -> float:
        with self._balancer_lock:
            attempt = self._model_cooldown_attempts.get(model, 0)
            if retry_after is not None:
                cooldown = min(3600.0, max(0.0, retry_after))
            elif daily:
                cooldown = 3600.0
            else:
                cooldown = min(300.0, 45.0 * (2**attempt))
            cooldown = min(3600.0, max(minimum_cooldown, cooldown))
            self._model_cooldown_attempts[model] = attempt + 1
            until = self.clock() + cooldown
            existing = self._model_cooldowns.get(model)
            if existing is None or until > existing:
                self._model_cooldowns[model] = until
            return cooldown

    def set_preferred_gemini_model(self, model: str, explicit: bool = False) -> None:
        """Select a specific Gemini model; if explicit=True, locks onto it without free-tier downgrades."""
        if "gemini" not in self.providers:
            return
        with self._balancer_lock:
            cfg = self.providers["gemini"]
            cfg.model = model
            if hasattr(cfg.adapter, "model"):
                cfg.adapter.model = model
            if explicit:
                self._explicit_gemini_models.add(model)
            else:
                self._explicit_gemini_models.discard(model)

    def _cooldown_remaining(self, model: str) -> float:
        with self._balancer_lock:
            until = self._model_cooldowns.get(model)
            if until is None:
                return 0.0
            remaining = max(0.0, until - self.clock())
            if remaining == 0.0:
                self._model_cooldowns.pop(model, None)
            return remaining

    def _mark_nvidia_cooldown(
        self,
        model: str,
        retry_after: Optional[float] = None,
    ) -> float:
        with self._balancer_lock:
            attempt = self._model_cooldown_attempts.get(model, 0)
            if retry_after is not None and retry_after > 0.0:
                cooldown = min(3600.0, retry_after)
            else:
                cooldown = min(
                    3600.0,
                    NVIDIA_RATE_LIMIT_COOLDOWN_SECONDS * (2**attempt),
                )
            self._model_cooldown_attempts[model] = attempt + 1
            until = self.clock() + cooldown
            existing = self._model_cooldowns.get(model)
            if existing is None or until > existing:
                self._model_cooldowns[model] = until
            return cooldown

    def _next_nvidia_model(
        self,
        cfg: ProviderConfig,
        wait_if_all_cooling: bool = True,
    ) -> Optional[str]:
        pool = self._nvidia_model_pools.setdefault(
            cfg.name,
            list(dict.fromkeys([*NVIDIA_CODING_MODELS, cfg.model])),
        )
        if cfg.model not in pool:
            pool.append(cfg.model)

        # Sticky check: if the current active model is healthy, stay on it
        if self._cooldown_remaining(cfg.model) == 0.0:
            self._nvidia_last_model[cfg.name] = cfg.model
            return cfg.model

        previous = self._nvidia_last_model.get(cfg.name)
        if previous is None or cfg.model != previous:
            start_index = pool.index(cfg.model)
        else:
            start_index = pool.index(previous)

        def available_model() -> Optional[str]:
            for offset in range(1, len(pool) + 1):
                candidate = pool[(start_index + offset) % len(pool)]
                if self._cooldown_remaining(candidate) == 0.0:
                    self._nvidia_last_model[cfg.name] = candidate
                    return candidate
            return None

        candidate = available_model()
        if candidate is not None:
            return candidate
        if not wait_if_all_cooling:
            return None

        remaining = [
            self._cooldown_remaining(model)
            for model in pool
            if self._cooldown_remaining(model) > 0.0
        ]
        if remaining:
            self.sleep_fn(min(remaining))
            return available_model()
        return None

    def _next_free_tier_model(
        self,
        cooled_model: str,
        wait_if_all_cooling: bool = True,
    ) -> Optional[str]:
        """Select the next healthy model in circular order without flapping back to cooled models."""
        if cooled_model in GEMINI_FREE_TIER_MODELS:
            start_idx = GEMINI_FREE_TIER_MODELS.index(cooled_model)
            ordered = [
                GEMINI_FREE_TIER_MODELS[(start_idx + offset) % len(GEMINI_FREE_TIER_MODELS)]
                for offset in range(1, len(GEMINI_FREE_TIER_MODELS) + 1)
            ]
        else:
            ordered = list(GEMINI_FREE_TIER_MODELS)

        for candidate in ordered:
            if self._cooldown_remaining(candidate) == 0.0:
                return candidate

        remaining = [
            cooldown
            for model in GEMINI_FREE_TIER_MODELS
            if (cooldown := self._cooldown_remaining(model)) > 0.0
        ]
        if remaining and wait_if_all_cooling:
            wait = min(GEMINI_COOLDOWN_MAX_WAIT_SECONDS, min(remaining))
            if self.status_callback:
                self.status_callback(
                    f"All Gemini free-tier models are cooling down — waiting {wait:.0f}s"
                )
            self.sleep_fn(wait)
            for candidate in ordered:
                if self._cooldown_remaining(candidate) == 0.0:
                    return candidate
        return None

    def _prepare_free_tier_gemini(
        self,
        cfg: ProviderConfig,
        wait_if_all_cooling: bool = True,
    ) -> bool:
        """Rotate ONLY if the current active model is cooling down (sticky on working models)."""
        if not self._is_gemini_free_tier_pool(cfg.name, cfg.model):
            return False
        if self._cooldown_remaining(cfg.model) == 0.0:
            return False
        next_model = self._next_free_tier_model(
            cfg.model,
            wait_if_all_cooling=wait_if_all_cooling,
        )
        if next_model and next_model != cfg.model:
            old_model = cfg.model
            cfg.model = next_model
            if hasattr(cfg.adapter, "model"):
                cfg.adapter.model = next_model
            if self.status_callback:
                self.status_callback(
                    f"Cooldown active on {old_model} — rotating to {next_model}"
                )
            return True
        return False

    def _pacing_wait(self, cfg: ProviderConfig) -> bool:
        """Thread-safe slot reservation pacing so parallel subagents do not burst the free tier."""
        if not self.free_tier_pacing:
            return True
        if cfg.model not in GEMINI_FREE_TIER_MODELS or cfg.model in self._explicit_gemini_models:
            return True
        with self._balancer_lock:
            now = self.clock()
            next_allowed = self._model_next_slot.get(cfg.model, now)
            scheduled_time = max(now, next_allowed)
            wait = max(0.0, scheduled_time - now)
            self._model_next_slot[cfg.model] = scheduled_time + self.min_request_interval_sec
        if wait > 0.0:
            if self.status_callback:
                self.status_callback(
                    f"Pacing {cfg.model} — waiting {wait:.1f}s"
                )
            self.sleep_fn(wait)
        return True

    def _retry_delay(self, attempt: int, retry_after: Optional[float] = None) -> float:
        if retry_after is not None:
            return min(self.max_retry_delay_sec, max(0.0, retry_after))
        jitter = self.random_fn(0.0, self.base_delay_sec)
        return min(self.max_retry_delay_sec, self.base_delay_sec * (2**attempt) + jitter)

    def call(
        self,
        role: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> tuple[str, ModelTurnResponse]:
        """Invoke the routed provider chain with sticky fallback, slot pacing, and cost caps."""
        chain = self.role_routes.get(role) or list(self.providers.keys())
        safe_messages = self.redactor.redact_messages(messages)
        last_error: Optional[Exception] = None

        for provider_index, provider_name in enumerate(chain):
            cfg = self.providers[provider_name]
            has_fallback_provider = provider_index + 1 < len(chain)
            if provider_name == "nvidia":
                next_model = self._next_nvidia_model(
                    cfg,
                    wait_if_all_cooling=not has_fallback_provider,
                )
                if next_model is None:
                    if self.status_callback:
                        self.status_callback(
                            "All NVIDIA models are cooling down — failing over"
                        )
                    continue
                cfg.model = next_model
                if hasattr(cfg.adapter, "model"):
                    cfg.adapter.model = next_model

            # Ensure enough attempts to try every model in the free-tier pool at least once
            max_attempts = self.max_retries + 1
            if self._is_gemini_free_tier_pool(provider_name, cfg.model):
                max_attempts = max(max_attempts, len(GEMINI_FREE_TIER_MODELS))

            for attempt in range(max_attempts):
                if self._is_gemini_free_tier_pool(provider_name, cfg.model):
                    self._prepare_free_tier_gemini(
                        cfg,
                        wait_if_all_cooling=not has_fallback_provider,
                    )
                    if self._cooldown_remaining(cfg.model) > 0.0:
                        if has_fallback_provider and self.status_callback:
                            self.status_callback(
                                f"Gemini model {cfg.model} is cooling down — failing over"
                            )
                        break

                if not self._pacing_wait(cfg):
                    continue

                message_chars = sum(len(str(m.get("content", ""))) for m in safe_messages)
                estimated_input_tokens = max(1, message_chars // 4)
                estimated_cost = CostMeter.estimate_for_model(
                    cfg.model,
                    estimated_input_tokens,
                    1024,
                )
                reservation_id = self.cost_meter.reserve(estimated_cost)
                try:
                    resp = cfg.adapter(safe_messages, tool_schemas)
                    cost = resp.cost_usd
                    if cost == 0.0 and (resp.input_tokens or resp.output_tokens):
                        cost = CostMeter.estimate_for_model(
                            cfg.model,
                            resp.input_tokens,
                            resp.output_tokens,
                        )
                        resp.cost_usd = cost

                    self.cost_meter.commit_reservation(
                        reservation_id,
                        provider_name,
                        resp.input_tokens,
                        resp.output_tokens,
                        cost,
                    )
                    with self._balancer_lock:
                        self._model_cooldowns.pop(cfg.model, None)
                        self._model_cooldown_attempts.pop(cfg.model, None)
                    return provider_name, resp

                except ProviderError as err:
                    last_error = err
                    if provider_name == "nvidia" and err.status_code == 429:
                        old_model = cfg.model
                        cooldown = self._mark_nvidia_cooldown(
                            old_model,
                            retry_after=err.retry_after,
                        )
                        if self.status_callback:
                            self.status_callback(
                                f"Rate limit on {old_model} — cooling down for {cooldown:.0f}s"
                            )
                        if attempt + 1 < max_attempts:
                            next_model = self._next_nvidia_model(
                                cfg,
                                wait_if_all_cooling=not has_fallback_provider,
                            )
                            if next_model:
                                cfg.model = next_model
                                if hasattr(cfg.adapter, "model"):
                                    cfg.adapter.model = next_model
                                if self.status_callback:
                                    self.status_callback(
                                        f"Rotating NVIDIA model to {next_model}"
                                    )
                                continue
                        if has_fallback_provider:
                            break

                    is_gemini_free_tier = self._is_gemini_free_tier_pool(
                        provider_name, cfg.model
                    )
                    if is_gemini_free_tier and err.status_code in {404, 429, 503}:
                        old_model = cfg.model
                        retry_after = err.retry_after
                        message_lower = str(err).lower()
                        daily_exhausted = (
                            err.status_code == 429
                            and (
                                (retry_after is not None and retry_after > 300)
                                or "daily" in message_lower
                                or "quota exceeded" in message_lower
                            )
                        )
                        cooldown = self._mark_gemini_cooldown(
                            old_model,
                            retry_after=retry_after,
                            daily=daily_exhausted,
                            minimum_cooldown=GEMINI_TRANSIENT_COOLDOWN_SECONDS,
                        )
                        if daily_exhausted and has_fallback_provider:
                            if self.status_callback:
                                self.status_callback(
                                    f"Daily quota exhausted on {old_model} — failing over"
                                )
                            break
                        next_model = self._next_free_tier_model(
                            old_model,
                            wait_if_all_cooling=not has_fallback_provider,
                        )
                        if next_model and next_model != old_model:
                            cfg.model = next_model
                            if hasattr(cfg.adapter, "model"):
                                cfg.adapter.model = next_model
                            label = {
                                404: "Model unavailable",
                                429: "Rate limit",
                                503: "Server error",
                            }[err.status_code]
                            if self.status_callback:
                                self.status_callback(
                                    f"{label} on {old_model} — rotating to {next_model}"
                                )
                            # Dispatch immediately to the newly rotated healthy model without extra sleep
                            continue
                        if has_fallback_provider:
                            if self.status_callback:
                                self.status_callback(
                                    f"{old_model} unavailable for {cooldown:.0f}s — failing over"
                                )
                        break

                    if (
                        err.is_retryable
                        and has_fallback_provider
                        and err.retry_after is not None
                        and err.retry_after > self.max_retry_delay_sec
                    ):
                        if self.status_callback:
                            self.status_callback(
                                f"{provider_name} requested a {err.retry_after:.0f}s retry delay — failing over"
                            )
                        break

                    if err.is_retryable and attempt + 1 < self.max_retries + 1:
                        delay = self._retry_delay(attempt, err.retry_after)
                        self.sleep_fn(delay)
                        continue
                    break

                except TRANSIENT_TRANSPORT_ERRORS as err:
                    last_error = err
                    if attempt + 1 < self.max_retries + 1:
                        delay = self._retry_delay(attempt)
                        if self.status_callback:
                            self.status_callback(
                                f"Transient transport error from {provider_name} "
                                f"({type(err).__name__}); retrying in {delay:.2f}s"
                            )
                        self.sleep_fn(delay)
                        continue
                    break
                finally:
                    self.cost_meter.rollback_reservation(reservation_id)

        raise RuntimeError(f"All providers failed for role '{role}'. Last error: {last_error}")