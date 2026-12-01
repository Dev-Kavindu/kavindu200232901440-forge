import pytest
import os
import urllib.error
from forge.orchestrator.loop import LoopLimits, ModelTurnResponse
from forge.orchestrator.model_router import (
    BudgetExceededError,
    CostMeter,
    ModelRouter,
    ProviderConfig,
    ProviderError,
    GEMINI_FREE_TIER_MODELS,
)
from forge.orchestrator.subagents import SubagentScheduler, SubagentSpec, SubagentTask
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.runtime import ForgeRuntime
from forge.tools.registry import ToolRegistry


def test_router_retries_429_with_backoff_and_fails_over():
    sleep_calls: list[float] = []
    primary_attempts = {"n": 0}

    def failing_gemini(messages, schemas):
        primary_attempts["n"] += 1
        raise ProviderError("Rate limit exceeded", status_code=429)

    def healthy_openai(messages, schemas):
        return ModelTurnResponse(
            content="Handled by OpenAI fallback",
            input_tokens=1000,
            output_tokens=500,
            cost_usd=0.02,
        )

    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(name="gemini", model="gemini-3.8-flash", adapter=failing_gemini),
            "openai": ProviderConfig(name="openai", model="gpt-6.2-sol", adapter=healthy_openai),
        },
        role_routes={"implementer": ["gemini", "openai"]},
        max_retries=2,
        base_delay_sec=0.01,
        sleep_fn=sleep_calls.append,
        free_tier_pacing=False,
    )

    used_provider, resp = router.call("implementer", [{"role": "user", "content": "Hi"}], [])
    assert used_provider == "openai"
    assert resp.content == "Handled by OpenAI fallback"
    assert primary_attempts["n"] == 3  # 1 initial + 2 retries
    assert len(sleep_calls) == 0
    assert "openai: $0.0200" in router.cost_meter.format_report()


@pytest.mark.parametrize(
    "error_factory",
    [
        pytest.param(
            lambda: ConnectionResetError(10054, "An existing connection was forcibly closed"),
            id="connection-reset",
        ),
        pytest.param(
            lambda: OSError(10054, "[WinError 10054] The remote host closed the connection"),
            id="winerror-10054",
        ),
        pytest.param(
            lambda: urllib.error.URLError(ConnectionResetError(10054, "connection reset")),
            id="url-error",
        ),
        pytest.param(lambda: TimeoutError("transport timed out"), id="timeout"),
    ],
)
def test_router_retries_transient_transport_errors_with_exponential_backoff(error_factory):
    attempts = {"count": 0}
    sleeps: list[float] = []
    statuses: list[str] = []

    def transient_then_healthy(messages, schemas):
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise error_factory()
        return ModelTurnResponse(
            content="recovered",
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.001,
        )

    router = ModelRouter(
        providers={
            "primary": ProviderConfig(name="primary", model="primary-model", adapter=transient_then_healthy),
        },
        role_routes={"default": ["primary"]},
        max_retries=2,
        base_delay_sec=0.25,
        sleep_fn=sleeps.append,
        free_tier_pacing=False,
        random_fn=lambda low, high: 0.0,
        status_callback=statuses.append,
    )

    provider, response = router.call("default", [{"role": "user", "content": "work"}], [])

    assert provider == "primary"
    assert response.content == "recovered"
    assert attempts["count"] == 3
    assert sleeps == pytest.approx([0.25, 0.50])
    assert len(statuses) == 2
    assert all("Transient transport error" in status for status in statuses)
    assert router.cost_meter.reserved_usd == 0.0


def test_router_fails_over_after_transient_transport_retries_are_exhausted():
    primary_attempts = {"count": 0}
    fallback_attempts = {"count": 0}
    sleeps: list[float] = []

    def disconnected_primary(messages, schemas):
        primary_attempts["count"] += 1
        raise ConnectionResetError(10054, "connection reset by peer")

    def healthy_fallback(messages, schemas):
        fallback_attempts["count"] += 1
        return ModelTurnResponse(content="fallback succeeded", input_tokens=10, output_tokens=5, cost_usd=0.001)

    router = ModelRouter(
        providers={
            "primary": ProviderConfig(name="primary", model="primary-model", adapter=disconnected_primary),
            "fallback": ProviderConfig(name="fallback", model="fallback-model", adapter=healthy_fallback),
        },
        role_routes={"default": ["primary", "fallback"]},
        max_retries=2,
        base_delay_sec=0.1,
        sleep_fn=sleeps.append,
        free_tier_pacing=False,
        random_fn=lambda low, high: 0.0,
    )

    provider, response = router.call("default", [{"role": "user", "content": "work"}], [])

    assert provider == "fallback"
    assert response.content == "fallback succeeded"
    assert primary_attempts["count"] == 3
    assert fallback_attempts["count"] == 1
    assert sleeps == pytest.approx([0.1, 0.2])
    assert router.cost_meter.reserved_usd == 0.0


def test_router_reports_last_transient_error_after_retry_exhaustion():
    router = ModelRouter(
        providers={
            "primary": ProviderConfig(
                name="primary",
                model="primary-model",
                adapter=lambda messages, schemas: (_ for _ in ()).throw(TimeoutError("transport timed out")),
            ),
        },
        role_routes={"default": ["primary"]},
        max_retries=1,
        base_delay_sec=0.1,
        sleep_fn=lambda seconds: None,
        free_tier_pacing=False,
        random_fn=lambda low, high: 0.0,
    )

    with pytest.raises(RuntimeError, match="transport timed out"):
        router.call("default", [{"role": "user", "content": "work"}], [])
    assert router.cost_meter.reserved_usd == 0.0


def test_router_enforces_hard_budget_cap():
    def cheap_model(messages, schemas):
        return ModelTurnResponse(content="ok", input_tokens=100, output_tokens=100, cost_usd=0.35)

    meter = CostMeter(hard_cap_usd=0.60)
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(name="gemini", model="gemini-3.8-flash", adapter=cheap_model),
            "openai": ProviderConfig(name="openai", model="gpt-6.2-sol", adapter=cheap_model),
        },
        role_routes={"explorer": ["gemini", "openai"]},
        cost_meter=meter,
    )

    # First call: $0.35 (allowed).
    router.call("explorer", [{"role": "user", "content": "step 1"}], [])
    # Actual overspend is recorded and rejected during reservation commit.
    with pytest.raises(BudgetExceededError, match="0.7000"):
        router.call("explorer", [{"role": "user", "content": "step 2"}], [])
    assert meter.total_cost_usd == pytest.approx(0.70)
    assert meter.reserved_usd == 0.0

    # Further calls are blocked before hitting any provider.
    with pytest.raises(BudgetExceededError):
        router.call("explorer", [{"role": "user", "content": "step 3"}], [])


def test_default_budget_caps_are_aligned_and_overridable():
    assert CostMeter().hard_cap_usd == 0.60
    assert LoopLimits().max_cost_usd == 0.60
    assert CostMeter(hard_cap_usd=1.25).hard_cap_usd == 1.25
    assert LoopLimits(max_cost_usd=1.25).max_cost_usd == 1.25


def test_runtime_model_callable_preserves_requested_role(tmp_path, monkeypatch):
    runtime = ForgeRuntime(
        workspace_root=tmp_path,
        providers={
            "mock": ProviderConfig(
                name="mock",
                model="mock-1",
                adapter=lambda messages, schemas: ModelTurnResponse(content="ok"),
            )
        },
        auto_verify=False,
    )
    roles = []
    original_call = runtime.model_router.call

    def recording_call(role, messages, tool_schemas):
        roles.append(role)
        return original_call(role, messages, tool_schemas)

    monkeypatch.setattr(runtime.model_router, "call", recording_call)
    for role in ("explorer", "architect", "implementer", "tester", "reviewer", "security_auditor", "default"):
        runtime.build_model_callable(role)([], [])

    assert roles == ["explorer", "architect", "implementer", "tester", "reviewer", "security_auditor", "default"]


def test_subagent_scheduler_routes_each_agent_role():
    role_names = ["explorer", "architect", "implementer", "tester", "reviewer", "security_auditor"]
    specs = {
        name: SubagentSpec(
            name=name,
            description=name,
            model="provider/model",
            prompt=f"Act as {name}.",
        )
        for name in role_names
    }
    seen_roles = []

    def adapter(messages, schemas):
        return ModelTurnResponse(content="done")

    router = ModelRouter(
        providers={"provider": ProviderConfig(name="provider", model="model", adapter=adapter)},
        role_routes={"default": ["provider"]},
        free_tier_pacing=False,
    )
    original_call = router.call

    def recording_call(role, messages, tool_schemas):
        seen_roles.append(role)
        return original_call(role, messages, tool_schemas)

    router.call = recording_call

    def unused_factory(model):
        raise AssertionError("model_factory must not bypass role routing")

    scheduler = SubagentScheduler(
        specs,
        unused_factory,
        lambda spec: ToolRegistry(PermissionEngine(mode=PermissionMode.ASK, auto_load=False)),
        model_router=router,
    )
    results = scheduler.run_concurrent(
        [SubagentTask(agent_name=name, goal=f"Work as {name}") for name in role_names]
    )

    assert all(result.status == "completed" for result in results)
    assert sorted(seen_roles) == sorted(role_names)


def test_router_redacts_secrets_before_provider_call():
    received_prompts: list[str] = []

    def spy_model(messages, schemas):
        received_prompts.append(messages[0]["content"])
        return ModelTurnResponse(content="done", input_tokens=10, output_tokens=10, cost_usd=0.001)

    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(name="gemini", model="gemini-3.8-flash", adapter=spy_model),
            "openai": ProviderConfig(name="openai", model="gpt-6.2-sol", adapter=spy_model),
        },
        role_routes={"reviewer": ["gemini", "openai"]},
    )

    router.call("reviewer", [{"role": "user", "content": "Key is sk-proj-1234567890abcdefghijklmnop"}], [])
    assert "sk-proj-" not in received_prompts[0]
    assert "[REDACTED:OPENAI_KEY]" in received_prompts[0]


class FakeClock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now


def test_free_tier_rotation_429_sequence():
    clock = FakeClock()
    sleeps = []
    statuses = []
    attempts = {"gemini": 0}

    def install_adapter_for_model(model):
        def adapter(messages, schemas):
            attempts["gemini"] += 1
            if attempts["gemini"] <= 4:
                raise ProviderError(
                    f"429 RESOURCE_EXHAUSTED on {model}",
                    status_code=429,
                )
            return ModelTurnResponse(content=model, input_tokens=10, output_tokens=5)
        return adapter

    adapter = install_adapter_for_model("gemini-3.8-flash")
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(name="gemini", model="gemini-3.8-flash", adapter=adapter),
            "openai": ProviderConfig(name="openai", model="gpt-6.2-sol", adapter=lambda m, s: ModelTurnResponse(content="fallback")),
        },
        role_routes={"implementer": ["gemini", "openai"]},
        free_tier_pacing=False,
        clock=clock,
        sleep_fn=lambda seconds: sleeps.append(seconds),
        status_callback=statuses.append,
        max_retries=8,
    )

    # The mock adapter itself sees cfg.model changes only if the ProviderConfig adapter
    # exposes a mutable model attribute. Verify rotation by inspecting status/cooldowns.
    provider, response = router.call("implementer", [{"role": "user", "content": "work"}], [])
    assert provider == "openai"
    assert response.content == "fallback"
    assert attempts["gemini"] == 4
    assert sleeps == []
    assert any("failing over" in status.lower() for status in statuses)


@pytest.mark.parametrize("status_code", [429, 503], ids=["rate-limit", "server-error"])
def test_router_fails_over_without_sleeping_on_long_retry_after(status_code: int):
    primary_attempts = {"count": 0}
    sleeps: list[float] = []
    statuses: list[str] = []

    def rate_limited_primary(messages, schemas):
        primary_attempts["count"] += 1
        raise ProviderError(
            "Provider requested a long cooldown",
            status_code=status_code,
            retry_after=300.0,
        )

    def healthy_fallback(messages, schemas):
        return ModelTurnResponse(content="fallback succeeded", input_tokens=10, output_tokens=5, cost_usd=0.001)

    router = ModelRouter(
        providers={
            "primary": ProviderConfig(name="primary", model="primary-model", adapter=rate_limited_primary),
            "fallback": ProviderConfig(name="fallback", model="fallback-model", adapter=healthy_fallback),
        },
        role_routes={"default": ["primary", "fallback"]},
        max_retries=3,
        free_tier_pacing=False,
        sleep_fn=sleeps.append,
        status_callback=statuses.append,
    )

    provider, response = router.call("default", [{"role": "user", "content": "work"}], [])

    assert provider == "fallback"
    assert response.content == "fallback succeeded"
    assert primary_attempts["count"] == 1
    assert sleeps == []
    assert any("failing over" in status.lower() for status in statuses)
    assert router.cost_meter.reserved_usd == 0.0


def test_router_daily_quota_fails_over_without_burning_other_free_tier_models():
    gemini_attempts = {"count": 0}
    sleeps: list[float] = []
    statuses: list[str] = []

    def daily_quota_exhausted(messages, schemas):
        gemini_attempts["count"] += 1
        raise ProviderError(
            "Daily quota exceeded for this project",
            status_code=429,
            retry_after=900.0,
        )

    def healthy_fallback(messages, schemas):
        return ModelTurnResponse(content="paid fallback succeeded", input_tokens=10, output_tokens=5, cost_usd=0.001)

    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(name="gemini", model="gemini-3.8-flash", adapter=daily_quota_exhausted),
            "openai": ProviderConfig(name="openai", model="gpt-6.2-sol", adapter=healthy_fallback),
        },
        role_routes={"implementer": ["gemini", "openai"]},
        max_retries=4,
        free_tier_pacing=False,
        sleep_fn=sleeps.append,
        status_callback=statuses.append,
    )

    provider, response = router.call("implementer", [{"role": "user", "content": "work"}], [])

    assert provider == "openai"
    assert response.content == "paid fallback succeeded"
    assert gemini_attempts["count"] == 1
    assert sleeps == []
    assert any("daily quota exhausted" in status.lower() for status in statuses)
    assert router._cooldown_remaining("gemini-3.8-flash") >= 899.0
    assert router.cost_meter.reserved_usd == 0.0


def test_retry_after_sets_only_specific_model_cooldown():
    clock = FakeClock(100.0)
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(
                name="gemini",
                model="gemini-3.8-flash",
                adapter=lambda m, s: ModelTurnResponse(content="ok"),
            )
        },
        role_routes={"default": ["gemini"]},
        free_tier_pacing=False,
        clock=clock,
        sleep_fn=lambda seconds: None,
    )

    cooldown = router._mark_gemini_cooldown(
        "gemini-3.8-flash",
        retry_after=25.0,
    )
    assert cooldown == 25.0
    assert router._cooldown_remaining("gemini-3.8-flash") == 25.0
    assert router._cooldown_remaining("gemini-3.6-flash") == 0.0


def test_free_tier_proactive_pacing_mocked_clock():
    clock = FakeClock()
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock.now += seconds

    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(
                name="gemini",
                model="gemini-3.8-flash",
                adapter=lambda m, s: ModelTurnResponse(content="ok", input_tokens=10, output_tokens=10),
            )
        },
        role_routes={"default": ["gemini"]},
        free_tier_pacing=True,
        min_request_interval_sec=4.0,
        clock=clock,
        sleep_fn=sleep,
    )
    router.call("default", [{"role": "user", "content": "one"}], [])
    router.call("default", [{"role": "user", "content": "two"}], [])
    assert sleeps == [4.0]


def test_free_tier_pacing_can_be_disabled():
    clock = FakeClock()
    sleeps = []
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(
                name="gemini",
                model="gemini-3.8-flash",
                adapter=lambda m, s: ModelTurnResponse(content="ok", input_tokens=10, output_tokens=10),
            )
        },
        role_routes={"default": ["gemini"]},
        free_tier_pacing=False,
        min_request_interval_sec=4.0,
        clock=clock,
        sleep_fn=sleeps.append,
    )
    router.call("default", [{"role": "user", "content": "one"}], [])
    router.call("default", [{"role": "user", "content": "two"}], [])
    assert sleeps == []


def test_all_free_tier_models_wait_for_shortest_cooldown():
    clock = FakeClock()
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock.now += seconds

    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(
                name="gemini",
                model="gemini-3.8-flash",
                adapter=lambda m, s: ModelTurnResponse(content="recovered"),
            )
        },
        role_routes={"default": ["gemini"]},
        free_tier_pacing=False,
        clock=clock,
        sleep_fn=sleep,
    )
    router._mark_gemini_cooldown("gemini-3.8-flash", retry_after=10)
    router._mark_gemini_cooldown("gemini-3.6-flash", retry_after=20)
    router._mark_gemini_cooldown("gemini-3.5-flash-lite", retry_after=30)
    router._mark_gemini_cooldown("gemini-3.1-flash-lite", retry_after=40)

    next_model = router._next_free_tier_model("gemini-3.8-flash")
    assert next_model in GEMINI_FREE_TIER_MODELS
    assert sleeps == [10.0]


def test_all_available_models_have_pricing_and_provider_inference():
    from forge.runtime import ForgeRuntime
    from forge.cli.headless import infer_provider_from_model

    for provider_name, models in ForgeRuntime.AVAILABLE_MODELS.items():
        for model in models:
            assert infer_provider_from_model(model) == provider_name
            cost = CostMeter.estimate_for_model(model, 1000, 1000)
            assert cost >= 0.0


def test_daily_quota_cooldown_is_long():
    clock = FakeClock(50.0)
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(
                name="gemini",
                model="gemini-3.8-flash",
                adapter=lambda m, s: ModelTurnResponse(content="ok"),
            )
        },
        role_routes={"default": ["gemini"]},
        clock=clock,
        sleep_fn=lambda seconds: None,
        free_tier_pacing=False,
    )
    router._mark_gemini_cooldown(
        "gemini-3.8-flash",
        retry_after=900,
        daily=True,
    )
    assert router._cooldown_remaining("gemini-3.8-flash") >= 899.0


def test_short_cooldown_exponential_backoff():
    clock = FakeClock(10.0)
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(
                name="gemini",
                model="gemini-3.8-flash",
                adapter=lambda m, s: ModelTurnResponse(content="ok"),
            )
        },
        role_routes={"default": ["gemini"]},
        clock=clock,
        sleep_fn=lambda seconds: None,
        free_tier_pacing=False,
    )
    assert router._mark_gemini_cooldown("gemini-3.8-flash") == 15.0
    assert router._mark_gemini_cooldown("gemini-3.8-flash") == 30.0


def test_429_rotates_live_adapter_to_next_free_tier_model():
    clock = FakeClock()
    statuses = []

    class RotatingAdapter:
        def __init__(self):
            self.model = "gemini-3.8-flash"
            self.calls = 0

        def __call__(self, messages, schemas):
            self.calls += 1
            if self.calls == 1:
                raise ProviderError(
                    "RESOURCE_EXHAUSTED rate limit",
                    status_code=429,
                    retry_after=15,
                )
            return ModelTurnResponse(
                content=f"handled by {self.model}",
                input_tokens=20,
                output_tokens=10,
            )

    adapter = RotatingAdapter()
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(
                name="gemini",
                model="gemini-3.8-flash",
                adapter=adapter,
            )
        },
        role_routes={"default": ["gemini"]},
        free_tier_pacing=False,
        clock=clock,
        sleep_fn=lambda seconds: None,
        status_callback=statuses.append,
    )

    provider, response = router.call(
        "default",
        [{"role": "user", "content": "continue task"}],
        [],
    )
    assert provider == "gemini"
    assert "gemini-3.6-flash" in response.content
    assert adapter.model == "gemini-3.6-flash"
    assert any("rotating" in status.lower() for status in statuses)


def test_prepare_and_pacing_status_helpers():
    clock = FakeClock(100.0)
    statuses = []
    sleeps = []
    adapter = type("Adapter", (), {"model": "gemini-3.8-flash"})()
    cfg = ProviderConfig(
        name="gemini",
        model="gemini-3.8-flash",
        adapter=adapter,
    )
    router = ModelRouter(
        providers={"gemini": cfg},
        role_routes={"default": ["gemini"]},
        free_tier_pacing=True,
        min_request_interval_sec=4.0,
        clock=clock,
        sleep_fn=sleeps.append,
        status_callback=statuses.append,
    )

    router._mark_gemini_cooldown("gemini-3.8-flash", retry_after=10)
    assert router._prepare_free_tier_gemini(cfg) is True
    assert cfg.model == "gemini-3.6-flash"
    assert any("Cooldown active" in status for status in statuses)

    cfg.model = "gemini-3.8-flash"
    router._model_last_request["gemini-3.8-flash"] = 99.0
    assert router._pacing_wait(cfg) is True
    assert sleeps == [3.0]
    assert any("Pacing" in status for status in statuses)


def test_daily_429_and_retryable_server_error_paths():
    clock = FakeClock()
    statuses = []
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(
                name="gemini",
                model="gemini-3.8-flash",
                adapter=lambda m, s: (_ for _ in ()).throw(
                    ProviderError("daily quota exceeded", status_code=429, retry_after=900)
                ),
            )
        },
        role_routes={"default": ["gemini"]},
        free_tier_pacing=False,
        clock=clock,
        sleep_fn=lambda seconds: None,
        status_callback=statuses.append,
        max_retries=1,
    )
    with pytest.raises(RuntimeError):
        router.call("default", [{"role": "user", "content": "work"}], [])
    assert any("Rate limit" in status for status in statuses)


def test_coding_503_retry_uses_stronger_gemini_before_lite():
    calls: list[str] = []
    sleeps: list[float] = []

    class RetryingAdapter:
        model = "gemini-3.8-flash"

        def __call__(self, messages, schemas):
            calls.append(self.model)
            if len(calls) == 1:
                raise ProviderError("Temporary 503", status_code=503)
            return ModelTurnResponse(
                content=f"handled by {self.model}",
                input_tokens=10,
                output_tokens=5,
                cost_usd=0.001,
            )

    adapter = RetryingAdapter()
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(
                name="gemini",
                model="gemini-3.8-flash",
                adapter=adapter,
            )
        },
        role_routes={"default": ["gemini"]},
        max_retries=1,
        base_delay_sec=0.25,
        sleep_fn=sleeps.append,
        random_fn=lambda low, high: 0.0,
        free_tier_pacing=False,
    )

    provider, response = router.call(
        "default",
        [{"role": "user", "content": "edit multiple files"}],
        [],
    )

    assert provider == "gemini"
    assert calls == ["gemini-3.8-flash", "gemini-3.6-flash"]
    assert sleeps == pytest.approx([0.25])
    assert response.content == "handled by gemini-3.6-flash"
    assert adapter.model == "gemini-3.6-flash"
    assert router.cost_meter.reserved_usd == 0.0


def test_coding_role_upgrades_lite_model_when_stronger_model_is_available():
    calls: list[str] = []

    class RecordingAdapter:
        model = "gemini-3.5-flash-lite"

        def __call__(self, messages, schemas):
            calls.append(self.model)
            return ModelTurnResponse(content="done", input_tokens=10, output_tokens=5)

    adapter = RecordingAdapter()
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(
                name="gemini",
                model="gemini-3.5-flash-lite",
                adapter=adapter,
            )
        },
        role_routes={"implementer": ["gemini"]},
        free_tier_pacing=False,
    )

    provider, response = router.call(
        "implementer",
        [{"role": "user", "content": "edit multiple files"}],
        [],
    )

    assert provider == "gemini"
    assert response.content == "done"
    assert calls == ["gemini-3.8-flash"]
    assert adapter.model == "gemini-3.8-flash"


@pytest.mark.parametrize("status_code", [503, 429], ids=["server-unavailable", "rate-limit"])
def test_coding_lite_fallback_respects_transient_cooldown_and_recovers(status_code):
    clock = FakeClock()
    calls: list[str] = []
    fail_strong_models = True

    class FallbackAdapter:
        model = "gemini-3.8-flash"

        def __call__(self, messages, schemas):
            calls.append(self.model)
            if fail_strong_models and self.model in {
                "gemini-3.8-flash",
                "gemini-3.6-flash",
            }:
                raise ProviderError(
                    f"Transient {status_code}",
                    status_code=status_code,
                    retry_after=0.0 if status_code == 429 else None,
                )
            return ModelTurnResponse(
                content=f"handled by {self.model}",
                input_tokens=10,
                output_tokens=5,
                cost_usd=0.001,
            )

    adapter = FallbackAdapter()
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(
                name="gemini",
                model="gemini-3.8-flash",
                adapter=adapter,
            )
        },
        role_routes={"default": ["gemini"]},
        max_retries=2,
        base_delay_sec=0.0,
        sleep_fn=lambda seconds: None,
        random_fn=lambda low, high: 0.0,
        free_tier_pacing=False,
        clock=clock,
    )

    _, first_response = router.call(
        "default",
        [{"role": "user", "content": "edit multiple files"}],
        [],
    )

    assert first_response.content == "handled by gemini-3.5-flash-lite"
    assert calls == [
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ]
    assert router._cooldown_remaining("gemini-3.8-flash") >= 30.0
    assert router._cooldown_remaining("gemini-3.6-flash") >= 30.0

    clock.now += 10.0
    _, second_response = router.call(
        "default",
        [{"role": "user", "content": "continue editing"}],
        [],
    )

    assert second_response.content == "handled by gemini-3.5-flash-lite"
    assert calls[-1] == "gemini-3.5-flash-lite"
    assert calls.count("gemini-3.8-flash") == 1
    assert calls.count("gemini-3.6-flash") == 1

    fail_strong_models = False
    clock.now += 45.0
    _, recovered_response = router.call(
        "default",
        [{"role": "user", "content": "continue editing"}],
        [],
    )

    assert recovered_response.content == "handled by gemini-3.8-flash"
    assert calls[-1] == "gemini-3.8-flash"
    assert adapter.model == "gemini-3.8-flash"