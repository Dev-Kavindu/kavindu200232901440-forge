import pytest
from forge.orchestrator.loop import ModelTurnResponse
from forge.orchestrator.model_router import (
    BudgetExceededError,
    CostMeter,
    ModelRouter,
    ProviderConfig,
    ProviderError,
)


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
            "gemini": ProviderConfig(name="gemini", model="gemini-2.5-flash", adapter=failing_gemini),
            "openai": ProviderConfig(name="openai", model="gpt-4o-mini", adapter=healthy_openai),
        },
        role_routes={"implementer": ["gemini", "openai"]},
        max_retries=2,
        base_delay_sec=0.01,
        sleep_fn=sleep_calls.append,
    )

    used_provider, resp = router.call("implementer", [{"role": "user", "content": "Hi"}], [])
    assert used_provider == "openai"
    assert resp.content == "Handled by OpenAI fallback"
    assert primary_attempts["n"] == 3  # 1 initial + 2 retries
    assert len(sleep_calls) == 2
    assert "openai: $0.0200" in router.cost_meter.format_report()


def test_router_enforces_hard_budget_cap():
    def cheap_model(messages, schemas):
        return ModelTurnResponse(content="ok", input_tokens=100, output_tokens=100, cost_usd=0.35)

    meter = CostMeter(hard_cap_usd=0.60)
    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(name="gemini", model="gemini-2.5-flash", adapter=cheap_model),
            "openai": ProviderConfig(name="openai", model="gpt-4o-mini", adapter=cheap_model),
        },
        role_routes={"explorer": ["gemini", "openai"]},
        cost_meter=meter,
    )

    # First call: $0.35 (allowed)
    router.call("explorer", [{"role": "user", "content": "step 1"}], [])
    # Second call: $0.70 total (recorded, now >= $0.60 cap)
    router.call("explorer", [{"role": "user", "content": "step 2"}], [])

    # Third call must be blocked immediately before hitting any provider
    with pytest.raises(BudgetExceededError):
        router.call("explorer", [{"role": "user", "content": "step 3"}], [])


def test_router_redacts_secrets_before_provider_call():
    received_prompts: list[str] = []

    def spy_model(messages, schemas):
        received_prompts.append(messages[0]["content"])
        return ModelTurnResponse(content="done", input_tokens=10, output_tokens=10, cost_usd=0.001)

    router = ModelRouter(
        providers={
            "gemini": ProviderConfig(name="gemini", model="gemini-2.5-flash", adapter=spy_model),
            "openai": ProviderConfig(name="openai", model="gpt-4o-mini", adapter=spy_model),
        },
        role_routes={"reviewer": ["gemini", "openai"]},
    )

    router.call("reviewer", [{"role": "user", "content": "Key is sk-proj-1234567890abcdefghijklmnop"}], [])
    assert "sk-proj-" not in received_prompts[0]
    assert "[REDACTED:OPENAI_KEY]" in received_prompts[0]