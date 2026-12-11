"""Token prices, the cost of one conversation, and the estimate printed before a run (AC4).

Prices are USD per million tokens. Cached input tokens are part of the input count (as
OpenAI reports them) and are charged at the cached rate instead of the full one.
"""

from __future__ import annotations

import pytest

from evals.cost import Price, TokenUse, UnknownModelPrice, cost_usd, estimate_run, load_prices

PRICES = {
    "model-a": Price(input=2.0, cached_input=0.5, output=8.0),
    "model-b": Price(input=0.10, cached_input=0.01, output=0.50),
}
# The models and per-conversation token assumptions the plan wrote into evals/prices.json.
AGENT_MODEL = "gpt-6-luna"
JUDGE_MODEL = "gpt-6.1-terra"


def _use(
    model: str = "model-a", input_tokens: int = 0, cached: int = 0, output: int = 0
) -> TokenUse:
    return TokenUse(
        model=model, input_tokens=input_tokens, cached_input_tokens=cached, output_tokens=output
    )


# cost_usd


def test_cost_of_no_tokens_is_zero() -> None:
    assert cost_usd(_use(), PRICES) == 0.0


def test_uncached_input_and_output_are_charged_at_their_rates() -> None:
    use = _use(input_tokens=1_000_000, output=500_000)

    assert cost_usd(use, PRICES) == pytest.approx(2.0 + 4.0)


def test_cached_input_is_charged_at_the_cached_rate_not_twice() -> None:
    # 600k uncached at $2, 400k cached at $0.50, 200k output at $8.
    use = _use(input_tokens=1_000_000, cached=400_000, output=200_000)

    assert cost_usd(use, PRICES) == pytest.approx(1.2 + 0.2 + 1.6)


def test_fully_cached_input_costs_only_the_cached_rate() -> None:
    use = _use(input_tokens=2_000_000, cached=2_000_000)

    assert cost_usd(use, PRICES) == pytest.approx(1.0)


def test_cost_uses_the_price_of_the_calls_model() -> None:
    use = _use("model-b", input_tokens=32_000, cached=16_000, output=2_400)

    assert cost_usd(use, PRICES) == pytest.approx(0.0016 + 0.00016 + 0.0012)


def test_unknown_model_has_no_price() -> None:
    with pytest.raises(UnknownModelPrice):
        cost_usd(_use("model-z", input_tokens=10), PRICES)


# The committed price file and the run estimate


def test_price_file_loads() -> None:
    load_prices()


def test_estimate_splits_into_agent_simulator_and_judges() -> None:
    estimate = estimate_run(10, AGENT_MODEL, JUDGE_MODEL, load_prices())

    assert estimate.total == pytest.approx(estimate.agent + estimate.simulator + estimate.judges)
    assert min(estimate.agent, estimate.simulator, estimate.judges) > 0


def test_estimate_grows_in_proportion_to_the_number_of_conversations() -> None:
    config = load_prices()
    ten = estimate_run(10, AGENT_MODEL, JUDGE_MODEL, config)
    two_seventy = estimate_run(270, AGENT_MODEL, JUDGE_MODEL, config)

    assert two_seventy.agent == pytest.approx(27 * ten.agent)
    assert two_seventy.simulator == pytest.approx(27 * ten.simulator)
    assert two_seventy.judges == pytest.approx(27 * ten.judges)
    assert two_seventy.total == pytest.approx(27 * ten.total)


def test_estimate_of_no_conversations_is_zero() -> None:
    estimate = estimate_run(0, AGENT_MODEL, JUDGE_MODEL, load_prices())

    assert estimate.total == 0.0


def test_estimate_matches_the_documented_prices_and_token_assumptions() -> None:
    # Per conversation, from the plan: agent 32k input (16k cached) and 2.4k output on the
    # agent model; simulator 7.5k input and 1.5k output, and judges 12k input and 1.2k
    # output, both on the judge model. Prices: gpt-6-luna $0.10 / $0.01 / $0.50 and
    # gpt-6.1-terra $1.00 / $0.05 / $5.00 per million tokens.
    agent = (16_000 * 0.10 + 16_000 * 0.01 + 2_400 * 0.50) / 1e6
    simulator = (7_500 * 1.00 + 1_500 * 5.00) / 1e6
    judges = (12_000 * 1.00 + 1_200 * 5.00) / 1e6

    estimate = estimate_run(10, AGENT_MODEL, JUDGE_MODEL, load_prices())

    assert estimate.agent == pytest.approx(10 * agent)
    assert estimate.simulator == pytest.approx(10 * simulator)
    assert estimate.judges == pytest.approx(10 * judges)
    assert estimate.total == pytest.approx(10 * (agent + simulator + judges))


def test_estimate_uses_the_judge_model_for_simulator_and_judges() -> None:
    config = load_prices()
    cheap_judge = estimate_run(10, AGENT_MODEL, AGENT_MODEL, config)
    dear_judge = estimate_run(10, AGENT_MODEL, JUDGE_MODEL, config)

    assert cheap_judge.agent == pytest.approx(dear_judge.agent)
    assert cheap_judge.simulator < dear_judge.simulator
    assert cheap_judge.judges < dear_judge.judges


def test_estimate_refuses_an_agent_model_without_a_price() -> None:
    with pytest.raises(UnknownModelPrice):
        estimate_run(10, "model-without-a-price", JUDGE_MODEL, load_prices())


def test_estimate_refuses_a_judge_model_without_a_price() -> None:
    with pytest.raises(UnknownModelPrice):
        estimate_run(10, AGENT_MODEL, "model-without-a-price", load_prices())
