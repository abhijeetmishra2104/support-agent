"""The agent's own price table and the arithmetic behind the daily spending guard (feature 08).

The guard prices the day's recorded model calls with the same formula as the eval runner:
cached input tokens are part of the input count and are billed at the cached rate, never on
top of it. The day is the UTC day, whatever time zone the clock reports in. No database is
needed here; summing the day's rows is covered in tests/integration/agent/test_daily_cost.py.

`agent.spending` is imported inside each test, so a missing name fails these tests alone
instead of stopping the whole run at collection.
"""

import dataclasses
import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent.config import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENT_PRICES = REPO_ROOT / "agent" / "prices.json"
EVALS_PRICES = REPO_ROOT / "evals" / "prices.json"
SECONDS_PER_DAY = 24 * 60 * 60


def _price_file(tmp_path: Path, content: dict[str, Any]) -> Path:
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def _valid_price_file() -> dict[str, Any]:
    return {
        "source": "test prices",
        "usd_per_million_tokens": {
            "paid-model": {"input": 1.0, "cached_input": 0.1, "output": 2.0},
            "free-model": {"input": 0, "cached_input": 0, "output": 0},
        },
    }


# The cost of one call


def test_call_cost_bills_cached_tokens_at_the_cached_rate_inside_the_input_count() -> None:
    from agent.spending import Price, call_cost_usd

    price = Price(input=1.0, cached_input=0.1, output=2.0)

    cost = call_cost_usd(
        price, input_tokens=1_000_000, cached_input_tokens=400_000, output_tokens=500_000
    )

    # 600k uncached at $1/M + 400k cached at $0.10/M + 500k output at $2/M
    assert cost == pytest.approx(0.6 + 0.04 + 1.0)


def test_call_cost_is_never_negative_when_more_tokens_are_cached_than_sent() -> None:
    from agent.spending import Price, call_cost_usd

    price = Price(input=1.0, cached_input=0.1, output=2.0)

    cost = call_cost_usd(price, input_tokens=100, cached_input_tokens=300, output_tokens=0)

    # The uncached part is clamped at zero; the cached tokens are still billed at their rate.
    assert cost >= 0
    assert cost == pytest.approx(300 * 0.1 / 1_000_000)


def test_call_cost_of_no_tokens_is_zero() -> None:
    from agent.spending import Price, call_cost_usd

    price = Price(input=1.0, cached_input=0.1, output=2.0)

    assert call_cost_usd(price, input_tokens=0, cached_input_tokens=0, output_tokens=0) == 0


def test_a_free_model_costs_nothing_whatever_it_uses() -> None:
    from agent.spending import Price, call_cost_usd

    free = Price(input=0, cached_input=0, output=0)

    assert call_cost_usd(free, 5_000_000, 1_000_000, 2_000_000) == 0


# The price file


def test_the_price_file_lives_next_to_the_agent_code() -> None:
    from agent.spending import PRICES_PATH

    assert Path(PRICES_PATH).resolve() == AGENT_PRICES


def test_load_prices_reads_every_model_with_its_three_rates(tmp_path: Path) -> None:
    from agent.spending import Price, load_prices

    prices = load_prices(_price_file(tmp_path, _valid_price_file()))

    assert prices == {
        "paid-model": Price(input=1.0, cached_input=0.1, output=2.0),
        "free-model": Price(input=0, cached_input=0, output=0),
    }


def test_load_prices_reads_the_agent_price_file_by_default() -> None:
    from agent.spending import load_prices

    prices = load_prices()

    assert prices, "agent/prices.json lists no models"


@pytest.mark.parametrize(
    "content",
    [
        {**_valid_price_file(), "estimate_tokens_per_conversation": {}},
        {
            "source": "test prices",
            "usd_per_million_tokens": {
                "paid-model": {"input": 1.0, "cached_input": 0.1, "output": 2.0, "discount": 0.5}
            },
        },
    ],
    ids=["extra-top-level-key", "extra-key-in-an-entry"],
)
def test_load_prices_refuses_unknown_keys(tmp_path: Path, content: dict[str, Any]) -> None:
    from agent.spending import load_prices

    path = _price_file(tmp_path, content)

    with pytest.raises((ValidationError, ConfigError)):
        load_prices(path)


@pytest.mark.parametrize("rate", ["input", "cached_input", "output"])
def test_load_prices_refuses_a_negative_rate(tmp_path: Path, rate: str) -> None:
    from agent.spending import load_prices

    entry = {"input": 1.0, "cached_input": 0.1, "output": 2.0, rate: -0.01}
    path = _price_file(
        tmp_path, {"source": "test prices", "usd_per_million_tokens": {"paid-model": entry}}
    )

    with pytest.raises((ValidationError, ConfigError)):
        load_prices(path)


def test_load_prices_refuses_an_entry_missing_a_rate(tmp_path: Path) -> None:
    from agent.spending import load_prices

    entry = {"input": 1.0, "cached_input": 0.1}
    path = _price_file(
        tmp_path, {"source": "test prices", "usd_per_million_tokens": {"paid-model": entry}}
    )

    with pytest.raises((ValidationError, ConfigError)):
        load_prices(path)


def test_agent_and_eval_price_tables_list_the_same_prices() -> None:
    # The agent cannot import evals/, so it keeps its own copy; the two must not drift.
    agent_table = json.loads(AGENT_PRICES.read_text(encoding="utf-8"))["usd_per_million_tokens"]
    evals_table = json.loads(EVALS_PRICES.read_text(encoding="utf-8"))["usd_per_million_tokens"]

    assert agent_table == evals_table


def test_the_agent_price_table_loads_to_the_same_prices_as_the_evals_one() -> None:
    from agent.spending import load_prices
    from evals.cost import load_prices as load_eval_prices

    agent_prices = load_prices()
    eval_prices = load_eval_prices().prices

    assert {model: dataclasses.asdict(price) for model, price in agent_prices.items()} == {
        model: dataclasses.asdict(price) for model, price in eval_prices.items()
    }


def test_the_larger_self_hosted_model_costs_nothing() -> None:
    # qwen3:30b-instruct runs on a rented GPU billed by time, not by token (feature 23).
    from agent.spending import load_prices

    prices = load_prices()

    assert "qwen3:30b-instruct" in prices, sorted(prices)
    price = prices["qwen3:30b-instruct"]
    assert (price.input, price.cached_input, price.output) == (0, 0, 0)


# The UTC day


def test_start_of_utc_day_of_a_utc_time_is_its_midnight() -> None:
    from agent.spending import start_of_utc_day

    start = start_of_utc_day(datetime(2026, 12, 11, 15, 42, 7, tzinfo=UTC))

    assert start == datetime(2026, 12, 11, tzinfo=UTC)
    assert start.utcoffset() == timedelta(0)


def test_start_of_utc_day_uses_the_utc_date_of_a_time_in_another_zone() -> None:
    from agent.spending import start_of_utc_day

    # 01:30 on the 11th at UTC+5 is 20:30 on the 10th in UTC.
    ahead = timezone(timedelta(hours=5))

    start = start_of_utc_day(datetime(2026, 12, 11, 1, 30, tzinfo=ahead))

    assert start == datetime(2026, 12, 10, tzinfo=UTC)
    assert start.utcoffset() == timedelta(0)


def test_start_of_utc_day_at_midnight_is_that_midnight() -> None:
    from agent.spending import start_of_utc_day

    midnight = datetime(2026, 12, 11, tzinfo=UTC)

    assert start_of_utc_day(midnight) == midnight


def test_seconds_until_next_utc_day_thirty_seconds_before_midnight() -> None:
    from agent.spending import seconds_until_next_utc_day

    assert seconds_until_next_utc_day(datetime(2026, 12, 11, 23, 59, 30, tzinfo=UTC)) == 30


def test_seconds_until_next_utc_day_at_midnight_is_a_whole_day() -> None:
    from agent.spending import seconds_until_next_utc_day

    assert seconds_until_next_utc_day(datetime(2026, 12, 11, tzinfo=UTC)) == SECONDS_PER_DAY


def test_seconds_until_next_utc_day_from_a_time_in_another_zone() -> None:
    from agent.spending import seconds_until_next_utc_day

    # 01:00 on the 11th at UTC+2 is 23:00 on the 10th in UTC: an hour to go.
    ahead = timezone(timedelta(hours=2))

    assert seconds_until_next_utc_day(datetime(2026, 12, 11, 1, 0, tzinfo=ahead)) == 3600


def test_seconds_until_next_utc_day_is_at_least_one() -> None:
    from agent.spending import seconds_until_next_utc_day

    half_a_second_left = datetime(2026, 12, 11, 23, 59, 59, 500_000, tzinfo=UTC)

    assert seconds_until_next_utc_day(half_a_second_left) == 1


# The exceptions the guard raises


def test_demo_paused_carries_the_seconds_until_it_lifts() -> None:
    from agent.spending import DemoPaused

    paused = DemoPaused(retry_after_seconds=1234)

    assert paused.retry_after_seconds == 1234


def test_the_paused_message_says_the_demo_is_paused_for_today() -> None:
    from agent.spending import PAUSED_MESSAGE

    assert PAUSED_MESSAGE == (
        "The demo is paused for today because it reached its daily spending limit. "
        "Please try again tomorrow."
    )


def test_unknown_model_price_is_an_exception() -> None:
    from agent.spending import UnknownModelPrice

    assert issubclass(UnknownModelPrice, Exception)
