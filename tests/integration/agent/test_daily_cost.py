"""The day's model cost, summed from `model_calls` in the agent database (feature 08).

The spending guard reads every model call recorded since the start of the UTC day, prices
each model with the agent's price table, and pauses the demo once the total is strictly
above the limit. Rows here are written with explicit `created_at` values so the day's
boundaries can be tested to the second. Failed attempts have no token counts and cost
nothing. A model with no price that used tokens cannot be priced, so the guard fails closed.
"""

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

if TYPE_CHECKING:
    from agent.spending import Price

TODAY_START = datetime(2026, 12, 11, tzinfo=UTC)
NOW = datetime(2026, 12, 11, 20, 0, 0, tzinfo=UTC)
SECONDS_TO_MIDNIGHT = 4 * 60 * 60
YESTERDAY_LAST_SECOND = datetime(2026, 12, 10, 23, 59, 59, tzinfo=UTC)
MILLION = 1_000_000


def _prices() -> dict[str, "Price"]:
    from agent.spending import Price

    return {
        "paid-model": Price(input=1.0, cached_input=0.5, output=2.0),
        "dear-model": Price(input=10.0, cached_input=0, output=0),
        "free-model": Price(input=0, cached_input=0, output=0),
    }


def _conversation(engine: Engine) -> int:
    with engine.begin() as connection:
        conversation_id: int = connection.execute(
            text("INSERT INTO conversations (customer_id) VALUES (1) RETURNING id")
        ).scalar_one()
    return conversation_id


def _call(
    engine: Engine,
    created_at: datetime,
    model: str = "paid-model",
    *,
    input_tokens: int | None = 0,
    cached_input_tokens: int | None = 0,
    output_tokens: int | None = 0,
    status: str = "ok",
) -> None:
    """One recorded model call, at a chosen moment."""
    conversation_id = _conversation(engine)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO model_calls (conversation_id, model, attempt, status, input_tokens, "
                "output_tokens, cached_input_tokens, latency_ms, purpose, created_at) VALUES "
                "(:conversation_id, :model, 1, :status, :input_tokens, :output_tokens, "
                ":cached_input_tokens, 100, 'turn', :created_at)"
            ),
            {
                "conversation_id": conversation_id,
                "model": model,
                "status": status,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_input_tokens": cached_input_tokens,
                "created_at": created_at,
            },
        )


def _cost_today(sessions: sessionmaker[Session], prices: Mapping[str, "Price"]) -> float:
    from agent.spending import cost_since

    with sessions() as session:
        return cost_since(session, TODAY_START, prices)


# Which rows count


def test_no_calls_cost_nothing(agent_sessions: sessionmaker[Session]) -> None:
    assert _cost_today(agent_sessions, _prices()) == 0


def test_the_last_second_of_yesterday_is_not_counted(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    _call(agent_migrated_engine, YESTERDAY_LAST_SECOND, input_tokens=3 * MILLION)

    assert _cost_today(agent_sessions, _prices()) == 0


def test_midnight_today_is_counted(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    _call(agent_migrated_engine, YESTERDAY_LAST_SECOND, input_tokens=3 * MILLION)
    _call(agent_migrated_engine, TODAY_START, input_tokens=MILLION)

    assert _cost_today(agent_sessions, _prices()) == pytest.approx(1.0)


def test_a_call_in_another_time_zone_counts_by_its_utc_moment(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    # 01:00 on the 11th at UTC+2 is 23:00 on the 10th: yesterday.
    _call(
        agent_migrated_engine,
        datetime(2026, 12, 11, 1, 0, tzinfo=timezone(timedelta(hours=2))),
        input_tokens=MILLION,
    )

    assert _cost_today(agent_sessions, _prices()) == 0


# Pricing


def test_calls_of_several_models_are_priced_each_at_their_own_rates_and_summed(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    at = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
    # paid-model: 1M uncached in ($1) + 1M out ($2)
    _call(agent_migrated_engine, at, input_tokens=MILLION, output_tokens=MILLION)
    # paid-model: 2M in of which 1M cached: 1M at $1 + 1M at $0.50
    _call(agent_migrated_engine, at, input_tokens=2 * MILLION, cached_input_tokens=MILLION)
    # dear-model: 100k in at $10/M
    _call(agent_migrated_engine, at, "dear-model", input_tokens=100_000)
    # free-model costs nothing however much it uses
    _call(agent_migrated_engine, at, "free-model", input_tokens=50 * MILLION, output_tokens=MILLION)

    assert _cost_today(agent_sessions, _prices()) == pytest.approx(3.0 + 1.5 + 1.0)


def test_failed_attempts_without_token_counts_cost_nothing(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    at = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
    for _ in range(3):
        _call(
            agent_migrated_engine,
            at,
            input_tokens=None,
            cached_input_tokens=None,
            output_tokens=None,
            status="error",
        )
    _call(agent_migrated_engine, at, input_tokens=MILLION)

    assert _cost_today(agent_sessions, _prices()) == pytest.approx(1.0)


def test_a_row_missing_only_its_cached_count_is_priced_as_none_cached(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    at = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
    _call(agent_migrated_engine, at, input_tokens=MILLION, cached_input_tokens=None)

    assert _cost_today(agent_sessions, _prices()) == pytest.approx(1.0)


def test_an_unpriced_model_that_used_tokens_cannot_be_priced(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    from agent.spending import UnknownModelPrice

    at = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
    _call(agent_migrated_engine, at, input_tokens=MILLION)
    _call(agent_migrated_engine, at, "mystery-model", output_tokens=10)

    with pytest.raises(UnknownModelPrice):
        _cost_today(agent_sessions, _prices())


def test_an_unpriced_model_that_used_no_tokens_is_ignored(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    at = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
    _call(agent_migrated_engine, at, input_tokens=MILLION)
    _call(agent_migrated_engine, at, "mystery-model")
    _call(
        agent_migrated_engine,
        at,
        "mystery-model",
        input_tokens=None,
        cached_input_tokens=None,
        output_tokens=None,
        status="error",
    )

    assert _cost_today(agent_sessions, _prices()) == pytest.approx(1.0)


def test_an_unpriced_model_used_only_yesterday_does_not_matter_today(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    _call(agent_migrated_engine, YESTERDAY_LAST_SECOND, "mystery-model", input_tokens=MILLION)

    assert _cost_today(agent_sessions, _prices()) == 0


# The guard


def _check(sessions: sessionmaker[Session], limit_usd: float, now: datetime = NOW) -> None:
    from agent.spending import SpendingGuard

    guard = SpendingGuard(limit_usd=limit_usd, prices=_prices())
    with sessions() as session:
        guard.check(session, now)


def test_the_guard_lets_a_day_under_the_limit_through(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    _call(agent_migrated_engine, TODAY_START, input_tokens=MILLION // 2)

    _check(agent_sessions, limit_usd=1.0)


def test_the_guard_lets_a_day_exactly_at_the_limit_through(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    _call(agent_migrated_engine, TODAY_START, input_tokens=MILLION)

    _check(agent_sessions, limit_usd=1.0)


def test_the_guard_pauses_a_day_just_over_the_limit(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    from agent.spending import DemoPaused

    _call(agent_migrated_engine, TODAY_START, input_tokens=MILLION + 1)

    with pytest.raises(DemoPaused) as raised:
        _check(agent_sessions, limit_usd=1.0)

    assert raised.value.retry_after_seconds == SECONDS_TO_MIDNIGHT


def test_the_guard_does_not_count_yesterday_against_today(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    _call(agent_migrated_engine, YESTERDAY_LAST_SECOND, input_tokens=5 * MILLION)

    _check(agent_sessions, limit_usd=1.0)


def test_the_guard_pauses_when_today_has_an_unpriced_model(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    from agent.spending import DemoPaused

    _call(agent_migrated_engine, TODAY_START, "mystery-model", input_tokens=1)

    with pytest.raises(DemoPaused):
        _check(agent_sessions, limit_usd=100.0)


def test_a_zero_limit_never_pauses_free_models(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    _call(agent_migrated_engine, TODAY_START, "free-model", input_tokens=90 * MILLION)

    _check(agent_sessions, limit_usd=0.0)


def test_a_zero_limit_pauses_after_any_paid_token(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    from agent.spending import DemoPaused

    _call(agent_migrated_engine, TODAY_START, output_tokens=1)

    with pytest.raises(DemoPaused):
        _check(agent_sessions, limit_usd=0.0)
