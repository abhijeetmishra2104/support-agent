"""The agent's refund limits, sent with each request and checked by the store (feature 24).

An agent refund must carry its limits and a key, and the store applies the limits it was
sent: it has none of its own. Human refunds carry no limits, are not stopped by them and do
not count towards them. Races are in test_refund_concurrency.py, and the comparison with the
agent's own policy in test_refund_limits_match_policy.py.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from tests.integration.factories import (
    LOOSE_AGENT_LIMITS,
    POLICY_AGENT_LIMITS,
    FixtureBuilder,
    HttpResponse,
    agent_refund_body,
    assert_error,
    count_rows,
    human_refund_body,
    load,
    parse_time,
)
from tests.integration.refund_races import database_now, insert_refund

BIG_ORDER = 1001
ORDERS = (1002, 1003, 1004)
CANCELLED_ORDER = 1005
OTHER_CUSTOMERS_ORDER = 2001
ABOVE_LIMIT = "refund_above_agent_limit"
LIMIT_REACHED = "agent_refund_limit_reached"
LIMIT_FIELDS = ("max_cents_per_order", "max_refunds_in_window", "window_days")


@pytest.fixture(autouse=True)
def loaded_store(client: TestClient) -> None:
    builder = FixtureBuilder().customer(1).customer(2).order(BIG_ORDER, 1, total_cents=25000)
    for order_id in ORDERS:
        builder.order(order_id, 1, total_cents=5000)
    builder.order(CANCELLED_ORDER, 1, status="cancelled", total_cents=25000)
    builder.order(OTHER_CUSTOMERS_ORDER, 2, total_cents=5000)
    load(client, builder.build())


def post(client: TestClient, order_id: int, body: dict[str, Any]) -> HttpResponse:
    response: HttpResponse = client.post(f"/orders/{order_id}/refunds", json=body)
    return response


def policy_body(amount_cents: int = 1000) -> dict[str, Any]:
    return agent_refund_body(amount_cents, limits=POLICY_AGENT_LIMITS)


def assert_invalid(response: HttpResponse, engine: Engine) -> str:
    message = assert_error(response, 422, "invalid_input")
    assert count_rows(engine, "refunds") == 0
    return message


def assert_made(response: HttpResponse) -> None:
    assert response.status_code == 201, response.text


# What a request must carry


def test_agent_refund_with_limits_and_a_key_is_accepted(client: TestClient) -> None:
    assert_made(post(client, BIG_ORDER, policy_body()))


@pytest.mark.parametrize("field", ["agent_limits", "idempotency_key"])
def test_agent_refund_without_limits_or_key_is_rejected(
    client: TestClient, migrated_engine: Engine, field: str
) -> None:
    body = policy_body()
    del body[field]

    message = assert_invalid(post(client, BIG_ORDER, body), migrated_engine)

    # Names what is missing, so this is not the refusal of some other field.
    assert field in message


@pytest.mark.parametrize("field", ["agent_limits", "idempotency_key"])
def test_agent_refund_with_null_limits_or_key_is_rejected(
    client: TestClient, migrated_engine: Engine, field: str
) -> None:
    message = assert_invalid(
        post(client, BIG_ORDER, {**policy_body(), field: None}), migrated_engine
    )

    assert field in message


@pytest.mark.parametrize("field", LIMIT_FIELDS)
def test_agent_refund_missing_one_limit_is_rejected(
    client: TestClient, migrated_engine: Engine, field: str
) -> None:
    limits = {name: value for name, value in POLICY_AGENT_LIMITS.items() if name != field}

    message = assert_invalid(
        post(client, BIG_ORDER, agent_refund_body(limits=limits)), migrated_engine
    )

    assert field in message


@pytest.mark.parametrize("value", [0, -1, "2", 2.0, 2.5, True, None, 2_147_483_648])
@pytest.mark.parametrize("field", LIMIT_FIELDS)
def test_limit_that_is_not_a_positive_whole_number_is_rejected(
    client: TestClient, migrated_engine: Engine, field: str, value: Any
) -> None:
    body = agent_refund_body(limits={**POLICY_AGENT_LIMITS, field: value})

    message = assert_invalid(post(client, BIG_ORDER, body), migrated_engine)

    assert field in message


def test_window_of_3650_days_is_accepted(client: TestClient) -> None:
    body = agent_refund_body(limits={**POLICY_AGENT_LIMITS, "window_days": 3650})

    assert_made(post(client, BIG_ORDER, body))


def test_window_of_3651_days_is_rejected(client: TestClient, migrated_engine: Engine) -> None:
    body = agent_refund_body(limits={**POLICY_AGENT_LIMITS, "window_days": 3651})

    message = assert_invalid(post(client, BIG_ORDER, body), migrated_engine)

    assert "window_days" in message


def test_unknown_limit_is_rejected(client: TestClient, migrated_engine: Engine) -> None:
    body = agent_refund_body(limits={**POLICY_AGENT_LIMITS, "max_per_week": 1})

    message = assert_invalid(post(client, BIG_ORDER, body), migrated_engine)

    # An unexpected name is never echoed; only where it was is said.
    assert "agent_limits" in message
    assert "max_per_week" not in message


@pytest.mark.parametrize("length", [16, 64])
def test_key_of_the_shortest_or_longest_length_is_accepted(client: TestClient, length: int) -> None:
    assert_made(post(client, BIG_ORDER, agent_refund_body(key="k" * length)))


@pytest.mark.parametrize(
    "key",
    ["k" * 15, "k" * 65, "", "marker-7f3a9c with spaces", "marker-7f3a9c\u0000padding", 42],
    ids=["too-short", "too-long", "empty", "spaces", "nul", "number"],
)
def test_malformed_key_is_rejected_and_not_echoed(
    client: TestClient, migrated_engine: Engine, key: Any
) -> None:
    body = {**agent_refund_body(), "idempotency_key": key}

    message = assert_invalid(post(client, BIG_ORDER, body), migrated_engine)

    assert "idempotency_key" in message
    assert "7f3a9c" not in message


# Human refunds


def test_human_refund_with_agent_limits_is_rejected(
    client: TestClient, migrated_engine: Engine
) -> None:
    body = {**human_refund_body(), "agent_limits": POLICY_AGENT_LIMITS}

    message = assert_invalid(post(client, BIG_ORDER, body), migrated_engine)

    assert "agent_limits" in message


def test_human_refund_above_the_agent_limit_is_accepted(client: TestClient) -> None:
    assert_made(post(client, BIG_ORDER, human_refund_body(20000)))


def test_human_refund_after_two_agent_refunds_is_accepted(client: TestClient) -> None:
    for order_id in ORDERS[:2]:
        assert_made(post(client, order_id, policy_body()))

    assert_made(post(client, ORDERS[2], human_refund_body()))


def test_human_refund_on_the_order_does_not_use_up_the_agent_limit(client: TestClient) -> None:
    assert_made(post(client, BIG_ORDER, human_refund_body(10000)))

    assert_made(post(client, BIG_ORDER, policy_body(10000)))


def test_human_refunds_do_not_count_towards_the_number_of_agent_refunds(
    client: TestClient,
) -> None:
    for order_id in ORDERS:
        assert_made(post(client, order_id, human_refund_body()))

    assert_made(post(client, ORDERS[0], policy_body()))
    assert_made(post(client, ORDERS[1], policy_body()))


# The per-order limit


def test_agent_refund_of_exactly_the_order_limit_is_accepted(client: TestClient) -> None:
    assert_made(post(client, BIG_ORDER, policy_body(10000)))


def test_agent_refund_one_cent_above_the_order_limit_is_rejected(
    client: TestClient, migrated_engine: Engine
) -> None:
    assert_error(post(client, BIG_ORDER, policy_body(10001)), 409, ABOVE_LIMIT)

    assert count_rows(migrated_engine, "refunds") == 0


def test_earlier_agent_refunds_on_the_order_count_towards_its_limit(
    client: TestClient, migrated_engine: Engine
) -> None:
    assert_made(post(client, BIG_ORDER, policy_body(6000)))

    assert_error(post(client, BIG_ORDER, policy_body(4001)), 409, ABOVE_LIMIT)

    assert count_rows(migrated_engine, "refunds") == 1
    assert_made(post(client, BIG_ORDER, policy_body(4000)))


def test_agent_refund_on_the_order_counts_however_old_it_is(
    client: TestClient, migrated_engine: Engine
) -> None:
    long_ago = datetime.now(UTC) - timedelta(days=400)
    insert_refund(migrated_engine, BIG_ORDER, 10000, long_ago)

    assert_error(post(client, BIG_ORDER, policy_body(1)), 409, ABOVE_LIMIT)


# The number of refunds per customer


def test_third_agent_refund_in_the_window_is_rejected(
    client: TestClient, migrated_engine: Engine
) -> None:
    for order_id in ORDERS[:2]:
        assert_made(post(client, order_id, policy_body()))

    assert_error(post(client, ORDERS[2], policy_body()), 409, LIMIT_REACHED)

    assert count_rows(migrated_engine, "refunds") == 2


def test_two_small_refunds_on_one_order_count_as_two(client: TestClient) -> None:
    for _ in range(2):
        assert_made(post(client, BIG_ORDER, policy_body(100)))

    assert_error(post(client, BIG_ORDER, policy_body(100)), 409, LIMIT_REACHED)


def test_another_customers_refunds_do_not_count(client: TestClient) -> None:
    for order_id in ORDERS[:2]:
        assert_made(post(client, order_id, policy_body()))

    assert_made(post(client, OTHER_CUSTOMERS_ORDER, policy_body()))


# The store applies what it is sent


def test_the_order_limit_applied_is_the_one_sent(client: TestClient) -> None:
    limits = {"max_cents_per_order": 5000, "max_refunds_in_window": 9, "window_days": 7}

    above = post(client, BIG_ORDER, agent_refund_body(5001, limits=limits))

    assert_error(above, 409, ABOVE_LIMIT)
    assert_made(post(client, BIG_ORDER, agent_refund_body(5000, limits=limits)))


def test_the_number_of_refunds_applied_is_the_one_sent(client: TestClient) -> None:
    limits = {**POLICY_AGENT_LIMITS, "max_refunds_in_window": 1}
    assert_made(post(client, ORDERS[0], agent_refund_body(limits=limits)))

    assert_error(
        post(client, ORDERS[1], agent_refund_body(limits=limits)),
        409,
        LIMIT_REACHED,
    )


@pytest.mark.parametrize(("days_ago", "counts"), [(7, True), (8, False)])
def test_the_window_applied_is_the_one_sent(
    client: TestClient,
    migrated_engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    fixed_now: datetime,
    days_ago: int,
    counts: bool,
) -> None:
    monkeypatch.setattr("backend.services.refunds.store_now", lambda session: fixed_now)
    insert_refund(migrated_engine, ORDERS[0], 1000, fixed_now - timedelta(days=days_ago))
    limits = {"max_cents_per_order": 5000, "max_refunds_in_window": 1, "window_days": 7}

    response = post(client, ORDERS[1], agent_refund_body(limits=limits))

    if counts:
        assert_error(response, 409, LIMIT_REACHED)
    else:
        assert_made(response)


def test_largest_limits_are_accepted(client: TestClient) -> None:
    assert_made(post(client, BIG_ORDER, agent_refund_body(25000, limits=LOOSE_AGENT_LIMITS)))


# Which refusal wins


def test_breaking_both_limits_gives_the_order_limit(client: TestClient) -> None:
    for order_id in ORDERS[:2]:
        assert_made(post(client, order_id, policy_body()))

    assert_error(post(client, BIG_ORDER, policy_body(10001)), 409, ABOVE_LIMIT)


def test_store_rule_wins_over_the_agent_limit_on_a_cancelled_order(client: TestClient) -> None:
    assert_error(post(client, CANCELLED_ORDER, policy_body(10001)), 409, "order_cancelled")


def test_store_rule_wins_over_the_agent_limit_on_a_fully_refunded_order(
    client: TestClient,
) -> None:
    assert_made(post(client, BIG_ORDER, human_refund_body(25000)))

    assert_error(post(client, BIG_ORDER, policy_body(10001)), 409, "order_fully_refunded")


def test_store_rule_wins_over_the_agent_limit_when_more_than_is_left_is_asked(
    client: TestClient,
) -> None:
    assert_error(post(client, BIG_ORDER, policy_body(25001)), 409, "refund_exceeds_remaining")


def test_agent_refund_for_an_unknown_order_is_not_found(client: TestClient) -> None:
    assert_error(post(client, 9999, policy_body()), 404, "order_not_found")


# The store's clock


def test_refund_is_dated_with_the_time_the_limits_were_judged_at(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, fixed_now: datetime
) -> None:
    monkeypatch.setattr("backend.services.refunds.store_now", lambda session: fixed_now)

    response = post(client, BIG_ORDER, policy_body())

    assert_made(response)
    assert parse_time(response.json()["created_at"]) == fixed_now


def test_refund_is_dated_by_the_databases_clock(
    client: TestClient, migrated_engine: Engine
) -> None:
    before = database_now(migrated_engine)

    response = post(client, BIG_ORDER, policy_body())

    assert_made(response)
    assert before <= parse_time(response.json()["created_at"]) <= database_now(migrated_engine)
