"""One key makes one refund, however often or however closely its request is sent (feature 24).

A refund whose response was lost is sent again with the same key. The store then returns the
refund it already made, before any rule is checked, and inserts nothing. A key used for
anything else is refused with `idempotency_key_reused`.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from backend.errors import Conflict
from tests.integration.factories import (
    POLICY_AGENT_LIMITS,
    FixtureBuilder,
    HttpResponse,
    agent_refund_body,
    assert_error,
    count_rows,
    human_refund_body,
    load,
)
from tests.integration.refund_races import (
    Running,
    backend_pid,
    make_refund,
    start_refund,
    wait_until_blocked,
)

ORDER = 1001
ORDER_TOTAL = 5000
SECOND_ORDER = 1002
OTHER_CUSTOMERS_ORDER = 2001
KEY = "first-request-key-0001"
REUSED = "idempotency_key_reused"


@pytest.fixture(autouse=True)
def loaded_store(client: TestClient) -> None:
    load(
        client,
        FixtureBuilder()
        .customer(1)
        .customer(2)
        .order(ORDER, 1, total_cents=ORDER_TOTAL)
        .order(SECOND_ORDER, 1, total_cents=ORDER_TOTAL)
        .order(OTHER_CUSTOMERS_ORDER, 2, total_cents=ORDER_TOTAL)
        .build(),
    )


def post(client: TestClient, order_id: int, body: dict[str, Any]) -> HttpResponse:
    response: HttpResponse = client.post(f"/orders/{order_id}/refunds", json=body)
    return response


def made(response: HttpResponse) -> dict[str, Any]:
    assert response.status_code == 201, response.text
    refund: dict[str, Any] = response.json()
    return refund


def body_with_key(amount_cents: int = 1000, **fields: Any) -> dict[str, Any]:
    return {
        **agent_refund_body(amount_cents, limits=POLICY_AGENT_LIMITS, key=KEY),
        **fields,
    }


# The same request again


def test_repeated_full_refund_returns_the_original(
    client: TestClient, migrated_engine: Engine
) -> None:
    original = made(post(client, ORDER, body_with_key(ORDER_TOTAL)))

    assert made(post(client, ORDER, body_with_key(ORDER_TOTAL))) == original

    assert count_rows(migrated_engine, "refunds") == 1
    assert client.get(f"/orders/{ORDER}").json()["refunded_cents"] == ORDER_TOTAL


def test_repeat_after_the_order_was_cancelled_returns_the_original(
    client: TestClient, migrated_engine: Engine
) -> None:
    original = made(post(client, ORDER, body_with_key()))
    with migrated_engine.begin() as connection:
        connection.execute(
            text("UPDATE orders SET status = 'cancelled' WHERE id = :id"), {"id": ORDER}
        )

    assert made(post(client, ORDER, body_with_key())) == original


def test_repeat_after_the_customer_reached_the_limit_returns_the_original(
    client: TestClient, migrated_engine: Engine
) -> None:
    original = made(post(client, ORDER, body_with_key()))
    made(post(client, SECOND_ORDER, agent_refund_body(limits=POLICY_AGENT_LIMITS)))

    assert made(post(client, ORDER, body_with_key())) == original

    assert count_rows(migrated_engine, "refunds") == 2


def test_repeated_human_refund_with_a_key_returns_the_original(
    client: TestClient, migrated_engine: Engine
) -> None:
    body = {**human_refund_body(ORDER_TOTAL), "idempotency_key": KEY}
    original = made(post(client, ORDER, body))

    assert made(post(client, ORDER, body)) == original

    assert count_rows(migrated_engine, "refunds") == 1


def test_reason_that_differs_only_in_outer_spaces_is_the_same_request(
    client: TestClient, migrated_engine: Engine
) -> None:
    original = made(post(client, ORDER, body_with_key(reason="Arrived damaged")))

    assert made(post(client, ORDER, body_with_key(reason="  Arrived damaged "))) == original

    assert count_rows(migrated_engine, "refunds") == 1


def test_requests_with_different_keys_are_different_refunds(
    client: TestClient, migrated_engine: Engine
) -> None:
    first = made(post(client, ORDER, agent_refund_body()))
    second = made(post(client, ORDER, agent_refund_body()))

    assert first["id"] != second["id"]
    assert count_rows(migrated_engine, "refunds") == 2


def test_human_refunds_without_a_key_are_never_taken_for_each_other(
    client: TestClient, migrated_engine: Engine
) -> None:
    first = made(post(client, ORDER, human_refund_body()))
    second = made(post(client, ORDER, human_refund_body()))

    assert first["id"] != second["id"]
    with migrated_engine.connect() as connection:
        keys = connection.execute(text("SELECT idempotency_key FROM refunds")).scalars().all()
    assert keys == [None, None]


def test_refused_refund_does_not_use_up_its_key(
    client: TestClient, migrated_engine: Engine
) -> None:
    refused = post(client, ORDER, body_with_key(ORDER_TOTAL + 1))
    assert_error(refused, 409, "refund_exceeds_remaining")

    made(post(client, ORDER, body_with_key(ORDER_TOTAL)))

    assert count_rows(migrated_engine, "refunds") == 1


# The same key for something else


@pytest.mark.parametrize(
    ("order_id", "body"),
    [
        (SECOND_ORDER, body_with_key()),
        (OTHER_CUSTOMERS_ORDER, body_with_key()),
        (ORDER, body_with_key(999)),
        (ORDER, body_with_key(reason="Changed my mind")),
        (ORDER, {**human_refund_body(), "idempotency_key": KEY}),
    ],
    ids=["order", "other-customers-order", "amount", "reason", "approver"],
)
def test_key_used_with_a_different_detail_is_refused(
    client: TestClient, migrated_engine: Engine, order_id: int, body: dict[str, Any]
) -> None:
    made(post(client, ORDER, body_with_key()))

    message = assert_error(post(client, order_id, body), 409, REUSED)

    assert count_rows(migrated_engine, "refunds") == 1
    # Neither the key nor the other refund, which can be another customer's, is named.
    assert KEY not in message
    if order_id != ORDER:
        assert str(ORDER) not in message


def test_human_key_used_by_the_agent_is_refused(client: TestClient) -> None:
    made(post(client, ORDER, {**human_refund_body(), "idempotency_key": KEY}))

    assert_error(post(client, ORDER, body_with_key()), 409, REUSED)


@pytest.mark.parametrize(
    "amount_cents", [1, 10001, ORDER_TOTAL + 1], ids=["refunded", "limit", "remaining"]
)
def test_reused_key_is_reported_before_any_refund_rule(
    client: TestClient, amount_cents: int
) -> None:
    made(post(client, ORDER, body_with_key(ORDER_TOTAL)))

    assert_error(post(client, ORDER, body_with_key(amount_cents)), 409, REUSED)


def test_known_key_on_an_unknown_order_is_not_found(client: TestClient) -> None:
    made(post(client, ORDER, body_with_key()))

    assert_error(post(client, 9999, body_with_key()), 404, "order_not_found")


# The same key at the same moment


def test_two_simultaneous_requests_with_one_key_both_get_the_one_refund(
    client: TestClient, held_session: Session, migrated_engine: Engine
) -> None:
    # Both are let go together, once both are waiting for the customer.
    held_session.execute(text("SELECT id FROM customers WHERE id = 1 FOR UPDATE"))

    requests = [Running(lambda: post(client, ORDER, body_with_key(ORDER_TOTAL))) for _ in range(2)]
    wait_until_blocked(migrated_engine, backend_pid(held_session), count=2)
    held_session.rollback()
    first, second = (made(request.result()) for request in requests)

    assert first == second
    assert count_rows(migrated_engine, "refunds") == 1


def test_request_that_waited_for_its_first_attempt_gets_that_refund(
    client: TestClient, held_session: Session, migrated_engine: Engine
) -> None:
    # The agent gave up waiting while its first request was still running in the store.
    original = make_refund(held_session, ORDER, body_with_key(ORDER_TOTAL))

    retry = Running(lambda: post(client, ORDER, body_with_key(ORDER_TOTAL)))
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    held_session.commit()

    assert made(retry.result())["id"] == original.id
    assert count_rows(migrated_engine, "refunds") == 1


def test_one_key_for_two_customers_at_once_is_a_409_not_a_500(
    client: TestClient, held_session: Session, migrated_engine: Engine
) -> None:
    # Different customers share no row lock, so only the UNIQUE constraint stops the second.
    make_refund(held_session, ORDER, body_with_key())

    other = Running(lambda: post(client, OTHER_CUSTOMERS_ORDER, body_with_key()))
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    held_session.commit()

    message = assert_error(other.result(), 409, REUSED)
    assert KEY not in message
    assert count_rows(migrated_engine, "refunds") == 1


def test_one_key_for_two_customers_succeeds_when_the_first_rolls_back(
    held_session: Session, session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    make_refund(held_session, ORDER, body_with_key())

    other = start_refund(session_factory, OTHER_CUSTOMERS_ORDER, body_with_key())
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    held_session.rollback()

    assert other.result().order_id == OTHER_CUSTOMERS_ORDER
    assert count_rows(migrated_engine, "refunds") == 1


def test_session_is_still_usable_after_its_key_was_taken(
    held_session: Session, session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    # The caller owns the transaction, so a refused insert must not have ended or broken it.
    make_refund(held_session, ORDER, body_with_key())

    def refused_then_refunded() -> int:
        with session_factory() as session:
            session.execute(text("SET LOCAL lock_timeout = '10s'"))
            with pytest.raises(Conflict) as refused:
                make_refund(session, OTHER_CUSTOMERS_ORDER, body_with_key())
            assert refused.value.code == REUSED
            refund = make_refund(session, OTHER_CUSTOMERS_ORDER, agent_refund_body())
            session.commit()
            return refund.order_id

    other = Running(refused_then_refunded)
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    held_session.commit()

    assert other.result() == OTHER_CUSTOMERS_ORDER
    assert count_rows(migrated_engine, "refunds") == 2


def test_another_unique_violation_is_not_reported_as_a_reused_key(
    session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    # Any other broken constraint is a bug in the store and must surface as one.
    with migrated_engine.begin() as connection:
        connection.execute(text("ALTER TABLE refunds ADD CONSTRAINT uq_test_only UNIQUE (reason)"))
    try:
        with session_factory() as session:
            make_refund(session, ORDER, agent_refund_body(reason="Twice"))
            with pytest.raises(IntegrityError, match="uq_test_only"):
                make_refund(session, ORDER, agent_refund_body(reason="Twice"))
    finally:
        # Later tests share this schema.
        with migrated_engine.begin() as connection:
            connection.execute(text("SET LOCAL lock_timeout = '5s'"))
            connection.execute(text("ALTER TABLE refunds DROP CONSTRAINT uq_test_only"))
