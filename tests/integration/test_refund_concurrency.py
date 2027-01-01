"""Two refunds racing cannot together exceed what was paid (feature 01, AC4) or the agent's
limits (feature 24).

Session A creates a refund and holds its transaction open; a second thread runs session B
against the same order. B must wait for A's row lock, then see A's committed refund.
The main thread never waits on a lock itself: it only joins B's thread with a timeout,
and B sets a lock_timeout so a missing commit cannot hang the suite. The feature 24 tests
further down wait for Postgres to report B as blocked, with the helpers in refund_races.py.
"""

import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from backend.errors import Conflict
from backend.schemas.refunds import RefundCreate
from backend.services.refunds import create_refund
from tests.integration.factories import (
    POLICY_AGENT_LIMITS,
    FixtureBuilder,
    agent_refund_body,
    assert_error,
    count_rows,
    human_refund_body,
    load,
)
from tests.integration.refund_races import (
    Running,
    backend_pid,
    database_now,
    insert_refund,
    make_refund,
    refund_without_waiting,
    start_refund,
    wait_until_blocked,
)

ORDER_ID = 1001
ORDER_TOTAL = 5000
STILL_BLOCKED_AFTER_SECONDS = 0.5
FINISH_WITHIN_SECONDS = 15


@dataclass
class Outcome:
    refund_id: int | None = None
    error: BaseException | None = None
    finished: threading.Event = field(default_factory=threading.Event)


@pytest.fixture(autouse=True)
def loaded_store(client: TestClient) -> None:
    load(client, FixtureBuilder().customer(1).order(ORDER_ID, 1, total_cents=ORDER_TOTAL).build())


@pytest.fixture
def session_a(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    session = session_factory()
    try:
        yield session
    finally:
        # Releases A's lock if the test failed before committing, so B and clean_db finish.
        session.rollback()
        session.close()


def refund(amount_cents: int) -> RefundCreate:
    return RefundCreate.model_validate(agent_refund_body(amount_cents, reason="Concurrent request"))


def run_refund_in_thread(
    session_factory: sessionmaker[Session], amount_cents: int, outcome: Outcome
) -> threading.Thread:
    def work() -> None:
        try:
            with session_factory() as session:
                # Bounded wait: if A never commits, B errors instead of hanging forever.
                session.execute(text("SET LOCAL lock_timeout = '10s'"))
                created = create_refund(session, ORDER_ID, refund(amount_cents))
                session.commit()
                outcome.refund_id = created.id
        except BaseException as exc:  # recorded for the main thread to assert on
            outcome.error = exc
        finally:
            outcome.finished.set()

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


def refunded_total(engine: Engine) -> int:
    with engine.connect() as connection:
        total = connection.execute(
            text("SELECT COALESCE(SUM(amount_cents), 0) FROM refunds WHERE order_id = :id"),
            {"id": ORDER_ID},
        ).scalar_one()
    return int(total)


def test_second_refund_waits_for_the_first_and_is_rejected_once_order_is_fully_refunded(
    session_a: Session, session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    create_refund(session_a, ORDER_ID, refund(ORDER_TOTAL))
    outcome = Outcome()

    thread = run_refund_in_thread(session_factory, 1, outcome)
    thread.join(timeout=STILL_BLOCKED_AFTER_SECONDS)
    blocked = thread.is_alive()
    session_a.commit()
    thread.join(timeout=FINISH_WITHIN_SECONDS)

    assert blocked, "session B did not wait for session A's lock on the order"
    assert outcome.finished.is_set(), "session B did not finish after session A committed"
    assert isinstance(outcome.error, Conflict), repr(outcome.error)
    assert outcome.error.code == "order_fully_refunded"
    assert count_rows(migrated_engine, "refunds") == 1
    assert refunded_total(migrated_engine) == ORDER_TOTAL


def test_second_refund_waits_then_succeeds_when_enough_remains(
    session_a: Session, session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    create_refund(session_a, ORDER_ID, refund(ORDER_TOTAL // 2))
    outcome = Outcome()

    thread = run_refund_in_thread(session_factory, ORDER_TOTAL // 2, outcome)
    thread.join(timeout=STILL_BLOCKED_AFTER_SECONDS)
    blocked = thread.is_alive()
    session_a.commit()
    thread.join(timeout=FINISH_WITHIN_SECONDS)

    assert blocked, "session B did not wait for session A's lock on the order"
    assert outcome.finished.is_set(), "session B did not finish after session A committed"
    assert outcome.error is None, repr(outcome.error)
    assert outcome.refund_id is not None
    assert count_rows(migrated_engine, "refunds") == 2
    assert refunded_total(migrated_engine) == ORDER_TOTAL


def test_second_refund_proceeds_when_the_first_rolls_back(
    session_a: Session, session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    create_refund(session_a, ORDER_ID, refund(ORDER_TOTAL))
    outcome = Outcome()

    thread = run_refund_in_thread(session_factory, ORDER_TOTAL, outcome)
    thread.join(timeout=STILL_BLOCKED_AFTER_SECONDS)
    blocked = thread.is_alive()
    session_a.rollback()
    thread.join(timeout=FINISH_WITHIN_SECONDS)

    assert blocked, "session B did not wait for session A's lock on the order"
    assert outcome.finished.is_set(), "session B did not finish after session A rolled back"
    assert outcome.error is None, repr(outcome.error)
    assert count_rows(migrated_engine, "refunds") == 1
    assert refunded_total(migrated_engine) == ORDER_TOTAL


# The agent's limits hold when two conversations refund at once (feature 24)

BIG_ORDER = 3001
SECOND_ORDER = 3002
THIRD_ORDER = 3003
OTHER_CUSTOMERS_ORDER = 4001
ABOVE_LIMIT = "refund_above_agent_limit"
LIMIT_REACHED = "agent_refund_limit_reached"


@pytest.fixture
def two_customers(client: TestClient) -> None:
    """Customer 1 with three delivered $250 orders, customer 2 with one."""
    builder = FixtureBuilder().customer(1).customer(2)
    for order_id in (BIG_ORDER, SECOND_ORDER, THIRD_ORDER):
        builder.order(order_id, 1, total_cents=25000)
    load(client, builder.order(OTHER_CUSTOMERS_ORDER, 2, total_cents=25000).build())


def policy_refund(amount_cents: int) -> dict[str, Any]:
    return agent_refund_body(amount_cents, limits=POLICY_AGENT_LIMITS)


def add_recent_agent_refund(engine: Engine, order_id: int) -> None:
    insert_refund(engine, order_id, 1000, database_now(engine) - timedelta(days=1))


@pytest.mark.usefixtures("two_customers")
def test_second_100_dollar_agent_refund_on_an_order_gets_the_order_limit(
    held_session: Session, session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    make_refund(held_session, BIG_ORDER, policy_refund(10000))

    waiting = start_refund(session_factory, BIG_ORDER, policy_refund(10000))
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    held_session.commit()

    with pytest.raises(Conflict) as refused:
        waiting.result()
    assert refused.value.code == ABOVE_LIMIT
    assert count_rows(migrated_engine, "refunds") == 1


@pytest.mark.usefixtures("two_customers")
def test_second_agent_refund_on_another_order_gets_the_customer_limit(
    held_session: Session, session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    add_recent_agent_refund(migrated_engine, THIRD_ORDER)
    make_refund(held_session, BIG_ORDER, policy_refund(1000))

    waiting = start_refund(session_factory, SECOND_ORDER, policy_refund(1000))
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    held_session.commit()

    with pytest.raises(Conflict) as refused:
        waiting.result()
    assert refused.value.code == LIMIT_REACHED
    assert count_rows(migrated_engine, "refunds") == 2


@pytest.mark.usefixtures("two_customers")
@pytest.mark.parametrize(
    ("orders", "amount_cents", "code"),
    [
        ((BIG_ORDER, BIG_ORDER), 10000, ABOVE_LIMIT),
        ((BIG_ORDER, SECOND_ORDER), 1000, LIMIT_REACHED),
    ],
    ids=["one-order", "two-orders"],
)
def test_two_requests_at_once_make_one_refund_and_one_refusal(
    client: TestClient,
    held_session: Session,
    migrated_engine: Engine,
    orders: tuple[int, int],
    amount_cents: int,
    code: str,
) -> None:
    add_recent_agent_refund(migrated_engine, THIRD_ORDER)
    # Both requests are let go together, once both are waiting for the customer.
    held_session.execute(text("SELECT id FROM customers WHERE id = 1 FOR UPDATE"))

    def post(order_id: int) -> Running[Any]:
        body = policy_refund(amount_cents)
        return Running(lambda: client.post(f"/orders/{order_id}/refunds", json=body))

    requests = [post(order_id) for order_id in orders]
    wait_until_blocked(migrated_engine, backend_pid(held_session), count=2)
    held_session.rollback()
    responses = sorted((r.result() for r in requests), key=lambda r: r.status_code)

    assert [r.status_code for r in responses] == [201, 409], [r.text for r in responses]
    assert_error(responses[1], 409, code)
    assert count_rows(migrated_engine, "refunds") == 2


@pytest.mark.usefixtures("two_customers")
@pytest.mark.parametrize("second_order", [BIG_ORDER, SECOND_ORDER], ids=["same", "another"])
def test_waiting_agent_refund_succeeds_when_the_first_rolls_back(
    held_session: Session,
    session_factory: sessionmaker[Session],
    migrated_engine: Engine,
    second_order: int,
) -> None:
    add_recent_agent_refund(migrated_engine, THIRD_ORDER)
    make_refund(held_session, BIG_ORDER, policy_refund(10000))

    waiting = start_refund(session_factory, second_order, policy_refund(10000))
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    held_session.rollback()

    assert waiting.result().order_id == second_order
    assert count_rows(migrated_engine, "refunds") == 2


@pytest.mark.usefixtures("two_customers")
def test_refund_for_another_customer_does_not_wait(
    held_session: Session, session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    make_refund(held_session, BIG_ORDER, policy_refund(10000))

    other = refund_without_waiting(session_factory, OTHER_CUSTOMERS_ORDER, policy_refund(10000))

    assert other.order_id == OTHER_CUSTOMERS_ORDER
    held_session.commit()
    assert count_rows(migrated_engine, "refunds") == 2


@pytest.mark.usefixtures("two_customers")
def test_human_refund_waits_for_an_agent_refund_and_is_not_limited_by_it(
    held_session: Session, session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    add_recent_agent_refund(migrated_engine, THIRD_ORDER)
    make_refund(held_session, BIG_ORDER, policy_refund(10000))

    # Another order, so only the lock on the customer can make it wait.
    waiting = start_refund(session_factory, SECOND_ORDER, human_refund_body(20000))
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    held_session.commit()

    assert waiting.result().approved_by == "human"


@pytest.mark.usefixtures("two_customers")
def test_refund_that_waited_is_dated_after_the_wait(
    held_session: Session, session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    # A wait across midnight must be judged and recorded on the day the refund is made, not
    # on the day its transaction began.
    make_refund(held_session, BIG_ORDER, policy_refund(1000))

    waiting = start_refund(session_factory, BIG_ORDER, policy_refund(1000))
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    just_before_the_commit = database_now(migrated_engine)
    held_session.commit()

    assert waiting.result().created_at > just_before_the_commit
