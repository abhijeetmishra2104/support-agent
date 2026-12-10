"""Two refunds racing on one order cannot together exceed what was paid (AC4).

Session A creates a refund and holds its transaction open; a second thread runs session B
against the same order. B must wait for A's row lock, then see A's committed refund.
The main thread never waits on a lock itself: it only joins B's thread with a timeout,
and B sets a lock_timeout so a missing commit cannot hang the suite.
"""

import threading
from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from backend.errors import Conflict
from backend.schemas.refunds import RefundCreate
from backend.services.refunds import create_refund
from tests.integration.factories import FixtureBuilder, count_rows, load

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
    return RefundCreate(amount_cents=amount_cents, reason="Concurrent request", approved_by="agent")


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
