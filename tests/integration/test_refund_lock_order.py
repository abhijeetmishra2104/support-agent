"""A refund's locks never form a circle with the rest of the store's (feature 24).

A refund locks its customer, then its order, and never touches `orders` before `customers`:
a fixture load locks whole tables in that order. Its row locks leave room for the share
locks that a new ticket's foreign keys take on the same two rows. pg_locks says which table
locks a waiting refund already holds.
"""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from backend.schemas.common import AddressIn
from backend.schemas.tickets import TicketCreate
from backend.services.orders import change_shipping_address
from backend.services.tickets import create_ticket
from tests.integration.factories import (
    FixtureBuilder,
    address_fields,
    agent_refund_body,
    count_rows,
    human_refund_body,
    load,
)
from tests.integration.refund_races import (
    WAIT_SECONDS,
    Running,
    backend_pid,
    make_refund,
    refund_without_waiting,
    start_refund,
    wait_until_blocked,
)

ORDER = 1001
CUSTOMER = 1
# psycopg prepares a statement after 5 uses and Postgres may fix its plan after 5 more. A
# fixed plan takes its table locks by another path, so that one is checked as well.
RUNS_TO_PREPARE = 12


def store_data() -> dict[str, Any]:
    return (
        FixtureBuilder()
        .customer(CUSTOMER)
        .order(ORDER, CUSTOMER, status="placed", total_cents=50000)
        .build()
    )


@pytest.fixture(autouse=True)
def loaded_store(client: TestClient) -> None:
    load(client, store_data())


def small_refund(approved_by: str) -> dict[str, Any]:
    return agent_refund_body(100) if approved_by == "agent" else human_refund_body(100)


# Table locks: customers before orders


@contextmanager
def refund_connection(engine: Engine, *, prepared: bool) -> Iterator[Session]:
    """A session that keeps one connection, whose refund statements are already prepared
    when asked for."""
    with engine.connect() as connection, Session(bind=connection) as session:
        if prepared:
            for _ in range(RUNS_TO_PREPARE):
                make_refund(session, ORDER, agent_refund_body(1))
                # Committed, because psycopg forgets its prepared statements on a rollback.
                session.commit()
            count = session.execute(
                text(
                    "SELECT count(*) FROM pg_prepared_statements "
                    "WHERE statement LIKE '%customers%FOR %UPDATE%'"
                )
            ).scalar_one()
            assert count > 0, "the statement that locks the customer was never prepared"
        session.execute(text(f"SET LOCAL lock_timeout = '{WAIT_SECONDS}s'"))
        yield session


def table_locks(engine: Engine, pid: int) -> set[str]:
    """The store tables the backend already holds a lock on."""
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT relation::regclass::text FROM pg_locks WHERE pid = :pid AND granted "
                "AND relation IN ('customers'::regclass, 'orders'::regclass, 'refunds'::regclass)"
            ),
            {"pid": pid},
        ).scalars()
        return set(rows)


def locks_while_waiting_for(
    table: str, held: Session, engine: Engine, *, prepared: bool
) -> set[str]:
    """What a refund holds while another transaction keeps `table` to itself."""
    with refund_connection(engine, prepared=prepared) as session:
        pid = backend_pid(session)
        held.execute(text(f"LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE"))

        def work() -> None:
            make_refund(session, ORDER, agent_refund_body(100))
            session.commit()

        refund = Running(work)
        try:
            assert wait_until_blocked(engine, backend_pid(held)) == {pid}
            return table_locks(engine, pid)
        finally:
            # Always let the refund end, before its connection goes back to the pool.
            held.rollback()
            refund.result()


@pytest.mark.parametrize("prepared", [False, True], ids=["fresh", "prepared"])
def test_refund_waiting_for_customers_holds_no_lock_on_orders(
    held_session: Session, migrated_engine: Engine, prepared: bool
) -> None:
    held = locks_while_waiting_for("customers", held_session, migrated_engine, prepared=prepared)

    assert held == set()


@pytest.mark.parametrize("prepared", [False, True], ids=["fresh", "prepared"])
def test_refund_waiting_for_orders_already_holds_customers(
    held_session: Session, migrated_engine: Engine, prepared: bool
) -> None:
    held = locks_while_waiting_for("orders", held_session, migrated_engine, prepared=prepared)

    assert held == {"customers"}


# Row locks: the customer before the order


def row_is_free(session_factory: sessionmaker[Session], table: str, row_id: int) -> bool:
    with session_factory() as session:
        try:
            session.execute(
                text(f"SELECT id FROM {table} WHERE id = :id FOR NO KEY UPDATE NOWAIT"),
                {"id": row_id},
            )
        except OperationalError as error:
            # 55P03: another transaction holds the row.
            if getattr(error.orig, "sqlstate", None) != "55P03":
                raise
            return False
        return True


@pytest.mark.parametrize("approved_by", ["agent", "human"])
def test_refund_waiting_for_the_customer_has_not_locked_the_order(
    held_session: Session,
    session_factory: sessionmaker[Session],
    migrated_engine: Engine,
    approved_by: str,
) -> None:
    held_session.execute(
        text("SELECT id FROM customers WHERE id = :id FOR NO KEY UPDATE"), {"id": CUSTOMER}
    )

    refund = start_refund(session_factory, ORDER, small_refund(approved_by))
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    order_is_free = row_is_free(session_factory, "orders", ORDER)
    held_session.rollback()

    assert order_is_free
    refund.result()


@pytest.mark.parametrize("approved_by", ["agent", "human"])
def test_refund_waiting_for_the_order_has_locked_the_customer(
    held_session: Session,
    session_factory: sessionmaker[Session],
    migrated_engine: Engine,
    approved_by: str,
) -> None:
    held_session.execute(
        text("SELECT id FROM orders WHERE id = :id FOR NO KEY UPDATE"), {"id": ORDER}
    )

    refund = start_refund(session_factory, ORDER, small_refund(approved_by))
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    customer_is_free = row_is_free(session_factory, "customers", CUSTOMER)
    held_session.rollback()

    assert not customer_is_free
    refund.result()


# Tickets for the same customer and order


def open_ticket(session: Session) -> int:
    ticket = create_ticket(
        session,
        TicketCreate.model_validate(
            {
                "customer_id": CUSTOMER,
                "order_id": ORDER,
                "reason": "customer_request",
                "summary": "Wants a person.",
            }
        ),
    )
    return ticket.id


@pytest.mark.parametrize("approved_by", ["agent", "human"])
def test_ticket_does_not_wait_for_an_uncommitted_refund(
    held_session: Session,
    session_factory: sessionmaker[Session],
    migrated_engine: Engine,
    approved_by: str,
) -> None:
    make_refund(held_session, ORDER, small_refund(approved_by))

    with session_factory() as session:
        session.execute(text("SET LOCAL lock_timeout = '1s'"))
        open_ticket(session)
        session.commit()

    held_session.commit()
    assert count_rows(migrated_engine, "tickets") == 1
    assert count_rows(migrated_engine, "refunds") == 1


@pytest.mark.parametrize("approved_by", ["agent", "human"])
def test_refund_does_not_wait_for_an_uncommitted_ticket(
    held_session: Session,
    session_factory: sessionmaker[Session],
    migrated_engine: Engine,
    approved_by: str,
) -> None:
    open_ticket(held_session)

    refund_without_waiting(session_factory, ORDER, small_refund(approved_by))

    held_session.commit()
    assert count_rows(migrated_engine, "tickets") == 1
    assert count_rows(migrated_engine, "refunds") == 1


# Address changes still take turns with refunds on the same order


def test_address_change_waits_for_an_uncommitted_refund(
    held_session: Session, session_factory: sessionmaker[Session], migrated_engine: Engine
) -> None:
    make_refund(held_session, ORDER, agent_refund_body(100))
    new_address = AddressIn(**address_fields(line1="9 New Road"))

    def change() -> str:
        with session_factory() as session:
            session.execute(text(f"SET LOCAL lock_timeout = '{WAIT_SECONDS}s'"))
            order = change_shipping_address(session, ORDER, new_address)
            session.commit()
            return order.shipping_address.line1

    changed = Running(change)
    wait_until_blocked(migrated_engine, backend_pid(held_session))
    held_session.commit()

    assert changed.result() == "9 New Road"


# Fixture loads


def test_load_that_starts_while_a_refund_is_between_its_locks_waits_for_it(
    client: TestClient,
    held_session: Session,
    session_factory: sessionmaker[Session],
    migrated_engine: Engine,
) -> None:
    # The refund has its customer and waits for its order, which is where a load that had
    # already locked one of the two tables would close a circle.
    held_session.execute(
        text("SELECT id FROM orders WHERE id = :id FOR NO KEY UPDATE"), {"id": ORDER}
    )
    refund = start_refund(session_factory, ORDER, agent_refund_body(100))
    (refund_pid,) = wait_until_blocked(migrated_engine, backend_pid(held_session))

    loading = Running(lambda: client.post("/admin/load", json=store_data()))
    wait_until_blocked(migrated_engine, refund_pid)
    held_session.rollback()

    assert refund.result().order_id == ORDER
    response = loading.result()
    assert response.status_code == 200, response.text
    # The load came last, so its data, which has no refunds, is what is left.
    assert count_rows(migrated_engine, "refunds") == 0


RACE_ROUNDS = 15


def test_refunds_tickets_and_loads_at_once_end_without_a_deadlock(client: TestClient) -> None:
    ticket = {"customer_id": CUSTOMER, "order_id": ORDER, "reason": "r", "summary": "s"}

    def refund() -> Any:
        return client.post(f"/orders/{ORDER}/refunds", json=agent_refund_body(100))

    work: list[Callable[[], Any]] = [
        refund,
        refund,
        lambda: client.post("/tickets", json=ticket),
        lambda: client.post("/tickets", json=ticket),
        lambda: client.post("/admin/load", json=store_data()),
    ]

    for _ in range(RACE_ROUNDS):
        start = threading.Barrier(len(work))

        def after_the_start(
            request: Callable[[], Any], start: threading.Barrier = start
        ) -> Callable[[], Any]:
            def run() -> Any:
                start.wait(WAIT_SECONDS)
                return request()

            return run

        # A deadlock surfaces here: the client re-raises what the store could not answer.
        responses = [r.result() for r in [Running(after_the_start(w)) for w in work]]

        statuses = [response.status_code for response in responses]
        assert statuses == [201, 201, 201, 201, 200], [r.text for r in responses]
