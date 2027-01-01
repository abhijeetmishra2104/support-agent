"""Helpers for tests that run refunds against each other on real second connections.

A test holds one transaction open, starts the competing work in a thread, and waits until
Postgres itself says that work is blocked behind the held transaction. Nothing relies on a
sleep being long enough. Every wait has a limit, and every session sets a lock_timeout, so a
deadlock or a missing commit fails the test instead of hanging the suite.
"""

import threading
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from backend.models import Refund
from backend.schemas.refunds import RefundCreate
from backend.services.refunds import create_refund

WAIT_SECONDS = 10.0
POLL_SECONDS = 0.02


class Running[T]:
    """Work started in a thread, whose result or error the test reads later."""

    def __init__(self, work: Callable[[], T]) -> None:
        self._work = work
        self._values: list[T] = []
        self._error: BaseException | None = None
        # A daemon, so a thread that never finishes cannot keep the test run alive.
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._values.append(self._work())
        except BaseException as error:  # kept for the test's own thread to raise
            self._error = error

    def result(self) -> T:
        """What the work returned, or its error raised here."""
        self._thread.join(WAIT_SECONDS * 2)
        assert not self._thread.is_alive(), "the work did not finish"
        if self._error is not None:
            raise self._error
        return self._values[0]


def backend_pid(session: Session) -> int:
    return int(session.execute(text("SELECT pg_backend_pid()")).scalar_one())


def _blocked_behind(engine: Engine, holder_pid: int) -> set[int]:
    """Every backend waiting for `holder_pid`, directly or behind another that waits for it."""
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT pid, pg_blocking_pids(pid) FROM pg_stat_activity "
                "WHERE datname = current_database() AND wait_event_type = 'Lock'"
            )
        ).all()
    blocked: set[int] = set()
    while True:
        found = {pid for pid, blockers in rows if {holder_pid, *blocked} & set(blockers)}
        if found <= blocked:
            return blocked
        blocked |= found


def wait_until_blocked(engine: Engine, holder_pid: int, count: int = 1) -> set[int]:
    """Wait until `count` backends wait for `holder_pid`, and return their pids."""
    deadline = time.monotonic() + WAIT_SECONDS / 2
    while time.monotonic() < deadline:
        blocked = _blocked_behind(engine, holder_pid)
        if len(blocked) >= count:
            return blocked
        time.sleep(POLL_SECONDS)
    raise AssertionError(f"fewer than {count} backends ever waited for the held transaction")


def make_refund(session: Session, order_id: int, body: dict[str, Any]) -> Refund:
    """Create a refund in `session`, leaving its transaction open."""
    return create_refund(session, order_id, RefundCreate.model_validate(body))


def start_refund(
    session_factory: sessionmaker[Session], order_id: int, body: dict[str, Any]
) -> Running[Refund]:
    """Create and commit a refund on a connection of its own, in a thread."""

    def work() -> Refund:
        with session_factory() as session:
            session.execute(text(f"SET LOCAL lock_timeout = '{WAIT_SECONDS}s'"))
            refund = make_refund(session, order_id, body)
            session.commit()
            return refund

    return Running(work)


def refund_without_waiting(
    session_factory: sessionmaker[Session], order_id: int, body: dict[str, Any]
) -> Refund:
    """Create and commit a refund that is expected to meet no lock: a wait is an error."""
    with session_factory() as session:
        session.execute(text("SET LOCAL lock_timeout = '1s'"))
        refund = make_refund(session, order_id, body)
        session.commit()
        return refund


def insert_refund(
    engine: Engine,
    order_id: int,
    amount_cents: int,
    created_at: datetime,
    *,
    approved_by: str = "agent",
) -> None:
    """A refund made earlier, dated as the test needs, without going through any rule."""
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO refunds (order_id, amount_cents, reason, approved_by, created_at) "
                "VALUES (:order_id, :amount, 'Earlier refund', :approved_by, :created_at)"
            ),
            {
                "order_id": order_id,
                "amount": amount_cents,
                "approved_by": approved_by,
                "created_at": created_at,
            },
        )


def database_now(engine: Engine) -> datetime:
    with engine.connect() as connection:
        now: datetime = connection.execute(text("SELECT clock_timestamp()")).scalar_one()
    return now
