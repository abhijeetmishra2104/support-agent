"""Replace all store data with a fixture. Used by /admin/reset, /admin/load and the seed CLI.

Everything runs in the caller's transaction, so a failure leaves the old data in place.
Passwords become Argon2id hashes here; a plain password is never written anywhere.
"""

from typing import Any

from sqlalchemy import insert, text
from sqlalchemy.orm import Session

from backend.models import (
    Address,
    Base,
    Customer,
    Order,
    OrderItem,
    Refund,
    Staff,
    Ticket,
    TicketNote,
    TicketReply,
)
from backend.passwords import hash_password
from backend.schemas.admin import LoadResult
from backend.schemas.fixtures import FixtureCustomer, FixtureOrder, FixtureStaff, StoreFixture

# Parents before children, the order rows must be inserted in. Staff stands alone.
STORE_TABLES: tuple[str, ...] = (
    "customers",
    "addresses",
    "orders",
    "order_items",
    "refunds",
    "tickets",
    "ticket_replies",
    "ticket_notes",
    "staff",
)

MODELS: dict[str, type[Base]] = {
    "customers": Customer,
    "addresses": Address,
    "orders": Order,
    "order_items": OrderItem,
    "refunds": Refund,
    "tickets": Ticket,
    "ticket_replies": TicketReply,
    "ticket_notes": TicketNote,
    "staff": Staff,
}


# Ticket ids are references the agent keeps (unique in its own database), so a load never
# hands one out again. Every other table restarts deterministically after a load.
NEVER_REUSED_IDS: tuple[str, ...] = ("tickets",)


def load_fixture(session: Session, fixture: StoreFixture) -> LoadResult:
    # Rows, and with them the password hashes (tens of milliseconds each), are built before
    # any table is locked, so the store's routes are not held up while Argon2 runs.
    rows = _rows_by_table(fixture)
    used = _ids_used_so_far(session)
    _truncate_all(session)
    for table in STORE_TABLES:
        if rows[table]:
            session.execute(insert(MODELS[table]), rows[table])
    _reset_id_sequences(session, used)
    return LoadResult(**{table: len(rows[table]) for table in STORE_TABLES})


def _ids_used_so_far(session: Session) -> dict[str, int]:
    """The highest id each never-reused table's sequence has handed out or been moved past.

    Every store table is locked first: a concurrent insert takes its id from the sequence
    only after getting its own lock on the table, so no id can be handed out between this
    read and the TRUNCATE.
    """
    _lock_all(session)
    used: dict[str, int] = {}
    for table in NEVER_REUSED_IDS:
        sequence = session.execute(
            text(f"SELECT pg_get_serial_sequence('{table}', 'id')")
        ).scalar_one()
        # Postgres quotes the name it returns, so it is safe to place in the query.
        last_value, is_called = session.execute(
            text(f"SELECT last_value, is_called FROM {sequence}")
        ).one()
        # is_called false means last_value is the next id, not one already used: true
        # both for a sequence that never handed out an id and after setval(..., false).
        used[table] = last_value if is_called else last_value - 1
    return used


def _lock_all(session: Session) -> None:
    # One statement, in the TRUNCATE's order (parents first), the order a ticket creation
    # takes its locks in too. Locking tickets alone first would hold it while waiting for
    # customers, which a ticket creation holding customers and waiting for tickets would
    # turn into a deadlock.
    session.execute(text(f"LOCK TABLE {', '.join(STORE_TABLES)} IN ACCESS EXCLUSIVE MODE"))


def _truncate_all(session: Session) -> None:
    # RESTART IDENTITY puts every id sequence back to 1, so ids after a load never depend
    # on what was in the store before. _reset_id_sequences moves the never-reused ones on.
    session.execute(text(f"TRUNCATE {', '.join(STORE_TABLES)} RESTART IDENTITY CASCADE"))


def _reset_id_sequences(session: Session, used: dict[str, int]) -> None:
    # Rows were inserted with explicit ids, which do not advance the sequences. Point each
    # sequence just past the highest id so new rows continue from there, and for tables
    # whose ids are never reused, past every id handed out before the load too. Table names
    # come from the constants above, never from input.
    for table in STORE_TABLES:
        session.execute(
            text(
                f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                f"GREATEST(COALESCE(MAX(id), 0), :used) + 1, false) FROM {table}"
            ),
            {"used": used.get(table, 0)},
        )


def _rows_by_table(fixture: StoreFixture) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {
        table: [row.model_dump() for row in getattr(fixture, table)] for table in STORE_TABLES
    }
    rows["orders"] = [_order_row(order) for order in fixture.orders]
    rows["customers"] = [_customer_row(customer) for customer in fixture.customers]
    rows["staff"] = [_staff_row(member) for member in fixture.staff]
    return rows


def _customer_row(customer: FixtureCustomer) -> dict[str, Any]:
    # Every row carries password_hash, NULL included, so one multi-row INSERT fits them all.
    row = customer.model_dump(exclude={"password"})
    password = customer.password
    row["password_hash"] = hash_password(password.get_secret_value()) if password else None
    return row


def _staff_row(member: FixtureStaff) -> dict[str, Any]:
    row = member.model_dump(exclude={"password"})
    row["password_hash"] = hash_password(member.password.get_secret_value())
    return row


def _order_row(order: FixtureOrder) -> dict[str, Any]:
    """Flatten the nested shipping address into the order's snapshot columns."""
    row = order.model_dump(exclude={"shipping_address"})
    for field, value in order.shipping_address.model_dump().items():
        row[f"shipping_{field}"] = value
    return row
