"""Replace all store data with a fixture. Used by /admin/reset, /admin/load and the seed CLI.

Everything runs in the caller's transaction, so a failure leaves the old data in place.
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
    Ticket,
    TicketNote,
    TicketReply,
)
from backend.schemas.admin import LoadResult
from backend.schemas.fixtures import FixtureOrder, StoreFixture

# Parents before children, the order rows must be inserted in.
STORE_TABLES: tuple[str, ...] = (
    "customers",
    "addresses",
    "orders",
    "order_items",
    "refunds",
    "tickets",
    "ticket_replies",
    "ticket_notes",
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
}


def load_fixture(session: Session, fixture: StoreFixture) -> LoadResult:
    _truncate_all(session)
    rows = _rows_by_table(fixture)
    for table in STORE_TABLES:
        if rows[table]:
            session.execute(insert(MODELS[table]), rows[table])
    _reset_id_sequences(session)
    return LoadResult(**{table: len(rows[table]) for table in STORE_TABLES})


def _truncate_all(session: Session) -> None:
    # RESTART IDENTITY puts every id sequence back to 1, so ids after a load never depend
    # on what was in the store before.
    session.execute(text(f"TRUNCATE {', '.join(STORE_TABLES)} RESTART IDENTITY CASCADE"))


def _reset_id_sequences(session: Session) -> None:
    # Rows were inserted with explicit ids, which do not advance the sequences. Point each
    # sequence just past the highest id so new rows continue from there. Table names come
    # from the constant above, never from input.
    for table in STORE_TABLES:
        session.execute(
            text(
                f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                f"COALESCE(MAX(id), 0) + 1, false) FROM {table}"
            )
        )


def _rows_by_table(fixture: StoreFixture) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {
        table: [row.model_dump() for row in getattr(fixture, table)] for table in STORE_TABLES
    }
    rows["orders"] = [_order_row(order) for order in fixture.orders]
    return rows


def _order_row(order: FixtureOrder) -> dict[str, Any]:
    """Flatten the nested shipping address into the order's snapshot columns."""
    row = order.model_dump(exclude={"shipping_address"})
    for field, value in order.shipping_address.model_dump().items():
        row[f"shipping_{field}"] = value
    return row
