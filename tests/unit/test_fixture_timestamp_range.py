"""`StoreFixture` rejects timestamps that leave years 1 to 9999 once converted to UTC.

Python and Postgres both stop at year 9999 and start at year 1. A timestamp such as
`9999-12-31T23:59:59-05:00` is written inside that range but is in year 10000 in UTC, so
it must be a 422 at validation and never reach the database or a UTC conversion.

Each rejected value is paired with an accepted one at the same edge, written in UTC, put
in the same place. The rows around the field are arranged so the field under test stays
in a valid order with the other timestamps on its row: on the late edge it is the latest,
on the early edge the earliest. A rejection can then only come from the range rule.
"""

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from backend.schemas.fixtures import StoreFixture
from tests.integration.factories import FixtureBuilder

LATEST_IN_RANGE = "9999-12-31T23:59:59Z"
LATEST_OUT_OF_RANGE = "9999-12-31T23:59:59-05:00"  # 10000-01-01T04:59:59Z
EARLIEST_IN_RANGE = "0001-01-01T00:00:00Z"
EARLIEST_OUT_OF_RANGE = "0001-01-01T00:00:00+05:00"  # 0000-12-31T19:00:00Z

LATE = "late"
EARLY = "early"
IN_RANGE = {LATE: LATEST_IN_RANGE, EARLY: EARLIEST_IN_RANGE}
OUT_OF_RANGE = {LATE: LATEST_OUT_OF_RANGE, EARLY: EARLIEST_OUT_OF_RANGE}

SUBJECT_ORDER = 1002
OPEN_TICKET = 2


def base_fixture() -> dict[str, Any]:
    """One row of every kind, plus an order and an open ticket that the tests change."""
    return (
        FixtureBuilder()
        .customer(1)
        .order(1001, 1, status="delivered", total_cents=5000)
        .order(SUBJECT_ORDER, 1, status="placed", total_cents=3000)
        .refund(1, 1001, 1000)
        .ticket(1, 1, order_id=1001, status="closed")
        .ticket(OPEN_TICKET, 1, status="open")
        .reply(1, 1, "A reply")
        .build()
    )


def _subject_order(data: dict[str, Any], status: str) -> dict[str, Any]:
    order: dict[str, Any] = next(o for o in data["orders"] if o["id"] == SUBJECT_ORDER)
    order["status"] = status
    return order


def _ticket(data: dict[str, Any], ticket_id: int) -> dict[str, Any]:
    ticket: dict[str, Any] = next(t for t in data["tickets"] if t["id"] == ticket_id)
    return ticket


# Each setter puts `value` into one kind of timestamp field. `edge` says which end of the
# range `value` sits at, so the other timestamps on the row can keep a valid order.
Setter = Callable[[dict[str, Any], str, str], None]


def customer_created_at(data: dict[str, Any], value: str, edge: str) -> None:
    data["customers"][0]["created_at"] = value


def order_placed_at(data: dict[str, Any], value: str, edge: str) -> None:
    _subject_order(data, "placed")["placed_at"] = value


def order_shipped_at(data: dict[str, Any], value: str, edge: str) -> None:
    order = _subject_order(data, "shipped")
    if edge == EARLY:
        order["placed_at"] = value
    order["shipped_at"] = value


def order_delivered_at(data: dict[str, Any], value: str, edge: str) -> None:
    order = _subject_order(data, "delivered")
    if edge == EARLY:
        order["placed_at"] = value
        order["shipped_at"] = value
    else:
        order["shipped_at"] = order["placed_at"]
    order["delivered_at"] = value


def refund_created_at(data: dict[str, Any], value: str, edge: str) -> None:
    data["refunds"][0]["created_at"] = value


def ticket_created_at(data: dict[str, Any], value: str, edge: str) -> None:
    ticket = _ticket(data, OPEN_TICKET)
    ticket["created_at"] = value
    if edge == LATE:
        ticket["updated_at"] = value


def ticket_updated_at(data: dict[str, Any], value: str, edge: str) -> None:
    ticket = _ticket(data, OPEN_TICKET)
    if edge == EARLY:
        ticket["created_at"] = value
    ticket["updated_at"] = value


def ticket_closed_at(data: dict[str, Any], value: str, edge: str) -> None:
    ticket = _ticket(data, 1)
    if edge == EARLY:
        ticket["created_at"] = value
    else:
        ticket["updated_at"] = value
    ticket["closed_at"] = value


def reply_created_at(data: dict[str, Any], value: str, edge: str) -> None:
    data["ticket_replies"][0]["created_at"] = value


SETTERS: list[Setter] = [
    customer_created_at,
    order_placed_at,
    order_shipped_at,
    order_delivered_at,
    refund_created_at,
    ticket_created_at,
    ticket_updated_at,
    ticket_closed_at,
    reply_created_at,
]
FIELD_KINDS = [pytest.param(setter, id=setter.__name__) for setter in SETTERS]
EDGES = [pytest.param(LATE, id=LATE), pytest.param(EARLY, id=EARLY)]


def fixture_with(put: Setter, value: str, edge: str) -> dict[str, Any]:
    data = base_fixture()
    put(data, value, edge)
    return data


def test_base_fixture_is_valid() -> None:
    StoreFixture.model_validate(base_fixture())


@pytest.mark.parametrize("edge", EDGES)
@pytest.mark.parametrize("put", FIELD_KINDS)
def test_timestamp_at_the_edge_of_years_1_to_9999_in_utc_is_accepted(
    put: Setter, edge: str
) -> None:
    StoreFixture.model_validate(fixture_with(put, IN_RANGE[edge], edge))


@pytest.mark.parametrize("edge", EDGES)
@pytest.mark.parametrize("put", FIELD_KINDS)
def test_timestamp_outside_years_1_to_9999_once_in_utc_is_rejected(put: Setter, edge: str) -> None:
    data = fixture_with(put, OUT_OF_RANGE[edge], edge)

    with pytest.raises(ValidationError):
        StoreFixture.model_validate(data)
