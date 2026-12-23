"""`StoreFixture` rejects inconsistent data before anything is written (AC6).

Each negative test changes one thing in an otherwise valid fixture, and the matching
positive test proves the base fixture and the added row are valid on their own, so a
rejection can only come from the rule under test.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from backend.schemas.fixtures import StoreFixture
from tests.integration.factories import (
    FIXTURE_KEYS,
    FixtureBuilder,
    address_fields,
    days_before_base,
    handoff_summary,
)

PLACED = days_before_base(10)
SHIPPED = days_before_base(8)
DELIVERED = days_before_base(5)
NAIVE = "2025-01-01T10:00:00"
FRESH_IDS: dict[str, int] = {
    "customers": 3,
    "addresses": 3,
    "orders": 1005,
    "order_items": 50,
    "refunds": 2,
    "tickets": 3,
    "ticket_replies": 2,
    "ticket_notes": 2,
    "staff": 2,
}
EXISTING_IDS: dict[str, int] = {
    "customers": 1,
    "addresses": 1,
    "orders": 1001,
    "order_items": 1,
    "refunds": 1,
    "tickets": 1,
    "ticket_replies": 1,
    "ticket_notes": 1,
    "staff": 1,
}


def valid_fixture() -> dict[str, Any]:
    return (
        FixtureBuilder()
        .customer(1)
        .customer(2)
        .order(1001, 1, status="delivered", total_cents=5000)
        .order(1002, 2, status="placed", total_cents=3000)
        .order(1003, 1, status="shipped", total_cents=4000)
        .order(1004, 1, status="cancelled", total_cents=2500)
        .refund(1, 1001, 2000)
        .ticket(1, 1, order_id=1001)
        .ticket(2, 2, status="closed")
        .reply(1, 1, "We are looking into it.")
        .note(1, 1, "Escalated again (model_requested): customer_asked")
        .staff(1, password="staff-pass-123")
        .build()
    )


def extra_row(table: str, row_id: int) -> dict[str, Any]:
    """A row that is valid when added to `valid_fixture()` under a fresh id."""
    rows: dict[str, dict[str, Any]] = {
        "customers": {
            "id": row_id,
            "name": "Extra Customer",
            "email": "extra@example.com",
            "created_at": PLACED,
        },
        "addresses": {"id": row_id, "customer_id": 1, **address_fields()},
        "orders": {
            "id": row_id,
            "customer_id": 1,
            "status": "placed",
            "placed_at": PLACED,
            "shipped_at": None,
            "delivered_at": None,
            "shipping_address": address_fields(),
        },
        "order_items": {
            "id": row_id,
            "order_id": 1002,
            "sku": "SKU-EXTRA",
            "name": "Extra item",
            "quantity": 1,
            "unit_price_cents": 100,
        },
        "refunds": {
            "id": row_id,
            "order_id": 1001,
            "amount_cents": 1,
            "reason": "Late delivery",
            "approved_by": "agent",
            "created_at": DELIVERED,
        },
        "tickets": {
            "id": row_id,
            "customer_id": 1,
            "order_id": None,
            "status": "open",
            "reason": "customer_asked_for_human",
            "summary": "Wants to talk to a person.",
            "transcript": [],
            "created_at": DELIVERED,
            "updated_at": DELIVERED,
            "closed_at": None,
        },
        "ticket_replies": {
            "id": row_id,
            "ticket_id": 1,
            "body": "Following up.",
            "created_at": DELIVERED,
        },
        "ticket_notes": {
            "id": row_id,
            "ticket_id": 1,
            "body": "Escalated again (round_limit): round_limit",
            "created_at": DELIVERED,
        },
        "staff": {
            "id": row_id,
            "name": "Extra Staff",
            "email": "extra-staff@example.com",
            "password": "extra-staff-pass",
            "created_at": PLACED,
        },
    }
    return rows[table]


def add_row(data: dict[str, Any], table: str, row: dict[str, Any]) -> None:
    data.setdefault(table, []).append(row)
    if table == "orders":
        # An order needs an item; give it one with an id no other row uses.
        item = extra_row("order_items", 900)
        item["order_id"] = row["id"]
        data["order_items"].append(item)


def accepted(data: dict[str, Any]) -> StoreFixture:
    return StoreFixture.model_validate(data)


def assert_rejected(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        StoreFixture.model_validate(data)


def order_with_dates(
    status: str, placed: str | None, shipped: str | None, delivered: str | None
) -> dict[str, Any]:
    data = valid_fixture()
    row = extra_row("orders", FRESH_IDS["orders"])
    row.update(status=status, placed_at=placed, shipped_at=shipped, delivered_at=delivered)
    add_row(data, "orders", row)
    return data


def test_valid_fixture_is_accepted() -> None:
    fixture = accepted(valid_fixture())

    assert len(fixture.customers) == 2
    assert len(fixture.orders) == 4


def test_empty_fixture_is_accepted_with_every_table_empty() -> None:
    dumped = accepted({}).model_dump()

    assert dumped == {key: [] for key in FIXTURE_KEYS}


def test_fixture_round_trips_through_json() -> None:
    # Passwords are write-only (feature 12): a JSON dump masks them, so they cannot come
    # back from one. test_fixture_passwords covers that; the rest must round-trip.
    data = valid_fixture()
    del data["staff"]

    dumped = accepted(data).model_dump(mode="json")

    assert accepted(dumped).model_dump() == accepted(data).model_dump()


@pytest.mark.parametrize("table", FIXTURE_KEYS)
def test_extra_row_with_fresh_id_is_accepted(table: str) -> None:
    data = valid_fixture()
    add_row(data, table, extra_row(table, FRESH_IDS[table]))

    accepted(data)


def test_unknown_top_level_key_is_rejected() -> None:
    data = valid_fixture()
    data["products"] = []

    assert_rejected(data)


@pytest.mark.parametrize(
    ("table", "field", "value"),
    [
        ("customers", "is_vip", True),
        ("orders", "total_cents", 5000),
        ("order_items", "discount_cents", 10),
        ("refunds", "customer_id", 1),
        ("tickets", "priority", "high"),
    ],
)
def test_unknown_field_in_a_row_is_rejected(table: str, field: str, value: Any) -> None:
    data = valid_fixture()
    data[table][0][field] = value

    assert_rejected(data)


def test_missing_required_field_is_rejected() -> None:
    data = valid_fixture()
    del data["customers"][0]["email"]

    assert_rejected(data)


@pytest.mark.parametrize("table", FIXTURE_KEYS)
def test_repeated_id_within_a_table_is_rejected(table: str) -> None:
    data = valid_fixture()
    add_row(data, table, extra_row(table, EXISTING_IDS[table]))

    assert_rejected(data)


@pytest.mark.parametrize("bad_id", [0, -1])
@pytest.mark.parametrize("table", FIXTURE_KEYS)
def test_id_below_1_is_rejected(table: str, bad_id: int) -> None:
    data = valid_fixture()
    add_row(data, table, extra_row(table, bad_id))

    assert_rejected(data)


def test_repeated_email_is_rejected() -> None:
    data = valid_fixture()
    customer = extra_row("customers", FRESH_IDS["customers"])
    customer["email"] = data["customers"][0]["email"]
    add_row(data, "customers", customer)

    assert_rejected(data)


@pytest.mark.parametrize(
    ("table", "field", "missing_id"),
    [
        ("addresses", "customer_id", 99),
        ("orders", "customer_id", 99),
        ("order_items", "order_id", 9999),
        ("refunds", "order_id", 9999),
        ("tickets", "customer_id", 99),
        ("tickets", "order_id", 9999),
        ("ticket_replies", "ticket_id", 99),
        ("ticket_notes", "ticket_id", 99),
    ],
)
def test_unresolved_reference_is_rejected(table: str, field: str, missing_id: int) -> None:
    data = valid_fixture()
    row = extra_row(table, FRESH_IDS[table])
    row[field] = missing_id
    add_row(data, table, row)

    assert_rejected(data)


def test_ticket_for_another_customers_order_is_rejected() -> None:
    data = valid_fixture()
    ticket = extra_row("tickets", FRESH_IDS["tickets"])
    ticket.update(customer_id=2, order_id=1001)
    add_row(data, "tickets", ticket)

    assert_rejected(data)


def test_ticket_for_the_customers_own_order_is_accepted() -> None:
    data = valid_fixture()
    ticket = extra_row("tickets", FRESH_IDS["tickets"])
    ticket.update(customer_id=2, order_id=1002)
    add_row(data, "tickets", ticket)

    accepted(data)


def test_order_with_no_items_is_rejected() -> None:
    data = valid_fixture()
    data["orders"].append(extra_row("orders", FRESH_IDS["orders"]))

    assert_rejected(data)


@pytest.mark.parametrize(
    ("status", "placed", "shipped", "delivered"),
    [
        ("placed", PLACED, None, None),
        ("shipped", PLACED, SHIPPED, None),
        ("delivered", PLACED, SHIPPED, DELIVERED),
        ("delivered", PLACED, PLACED, PLACED),
        ("cancelled", PLACED, None, None),
    ],
)
def test_order_dates_that_match_the_status_are_accepted(
    status: str, placed: str, shipped: str | None, delivered: str | None
) -> None:
    accepted(order_with_dates(status, placed, shipped, delivered))


@pytest.mark.parametrize(
    ("status", "placed", "shipped", "delivered"),
    [
        ("placed", PLACED, SHIPPED, None),
        ("placed", PLACED, None, DELIVERED),
        ("shipped", PLACED, None, None),
        ("shipped", PLACED, SHIPPED, DELIVERED),
        ("delivered", PLACED, None, DELIVERED),
        ("delivered", PLACED, SHIPPED, None),
        ("delivered", PLACED, DELIVERED, SHIPPED),
        ("delivered", SHIPPED, PLACED, DELIVERED),
        ("cancelled", PLACED, SHIPPED, None),
        ("cancelled", PLACED, None, DELIVERED),
    ],
)
def test_order_dates_that_disagree_with_the_status_are_rejected(
    status: str, placed: str, shipped: str | None, delivered: str | None
) -> None:
    assert_rejected(order_with_dates(status, placed, shipped, delivered))


def test_unknown_order_status_is_rejected() -> None:
    assert_rejected(order_with_dates("lost", PLACED, None, None))


def test_refunds_summing_to_exactly_the_order_total_are_accepted() -> None:
    data = valid_fixture()
    refund = extra_row("refunds", FRESH_IDS["refunds"])
    refund["amount_cents"] = 3000  # 2000 already refunded on a 5000 order
    add_row(data, "refunds", refund)

    accepted(data)


def test_refunds_summing_one_cent_above_the_order_total_are_rejected() -> None:
    data = valid_fixture()
    refund = extra_row("refunds", FRESH_IDS["refunds"])
    refund["amount_cents"] = 3001
    add_row(data, "refunds", refund)

    assert_rejected(data)


def test_closed_ticket_without_closed_at_is_rejected() -> None:
    data = valid_fixture()
    ticket = extra_row("tickets", FRESH_IDS["tickets"])
    ticket["status"] = "closed"
    add_row(data, "tickets", ticket)

    assert_rejected(data)


def test_open_ticket_with_closed_at_is_rejected() -> None:
    data = valid_fixture()
    ticket = extra_row("tickets", FRESH_IDS["tickets"])
    ticket["closed_at"] = DELIVERED
    add_row(data, "tickets", ticket)

    assert_rejected(data)


def test_unknown_ticket_status_is_rejected() -> None:
    data = valid_fixture()
    ticket = extra_row("tickets", FRESH_IDS["tickets"])
    ticket["status"] = "pending"
    add_row(data, "tickets", ticket)

    assert_rejected(data)


@pytest.mark.parametrize(
    ("table", "field"),
    [
        ("customers", "created_at"),
        ("orders", "placed_at"),
        ("refunds", "created_at"),
        ("tickets", "created_at"),
        ("ticket_replies", "created_at"),
        ("ticket_notes", "created_at"),
    ],
)
def test_naive_timestamp_is_rejected(table: str, field: str) -> None:
    data = valid_fixture()
    data[table][0][field] = NAIVE

    assert_rejected(data)


def test_unknown_refund_approver_is_rejected() -> None:
    data = valid_fixture()
    data["refunds"][0]["approved_by"] = "manager"

    assert_rejected(data)


# The rules below mirror the database CHECK constraints. Without them a bad fixture would
# reach Postgres and fail as a 500 instead of a 422.
@pytest.mark.parametrize("quantity", [0, -1])
def test_non_positive_item_quantity_is_rejected(quantity: int) -> None:
    data = valid_fixture()
    data["order_items"][0]["quantity"] = quantity

    assert_rejected(data)


def test_negative_unit_price_is_rejected() -> None:
    data = valid_fixture()
    data["order_items"][0]["unit_price_cents"] = -1

    assert_rejected(data)


@pytest.mark.parametrize("amount", [0, -100])
def test_non_positive_refund_amount_is_rejected(amount: int) -> None:
    data = valid_fixture()
    data["refunds"][0]["amount_cents"] = amount

    assert_rejected(data)


# The structured handoff summary on a fixture ticket (feature 05)


def test_ticket_with_a_valid_handoff_is_accepted() -> None:
    data = valid_fixture()
    data["tickets"][0]["handoff"] = handoff_summary()

    fixture = accepted(data)

    dumped = fixture.model_dump(mode="json")
    assert dumped["tickets"][0]["handoff"] == handoff_summary()


def test_ticket_without_a_handoff_has_none() -> None:
    fixture = accepted(valid_fixture())

    assert fixture.model_dump()["tickets"][0]["handoff"] is None


@pytest.mark.parametrize(
    "handoff",
    [
        handoff_summary(priority="high"),
        {k: v for k, v in handoff_summary().items() if k != "next_step"},
        handoff_summary(trigger="customer_asked"),
        handoff_summary(customer_goal="x" * 301),
        handoff_summary(checked=handoff_summary()["checked"] * 11),
        "a plain string",
    ],
    ids=["extra-key", "missing-field", "unknown-trigger", "goal-301", "eleven-checked", "string"],
)
def test_ticket_with_an_invalid_handoff_is_rejected(handoff: Any) -> None:
    data = valid_fixture()
    data["tickets"][0]["handoff"] = handoff

    assert_rejected(data)


def test_notes_on_another_tickets_id_are_accepted() -> None:
    data = valid_fixture()
    note = extra_row("ticket_notes", FRESH_IDS["ticket_notes"])
    note["ticket_id"] = 2  # the closed ticket: loading history, not adding a note
    add_row(data, "ticket_notes", note)

    accepted(data)


@pytest.mark.parametrize("body", ["", "x" * 5001])
def test_note_with_a_body_outside_1_to_5000_characters_is_rejected(body: str) -> None:
    data = valid_fixture()
    data["ticket_notes"][0]["body"] = body

    assert_rejected(data)
