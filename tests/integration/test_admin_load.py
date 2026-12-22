"""`POST /admin/load` replaces all data; reads then return exactly the fixture (AC6)."""

import re
from collections.abc import Callable
from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from backend.seed.generate import build_seed_fixture
from tests.integration.factories import (
    FIXTURE_KEYS,
    STORE_TABLES,
    FixtureBuilder,
    address_fields,
    assert_error,
    count_rows,
    handoff_summary,
    load,
    normalise_times,
    parse_time,
    row,
)


def rich_fixture() -> dict[str, Any]:
    """Every table, every order status, several items, partial and full refunds."""
    return (
        FixtureBuilder()
        .customer(1, name="Ada Lovelace", email="ada@example.com")
        .address(7, 1, line1="2 Work Avenue", line2="Floor 3", city="Chicago")
        .customer(2, name="Ben Okafor", email="ben@example.com")
        .customer(3, name="Cleo Quiet", email="cleo@example.com", with_address=False)
        .order(
            1001,
            1,
            items=[(2, 1250), (1, 999)],
            placed_days_ago=20,
            shipping_address=address_fields(line1="9 Gift Lane", line2="c/o Mum", country="GB"),
        )
        .order(1002, 1, status="placed", total_cents=3000, placed_days_ago=1)
        .order(1003, 1, status="shipped", total_cents=12000, placed_days_ago=3)
        .order(1004, 2, status="cancelled", items=[(3, 700)], placed_days_ago=8)
        .order(1005, 2, total_cents=8000, placed_days_ago=15)
        .refund(3, 1001, 500, created_days_ago=10)
        .refund(5, 1005, 2000, approved_by="human", created_days_ago=9)
        .refund(7, 1005, 6000, created_days_ago=4)
        .ticket(
            4,
            1,
            order_id=1001,
            transcript=[{"role": "customer", "content": "Where is it?", "meta": {"n": 1}}],
            handoff=handoff_summary(),
            created_days_ago=6,
        )
        .ticket(5, 2, status="closed", created_days_ago=5)
        .reply(8, 4, "Looking now", created_days_ago=3)
        .reply(9, 4, "Found it", created_days_ago=2)
        .reply(2, 5, "Closed by phone", created_days_ago=4.5)
        .note(6, 4, "Escalated again (model_requested): customer_asked", created_days_ago=2.5)
        .note(4, 5, "Escalated again (round_limit): round_limit", created_days_ago=4.8)
        .build()
    )


def expected_customer(fixture: dict[str, Any], customer_id: int) -> dict[str, Any]:
    addresses = [
        {k: v for k, v in a.items() if k != "customer_id"}
        for a in sorted(fixture["addresses"], key=lambda a: a["id"])
        if a["customer_id"] == customer_id
    ]
    return {**row(fixture["customers"], customer_id), "addresses": addresses}


def _total(fixture: dict[str, Any], order_id: int) -> int:
    return sum(
        i["quantity"] * i["unit_price_cents"]
        for i in fixture["order_items"]
        if i["order_id"] == order_id
    )


def _refunded(fixture: dict[str, Any], order_id: int) -> int:
    return sum(r["amount_cents"] for r in fixture["refunds"] if r["order_id"] == order_id)


def expected_summary(fixture: dict[str, Any], order_id: int) -> dict[str, Any]:
    order = row(fixture["orders"], order_id)
    summary = {k: v for k, v in order.items() if k != "shipping_address"}
    return {
        **summary,
        "total_cents": _total(fixture, order_id),
        "refunded_cents": _refunded(fixture, order_id),
    }


def expected_order(fixture: dict[str, Any], order_id: int) -> dict[str, Any]:
    items = [
        {
            **{k: v for k, v in i.items() if k != "order_id"},
            "line_total_cents": i["quantity"] * i["unit_price_cents"],
        }
        for i in sorted(fixture["order_items"], key=lambda i: i["id"])
        if i["order_id"] == order_id
    ]
    shipping = row(fixture["orders"], order_id)["shipping_address"]
    return {**expected_summary(fixture, order_id), "items": items, "shipping_address": shipping}


def _children(fixture: dict[str, Any], table: str, ticket_id: int) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in r.items() if k != "ticket_id"}
        for r in sorted(fixture.get(table, []), key=lambda r: r["created_at"])
        if r["ticket_id"] == ticket_id
    ]


def expected_ticket(fixture: dict[str, Any], ticket_id: int) -> dict[str, Any]:
    return {
        "handoff": None,
        **row(fixture["tickets"], ticket_id),
        "replies": _children(fixture, "ticket_replies", ticket_id),
        "notes": _children(fixture, "ticket_notes", ticket_id),
    }


def sorted_by(rows: list[dict[str, Any]], *keys: str) -> list[dict[str, Any]]:
    """Newest first on each key in turn, matching the API's documented order."""
    return sorted(rows, key=lambda r: tuple(r[k] for k in keys), reverse=True)


@pytest.fixture
def fixture(client: TestClient) -> dict[str, Any]:
    data = rich_fixture()
    load(client, data)
    return data


def test_load_returns_the_row_counts(client: TestClient) -> None:
    data = rich_fixture()

    counts = load(client, data)

    assert counts == {table: len(data.get(table, [])) for table in STORE_TABLES}
    assert counts["ticket_notes"] == 2


@pytest.mark.parametrize("customer_id", [1, 2, 3])
def test_customer_read_after_load_matches_the_fixture(
    client: TestClient, fixture: dict[str, Any], customer_id: int
) -> None:
    body = client.get(f"/customers/{customer_id}").json()
    body["addresses"].sort(key=lambda a: a["id"])

    assert normalise_times(body) == normalise_times(expected_customer(fixture, customer_id))


@pytest.mark.parametrize("order_id", [1001, 1002, 1003, 1004, 1005])
def test_order_read_after_load_matches_the_fixture(
    client: TestClient, fixture: dict[str, Any], order_id: int
) -> None:
    body = client.get(f"/orders/{order_id}").json()
    body["items"].sort(key=lambda i: i["id"])

    assert normalise_times(body) == normalise_times(expected_order(fixture, order_id))


@pytest.mark.parametrize("customer_id", [1, 2, 3])
def test_customer_orders_after_load_match_the_fixture(
    client: TestClient, fixture: dict[str, Any], customer_id: int
) -> None:
    body = client.get(f"/customers/{customer_id}/orders").json()

    orders = [
        expected_summary(fixture, o["id"])
        for o in fixture["orders"]
        if o["customer_id"] == customer_id
    ]
    expected = sorted_by(normalise_times(orders), "placed_at", "id")
    assert normalise_times(body) == expected


@pytest.mark.parametrize("customer_id", [1, 2, 3])
def test_customer_refunds_after_load_match_the_fixture(
    client: TestClient, fixture: dict[str, Any], customer_id: int
) -> None:
    body = client.get(f"/customers/{customer_id}/refunds").json()

    owned = {o["id"] for o in fixture["orders"] if o["customer_id"] == customer_id}
    refunds = [r for r in fixture["refunds"] if r["order_id"] in owned]
    assert normalise_times(body) == sorted_by(normalise_times(refunds), "created_at", "id")


@pytest.mark.parametrize("ticket_id", [4, 5])
def test_ticket_read_after_load_matches_the_fixture(
    client: TestClient, fixture: dict[str, Any], ticket_id: int
) -> None:
    body = client.get(f"/tickets/{ticket_id}").json()

    assert normalise_times(body) == normalise_times(expected_ticket(fixture, ticket_id))


def test_ticket_list_after_load_matches_the_fixture(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    body = client.get("/tickets").json()

    summaries = [
        {k: v for k, v in t.items() if k not in ("summary", "transcript", "handoff")}
        for t in sorted(fixture["tickets"], key=lambda t: t["id"], reverse=True)
    ]
    assert normalise_times(body) == normalise_times(summaries)


def test_load_replaces_all_existing_data(client: TestClient) -> None:
    load(client, rich_fixture())

    load(client, FixtureBuilder().customer(9).order(9001, 9).build())

    assert_error(client.get("/customers/1"), 404, "customer_not_found")
    assert_error(client.get("/orders/1001"), 404, "order_not_found")
    assert_error(client.get("/tickets/4"), 404, "ticket_not_found")
    assert client.get("/customers/9").status_code == 200
    assert client.get("/tickets").json() == []


def test_new_ids_continue_after_the_highest_loaded_id(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    refund = {"amount_cents": 100, "reason": "Test", "approved_by": "agent"}
    ticket = {"customer_id": 1, "reason": "Test", "summary": "Test"}

    refund_id = client.post("/orders/1003/refunds", json=refund).json()["id"]
    ticket_body = client.post("/tickets", json=ticket).json()
    replied = client.post(f"/tickets/{ticket_body['id']}/replies", json={"body": "Hi"}).json()
    noted = client.post(f"/tickets/{ticket_body['id']}/notes", json={"body": "Note"}).json()

    assert refund_id == 8
    assert ticket_body["id"] == 6
    assert replied["replies"][-1]["id"] == 10
    assert noted["notes"][-1]["id"] == 7


def test_ids_restart_at_1_for_tables_the_fixture_leaves_empty(client: TestClient) -> None:
    load(client, rich_fixture())

    load(client, FixtureBuilder().customer(1).order(1001, 1).build())
    refund = {"amount_cents": 100, "reason": "Test", "approved_by": "agent"}
    refund_id = client.post("/orders/1001/refunds", json=refund).json()["id"]

    assert refund_id == 1


def test_ticket_ids_do_not_restart_when_the_fixture_leaves_tickets_empty(
    client: TestClient,
) -> None:
    # Ticket ids are the one exception to the restart (smoke finding S4): the agent keeps
    # every store ticket id it has seen, so ids 4 and 5 from the first load must never be
    # handed out again. See test_ticket_ids_after_load.py.
    load(client, rich_fixture())

    load(client, FixtureBuilder().customer(1).order(1001, 1).build())
    ticket = {"customer_id": 1, "reason": "Test", "summary": "Test"}
    ticket_id = client.post("/tickets", json=ticket).json()["id"]

    assert ticket_id > 5


def test_empty_fixture_empties_the_store(client: TestClient, migrated_engine: Engine) -> None:
    load(client, rich_fixture())

    counts = load(client, {})

    assert counts == {table: 0 for table in STORE_TABLES}
    assert all(count_rows(migrated_engine, table) == 0 for table in STORE_TABLES)
    assert_error(client.get("/customers/1"), 404, "customer_not_found")
    assert client.get("/tickets").json() == []


def test_fixture_with_every_key_present_but_empty_is_accepted(client: TestClient) -> None:
    counts = load(client, {key: [] for key in FIXTURE_KEYS})

    assert counts == {table: 0 for table in STORE_TABLES}


def _duplicate_customer_id(data: dict[str, Any]) -> None:
    data["customers"].append({**data["customers"][0], "email": "other@example.com"})


def _unresolved_order_customer(data: dict[str, Any]) -> None:
    data["orders"][0]["customer_id"] = 99


def _naive_timestamp(data: dict[str, Any]) -> None:
    data["customers"][0]["created_at"] = "2025-01-01T10:00:00"


def _unknown_top_level_key(data: dict[str, Any]) -> None:
    data["products"] = []


def _refunds_above_total(data: dict[str, Any]) -> None:
    data["refunds"][0]["amount_cents"] = 1_000_000


def _order_without_items(data: dict[str, Any]) -> None:
    data["order_items"] = [i for i in data["order_items"] if i["order_id"] != 1002]


def _ticket_on_another_customers_order(data: dict[str, Any]) -> None:
    data["tickets"][0]["customer_id"] = 2


@pytest.mark.parametrize(
    "corrupt",
    [
        _duplicate_customer_id,
        _unresolved_order_customer,
        _naive_timestamp,
        _unknown_top_level_key,
        _refunds_above_total,
        _order_without_items,
        _ticket_on_another_customers_order,
    ],
)
def test_invalid_fixture_is_rejected_and_leaves_data_unchanged(
    client: TestClient, migrated_engine: Engine, corrupt: Callable[[dict[str, Any]], None]
) -> None:
    load(client, rich_fixture())
    before = {table: count_rows(migrated_engine, table) for table in STORE_TABLES}
    customer_before = client.get("/customers/1").json()
    bad = (
        FixtureBuilder()
        .customer(1, name="Replacement", email="new@example.com")
        .customer(2)
        .order(1001, 1)
        .order(1002, 1)
        .refund(1, 1001, 100)
        .ticket(1, 1, order_id=1001)
        .build()
    )
    corrupt(bad)

    assert_error(client.post("/admin/load", json=bad), 422, "invalid_input")

    assert {table: count_rows(migrated_engine, table) for table in STORE_TABLES} == before
    assert client.get("/customers/1").json() == customer_before


def test_seed_fixture_loads_through_admin_load(client: TestClient, fixed_now: datetime) -> None:
    seed = build_seed_fixture(fixed_now).model_dump(mode="json")

    counts = load(client, seed)

    assert counts == {table: len(seed.get(table, [])) for table in STORE_TABLES}


# --- One validation message stays bounded however many rows are wrong -------------------

MAX_MESSAGE_LENGTH = 2000
ORDERS_WITHOUT_ITEMS = 10_000


def test_message_for_thousands_of_problems_is_bounded_and_counts_the_rest(
    client: TestClient,
) -> None:
    data = FixtureBuilder().customer(1).build()
    # Orders are valid on their own; none has an item, so each is one consistency problem.
    template = FixtureBuilder().customer(1).order(1, 1).build()["orders"][0]
    data["orders"] = [{**template, "id": 100_000 + n} for n in range(ORDERS_WITHOUT_ITEMS)]

    message = assert_error(client.post("/admin/load", json=data), 422, "invalid_input")

    assert len(message) <= MAX_MESSAGE_LENGTH
    more = re.search(r"(\d[\d,]*) more", message)
    assert more is not None, message
    # Each problem is one order; a count of Pydantic errors (one here) would be too small.
    hidden = int(more.group(1).replace(",", ""))
    assert ORDERS_WITHOUT_ITEMS - 100 <= hidden < ORDERS_WITHOUT_ITEMS


# --- IDs: the largest allowed fixture ID is one below Postgres's INTEGER maximum --------
# After a load each table's sequence restarts above its highest ID, so an ID of
# 2147483647 would leave no valid next value and fail as a 500.

MAX_FIXTURE_ID = 2_147_483_646
DEFAULT_IDS: dict[str, int] = {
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
STAFF_PASSWORD = "staff-pass-123"


def fixture_with_id(table: str, row_id: int) -> tuple[dict[str, Any], dict[str, int]]:
    """One row per table, with `row_id` as the id in `table` and references following it."""
    ids = {**DEFAULT_IDS, table: row_id}
    data = (
        FixtureBuilder()
        .customer(ids["customers"], with_address=False)
        .address(ids["addresses"], ids["customers"])
        .order(ids["orders"], ids["customers"], total_cents=5000)
        .refund(ids["refunds"], ids["orders"], 1000)
        .ticket(ids["tickets"], ids["customers"], order_id=ids["orders"])
        .reply(ids["ticket_replies"], ids["tickets"], "A reply")
        .note(ids["ticket_notes"], ids["tickets"], "A note")
        .staff(ids["staff"], password=STAFF_PASSWORD)
        .build()
    )
    data["order_items"][0]["id"] = ids["order_items"]
    return data, ids


@pytest.mark.parametrize("table", STORE_TABLES)
def test_fixture_id_at_the_maximum_loads_and_reads_back(client: TestClient, table: str) -> None:
    data, ids = fixture_with_id(table, MAX_FIXTURE_ID)

    load(client, data)

    customer = client.get(f"/customers/{ids['customers']}").json()
    order = client.get(f"/orders/{ids['orders']}").json()
    ticket = client.get(f"/tickets/{ids['tickets']}").json()
    refunds = client.get(f"/customers/{ids['customers']}/refunds").json()
    assert customer["id"] == ids["customers"]
    assert [a["id"] for a in customer["addresses"]] == [ids["addresses"]]
    assert order["id"] == ids["orders"]
    assert [i["id"] for i in order["items"]] == [ids["order_items"]]
    assert [r["id"] for r in refunds] == [ids["refunds"]]
    assert ticket["id"] == ids["tickets"]
    assert [r["id"] for r in ticket["replies"]] == [ids["ticket_replies"]]
    assert [n["id"] for n in ticket["notes"]] == [ids["ticket_notes"]]
    # Staff rows have no read route; the store's credential check returns the id.
    credentials = {"email": f"staff{ids['staff']}@example.com", "password": STAFF_PASSWORD}
    staff = client.post("/auth/staff/verify", json=credentials)
    assert staff.status_code == 200, staff.text
    assert staff.json()["id"] == ids["staff"]


@pytest.mark.parametrize("table", STORE_TABLES)
def test_fixture_id_of_2147483647_is_rejected_and_leaves_data_unchanged(
    client: TestClient, migrated_engine: Engine, table: str
) -> None:
    load(client, rich_fixture())
    before = {t: count_rows(migrated_engine, t) for t in STORE_TABLES}
    data, _ = fixture_with_id(table, MAX_FIXTURE_ID + 1)

    assert_error(client.post("/admin/load", json=data), 422, "invalid_input")

    assert {t: count_rows(migrated_engine, t) for t in STORE_TABLES} == before


# --- An order must have cost something --------------------------------------------------


def test_fixture_order_totalling_zero_is_rejected(
    client: TestClient, migrated_engine: Engine
) -> None:
    load(client, rich_fixture())
    before = {t: count_rows(migrated_engine, t) for t in STORE_TABLES}
    data = FixtureBuilder().customer(1).order(1001, 1, items=[(1, 0), (3, 0)]).build()

    assert_error(client.post("/admin/load", json=data), 422, "invalid_input")

    assert {t: count_rows(migrated_engine, t) for t in STORE_TABLES} == before


def test_fixture_order_with_a_free_item_and_a_paid_one_is_accepted(client: TestClient) -> None:
    data = FixtureBuilder().customer(1).order(1001, 1, items=[(1, 0), (1, 1)]).build()

    load(client, data)

    assert client.get("/orders/1001").json()["total_cents"] == 1


# --- Timestamps must stay within years 1 to 9999 once converted to UTC -------------------
# Each value below is written inside that range but falls outside it in UTC, which neither
# Python nor Postgres can hold; the in-range values are the same edges written in UTC.

LATEST_IN_RANGE = "9999-12-31T23:59:59Z"
EARLIEST_IN_RANGE = "0001-01-01T00:00:00Z"


@pytest.mark.parametrize(
    "created_at",
    ["9999-12-31T23:59:59-05:00", "0001-01-01T00:00:00+05:00"],
    ids=["after_year_9999", "before_year_1"],
)
def test_fixture_timestamp_outside_years_1_to_9999_in_utc_is_rejected_and_leaves_data_unchanged(
    client: TestClient, migrated_engine: Engine, created_at: str
) -> None:
    load(client, rich_fixture())
    before = {t: count_rows(migrated_engine, t) for t in STORE_TABLES}
    customer_before = client.get("/customers/1").json()
    data = FixtureBuilder().customer(1, name="Replacement", email="new@example.com").build()
    data["customers"][0]["created_at"] = created_at

    assert_error(client.post("/admin/load", json=data), 422, "invalid_input")

    assert {t: count_rows(migrated_engine, t) for t in STORE_TABLES} == before
    assert client.get("/customers/1").json() == customer_before


@pytest.mark.parametrize(
    "created_at", [LATEST_IN_RANGE, EARLIEST_IN_RANGE], ids=["latest", "earliest"]
)
def test_fixture_timestamp_at_the_edge_of_years_1_to_9999_in_utc_loads_and_reads_back(
    client: TestClient, created_at: str
) -> None:
    data = FixtureBuilder().customer(1).build()
    data["customers"][0]["created_at"] = created_at

    load(client, data)

    response = client.get("/customers/1")
    assert response.status_code == 200, response.text
    assert parse_time(response.json()["created_at"]) == parse_time(created_at)
