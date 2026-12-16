"""Customer list (id and name only), profile, orders (newest first) and refunds (with dates)."""

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.integration.factories import (
    ORDER_SUMMARY_FIELDS,
    REFUND_FIELDS,
    FixtureBuilder,
    assert_error,
    load,
    normalise_times,
    row,
)


def _fixture() -> dict[str, Any]:
    return (
        FixtureBuilder()
        .customer(1, name="Ada Lovelace", email="ada@example.com")
        .address(10, 1, line1="2 Work Avenue", line2="Floor 3", city="Chicago")
        .customer(2, name="Ben Okafor", email="ben@example.com")
        .customer(3, name="Cleo No-Orders", email="cleo@example.com")
        # 1002 and 1003 share placed_at, so the id breaks the tie.
        .order(1001, 1, placed_days_ago=10, total_cents=4500)
        .order(1002, 1, placed_days_ago=4, total_cents=1200)
        .order(1003, 1, placed_days_ago=4, status="placed", total_cents=3000)
        .order(1004, 1, placed_days_ago=30, status="cancelled", total_cents=2500)
        .order(2001, 2, placed_days_ago=1, total_cents=9900)
        # 2 and 3 share created_at, so the id breaks the tie.
        .refund(1, 1001, 500, created_days_ago=5)
        .refund(2, 1002, 200, created_days_ago=1)
        .refund(3, 1001, 300, created_days_ago=1, approved_by="human")
        .refund(4, 1002, 100, created_days_ago=9)
        .refund(5, 2001, 900, created_days_ago=2)
        .build()
    )


@pytest.fixture
def fixture(client: TestClient) -> dict[str, Any]:
    data = _fixture()
    load(client, data)
    return data


# GET /customers: the web UI's customer picker (feature 07)

CUSTOMER_LIST_FIELDS = {"id", "name"}


def test_customer_list_returns_every_customer_ordered_by_id(client: TestClient) -> None:
    # Loaded out of id order, so only an explicit order can put them right.
    load(
        client,
        FixtureBuilder()
        .customer(30, name="Cleo Third")
        .customer(4, name="Ada First")
        .customer(12, name="Ben Second")
        .build(),
    )

    response = client.get("/customers")

    assert response.status_code == 200
    assert response.json() == [
        {"id": 4, "name": "Ada First"},
        {"id": 12, "name": "Ben Second"},
        {"id": 30, "name": "Cleo Third"},
    ]


def test_customer_list_items_carry_only_id_and_name(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    customers = client.get("/customers").json()

    assert [c["id"] for c in customers] == [1, 2, 3]
    assert all(set(c) == CUSTOMER_LIST_FIELDS for c in customers)
    assert "ada@example.com" not in json.dumps(customers)
    assert "Work Avenue" not in json.dumps(customers)


def test_customer_list_on_an_empty_store_is_an_empty_list(client: TestClient) -> None:
    response = client.get("/customers")

    assert response.status_code == 200
    assert response.json() == []


def test_get_customer_returns_profile_with_addresses(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    response = client.get("/customers/1")

    assert response.status_code == 200
    body = response.json()
    body["addresses"].sort(key=lambda a: a["id"])
    customer = row(fixture["customers"], 1)
    expected_addresses = [
        {k: v for k, v in a.items() if k != "customer_id"}
        for a in sorted(fixture["addresses"], key=lambda a: a["id"])
        if a["customer_id"] == 1
    ]
    assert normalise_times(body) == normalise_times({**customer, "addresses": expected_addresses})


def test_get_customer_does_not_include_other_customers_addresses(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    body = client.get("/customers/2").json()

    assert [a["id"] for a in body["addresses"]] == [2]


def test_unknown_customer_returns_404(client: TestClient, fixture: dict[str, Any]) -> None:
    assert_error(client.get("/customers/999"), 404, "customer_not_found")


def test_customer_orders_are_newest_first_with_id_breaking_ties(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    response = client.get("/customers/1/orders")

    assert response.status_code == 200
    assert [o["id"] for o in response.json()] == [1003, 1002, 1001, 1004]


def test_customer_orders_include_only_that_customers_orders(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    orders = client.get("/customers/2/orders").json()

    assert [o["id"] for o in orders] == [2001]


def test_customer_orders_are_summaries_with_computed_totals(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    orders = {o["id"]: o for o in client.get("/customers/1/orders").json()}

    assert all(set(o) == ORDER_SUMMARY_FIELDS for o in orders.values())
    assert (orders[1001]["total_cents"], orders[1001]["refunded_cents"]) == (4500, 800)
    assert (orders[1002]["total_cents"], orders[1002]["refunded_cents"]) == (1200, 300)
    assert (orders[1003]["total_cents"], orders[1003]["refunded_cents"]) == (3000, 0)
    assert orders[1004]["status"] == "cancelled"


def test_customer_with_no_orders_gets_an_empty_list(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    response = client.get("/customers/3/orders")

    assert response.status_code == 200
    assert response.json() == []


def test_orders_for_unknown_customer_return_404_not_an_empty_list(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    assert_error(client.get("/customers/999/orders"), 404, "customer_not_found")


def test_customer_refunds_are_newest_first_with_id_breaking_ties(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    response = client.get("/customers/1/refunds")

    assert response.status_code == 200
    assert [r["id"] for r in response.json()] == [3, 2, 1, 4]


def test_customer_refunds_carry_dates_and_approver(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    refunds = client.get("/customers/1/refunds").json()

    assert all(set(r) == REFUND_FIELDS for r in refunds)
    expected = sorted(
        (r for r in fixture["refunds"] if r["order_id"] in (1001, 1002, 1003, 1004)),
        key=lambda r: r["id"],
    )
    assert normalise_times(sorted(refunds, key=lambda r: r["id"])) == normalise_times(expected)


def test_customer_refunds_include_only_that_customers_refunds(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    refunds = client.get("/customers/2/refunds").json()

    assert [r["id"] for r in refunds] == [5]


def test_customer_with_no_refunds_gets_an_empty_list(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    response = client.get("/customers/3/refunds")

    assert response.status_code == 200
    assert response.json() == []


def test_refunds_for_unknown_customer_return_404(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    assert_error(client.get("/customers/999/refunds"), 404, "customer_not_found")
