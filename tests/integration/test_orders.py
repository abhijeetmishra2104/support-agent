"""`GET /orders/{id}`: items, status, dates, shipping address and refunded total."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.integration.factories import (
    ORDER_DETAIL_FIELDS,
    FixtureBuilder,
    address_fields,
    assert_error,
    load,
    normalise_times,
    row,
)

SHIP_TO = address_fields(
    line1="10 Downing Street",
    line2="Door B",
    city="London",
    region="London",
    postal_code="SW1A 2AA",
    country="GB",
)


def _fixture() -> dict[str, Any]:
    return (
        FixtureBuilder()
        .customer(1)
        .order(1001, 1, items=[(2, 1250), (1, 999)], shipping_address=SHIP_TO)
        .order(1002, 1, status="placed", total_cents=3000)
        .order(1003, 1, status="shipped", total_cents=4000)
        .refund(1, 1001, 1000)
        .refund(2, 1001, 499)
        .build()
    )


@pytest.fixture
def fixture(client: TestClient) -> dict[str, Any]:
    data = _fixture()
    load(client, data)
    return data


def test_get_order_returns_items_status_dates_address_and_refunded_total(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    response = client.get("/orders/1001")

    assert response.status_code == 200
    body = response.json()
    body["items"].sort(key=lambda item: item["id"])
    order = row(fixture["orders"], 1001)
    items = [i for i in fixture["order_items"] if i["order_id"] == 1001]
    expected = {
        **order,
        "total_cents": 3499,
        "refunded_cents": 1499,
        "items": [
            {
                **{k: v for k, v in item.items() if k != "order_id"},
                "line_total_cents": item["quantity"] * item["unit_price_cents"],
            }
            for item in sorted(items, key=lambda i: i["id"])
        ],
    }
    assert set(body) == ORDER_DETAIL_FIELDS
    assert normalise_times(body) == normalise_times(expected)


def test_order_total_is_the_sum_of_quantity_times_unit_price(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    body = client.get("/orders/1001").json()

    assert sorted(i["line_total_cents"] for i in body["items"]) == [999, 2500]
    assert body["total_cents"] == 2 * 1250 + 999


def test_order_shipping_address_is_the_order_snapshot(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    assert client.get("/orders/1001").json()["shipping_address"] == SHIP_TO


def test_order_without_refunds_has_refunded_cents_zero(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    assert client.get("/orders/1002").json()["refunded_cents"] == 0


def test_placed_order_has_no_shipped_or_delivered_date(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    body = client.get("/orders/1002").json()

    assert body["status"] == "placed"
    assert body["shipped_at"] is None
    assert body["delivered_at"] is None


def test_shipped_order_has_a_shipped_date_but_no_delivered_date(
    client: TestClient, fixture: dict[str, Any]
) -> None:
    body = client.get("/orders/1003").json()

    assert body["status"] == "shipped"
    assert body["shipped_at"] is not None
    assert body["delivered_at"] is None


def test_unknown_order_returns_404(client: TestClient, fixture: dict[str, Any]) -> None:
    assert_error(client.get("/orders/9999"), 404, "order_not_found")
