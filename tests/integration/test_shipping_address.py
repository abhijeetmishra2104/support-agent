"""`PATCH /orders/{id}/shipping-address`: allowed only before the order ships (AC3).

Decision Q2: a cancelled order's address cannot change either (409 `order_cancelled`).
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.integration.factories import (
    ORDER_DETAIL_FIELDS,
    FixtureBuilder,
    HttpResponse,
    address_fields,
    assert_error,
    load,
)

NEW_ADDRESS = address_fields(
    line1="221B Baker Street",
    line2="Flat 2",
    city="London",
    region="Greater London",
    postal_code="NW1 6XE",
    country="GB",
)


@pytest.fixture(autouse=True)
def loaded_store(client: TestClient) -> None:
    load(
        client,
        FixtureBuilder()
        .customer(1)
        .order(1001, 1, status="placed")
        .order(1002, 1, status="shipped")
        .order(1003, 1, status="delivered")
        .order(1004, 1, status="cancelled")
        .order(1005, 1, status="placed")
        .build(),
    )


def patch_address(client: TestClient, order_id: int, body: Any) -> HttpResponse:
    response: HttpResponse = client.patch(f"/orders/{order_id}/shipping-address", json=body)
    return response


def shipping_address(client: TestClient, order_id: int) -> dict[str, Any]:
    address: dict[str, Any] = client.get(f"/orders/{order_id}").json()["shipping_address"]
    return address


def test_address_change_on_placed_order_returns_the_updated_order(client: TestClient) -> None:
    response = patch_address(client, 1001, NEW_ADDRESS)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == ORDER_DETAIL_FIELDS
    assert (body["id"], body["status"]) == (1001, "placed")
    assert body["shipping_address"] == NEW_ADDRESS


def test_address_change_is_persisted(client: TestClient) -> None:
    patch_address(client, 1001, NEW_ADDRESS)

    assert shipping_address(client, 1001) == NEW_ADDRESS


def test_address_change_leaves_the_customers_address_book_alone(client: TestClient) -> None:
    before = client.get("/customers/1").json()

    patch_address(client, 1001, NEW_ADDRESS)

    assert client.get("/customers/1").json() == before


def test_address_change_leaves_other_orders_alone(client: TestClient) -> None:
    before = client.get("/orders/1005").json()

    patch_address(client, 1001, NEW_ADDRESS)

    assert client.get("/orders/1005").json() == before


def test_address_without_line2_is_stored_as_null(client: TestClient) -> None:
    body = {k: v for k, v in NEW_ADDRESS.items() if k != "line2"}

    response = patch_address(client, 1001, body)

    assert response.status_code == 200
    assert shipping_address(client, 1001) == {**body, "line2": None}


def test_surrounding_whitespace_is_trimmed(client: TestClient) -> None:
    response = patch_address(client, 1001, {**NEW_ADDRESS, "line1": "  221B Baker Street  "})

    assert response.status_code == 200
    assert shipping_address(client, 1001)["line1"] == "221B Baker Street"


@pytest.mark.parametrize(("order_id", "status"), [(1002, "shipped"), (1003, "delivered")])
def test_address_change_after_shipping_is_rejected(
    client: TestClient, order_id: int, status: str
) -> None:
    before = client.get(f"/orders/{order_id}").json()

    message = assert_error(
        patch_address(client, order_id, NEW_ADDRESS), 409, "address_change_after_shipping"
    )

    assert str(order_id) in message
    assert status in message.lower()
    assert client.get(f"/orders/{order_id}").json() == before


def test_address_change_on_cancelled_order_is_rejected(client: TestClient) -> None:
    before = client.get("/orders/1004").json()

    message = assert_error(patch_address(client, 1004, NEW_ADDRESS), 409, "order_cancelled")

    assert "1004" in message
    assert "cancelled" in message.lower()
    assert client.get("/orders/1004").json() == before


def test_address_change_on_unknown_order_returns_404(client: TestClient) -> None:
    assert_error(patch_address(client, 9999, NEW_ADDRESS), 404, "order_not_found")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("country", "us"),
        ("country", "USA"),
        ("country", "U1"),
        ("country", ""),
        ("line1", ""),
        ("line1", "   "),
        ("line1", "x" * 201),
        ("line1", 123),
        ("line1", None),
        ("line2", "x" * 201),
        ("city", ""),
        ("city", "x" * 101),
        ("region", ""),
        ("region", "x" * 101),
        ("postal_code", ""),
        ("postal_code", "x" * 21),
    ],
)
def test_invalid_address_field_is_rejected_and_order_unchanged(
    client: TestClient, field: str, value: Any
) -> None:
    before = client.get("/orders/1001").json()

    response = patch_address(client, 1001, {**NEW_ADDRESS, field: value})

    assert_error(response, 422, "invalid_input")
    assert client.get("/orders/1001").json() == before


@pytest.mark.parametrize("field", ["line1", "city", "region", "postal_code", "country"])
def test_missing_required_address_field_is_rejected(client: TestClient, field: str) -> None:
    body = {k: v for k, v in NEW_ADDRESS.items() if k != field}

    assert_error(patch_address(client, 1001, body), 422, "invalid_input")


def test_extra_address_field_is_rejected(client: TestClient) -> None:
    body = {**NEW_ADDRESS, "customer_id": 2}

    assert_error(patch_address(client, 1001, body), 422, "invalid_input")


def test_empty_body_is_rejected(client: TestClient) -> None:
    assert_error(patch_address(client, 1001, {}), 422, "invalid_input")


@pytest.mark.parametrize(
    ("field", "value"),
    [("line1", "x" * 200), ("line2", "y" * 200), ("city", "c" * 100), ("postal_code", "9" * 20)],
)
def test_address_fields_at_their_maximum_length_are_accepted(
    client: TestClient, field: str, value: str
) -> None:
    response = patch_address(client, 1001, {**NEW_ADDRESS, field: value})

    assert response.status_code == 200
    assert shipping_address(client, 1001)[field] == value
