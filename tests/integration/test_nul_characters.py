"""Text containing a NUL character is invalid input (422), never a database error (500).

Postgres cannot store U+0000 in text or JSONB, so a NUL that reaches the database fails
as a 500. The store must reject it while validating, with the documented error body,
and write nothing.
"""

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from tests.integration.factories import (
    STORE_TABLES,
    FixtureBuilder,
    address_fields,
    assert_error,
    count_rows,
    load,
)

NUL_TEXT = "before\u0000after"


def _store() -> dict[str, Any]:
    return (
        FixtureBuilder()
        .customer(1)
        .order(1001, 1, status="placed", total_cents=5000)
        .ticket(1, 1, order_id=1001)
        .reply(1, 1, "First reply")
        .build()
    )


@pytest.fixture(autouse=True)
def loaded_store(client: TestClient) -> dict[str, Any]:
    data = _store()
    load(client, data)
    return data


def _row_counts(engine: Engine) -> dict[str, int]:
    return {table: count_rows(engine, table) for table in STORE_TABLES}


@pytest.mark.parametrize("field", ["line1", "line2", "city", "region", "postal_code"])
def test_address_field_with_nul_is_rejected_and_order_unchanged(
    client: TestClient, field: str
) -> None:
    before = client.get("/orders/1001").json()["shipping_address"]
    body = {**address_fields(line2="Flat 1"), field: NUL_TEXT}

    response = client.patch("/orders/1001/shipping-address", json=body)

    assert_error(response, 422, "invalid_input")
    assert client.get("/orders/1001").json()["shipping_address"] == before


def test_refund_reason_with_nul_is_rejected_without_creating_a_refund(
    client: TestClient, migrated_engine: Engine
) -> None:
    body = {"amount_cents": 100, "reason": NUL_TEXT, "approved_by": "agent"}

    response = client.post("/orders/1001/refunds", json=body)

    assert_error(response, 422, "invalid_input")
    assert count_rows(migrated_engine, "refunds") == 0


@pytest.mark.parametrize("field", ["reason", "summary"])
def test_ticket_text_with_nul_is_rejected_without_creating_a_ticket(
    client: TestClient, migrated_engine: Engine, field: str
) -> None:
    body = {"customer_id": 1, "reason": "refund_above_limit", "summary": "Wants $150 back."}
    body[field] = NUL_TEXT

    response = client.post("/tickets", json=body)

    assert_error(response, 422, "invalid_input")
    assert count_rows(migrated_engine, "tickets") == 1


def test_note_body_with_nul_is_rejected_without_adding_a_note(
    client: TestClient, migrated_engine: Engine
) -> None:
    response = client.post("/tickets/1/notes", json={"body": NUL_TEXT})

    assert_error(response, 422, "invalid_input")
    assert count_rows(migrated_engine, "ticket_notes") == 0


def test_reply_body_with_nul_is_rejected_without_adding_a_reply(
    client: TestClient, migrated_engine: Engine
) -> None:
    response = client.post("/tickets/1/replies", json={"body": NUL_TEXT})

    assert_error(response, 422, "invalid_input")
    assert count_rows(migrated_engine, "ticket_replies") == 1


def _setter(table: str, *path: str) -> Callable[[dict[str, Any]], None]:
    """Put NUL_TEXT at data[table][0][path...]."""

    def put(data: dict[str, Any]) -> None:
        target = data[table][0]
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = NUL_TEXT

    put.__name__ = ".".join((table, *path))
    return put


FIXTURE_TEXT_FIELDS = [
    _setter("customers", "name"),
    _setter("customers", "email"),
    _setter("addresses", "line1"),
    _setter("addresses", "line2"),
    _setter("addresses", "city"),
    _setter("addresses", "region"),
    _setter("addresses", "postal_code"),
    _setter("orders", "shipping_address", "line1"),
    _setter("orders", "shipping_address", "line2"),
    _setter("orders", "shipping_address", "city"),
    _setter("orders", "shipping_address", "region"),
    _setter("orders", "shipping_address", "postal_code"),
    _setter("order_items", "sku"),
    _setter("order_items", "name"),
    _setter("refunds", "reason"),
    _setter("tickets", "reason"),
    _setter("tickets", "summary"),
    _setter("ticket_replies", "body"),
    _setter("ticket_notes", "body"),
]


def _replacement_fixture() -> dict[str, Any]:
    return (
        FixtureBuilder()
        .customer(5)
        .order(5001, 5, total_cents=4000)
        .refund(1, 5001, 1000)
        .ticket(5, 5, order_id=5001)
        .reply(5, 5, "Replacement reply")
        .note(5, 5, "Replacement note")
        .build()
    )


def test_replacement_fixture_is_valid_without_nul(client: TestClient) -> None:
    """Proves the rejections below come from the NUL alone."""
    load(client, _replacement_fixture())


@pytest.mark.parametrize("put_nul", FIXTURE_TEXT_FIELDS, ids=lambda f: f.__name__)
def test_fixture_text_with_nul_is_rejected_and_leaves_data_unchanged(
    client: TestClient, migrated_engine: Engine, put_nul: Callable[[dict[str, Any]], None]
) -> None:
    before = _row_counts(migrated_engine)
    customer_before = client.get("/customers/1").json()
    data = _replacement_fixture()
    put_nul(data)

    assert_error(client.post("/admin/load", json=data), 422, "invalid_input")

    assert _row_counts(migrated_engine) == before
    assert client.get("/customers/1").json() == customer_before
