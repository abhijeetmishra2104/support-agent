"""Injected write failures for eval fixtures: `failing_write_orders` and `WriteFaults`.

An eval case can make the store fail the agent's writes on its own orders, so the
"same tool fails twice" escalation can be measured (feature 05, decision 14). A load
through `POST /admin/load` may list `failing_write_orders`; while that list is in force,
`POST /orders/{id}/refunds` and `PATCH /orders/{id}/shipping-address` for a listed order
answer 503 `injected_fault` and change nothing. Reads are unaffected. `/admin/reset`
clears the list, and each load replaces it.

The fault exists only when admin routes are on: a store started without them has no way
to fail writes on purpose, even if its in-memory list were set.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from tests.integration.factories import (
    FixtureBuilder,
    HttpResponse,
    address_fields,
    agent_refund_body,
    assert_error,
    count_rows,
    human_refund_body,
    load,
)

FAILING_ORDER = 1001
WORKING_ORDER = 1002
PLACED_FAILING_ORDER = 1003
PLACED_WORKING_ORDER = 1004
NEW_ADDRESS = address_fields(line1="12 Oak Lane", city="Portland", region="OR", postal_code="97201")


def _fixture(failing: list[Any] | None = None) -> dict[str, Any]:
    data = (
        FixtureBuilder()
        .customer(1)
        .customer(2)
        .order(FAILING_ORDER, 1, total_cents=5000)
        .order(WORKING_ORDER, 1, total_cents=5000)
        .order(PLACED_FAILING_ORDER, 1, status="placed", total_cents=3000)
        .order(PLACED_WORKING_ORDER, 2, status="placed", total_cents=3000)
        .build()
    )
    if failing is not None:
        data["failing_write_orders"] = failing
    return data


def refund(client: TestClient, order_id: int, approved_by: str = "agent") -> HttpResponse:
    body = agent_refund_body(1000) if approved_by == "agent" else human_refund_body(1000)
    response: HttpResponse = client.post(f"/orders/{order_id}/refunds", json=body)
    return response


def change_address(client: TestClient, order_id: int) -> HttpResponse:
    response: HttpResponse = client.patch(f"/orders/{order_id}/shipping-address", json=NEW_ADDRESS)
    return response


def assert_injected_fault(response: HttpResponse) -> None:
    assert_error(response, 503, "injected_fault")


@pytest.fixture
def faulty(client: TestClient) -> TestClient:
    load(client, _fixture([FAILING_ORDER, PLACED_FAILING_ORDER]))
    return client


# Listed orders fail their writes and nothing changes


@pytest.mark.parametrize("approved_by", ["agent", "human"])
def test_refund_on_a_listed_order_is_an_injected_fault_and_writes_nothing(
    faulty: TestClient, migrated_engine: Engine, approved_by: str
) -> None:
    before = faulty.get(f"/orders/{FAILING_ORDER}").json()

    assert_injected_fault(refund(faulty, FAILING_ORDER, approved_by))

    assert count_rows(migrated_engine, "refunds") == 0
    assert faulty.get(f"/orders/{FAILING_ORDER}").json() == before


def test_address_change_on_a_listed_order_is_an_injected_fault_and_writes_nothing(
    faulty: TestClient,
) -> None:
    before = faulty.get(f"/orders/{PLACED_FAILING_ORDER}").json()

    assert_injected_fault(change_address(faulty, PLACED_FAILING_ORDER))

    assert faulty.get(f"/orders/{PLACED_FAILING_ORDER}").json() == before


def test_injected_fault_message_says_it_is_a_test_fault(faulty: TestClient) -> None:
    message = assert_error(refund(faulty, FAILING_ORDER), 503, "injected_fault")

    assert "test fault" in message.lower()


def test_listed_order_fails_every_time_not_only_once(faulty: TestClient) -> None:
    # The agent must see the same tool fail twice to escalate.
    assert_injected_fault(refund(faulty, FAILING_ORDER))
    assert_injected_fault(refund(faulty, FAILING_ORDER))
    assert_injected_fault(refund(faulty, FAILING_ORDER))


# Everything else keeps working


def test_refund_on_an_order_not_listed_still_works(
    faulty: TestClient, migrated_engine: Engine
) -> None:
    response = refund(faulty, WORKING_ORDER)

    assert response.status_code == 201, response.text
    assert count_rows(migrated_engine, "refunds") == 1


def test_address_change_on_an_order_not_listed_still_works(faulty: TestClient) -> None:
    response = change_address(faulty, PLACED_WORKING_ORDER)

    assert response.status_code == 200, response.text
    assert response.json()["shipping_address"]["line1"] == "12 Oak Lane"


@pytest.mark.parametrize(
    "path",
    [
        f"/orders/{FAILING_ORDER}",
        f"/orders/{PLACED_FAILING_ORDER}",
        "/customers/1",
        "/customers/1/orders",
        "/customers/1/refunds",
    ],
)
def test_reads_of_listed_orders_are_unaffected(faulty: TestClient, path: str) -> None:
    response = faulty.get(path)

    assert response.status_code == 200, response.text


def test_ticket_for_a_listed_order_can_still_be_created(faulty: TestClient) -> None:
    # Escalation must still work while the order's writes fail.
    body = {
        "customer_id": 1,
        "order_id": FAILING_ORDER,
        "reason": "tool_failures",
        "summary": "Refunds kept failing.",
    }

    response = faulty.post("/tickets", json=body)

    assert response.status_code == 201, response.text


def test_a_load_without_the_list_injects_no_fault(client: TestClient) -> None:
    load(client, _fixture())

    assert refund(client, FAILING_ORDER).status_code == 201
    assert change_address(client, PLACED_FAILING_ORDER).status_code == 200


def test_an_empty_list_injects_no_fault(client: TestClient) -> None:
    load(client, _fixture([]))

    assert refund(client, FAILING_ORDER).status_code == 201


def test_load_result_does_not_count_the_list_as_a_table(client: TestClient) -> None:
    counts = load(client, _fixture([FAILING_ORDER]))

    assert "failing_write_orders" not in counts


# Reset and reload


def test_reset_clears_the_list(faulty: TestClient) -> None:
    assert faulty.post("/admin/reset").status_code == 200

    # The seed data has a delivered order 1001 belonging to customer 1.
    response = refund(faulty, FAILING_ORDER)

    assert response.status_code == 201, response.text


def test_a_new_load_replaces_the_list(faulty: TestClient) -> None:
    load(faulty, _fixture([WORKING_ORDER]))

    assert refund(faulty, FAILING_ORDER).status_code == 201
    assert_injected_fault(refund(faulty, WORKING_ORDER))


def test_a_new_load_without_the_list_clears_it(faulty: TestClient) -> None:
    load(faulty, _fixture())

    assert refund(faulty, FAILING_ORDER).status_code == 201
    assert change_address(faulty, PLACED_FAILING_ORDER).status_code == 200


def test_a_rejected_load_leaves_the_list_and_the_data_as_they_were(
    faulty: TestClient, migrated_engine: Engine
) -> None:
    bad = _fixture([9999])

    assert_error(faulty.post("/admin/load", json=bad), 422, "invalid_input")

    assert_injected_fault(refund(faulty, FAILING_ORDER))
    assert count_rows(migrated_engine, "orders") == 4


# Validation of the list


@pytest.mark.parametrize(
    "failing",
    [
        [9999],
        [FAILING_ORDER, FAILING_ORDER],
        ["1001"],
        [0],
        [True],
        [2_147_483_647],
        "1001",
    ],
    ids=[
        "unknown-order",
        "repeated",
        "text-id",
        "zero",
        "boolean",
        "above-fixture-id-range",
        "not-a-list",
    ],
)
def test_invalid_failing_write_orders_is_rejected_and_writes_nothing(
    client: TestClient, migrated_engine: Engine, failing: Any
) -> None:
    load(client, FixtureBuilder().customer(77).order(7001, 77).build())

    assert_error(client.post("/admin/load", json=_fixture(failing)), 422, "invalid_input")

    assert count_rows(migrated_engine, "orders") == 1
    assert client.get("/orders/7001").status_code == 200


# Absent when admin routes are off


def test_listed_writes_fail_when_the_list_is_set_on_an_admin_enabled_store(
    client: TestClient,
) -> None:
    # Proves the state the next test sets is the one the fault reads.
    load(client, _fixture())
    client.app.state.failing_write_orders = frozenset({FAILING_ORDER})  # type: ignore[attr-defined]

    assert_injected_fault(refund(client, FAILING_ORDER))


def test_no_fault_is_injected_when_admin_routes_are_off(
    client: TestClient, client_admin_disabled: TestClient, migrated_engine: Engine
) -> None:
    load(client, _fixture())
    client_admin_disabled.app.state.failing_write_orders = frozenset(  # type: ignore[attr-defined]
        {FAILING_ORDER, PLACED_FAILING_ORDER}
    )

    assert refund(client_admin_disabled, FAILING_ORDER).status_code == 201
    assert change_address(client_admin_disabled, PLACED_FAILING_ORDER).status_code == 200
    assert count_rows(migrated_engine, "refunds") == 1
