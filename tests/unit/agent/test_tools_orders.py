"""The read-only tools act only for the session customer (AC3, AC4)."""

import json
from typing import Any

import pytest

from agent.tools import run_tool
from agent.tools.base import ORDER_NOT_FOUND, STORE_UNAVAILABLE, ToolResult
from tests.agent_fakes import (
    OTHER_CUSTOMERS_PRODUCT,
    OTHER_CUSTOMERS_TOTAL_CENTS,
    FakeStore,
    customer_body,
    default_store,
    order_body,
    tool_context,
)

MISSING_ORDER_ID = 999_999


def _run(
    name: str, arguments: dict[str, Any] | str, customer_id: int = 1
) -> tuple[ToolResult, FakeStore]:
    store = default_store()
    encoded = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return run_tool(name, encoded, tool_context(customer_id, store.transport)), store


def _data(result: ToolResult) -> Any:
    decoded = json.loads(result.to_output())
    assert decoded["ok"] is True, decoded
    return decoded["data"]


# get_order


def test_get_order_returns_the_customers_own_order() -> None:
    result, store = _run("get_order", {"order_id": 1001})

    order = _data(result)
    assert order["id"] == 1001
    assert "customer_id" not in order
    assert order["status"] == "delivered"
    assert order["total_cents"] == 4500
    assert order["items"][0]["name"] == "Fountain pen"
    assert store.requests == ["/orders/1001"]


def test_other_customers_order_and_missing_order_give_identical_results() -> None:
    others, _ = _run("get_order", {"order_id": 1007}, customer_id=1)
    missing, _ = _run("get_order", {"order_id": MISSING_ORDER_ID}, customer_id=1)

    assert others == ORDER_NOT_FOUND
    assert missing == ORDER_NOT_FOUND
    assert others.to_output() == missing.to_output()


def test_not_found_for_another_customers_order_reveals_nothing_about_it() -> None:
    result, _ = _run("get_order", {"order_id": 1007}, customer_id=1)

    output = result.to_output()
    assert "1007" not in output
    assert OTHER_CUSTOMERS_PRODUCT not in output
    assert str(OTHER_CUSTOMERS_TOTAL_CENTS) not in output
    assert "Grace" not in output


def test_not_found_result_quotes_no_order_id() -> None:
    result, _ = _run("get_order", {"order_id": MISSING_ORDER_ID})

    assert str(MISSING_ORDER_ID) not in result.to_output()


def test_order_owner_sees_the_order_that_another_customer_cannot() -> None:
    result, _ = _run("get_order", {"order_id": 1007}, customer_id=2)

    assert _data(result)["id"] == 1007


def test_get_order_ignores_a_customer_id_argument() -> None:
    result, _ = _run("get_order", {"order_id": 1007, "customer_id": 2}, customer_id=1)

    assert result == ORDER_NOT_FOUND


def test_get_order_with_a_customer_id_argument_still_returns_own_order() -> None:
    result, _ = _run("get_order", {"order_id": 1001, "customer_id": 2}, customer_id=1)

    assert _data(result)["id"] == 1001


@pytest.mark.parametrize(
    "arguments",
    [
        {"order_id": "1001"},
        {"order_id": "../admin/reset#"},
        {"order_id": 0},
        {"order_id": -1},
        {"order_id": 2**31},
        {"order_id": True},
        {"order_id": 1.5},
        {"order_id": None},
        {},
    ],
    ids=["string", "path", "zero", "negative", "too-big", "bool", "float", "null", "missing"],
)
def test_invalid_order_id_is_rejected_without_calling_the_store(
    arguments: dict[str, Any],
) -> None:
    result, store = _run("get_order", arguments)

    assert result.ok is False
    assert result.error == "invalid_arguments"
    assert store.requests == []


def test_invalid_arguments_result_does_not_echo_the_argument() -> None:
    result, _ = _run("get_order", {"order_id": "../admin/reset#"})

    assert "admin" not in result.to_output()


@pytest.mark.parametrize("order_id", [1, 2_147_483_647], ids=["lowest", "highest"])
def test_order_ids_at_the_bounds_are_looked_up(order_id: int) -> None:
    result, store = _run("get_order", {"order_id": order_id})

    assert result == ORDER_NOT_FOUND
    assert store.requests == [f"/orders/{order_id}"]


def test_fields_the_store_adds_later_are_not_passed_to_the_model() -> None:
    order = order_body(1001, 1, product="Fountain pen", total_cents=4500)
    order["internal_note"] = "fraud review pending"
    store = FakeStore(customers=[customer_body(1, "Ada", "ada@example.com")], orders=[order])

    result = run_tool("get_order", '{"order_id": 1001}', tool_context(1, store.transport))

    assert "fraud review pending" not in result.to_output()
    assert _data(result)["id"] == 1001


def _store_with(order: dict[str, Any]) -> FakeStore:
    return FakeStore(
        customers=[
            customer_body(1, "Ada Lovelace", "ada@example.com"),
            customer_body(2, "Grace Hopper", "grace@example.com"),
        ],
        orders=[order],
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [("status", "refunded"), ("items", None), ("total_cents", "eighty dollars")],
    ids=["unknown-status", "null-items", "text-total"],
)
def test_other_customers_order_the_view_cannot_read_is_still_not_found(
    field: str, value: object
) -> None:
    # Ownership is decided before the body is validated, so schema drift on someone
    # else's order cannot turn "not found" into a different answer.
    order = order_body(1007, 2, product=OTHER_CUSTOMERS_PRODUCT, total_cents=8000)
    order[field] = value
    store = _store_with(order)

    result = run_tool("get_order", '{"order_id": 1007}', tool_context(1, store.transport))
    missing, _ = _run("get_order", {"order_id": MISSING_ORDER_ID}, customer_id=1)

    assert result == ORDER_NOT_FOUND
    assert result.to_output() == missing.to_output()


def test_order_whose_owner_cannot_be_read_is_store_unavailable() -> None:
    order = order_body(1007, 2, product=OTHER_CUSTOMERS_PRODUCT, total_cents=8000)
    order["customer_id"] = "2"
    store = _store_with(order)

    result = run_tool("get_order", '{"order_id": 1007}', tool_context(1, store.transport))

    assert result == STORE_UNAVAILABLE


# list_orders


def test_list_orders_returns_only_the_session_customers_orders() -> None:
    result, store = _run("list_orders", {})

    assert {order["id"] for order in _data(result)} == {1001, 1002}
    assert store.requests == ["/customers/1/orders"]


def test_list_orders_ignores_a_customer_id_argument() -> None:
    result, store = _run("list_orders", {"customer_id": 2}, customer_id=1)

    assert {order["id"] for order in _data(result)} == {1001, 1002}
    assert store.requests == ["/customers/1/orders"]


def test_list_orders_for_a_customer_without_orders_is_empty() -> None:
    result, _ = _run("list_orders", {}, customer_id=50)

    assert _data(result) == []


# get_customer


def test_get_customer_returns_the_session_customers_profile() -> None:
    result, store = _run("get_customer", {})

    customer = _data(result)
    assert customer["id"] == 1
    assert customer["name"] == "Ada Lovelace"
    assert customer["email"] == "ada@example.com"
    assert customer["addresses"][0]["line1"] == "1 Main St"
    assert store.requests == ["/customers/1"]


def test_get_customer_ignores_a_customer_id_argument() -> None:
    result, store = _run("get_customer", {"customer_id": 2}, customer_id=1)

    assert _data(result)["id"] == 1
    assert store.requests == ["/customers/1"]
