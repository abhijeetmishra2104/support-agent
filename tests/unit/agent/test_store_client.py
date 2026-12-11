"""The HTTP client the tools use to read the store."""

from collections.abc import Callable
from datetime import datetime
from functools import partial
from typing import Any, get_args

import httpx2
import pytest

from agent.tools.store_client import (
    MAX_DB_INT,
    STORE_TIMEOUT_SECONDS,
    StoreNotFound,
    StoreUnavailable,
    validate_id,
)
from tests.agent_fakes import (
    SUMMARY_FIELDS,
    UnavailableKind,
    default_store,
    order_body,
    store_client,
    unavailable_transport,
)


def test_store_limits() -> None:
    assert MAX_DB_INT == 2_147_483_647
    assert STORE_TIMEOUT_SECONDS == 5.0


@pytest.mark.parametrize("value", [1, 1001, MAX_DB_INT])
def test_validate_id_accepts_ids_the_database_can_hold(value: int) -> None:
    assert validate_id(value) == value


@pytest.mark.parametrize(
    "value",
    [0, -1, MAX_DB_INT + 1, True, False, "1", 1.0, 1.5, None],
    ids=["zero", "negative", "too-big", "true", "false", "string", "float-int", "float", "none"],
)
def test_validate_id_rejects_anything_but_a_positive_database_integer(value: object) -> None:
    with pytest.raises(ValueError):
        validate_id(value)


def test_get_order_reads_the_order() -> None:
    order = store_client(default_store().transport).get_order(1001, owner_id=1)

    assert order.id == 1001
    assert order.customer_id == 1
    assert order.status == "delivered"
    assert order.items[0].name == "Fountain pen"
    assert order.shipping_address.city == "Springfield"


def test_list_orders_reads_the_customers_orders() -> None:
    orders = store_client(default_store().transport).list_orders(1)

    assert {order.id for order in orders} == {1001, 1002}


def test_get_customer_reads_the_profile() -> None:
    customer = store_client(default_store().transport).get_customer(2)

    assert (customer.id, customer.name) == (2, "Grace Hopper")


def test_missing_order_raises_not_found() -> None:
    with pytest.raises(StoreNotFound):
        store_client(default_store().transport).get_order(999_999, owner_id=1)


def test_missing_customer_raises_not_found() -> None:
    client = store_client(default_store().transport)

    with pytest.raises(StoreNotFound):
        client.get_customer(999_999)
    with pytest.raises(StoreNotFound):
        client.list_orders(999_999)


@pytest.mark.parametrize("bad_id", [0, MAX_DB_INT + 1])
def test_client_revalidates_ids_before_any_request(bad_id: int) -> None:
    store = default_store()
    client = store_client(store.transport)

    calls: list[Callable[[int], object]] = [
        partial(client.get_order, owner_id=1),
        client.get_customer,
        client.list_orders,
    ]
    for call in calls:
        with pytest.raises(ValueError):
            call(bad_id)

    assert store.requests == []


@pytest.mark.parametrize("kind", get_args(UnavailableKind))
def test_transport_failures_raise_store_unavailable(kind: UnavailableKind) -> None:
    with pytest.raises(StoreUnavailable):
        store_client(unavailable_transport(kind)).get_order(1001, owner_id=1)


# Ownership is checked before the order is fully read: another customer's order is "not
# found" even when its body would not pass validation, so whether it exists, and what
# shape it has, never shows through as a different result.


def _order_store(order: dict[str, Any]) -> httpx2.MockTransport:
    return httpx2.MockTransport(lambda _: httpx2.Response(200, json=order))


def test_get_order_of_another_customer_raises_not_found() -> None:
    with pytest.raises(StoreNotFound):
        store_client(default_store().transport).get_order(1007, owner_id=1)


def test_get_order_owner_id_is_keyword_only() -> None:
    client = store_client(default_store().transport)

    with pytest.raises(TypeError):
        client.get_order(1001, 1)  # type: ignore[call-arg]


def _without_time_zone(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).replace(tzinfo=None).isoformat()


def _drifted(change: str) -> dict[str, Any]:
    order = order_body(1007, 2, product="Bluetooth speaker", total_cents=8000)
    if change.startswith("naive-"):
        # A time with no time zone could be read as any zone and shift the refund window.
        field = change.removeprefix("naive-").replace("-", "_")
        order[field] = _without_time_zone(order[field])
    elif change == "unknown-status":
        order["status"] = "refunded"
    elif change == "missing-items":
        del order["items"]
    elif change == "text-total":
        order["total_cents"] = "eighty dollars"
    return order


DRIFTS = [
    "unknown-status",
    "missing-items",
    "text-total",
    "naive-placed-at",
    "naive-shipped-at",
    "naive-delivered-at",
]


def test_order_list_with_a_time_without_a_time_zone_is_unavailable() -> None:
    order = order_body(1001, 1, product="Fountain pen", total_cents=4500)
    summary = {k: order[k] for k in SUMMARY_FIELDS}
    summary["placed_at"] = _without_time_zone(summary["placed_at"])
    transport = httpx2.MockTransport(lambda _: httpx2.Response(200, json=[summary]))

    with pytest.raises(StoreUnavailable):
        store_client(transport).list_orders(1)


@pytest.mark.parametrize("change", DRIFTS)
def test_another_customers_order_that_fails_validation_is_not_found(change: str) -> None:
    client = store_client(_order_store(_drifted(change)))

    with pytest.raises(StoreNotFound):
        client.get_order(1007, owner_id=1)


@pytest.mark.parametrize("change", DRIFTS)
def test_own_order_that_fails_validation_is_unavailable(change: str) -> None:
    client = store_client(_order_store(_drifted(change)))

    with pytest.raises(StoreUnavailable):
        client.get_order(1007, owner_id=2)


MISSING = object()


@pytest.mark.parametrize(
    "customer_id",
    [MISSING, None, "1", "2", True, 1.0],
    ids=["missing", "null", "text-own", "text-other", "true", "float"],
)
def test_order_without_a_valid_integer_owner_is_unavailable(customer_id: object) -> None:
    order = order_body(1001, 1, product="Fountain pen", total_cents=4500)
    if customer_id is MISSING:
        del order["customer_id"]
    else:
        order["customer_id"] = customer_id

    with pytest.raises(StoreUnavailable):
        store_client(_order_store(order)).get_order(1001, owner_id=1)


@pytest.mark.parametrize("body", [[], "order", 1001, None], ids=["list", "text", "int", "null"])
def test_order_body_that_is_not_an_object_is_unavailable(body: object) -> None:
    transport = httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))

    with pytest.raises(StoreUnavailable):
        store_client(transport).get_order(1001, owner_id=1)


def test_own_order_is_still_read_in_full() -> None:
    order = order_body(1001, 1, product="Fountain pen", total_cents=4500)
    store = _order_store(order)

    read = store_client(store).get_order(1001, owner_id=1)

    assert read.items[0].name == "Fountain pen"
    assert read.customer_id == 1


# A body nested deeper than the JSON parser can follow is a broken store response like any
# other: the client's contract is that it raises only StoreNotFound or StoreUnavailable.

DEPTH = 100_000
DEEP_BODIES = {
    "object": '{"customer_id": 1, "x": ' + "[" * DEPTH + "]" * DEPTH + "}",
    "array": "[" * DEPTH + "]" * DEPTH,
}


def _deep_store(body: str) -> httpx2.MockTransport:
    return httpx2.MockTransport(
        lambda _: httpx2.Response(
            200, content=body.encode(), headers={"content-type": "application/json"}
        )
    )


@pytest.mark.parametrize("body", DEEP_BODIES.values(), ids=DEEP_BODIES.keys())
def test_deeply_nested_order_body_is_unavailable(body: str) -> None:
    with pytest.raises(StoreUnavailable):
        store_client(_deep_store(body)).get_order(1001, owner_id=1)


@pytest.mark.parametrize("body", DEEP_BODIES.values(), ids=DEEP_BODIES.keys())
def test_deeply_nested_customer_body_is_unavailable(body: str) -> None:
    with pytest.raises(StoreUnavailable):
        store_client(_deep_store(body)).get_customer(1)


@pytest.mark.parametrize("body", DEEP_BODIES.values(), ids=DEEP_BODIES.keys())
def test_deeply_nested_order_list_body_is_unavailable(body: str) -> None:
    with pytest.raises(StoreUnavailable):
        store_client(_deep_store(body)).list_orders(1)
