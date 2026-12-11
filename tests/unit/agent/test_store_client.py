"""The HTTP client the tools use to read the store."""

from typing import get_args

import pytest

from agent.tools.store_client import (
    MAX_DB_INT,
    STORE_TIMEOUT_SECONDS,
    StoreNotFound,
    StoreUnavailable,
    validate_id,
)
from tests.agent_fakes import (
    UnavailableKind,
    default_store,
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
    order = store_client(default_store().transport).get_order(1001)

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
        store_client(default_store().transport).get_order(999_999)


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

    for call in (client.get_order, client.get_customer, client.list_orders):
        with pytest.raises(ValueError):
            call(bad_id)

    assert store.requests == []


@pytest.mark.parametrize("kind", get_args(UnavailableKind))
def test_transport_failures_raise_store_unavailable(kind: UnavailableKind) -> None:
    with pytest.raises(StoreUnavailable):
        store_client(unavailable_transport(kind)).get_order(1001)
