"""The HTTP client the tools use to read and write the store."""

import json
from collections.abc import Callable
from datetime import timedelta
from functools import partial
from typing import Any, get_args

import httpx2
import pytest

from agent.policy.decisions import Allowed, Denied, MustEscalate
from agent.tools.schemas import AddressView
from agent.tools.store_client import (
    AGENT_APPROVER,
    MAX_DB_INT,
    STORE_TIMEOUT_SECONDS,
    StoreClient,
    StoreConflict,
    StoreNotFound,
    StoreUnavailable,
    validate_id,
)
from tests.agent_fakes import (
    FAKE_NOW,
    STORE_CONFLICT_MESSAGE,
    TRANSPORT_ERROR_DETAIL,
    FakeStore,
    RecordedRequest,
    UnavailableKind,
    customer_body,
    default_store,
    order_body,
    refund_body,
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


def _drifted(change: str) -> dict[str, Any]:
    order = order_body(1007, 2, product="Bluetooth speaker", total_cents=8000)
    if change == "unknown-status":
        order["status"] = "refunded"
    elif change == "missing-items":
        del order["items"]
    elif change == "text-total":
        order["total_cents"] = "eighty dollars"
    return order


DRIFTS = ["unknown-status", "missing-items", "text-total"]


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


# Writes. Each write method takes the policy's Allowed decision, so a call that skipped
# the policy check cannot be written by accident; the request body, approver included, is
# built inside the client.


def _allowed() -> Allowed:
    return Allowed(code="allowed", reason="The request meets every rule.")


NOT_ALLOWED: dict[str, object] = {
    "denied": Denied(code="order_cancelled", reason="Order 1001 is cancelled."),
    "must-escalate": MustEscalate(code="refund_above_agent_limit", reason="Above $100.00."),
    "none": None,
    "true": True,
    "string": "allowed",
}
NEW_ADDRESS = AddressView(
    line1="221B Baker Street",
    line2=None,
    city="London",
    region="Greater London",
    postal_code="NW1 6XE",
    country="GB",
)


def _placed_store() -> FakeStore:
    return FakeStore(
        customers=[customer_body(1, "Ada Lovelace", "ada@example.com")],
        orders=[order_body(1001, 1, product="Fountain pen", total_cents=4500, status="placed")],
    )


def _answering(status: int, body: object) -> httpx2.MockTransport:
    return httpx2.MockTransport(lambda _: httpx2.Response(status, json=body))


def test_store_client_exposes_no_generic_write_method() -> None:
    public = {name for name in dir(StoreClient) if not name.startswith("_")}

    assert public == {
        "get_customer",
        "list_orders",
        "get_order",
        "list_refunds",
        "create_refund",
        "change_shipping_address",
        "create_ticket",
    }


def test_agent_approver_is_agent() -> None:
    assert AGENT_APPROVER == "agent"


def test_list_refunds_reads_every_refund_on_the_customers_orders() -> None:
    store = FakeStore(
        customers=[customer_body(1, "Ada Lovelace", "ada@example.com")],
        orders=[
            order_body(1001, 1, product="Fountain pen", total_cents=4500),
            order_body(1003, 1, product="Notebook", total_cents=2000),
        ],
        refunds=[
            refund_body(1, 1001, 500, approved_by="agent", days_ago=2),
            refund_body(2, 1003, 700, approved_by="human", days_ago=40),
        ],
    )

    refunds = store_client(store.transport).list_refunds(1)

    assert [(r.id, r.order_id, r.amount_cents, r.approved_by) for r in refunds] == [
        (1, 1001, 500, "agent"),
        (2, 1003, 700, "human"),
    ]
    assert refunds[0].created_at == FAKE_NOW - timedelta(days=2)
    assert store.requests == ["/customers/1/refunds"]


def test_refund_view_does_not_carry_the_reason_text() -> None:
    store = default_store()

    refunds = store_client(store.transport).list_refunds(2)

    assert "reason" not in refunds[0].model_dump()


def test_list_refunds_of_a_missing_customer_raises_not_found() -> None:
    with pytest.raises(StoreNotFound):
        store_client(default_store().transport).list_refunds(999_999)


def test_create_refund_posts_the_amount_and_reason_approved_by_the_agent() -> None:
    store = default_store()

    refund = store_client(store.transport).create_refund(
        1001, amount_cents=4000, reason="Damaged", allowed=_allowed()
    )

    assert (refund.order_id, refund.amount_cents, refund.approved_by) == (1001, 4000, "agent")
    assert store.writes == [
        RecordedRequest(
            "POST",
            "/orders/1001/refunds",
            {"amount_cents": 4000, "reason": "Damaged", "approved_by": "agent"},
        )
    ]


@pytest.mark.parametrize("decision", NOT_ALLOWED.values(), ids=NOT_ALLOWED.keys())
def test_create_refund_without_an_allowed_decision_raises_before_any_request(
    decision: object,
) -> None:
    store = default_store()
    client = store_client(store.transport)

    with pytest.raises(TypeError):
        client.create_refund(
            1001,
            amount_cents=4000,
            reason="Damaged",
            allowed=decision,  # type: ignore[arg-type]
        )

    assert store.requests == []


def test_create_refund_takes_the_decision_as_a_keyword() -> None:
    client = store_client(default_store().transport)

    with pytest.raises(TypeError):
        client.create_refund(1001, 4000, "Damaged", _allowed())  # type: ignore[call-arg]


def test_change_shipping_address_patches_the_order() -> None:
    store = _placed_store()

    order = store_client(store.transport).change_shipping_address(
        1001, NEW_ADDRESS, allowed=_allowed()
    )

    assert order.shipping_address == NEW_ADDRESS
    assert store.writes == [
        RecordedRequest("PATCH", "/orders/1001/shipping-address", NEW_ADDRESS.model_dump())
    ]


@pytest.mark.parametrize("decision", NOT_ALLOWED.values(), ids=NOT_ALLOWED.keys())
def test_change_shipping_address_without_an_allowed_decision_raises_before_any_request(
    decision: object,
) -> None:
    store = _placed_store()
    client = store_client(store.transport)

    with pytest.raises(TypeError):
        client.change_shipping_address(1001, NEW_ADDRESS, allowed=decision)  # type: ignore[arg-type]

    assert store.requests == []


def test_create_ticket_posts_customer_order_reason_and_summary() -> None:
    store = default_store()

    ticket = store_client(store.transport).create_ticket(
        customer_id=1, order_id=1001, reason="refund_above_agent_limit", summary="Wants $150."
    )

    assert (ticket.customer_id, ticket.order_id, ticket.status) == (1, 1001, "open")
    [write] = store.writes
    assert (write.method, write.path) == ("POST", "/tickets")
    assert {k: write.body[k] for k in ("customer_id", "order_id", "reason", "summary")} == {
        "customer_id": 1,
        "order_id": 1001,
        "reason": "refund_above_agent_limit",
        "summary": "Wants $150.",
    }


def test_create_ticket_without_an_order() -> None:
    store = default_store()

    ticket = store_client(store.transport).create_ticket(
        customer_id=1, order_id=None, reason="customer_asked_for_human", summary="Wants a person."
    )

    assert ticket.order_id is None
    assert [w.body["order_id"] for w in store.writes] == [None]


# How the store's answers to a write are read


WRITES: dict[str, Callable[[StoreClient], object]] = {
    "refund": lambda c: c.create_refund(1001, amount_cents=4000, reason="x", allowed=_allowed()),
    "address": lambda c: c.change_shipping_address(1001, NEW_ADDRESS, allowed=_allowed()),
    "ticket": lambda c: c.create_ticket(customer_id=1, order_id=1001, reason="x", summary="y"),
}
KNOWN_CONFLICTS = {
    "refund": ["order_cancelled", "order_fully_refunded", "refund_exceeds_remaining"],
    "address": ["order_cancelled", "address_change_after_shipping"],
    "ticket": ["order_customer_mismatch"],
}
CONFLICT_CASES = [(write, code) for write, codes in KNOWN_CONFLICTS.items() for code in codes]


@pytest.mark.parametrize(("write", "code"), CONFLICT_CASES)
def test_known_conflict_raises_store_conflict_with_only_its_code(write: str, code: str) -> None:
    transport = _answering(409, {"code": code, "message": STORE_CONFLICT_MESSAGE})

    with pytest.raises(StoreConflict) as raised:
        WRITES[write](store_client(transport))

    assert raised.value.code == code
    assert STORE_CONFLICT_MESSAGE not in str(raised.value)


@pytest.mark.parametrize("write", WRITES)
def test_unknown_conflict_code_is_unavailable(write: str) -> None:
    transport = _answering(409, {"code": "something_new", "message": STORE_CONFLICT_MESSAGE})

    with pytest.raises(StoreUnavailable):
        WRITES[write](store_client(transport))


@pytest.mark.parametrize("write", WRITES)
def test_validation_error_from_the_store_is_unavailable(write: str) -> None:
    transport = _answering(422, {"code": "validation_error", "message": "Bad body."})

    with pytest.raises(StoreUnavailable):
        WRITES[write](store_client(transport))


@pytest.mark.parametrize("write", WRITES)
def test_write_on_a_missing_order_raises_not_found(write: str) -> None:
    transport = _answering(404, {"code": "order_not_found", "message": "Order 1001 is missing."})

    with pytest.raises(StoreNotFound):
        WRITES[write](store_client(transport))


def _with_write_status(store: FakeStore, status: int) -> httpx2.MockTransport:
    """The fake store, except that writes answer with `status` and their usual body."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        response = store.transport.handle_request(request)
        if request.method == "GET":
            return response
        return httpx2.Response(status, json=json.loads(response.content))

    return httpx2.MockTransport(answer)


@pytest.mark.parametrize(
    ("write", "wrong_status"), [("refund", 200), ("ticket", 200), ("address", 201)]
)
def test_write_answered_with_an_unexpected_success_status_is_unavailable(
    write: str, wrong_status: int
) -> None:
    # Creates must answer 201 and the address change 200; anything else is not trusted.
    store = _placed_store() if write == "address" else default_store()

    with pytest.raises(StoreUnavailable):
        WRITES[write](store_client(_with_write_status(store, wrong_status)))


@pytest.mark.parametrize("kind", get_args(UnavailableKind))
@pytest.mark.parametrize("write", WRITES)
def test_write_to_an_unavailable_store_raises_without_transport_details(
    kind: UnavailableKind, write: str
) -> None:
    with pytest.raises(StoreUnavailable) as raised:
        WRITES[write](store_client(unavailable_transport(kind)))

    assert TRANSPORT_ERROR_DETAIL not in str(raised.value)
    assert "store.test" not in str(raised.value)
    assert raised.value.__cause__ is None
