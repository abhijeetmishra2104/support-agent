"""The store client's write methods: gated on the policy, strict about the store's answers.

Each write method takes the policy's Allowed decision, so a call that skipped the policy
check cannot be written by accident; the request body, approver included, is built inside
the client. Store failures come back as three exceptions only: StoreNotFound, StoreConflict
(a known 409 code, and nothing else from the store's answer) and StoreUnavailable.
"""

import json
from collections.abc import Callable
from datetime import timedelta
from typing import get_args

import httpx2
import pytest

from agent.policy.decisions import Allowed, Denied, MustEscalate
from agent.tools.schemas import AddressView
from agent.tools.store_client import (
    AGENT_APPROVER,
    StoreClient,
    StoreConflict,
    StoreNotFound,
    StoreUnavailable,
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
