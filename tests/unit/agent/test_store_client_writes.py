"""The store client's write methods: gated on the policy, strict about the store's answers.

Each write method takes the policy's Allowed decision, so a call that skipped the policy
check cannot be written by accident, and the decision must be for this very write: the
same action, the same order and, for a refund, the same amount. The request body,
approver included, is built inside the client. Store failures come back as three
exceptions only: StoreNotFound, StoreConflict (a known 409 code, and nothing else from the
store's answer) and StoreUnavailable.
"""

import json
from collections.abc import Callable
from datetime import timedelta
from typing import Any, get_args

import httpx2
import pytest

import agent.tools.addresses
import agent.tools.refunds
import agent.tools.store_client
from agent.policy.decisions import Allowed, Denied, MustEscalate
from agent.tools.schemas import AddressView
from agent.tools.store_client import (
    AGENT_APPROVER,
    MAX_DB_INT,
    StoreClient,
    StoreConflict,
    StoreNotFound,
    StoreUnavailable,
)
from tests.agent_fakes import (
    AGENT_LIMITS,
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
    sent_key,
    store_client,
    unavailable_transport,
)


def _refund_allowed(order_id: int = 1001, amount_cents: int = 4000) -> Allowed:
    """A refund decision, written by hand: in the agent only the policy builds these."""
    return Allowed(
        code="allowed",
        reason="The request meets every rule.",
        action="refund",
        order_id=order_id,
        amount_cents=amount_cents,
    )


def _address_allowed(order_id: int = 1001) -> Allowed:
    return Allowed(
        code="allowed",
        reason="The order has not shipped.",
        action="address",
        order_id=order_id,
        amount_cents=None,
    )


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
        "add_ticket_note",
        "get_ticket",
        "verify_customer",
        "verify_staff",
        "list_tickets",
        "get_ticket_for_staff",
        "reply_to_ticket",
        "close_ticket",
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
        1001, amount_cents=4000, reason="Damaged", allowed=_refund_allowed()
    )

    assert (refund.order_id, refund.amount_cents, refund.approved_by) == (1001, 4000, "agent")
    assert store.writes == [
        RecordedRequest(
            "POST",
            "/orders/1001/refunds",
            {
                "amount_cents": 4000,
                "reason": "Damaged",
                "approved_by": "agent",
                "agent_limits": AGENT_LIMITS,
                "idempotency_key": sent_key(store.writes[0].body),
            },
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
    allowed = _refund_allowed()

    with pytest.raises(TypeError):
        client.create_refund(1001, 4000, "Damaged", allowed)  # type: ignore[call-arg]


# A decision approves one write only: the action, order and amount it was made for


WRONG_REFUND_DECISIONS: dict[str, Callable[[], Allowed]] = {
    "address-decision": lambda: _address_allowed(1001),
    "another-order": lambda: _refund_allowed(order_id=1002, amount_cents=4000),
    "larger-amount": lambda: _refund_allowed(order_id=1001, amount_cents=4001),
    "smaller-amount": lambda: _refund_allowed(order_id=1001, amount_cents=3999),
}


@pytest.mark.parametrize(
    "decision", WRONG_REFUND_DECISIONS.values(), ids=WRONG_REFUND_DECISIONS.keys()
)
def test_create_refund_with_a_decision_for_another_write_raises_before_any_request(
    decision: Callable[[], Allowed],
) -> None:
    store = default_store()
    client = store_client(store.transport)
    allowed = decision()

    with pytest.raises(ValueError):
        client.create_refund(1001, amount_cents=4000, reason="Damaged", allowed=allowed)

    assert store.requests == []


WRONG_ADDRESS_DECISIONS: dict[str, Callable[[], Allowed]] = {
    "refund-decision": lambda: _refund_allowed(order_id=1001, amount_cents=4000),
    "another-order": lambda: _address_allowed(1002),
}


@pytest.mark.parametrize(
    "decision", WRONG_ADDRESS_DECISIONS.values(), ids=WRONG_ADDRESS_DECISIONS.keys()
)
def test_change_shipping_address_with_a_decision_for_another_write_raises_before_any_request(
    decision: Callable[[], Allowed],
) -> None:
    store = _placed_store()
    client = store_client(store.transport)
    allowed = decision()

    with pytest.raises(ValueError):
        client.change_shipping_address(1001, NEW_ADDRESS, allowed=allowed)

    assert store.requests == []


# The amount is checked as an amount, not as an id


@pytest.mark.parametrize("amount", [0, -1, MAX_DB_INT + 1], ids=["zero", "negative", "too-big"])
def test_create_refund_rejects_an_amount_the_store_cannot_take_naming_the_amount(
    amount: int,
) -> None:
    # The decision matches the amount, so the only thing wrong is the amount itself.
    store = default_store()
    client = store_client(store.transport)
    allowed = _refund_allowed(amount_cents=amount)

    with pytest.raises(ValueError, match="amount"):
        client.create_refund(1001, amount_cents=amount, reason="Damaged", allowed=allowed)

    assert store.requests == []


def test_change_shipping_address_patches_the_order() -> None:
    store = _placed_store()

    order = store_client(store.transport).change_shipping_address(
        1001, NEW_ADDRESS, allowed=_address_allowed()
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


HANDOFF: dict[str, Any] = {
    "source": "fallback",
    "trigger": "model_requested",
    "customer_goal": "The customer asked for help that needs a person.",
    "order_id": None,
    "checked": [],
    "tried": [],
    "stop_reason": "The agent escalated the conversation.",
    "next_step": "Read the transcript and contact the customer.",
}
TRANSCRIPT: list[dict[str, Any]] = [
    {"kind": "user", "text": "I want a person."},
    {"kind": "tool_call", "tool_name": "escalate_to_human", "arguments": "{}"},
]


def _create_ticket(client: StoreClient, order_id: int | None = 1001, **overrides: Any) -> Any:
    fields: dict[str, Any] = {
        "customer_id": 1,
        "order_id": order_id,
        "reason": "x",
        "summary": "y",
        "handoff": HANDOFF,
        "transcript": TRANSCRIPT,
        **overrides,
    }
    return client.create_ticket(**fields)


def test_create_ticket_posts_customer_order_reason_summary_handoff_and_transcript() -> None:
    store = default_store()

    ticket = _create_ticket(
        store_client(store.transport), reason="refund_above_agent_limit", summary="Wants $150."
    )

    assert (ticket.customer_id, ticket.order_id, ticket.status) == (1, 1001, "open")
    [write] = store.writes
    assert (write.method, write.path) == ("POST", "/tickets")
    assert write.body == {
        "customer_id": 1,
        "order_id": 1001,
        "reason": "refund_above_agent_limit",
        "summary": "Wants $150.",
        "handoff": HANDOFF,
        "transcript": TRANSCRIPT,
    }


def test_create_ticket_without_an_order() -> None:
    store = default_store()

    ticket = _create_ticket(store_client(store.transport), order_id=None)

    assert ticket.order_id is None
    assert [w.body["order_id"] for w in store.writes] == [None]


# Notes on a ticket, and reading a ticket back


def _store_with_ticket(customer_id: int = 1) -> tuple[FakeStore, int]:
    store = default_store()
    ticket = _create_ticket(store_client(store.transport), order_id=None, customer_id=customer_id)
    store.calls.clear()
    store.requests.clear()
    return store, ticket.id


def test_add_ticket_note_posts_the_body_to_the_tickets_notes() -> None:
    store, ticket_id = _store_with_ticket()

    ticket = store_client(store.transport).add_ticket_note(
        ticket_id, body="Escalated again (model_requested): asked again"
    )

    assert (ticket.id, ticket.status) == (ticket_id, "open")
    assert store.writes == [
        RecordedRequest(
            "POST",
            f"/tickets/{ticket_id}/notes",
            {"body": "Escalated again (model_requested): asked again"},
        )
    ]
    assert [n["body"] for n in store.ticket(ticket_id)["notes"]] == [
        "Escalated again (model_requested): asked again"
    ]


def test_add_ticket_note_on_a_closed_ticket_raises_ticket_closed() -> None:
    store, ticket_id = _store_with_ticket()
    store.close_ticket(ticket_id)

    with pytest.raises(StoreConflict) as raised:
        store_client(store.transport).add_ticket_note(ticket_id, body="again")

    assert raised.value.code == "ticket_closed"


def test_add_ticket_note_on_a_missing_ticket_raises_not_found() -> None:
    with pytest.raises(StoreNotFound):
        store_client(default_store().transport).add_ticket_note(999, body="again")


def test_add_ticket_note_answered_200_is_unavailable() -> None:
    store, ticket_id = _store_with_ticket()

    with pytest.raises(StoreUnavailable):
        store_client(_with_write_status(store, 200)).add_ticket_note(ticket_id, body="again")


@pytest.mark.parametrize("kind", get_args(UnavailableKind))
def test_add_ticket_note_to_an_unavailable_store_raises_unavailable(kind: UnavailableKind) -> None:
    with pytest.raises(StoreUnavailable) as raised:
        store_client(unavailable_transport(kind)).add_ticket_note(1, body="again")

    assert TRANSPORT_ERROR_DETAIL not in str(raised.value)


def test_get_ticket_returns_the_ticket_with_its_replies_oldest_first() -> None:
    store, ticket_id = _store_with_ticket()
    store.add_reply(ticket_id, "We are looking into it.", at=FAKE_NOW - timedelta(hours=2))
    store.add_reply(ticket_id, "Refund approved.", at=FAKE_NOW - timedelta(hours=1))

    ticket = store_client(store.transport).get_ticket(ticket_id, owner_id=1)

    assert (ticket.id, ticket.customer_id, ticket.status) == (ticket_id, 1, "open")
    assert [r.body for r in ticket.replies] == ["We are looking into it.", "Refund approved."]
    assert ticket.replies[0].created_at == FAKE_NOW - timedelta(hours=2)
    assert store.requests == [f"/tickets/{ticket_id}"]


def test_get_ticket_shows_a_closed_ticket_as_closed() -> None:
    store, ticket_id = _store_with_ticket()
    store.close_ticket(ticket_id)

    assert store_client(store.transport).get_ticket(ticket_id, owner_id=1).status == "closed"


def test_get_ticket_of_another_customer_is_not_found() -> None:
    store, ticket_id = _store_with_ticket(customer_id=2)

    with pytest.raises(StoreNotFound):
        store_client(store.transport).get_ticket(ticket_id, owner_id=1)


def test_get_ticket_of_another_customer_is_not_found_even_when_its_body_is_broken() -> None:
    transport = _answering(200, {"id": 5, "customer_id": 2, "replies": "not a list"})

    with pytest.raises(StoreNotFound):
        store_client(transport).get_ticket(5, owner_id=1)


def test_get_ticket_that_does_not_exist_is_not_found() -> None:
    with pytest.raises(StoreNotFound):
        store_client(default_store().transport).get_ticket(999, owner_id=1)


def test_get_ticket_with_a_reply_time_without_a_time_zone_is_unavailable() -> None:
    store, ticket_id = _store_with_ticket()
    reply = store.add_reply(ticket_id, "Hello.")
    reply["created_at"] = _naive(0)

    with pytest.raises(StoreUnavailable):
        store_client(store.transport).get_ticket(ticket_id, owner_id=1)


@pytest.mark.parametrize("kind", get_args(UnavailableKind))
def test_get_ticket_from_an_unavailable_store_raises_unavailable(kind: UnavailableKind) -> None:
    with pytest.raises(StoreUnavailable):
        store_client(unavailable_transport(kind)).get_ticket(1, owner_id=1)


# How the store's answers to a write are read


WRITES: dict[str, Callable[[StoreClient], object]] = {
    "refund": lambda c: c.create_refund(
        1001, amount_cents=4000, reason="x", allowed=_refund_allowed()
    ),
    "address": lambda c: c.change_shipping_address(1001, NEW_ADDRESS, allowed=_address_allowed()),
    "ticket": lambda c: _create_ticket(c),
}
KNOWN_CONFLICTS = {
    "refund": [
        "order_cancelled",
        "order_fully_refunded",
        "refund_exceeds_remaining",
        "refund_above_agent_limit",
        "agent_refund_limit_reached",
    ],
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


def test_each_handler_words_exactly_the_conflicts_its_route_is_known_to_answer() -> None:
    # Every code the client lets through as StoreConflict has its own wording in the
    # handler, and the handler words no code the client would never pass on.
    assert set(agent.tools.refunds._STORE_REFUSALS) == set(
        agent.tools.store_client._REFUND_CONFLICTS
    )
    assert set(agent.tools.addresses._STORE_REFUSALS) == set(
        agent.tools.store_client._ADDRESS_CONFLICTS
    )


def test_client_conflict_lists_match_the_store_routes() -> None:
    assert set(agent.tools.store_client._REFUND_CONFLICTS) == set(KNOWN_CONFLICTS["refund"])
    assert set(agent.tools.store_client._ADDRESS_CONFLICTS) == set(KNOWN_CONFLICTS["address"])
    assert set(agent.tools.store_client._TICKET_CONFLICTS) == set(KNOWN_CONFLICTS["ticket"])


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


# Times without a time zone are a broken answer, not something to guess at


def _naive(days_ago: float) -> str:
    return (FAKE_NOW - timedelta(days=days_ago)).replace(tzinfo=None).isoformat()


def test_refund_list_with_a_time_without_a_time_zone_is_unavailable() -> None:
    refund = refund_body(1, 1001, 500, days_ago=2)
    refund["created_at"] = _naive(2)

    with pytest.raises(StoreUnavailable):
        store_client(_answering(200, [refund])).list_refunds(1)


def test_created_refund_with_a_time_without_a_time_zone_is_unavailable() -> None:
    refund = refund_body(100, 1001, 4000, days_ago=0)
    refund["created_at"] = _naive(0)

    with pytest.raises(StoreUnavailable):
        store_client(_answering(201, refund)).create_refund(
            1001, amount_cents=4000, reason="x", allowed=_refund_allowed()
        )


def test_created_ticket_with_a_time_without_a_time_zone_is_unavailable() -> None:
    ticket: dict[str, Any] = {
        "id": 1,
        "customer_id": 1,
        "order_id": None,
        "status": "open",
        "created_at": _naive(0),
    }

    with pytest.raises(StoreUnavailable):
        _create_ticket(store_client(_answering(201, ticket)), order_id=None)
