"""The store client and the store's service token (feature 12, AC6 the agent's side).

`make_store_client(base_url, service_token)` sends `Authorization: Bearer <token>` on every
call, read or write, so every refund and address change the store accepts came through the
agent. A 401 from the store (a missing or wrong token) is the store being unusable for the
agent: StoreUnavailable, logged without the token. The client also gains the sign-in checks
(a 401 `invalid_credentials` there is a wrong password, so None) and the console's ticket
calls.

The HTTP client is pointed at the fake store by wrapping `httpx2.Client`, so the test sees
exactly the headers `make_store_client` set up.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any

import httpx2
import pytest

from agent.policy.decisions import Allowed
from agent.tools.schemas import AddressView
from agent.tools.store_client import (
    StoreClient,
    StoreConflict,
    StoreUnavailable,
    make_store_client,
)
from tests.agent_fakes import (
    CUSTOMER_PASSWORDS,
    STAFF_ACCOUNT,
    STORE_BASE_URL,
    FakeStore,
    customer_body,
    default_store,
    order_body,
)

TOKEN = "agent-unit-service-token-0123456789abcdef"  # gitleaks:allow
BEARER = f"Bearer {TOKEN}"
ADA_EMAIL = "ada@example.com"
ADA_PASSWORD = CUSTOMER_PASSWORDS[ADA_EMAIL]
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
NEW_ADDRESS = AddressView(
    line1="221B Baker Street",
    line2=None,
    city="London",
    region="Greater London",
    postal_code="NW1 6XE",
    country="GB",
)


@pytest.fixture
def store() -> FakeStore:
    store = default_store()
    # A placed order, so the address change is accepted.
    store.orders[1003] = order_body(1003, 1, product="Notebook", total_cents=1200, status="placed")
    return store


def _pointed_at(monkeypatch: pytest.MonkeyPatch, transport: httpx2.BaseTransport) -> None:
    real_client = httpx2.Client

    def client(*args: Any, **kwargs: Any) -> httpx2.Client:
        return real_client(*args, **{**kwargs, "transport": transport})

    # The store client module refers to httpx2.Client when it builds its client.
    monkeypatch.setattr(httpx2, "Client", client)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, store: FakeStore) -> Iterator[StoreClient]:
    _pointed_at(monkeypatch, store.transport)
    yield make_store_client(STORE_BASE_URL, TOKEN)


def _refund_allowed() -> Allowed:
    return Allowed(
        code="allowed",
        reason="The request meets every rule.",
        action="refund",
        order_id=1001,
        amount_cents=1000,
    )


def _address_allowed() -> Allowed:
    return Allowed(
        code="allowed",
        reason="The order has not shipped.",
        action="address",
        order_id=1003,
        amount_cents=None,
    )


def _open_ticket(client: StoreClient) -> int:
    ticket = client.create_ticket(
        customer_id=1,
        order_id=None,
        reason="asked",
        summary="Wants a person.",
        handoff=HANDOFF,
        transcript=[],
    )
    return ticket.id


# Every method, by name: what it calls the store with.
CALLS: dict[str, Callable[[StoreClient], object]] = {
    "get_customer": lambda c: c.get_customer(1),
    "list_orders": lambda c: c.list_orders(1),
    "list_refunds": lambda c: c.list_refunds(1),
    "get_order": lambda c: c.get_order(1001, owner_id=1),
    "get_ticket": lambda c: c.get_ticket(_open_ticket(c), owner_id=1),
    "create_refund": lambda c: c.create_refund(
        1001, amount_cents=1000, reason="Arrived damaged", allowed=_refund_allowed()
    ),
    "change_shipping_address": lambda c: c.change_shipping_address(
        1003, NEW_ADDRESS, allowed=_address_allowed()
    ),
    "create_ticket": _open_ticket,
    "add_ticket_note": lambda c: c.add_ticket_note(_open_ticket(c), body="Still waiting."),
    "verify_customer": lambda c: c.verify_customer(ADA_EMAIL, ADA_PASSWORD),
    "verify_staff": lambda c: c.verify_staff(STAFF_ACCOUNT["email"], STAFF_ACCOUNT["password"]),
    "list_tickets": lambda c: c.list_tickets(status="open"),
    "get_ticket_for_staff": lambda c: c.get_ticket_for_staff(_open_ticket(c)),
    "reply_to_ticket": lambda c: c.reply_to_ticket(_open_ticket(c), body="We are on it."),
    "close_ticket": lambda c: c.close_ticket(_open_ticket(c)),
}


# The token goes on every call


@pytest.mark.parametrize("method", CALLS)
def test_every_store_call_carries_the_service_token(
    client: StoreClient, store: FakeStore, method: str
) -> None:
    CALLS[method](client)

    assert store.authorizations
    assert set(store.authorizations) == {BEARER}


def test_every_public_store_client_method_is_covered_by_the_token_check() -> None:
    public = {
        name
        for name, value in vars(StoreClient).items()
        if callable(value) and not name.startswith("_")
    }

    assert public == set(CALLS)


@pytest.mark.parametrize("method", CALLS)
def test_a_store_that_requires_the_token_accepts_every_call(
    client: StoreClient, store: FakeStore, method: str
) -> None:
    store.service_token = TOKEN

    CALLS[method](client)

    assert store.calls


# A 401 from the store is the store being unusable


@pytest.mark.parametrize(
    "method", ["get_customer", "list_orders", "create_refund", "list_tickets", "close_ticket"]
)
def test_a_store_refusing_the_token_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, store: FakeStore, method: str
) -> None:
    store.tickets.append(_ticket(1))
    store.service_token = "a-different-token-the-store-expects-0000"
    _pointed_at(monkeypatch, store.transport)
    client = make_store_client(STORE_BASE_URL, TOKEN)
    calls: dict[str, Callable[[StoreClient], object]] = {
        **CALLS,
        "close_ticket": lambda c: c.close_ticket(1),
    }

    with pytest.raises(StoreUnavailable):
        calls[method](client)


@pytest.mark.parametrize("method", ["verify_customer", "verify_staff"])
def test_a_store_refusing_the_token_at_sign_in_is_unavailable_not_a_wrong_password(
    monkeypatch: pytest.MonkeyPatch, store: FakeStore, method: str
) -> None:
    store.service_token = "a-different-token-the-store-expects-0000"
    _pointed_at(monkeypatch, store.transport)

    with pytest.raises(StoreUnavailable):
        CALLS[method](make_store_client(STORE_BASE_URL, TOKEN))


def test_a_refused_token_is_never_logged_or_put_in_the_error(
    monkeypatch: pytest.MonkeyPatch, store: FakeStore, caplog: pytest.LogCaptureFixture
) -> None:
    store.service_token = "a-different-token-the-store-expects-0000"
    _pointed_at(monkeypatch, store.transport)
    caplog.set_level(logging.DEBUG)

    with pytest.raises(StoreUnavailable) as caught:
        make_store_client(STORE_BASE_URL, TOKEN).get_customer(1)

    assert TOKEN not in caplog.text
    assert TOKEN not in str(caught.value)
    assert TOKEN not in repr(caught.value)


def test_a_store_outage_error_never_carries_the_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError(f"refused {request.headers.get('authorization')}")

    _pointed_at(monkeypatch, httpx2.MockTransport(refuse))

    with pytest.raises(StoreUnavailable) as caught:
        make_store_client(STORE_BASE_URL, TOKEN).verify_customer(ADA_EMAIL, ADA_PASSWORD)

    assert TOKEN not in str(caught.value)


def test_the_store_client_repr_does_not_show_the_token(
    monkeypatch: pytest.MonkeyPatch, store: FakeStore
) -> None:
    _pointed_at(monkeypatch, store.transport)

    assert TOKEN not in repr(make_store_client(STORE_BASE_URL, TOKEN))


# Sign-in checks


def test_verify_customer_returns_the_account_for_the_right_password(
    client: StoreClient, store: FakeStore
) -> None:
    account = client.verify_customer(ADA_EMAIL, ADA_PASSWORD)

    assert account is not None
    assert (account.id, account.name, account.role) == (1, "Ada Lovelace", "customer")
    [call] = store.calls
    assert (call.method, call.path) == ("POST", "/auth/customers/verify")
    assert call.body == {"email": ADA_EMAIL, "password": ADA_PASSWORD}


@pytest.mark.parametrize(
    ("email", "password"),
    [
        (ADA_EMAIL, "not-the-password"),
        ("nobody@example.com", ADA_PASSWORD),
        ("alan@example.com", "any-password-at-all"),
    ],
    ids=["wrong-password", "unknown-email", "no-password-set"],
)
def test_verify_customer_returns_none_for_wrong_credentials(
    client: StoreClient, email: str, password: str
) -> None:
    assert client.verify_customer(email, password) is None


def test_verify_staff_returns_the_staff_account(client: StoreClient, store: FakeStore) -> None:
    account = client.verify_staff(STAFF_ACCOUNT["email"], STAFF_ACCOUNT["password"])

    assert account is not None
    assert (account.id, account.name, account.role) == (7, "Sam Staff", "staff")
    assert store.calls[-1].path == "/auth/staff/verify"


def test_customer_credentials_do_not_verify_as_staff(client: StoreClient) -> None:
    assert client.verify_staff(ADA_EMAIL, ADA_PASSWORD) is None


def test_staff_credentials_do_not_verify_as_a_customer(client: StoreClient) -> None:
    assert client.verify_customer(STAFF_ACCOUNT["email"], STAFF_ACCOUNT["password"]) is None


@pytest.mark.parametrize("kind", ["connect", "timeout", "500", "bad_json"])
def test_verify_customer_with_the_store_down_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, store: FakeStore, kind: Any
) -> None:
    store.failures["verify_customer"] = kind
    _pointed_at(monkeypatch, store.transport)

    with pytest.raises(StoreUnavailable):
        make_store_client(STORE_BASE_URL, TOKEN).verify_customer(ADA_EMAIL, ADA_PASSWORD)


# Console calls


def _ticket(ticket_id: int) -> dict[str, Any]:
    store = FakeStore(customers=[customer_body(1, "Ada Lovelace", "ada@example.com")], orders=[])
    store.next_ticket_id = ticket_id
    store.seed_ticket(1)
    return store.tickets[0]


def test_list_tickets_asks_for_the_status(client: StoreClient, store: FakeStore) -> None:
    client.list_tickets(status="open")

    [call] = store.calls
    assert (call.method, call.path) == ("GET", "/tickets")


def test_reply_to_ticket_posts_the_body(client: StoreClient, store: FakeStore) -> None:
    ticket_id = _open_ticket(client)

    client.reply_to_ticket(ticket_id, body="We are on it.")

    assert store.posts_to(f"/tickets/{ticket_id}/replies") == [{"body": "We are on it."}]
    assert [r["body"] for r in store.ticket(ticket_id)["replies"]] == ["We are on it."]


# The store caps a ticket's replies at 20 (MAX_REPLIES_PER_TICKET) and answers 409
# reply_limit past it; the client passes that on as a conflict, as it does ticket_closed.
REPLY_LIMIT = 20


def _fill_replies(store: FakeStore, ticket_id: int, count: int) -> None:
    for number in range(count):
        store.add_reply(ticket_id, f"Still looking into it #{number}")


def test_reply_to_ticket_that_fills_the_ticket_is_accepted(
    client: StoreClient, store: FakeStore
) -> None:
    ticket_id = _open_ticket(client)
    _fill_replies(store, ticket_id, REPLY_LIMIT - 1)

    client.reply_to_ticket(ticket_id, body="We are on it.")

    assert len(store.ticket(ticket_id)["replies"]) == REPLY_LIMIT


def test_reply_to_a_full_ticket_raises_reply_limit(client: StoreClient, store: FakeStore) -> None:
    ticket_id = _open_ticket(client)
    _fill_replies(store, ticket_id, REPLY_LIMIT)

    with pytest.raises(StoreConflict) as raised:
        client.reply_to_ticket(ticket_id, body="We are on it.")

    assert raised.value.code == "reply_limit"
    assert len(store.ticket(ticket_id)["replies"]) == REPLY_LIMIT


def test_reply_to_a_closed_ticket_raises_ticket_closed(
    client: StoreClient, store: FakeStore
) -> None:
    ticket_id = _open_ticket(client)
    store.close_ticket(ticket_id)

    with pytest.raises(StoreConflict) as raised:
        client.reply_to_ticket(ticket_id, body="We are on it.")

    assert raised.value.code == "ticket_closed"


@pytest.mark.parametrize("code", ["ticket_closed", "reply_limit"])
def test_reply_to_ticket_conflict_carries_only_its_code(
    monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    message = "STORE-MESSAGE-5521 must not be passed on."
    _pointed_at(
        monkeypatch,
        httpx2.MockTransport(
            lambda request: httpx2.Response(409, json={"code": code, "message": message})
        ),
    )

    with pytest.raises(StoreConflict) as raised:
        make_store_client(STORE_BASE_URL, TOKEN).reply_to_ticket(1, body="Hello")

    assert raised.value.code == code
    assert message not in str(raised.value)


def test_close_ticket_posts_to_the_close_route(client: StoreClient, store: FakeStore) -> None:
    ticket_id = _open_ticket(client)

    client.close_ticket(ticket_id)

    assert store.ticket(ticket_id)["status"] == "closed"


@pytest.mark.parametrize("method", ["list_tickets", "reply_to_ticket", "close_ticket"])
def test_console_calls_with_the_store_down_are_unavailable(
    monkeypatch: pytest.MonkeyPatch, store: FakeStore, method: str
) -> None:
    store.tickets.append(_ticket(1))
    store.failures = {"list_tickets": "500", "reply_ticket": "500", "close_ticket": "500"}
    _pointed_at(monkeypatch, store.transport)
    client = make_store_client(STORE_BASE_URL, TOKEN)
    calls: dict[str, Callable[[StoreClient], object]] = {
        "list_tickets": lambda c: c.list_tickets(status="open"),
        "reply_to_ticket": lambda c: c.reply_to_ticket(1, body="Hello"),
        "close_ticket": lambda c: c.close_ticket(1),
    }

    with pytest.raises(StoreUnavailable):
        calls[method](client)
