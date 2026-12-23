"""The human console's routes on the agent API (feature 12, AC7).

The console no longer calls the store from the browser: it calls
`/console/tickets[?status=]`, `/console/tickets/{id}`, `POST .../replies` ({"body"}, 1 to
5,000 characters, no NUL) and `POST .../close` on the agent, which checks a staff session
and passes the store's ticket JSON through. A customer session, a customer's token under
the staff cookie name, an expired staff cookie or no cookie at all is 401 and never
reaches the store.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient

from tests.agent_fakes import FakeStore, RouteName, UnavailableKind
from tests.agent_sessions import (
    STAFF_COOKIE_NAME,
    TEST_SESSION_SECRET,
    session_token,
    signed_in_as,
    signed_in_as_staff,
)

NOT_SIGNED_IN = {"code": "not_signed_in", "message": "Please sign in."}
REPLY = "Thanks for waiting: the refund has gone through."


@pytest.fixture
def tickets(fake_store: FakeStore) -> tuple[int, int]:
    """An open ticket of Ada's and a closed one of Grace's."""
    open_ticket = fake_store.seed_ticket(1, "Ada wants a person.")
    closed_ticket = fake_store.seed_ticket(2, "Grace wanted a person.")
    fake_store.close_ticket(closed_ticket)
    return open_ticket, closed_ticket


@pytest.fixture
def staff_client(agent_client: TestClient) -> TestClient:
    return signed_in_as_staff(agent_client)


def _reply(client: TestClient, ticket_id: int, body: Any = None) -> httpx2.Response:
    return client.post(
        f"/console/tickets/{ticket_id}/replies", json={"body": REPLY} if body is None else body
    )


# Staff work the tickets


def test_staff_list_the_tickets(staff_client: TestClient, tickets: tuple[int, int]) -> None:
    response = staff_client.get("/console/tickets")

    assert response.status_code == 200, response.text
    assert {ticket["id"] for ticket in response.json()} == set(tickets)


@pytest.mark.parametrize("status", ["open", "closed"])
def test_staff_filter_the_tickets_by_status(
    staff_client: TestClient, tickets: tuple[int, int], status: str
) -> None:
    response = staff_client.get("/console/tickets", params={"status": status})

    assert response.status_code == 200, response.text
    expected = tickets[0] if status == "open" else tickets[1]
    assert [ticket["id"] for ticket in response.json()] == [expected]


def test_an_unknown_status_filter_is_422(staff_client: TestClient, fake_store: FakeStore) -> None:
    response = staff_client.get("/console/tickets", params={"status": "pending"})

    assert response.status_code == 422
    assert fake_store.calls == []


def test_staff_read_a_ticket_as_the_store_has_it(
    staff_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int]
) -> None:
    response = staff_client.get(f"/console/tickets/{tickets[0]}")

    assert response.status_code == 200, response.text
    body = response.json()
    stored = fake_store.ticket(tickets[0])
    for field in ("id", "customer_id", "status", "summary", "replies", "notes", "transcript"):
        assert body[field] == stored[field], field


def test_reading_a_missing_ticket_is_404(staff_client: TestClient) -> None:
    response = staff_client.get("/console/tickets/424242")

    assert response.status_code == 404
    assert response.json()["code"] == "ticket_not_found"


@pytest.mark.parametrize("ticket_id", ["0", "-1", "abc", "2147483648"])
def test_an_invalid_ticket_id_is_422(
    staff_client: TestClient, fake_store: FakeStore, ticket_id: str
) -> None:
    response = staff_client.get(f"/console/tickets/{ticket_id}")

    assert response.status_code == 422
    assert fake_store.calls == []


def test_staff_reply_to_an_open_ticket(
    staff_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int]
) -> None:
    response = _reply(staff_client, tickets[0])

    assert response.is_success, response.text
    assert [r["body"] for r in fake_store.ticket(tickets[0])["replies"]] == [REPLY]
    assert [r["body"] for r in response.json()["replies"]] == [REPLY]


def test_replying_to_a_closed_ticket_is_409(
    staff_client: TestClient, tickets: tuple[int, int]
) -> None:
    response = _reply(staff_client, tickets[1])

    assert response.status_code == 409
    assert response.json()["code"] == "ticket_closed"


# The store caps a ticket's replies at 20 (MAX_REPLIES_PER_TICKET) and answers 409
# reply_limit past it. The console passes that on as a 409 the person can act on, not as
# the store being down.
REPLY_LIMIT = 20


def _fill_replies(store: FakeStore, ticket_id: int, count: int = REPLY_LIMIT) -> None:
    for number in range(count):
        store.add_reply(ticket_id, f"Still looking into it #{number}")


def test_the_reply_that_fills_a_ticket_is_accepted(
    staff_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int]
) -> None:
    _fill_replies(fake_store, tickets[0], REPLY_LIMIT - 1)

    response = _reply(staff_client, tickets[0])

    assert response.is_success, response.text
    assert len(fake_store.ticket(tickets[0])["replies"]) == REPLY_LIMIT


def test_replying_to_a_full_ticket_is_409_reply_limit(
    staff_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int]
) -> None:
    _fill_replies(fake_store, tickets[0])

    response = _reply(staff_client, tickets[0])

    assert response.status_code == 409, response.text
    body = response.json()
    assert body["code"] == "reply_limit"
    assert isinstance(body["message"], str) and body["message"].strip()
    assert REPLY not in body["message"]


def test_a_reply_to_a_full_ticket_stores_nothing(
    staff_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int]
) -> None:
    _fill_replies(fake_store, tickets[0])

    _reply(staff_client, tickets[0])

    replies = fake_store.ticket(tickets[0])["replies"]
    assert len(replies) == REPLY_LIMIT
    assert REPLY not in [r["body"] for r in replies]


def test_a_full_ticket_keeps_answering_reply_limit(
    staff_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int]
) -> None:
    _fill_replies(fake_store, tickets[0])

    statuses = [_reply(staff_client, tickets[0]).status_code for _ in range(3)]

    assert statuses == [409, 409, 409]


def test_a_full_closed_ticket_still_answers_ticket_closed(
    staff_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int]
) -> None:
    _fill_replies(fake_store, tickets[1])

    response = _reply(staff_client, tickets[1])

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "ticket_closed"


def test_replying_to_a_missing_ticket_is_404(staff_client: TestClient) -> None:
    response = _reply(staff_client, 424242)

    assert response.status_code == 404
    assert response.json()["code"] == "ticket_not_found"


@pytest.mark.parametrize(
    "body",
    [
        {"body": ""},
        {"body": "   "},
        {"body": "x" * 5001},
        {"body": "a\x00b"},
        {"body": 5},
        {},
        {"body": "ok", "author": "admin"},
    ],
    ids=["empty", "blank", "too-long", "nul", "number", "missing", "extra-field"],
)
def test_a_bad_reply_is_422_and_never_reaches_the_store(
    staff_client: TestClient,
    fake_store: FakeStore,
    tickets: tuple[int, int],
    body: dict[str, Any],
) -> None:
    response = _reply(staff_client, tickets[0], body)

    assert response.status_code == 422
    assert fake_store.posts_to(f"/tickets/{tickets[0]}/replies") == []


def test_a_reply_of_5000_characters_is_accepted(
    staff_client: TestClient, tickets: tuple[int, int]
) -> None:
    assert _reply(staff_client, tickets[0], {"body": "x" * 5000}).is_success


def test_staff_close_a_ticket(
    staff_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int]
) -> None:
    response = staff_client.post(f"/console/tickets/{tickets[0]}/close")

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "closed"
    assert fake_store.ticket(tickets[0])["status"] == "closed"


def test_closing_a_closed_ticket_changes_nothing(
    staff_client: TestClient, tickets: tuple[int, int]
) -> None:
    response = staff_client.post(f"/console/tickets/{tickets[1]}/close")

    assert response.status_code == 200
    assert response.json()["status"] == "closed"


def test_closing_a_missing_ticket_is_404(staff_client: TestClient) -> None:
    response = staff_client.post("/console/tickets/424242/close")

    assert response.status_code == 404
    assert response.json()["code"] == "ticket_not_found"


CONSOLE_CALLS: dict[str, Callable[[TestClient, int], httpx2.Response]] = {
    "list": lambda c, _: c.get("/console/tickets"),
    "read": lambda c, ticket_id: c.get(f"/console/tickets/{ticket_id}"),
    "reply": lambda c, ticket_id: _reply(c, ticket_id),
    "close": lambda c, ticket_id: c.post(f"/console/tickets/{ticket_id}/close"),
}
STORE_ROUTE: dict[str, RouteName] = {
    "list": "list_tickets",
    "read": "get_ticket",
    "reply": "reply_ticket",
    "close": "close_ticket",
}


@pytest.mark.parametrize("call", CONSOLE_CALLS)
@pytest.mark.parametrize("kind", ["connect", "timeout", "500"])
def test_console_calls_with_the_store_down_are_503(
    staff_client: TestClient,
    fake_store: FakeStore,
    tickets: tuple[int, int],
    call: str,
    kind: UnavailableKind,
) -> None:
    fake_store.failures[STORE_ROUTE[call]] = kind

    response = CONSOLE_CALLS[call](staff_client, tickets[0])

    assert response.status_code == 503
    assert response.json()["code"] == "store_unavailable"


# AC7: nobody but staff


def _assert_refused(response: httpx2.Response, store: FakeStore) -> None:
    assert response.status_code == 401
    assert response.json() == NOT_SIGNED_IN
    assert store.calls == []


@pytest.mark.parametrize("call", CONSOLE_CALLS)
def test_the_console_refuses_a_request_without_a_session(
    agent_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int], call: str
) -> None:
    fake_store.calls.clear()

    _assert_refused(CONSOLE_CALLS[call](agent_client, tickets[0]), fake_store)


@pytest.mark.parametrize("call", CONSOLE_CALLS)
def test_the_console_refuses_a_customer_session(
    agent_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int], call: str
) -> None:
    signed_in_as(agent_client, 1)
    fake_store.calls.clear()

    _assert_refused(CONSOLE_CALLS[call](agent_client, tickets[0]), fake_store)


@pytest.mark.parametrize("call", CONSOLE_CALLS)
def test_the_console_refuses_a_customer_token_under_the_staff_cookie_name(
    agent_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int], call: str
) -> None:
    agent_client.cookies.set(STAFF_COOKIE_NAME, session_token(agent_client, 1))
    fake_store.calls.clear()

    _assert_refused(CONSOLE_CALLS[call](agent_client, tickets[0]), fake_store)


@pytest.mark.parametrize("call", CONSOLE_CALLS)
def test_the_console_refuses_an_expired_staff_cookie(
    agent_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int], call: str
) -> None:
    from agent.auth import SESSION_TTL_SECONDS, Account, SessionSigner

    expired = SessionSigner(
        TEST_SESSION_SECRET,
        ttl_seconds=SESSION_TTL_SECONDS,
        clock=lambda: time.time() - SESSION_TTL_SECONDS - 60,
    ).issue(Account(id=7, name="Sam Staff", role="staff"))
    agent_client.cookies.set(STAFF_COOKIE_NAME, expired)
    fake_store.calls.clear()

    _assert_refused(CONSOLE_CALLS[call](agent_client, tickets[0]), fake_store)


@pytest.mark.parametrize("call", CONSOLE_CALLS)
def test_the_console_refuses_a_staff_cookie_signed_with_another_secret(
    agent_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int], call: str
) -> None:
    from agent.auth import SESSION_TTL_SECONDS, Account, SessionSigner

    forged = SessionSigner(
        "not-the-agents-secret-0123456789abcdefghij",
        ttl_seconds=SESSION_TTL_SECONDS,
        clock=time.time,
    ).issue(Account(id=7, name="Sam Staff", role="staff"))
    agent_client.cookies.set(STAFF_COOKIE_NAME, forged)
    fake_store.calls.clear()

    _assert_refused(CONSOLE_CALLS[call](agent_client, tickets[0]), fake_store)


def test_a_customer_cannot_close_their_own_ticket(
    agent_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int]
) -> None:
    signed_in_as(agent_client, 1)

    response = agent_client.post(f"/console/tickets/{tickets[0]}/close")

    assert response.status_code == 401
    assert fake_store.ticket(tickets[0])["status"] == "open"


def test_staff_and_customer_sessions_work_side_by_side(
    agent_client: TestClient, tickets: tuple[int, int]
) -> None:
    signed_in_as_staff(signed_in_as(agent_client, 1))

    assert agent_client.get("/console/tickets").status_code == 200
    assert agent_client.post("/conversations", json={}).status_code == 201


def test_a_reply_from_a_foreign_origin_is_refused(
    staff_client: TestClient, fake_store: FakeStore, tickets: tuple[int, int]
) -> None:
    response = staff_client.post(
        f"/console/tickets/{tickets[0]}/replies",
        json={"body": REPLY},
        headers={"origin": "http://evil.example"},
    )

    assert response.status_code == 403
    assert fake_store.ticket(tickets[0])["replies"] == []
