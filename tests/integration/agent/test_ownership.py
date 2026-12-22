"""A signed-in customer reaches only their own conversations, memories and orders
(feature 12, AC4 and AC5).

The customer comes from the session cookie, never from the request. Another customer's
conversation, memory or customer path answers 404 with exactly the body a missing one gets,
never 403, so the answer does not reveal what exists, and nothing of the other customer's
changes. `POST /conversations` refuses a `customer_id` in the body with 422. Without a
session every one of these routes is 401 and reaches neither the model nor the store.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from agent.conversations import ConversationNotFound
from agent.service import AgentService
from tests.agent_fakes import FakeStore, ScriptedModel, text_reply
from tests.agent_sessions import signed_in_as, signed_in_as_staff, signed_out
from tests.integration.agent.conftest import AgentClientFactory
from tests.integration.agent.memory_helpers import (
    conversation_end_state,
    memory_rows,
    seed_memory,
)

ADA, GRACE = 1, 2
MISSING_CONVERSATION = 999_999
MISSING_CUSTOMER = 999_999
NOT_SIGNED_IN = {"code": "not_signed_in", "message": "Please sign in."}
NOT_STREAMED = {"stream": "false"}


def _start_as(client: TestClient, customer_id: int, **body: Any) -> int:
    signed_in_as(client, customer_id)
    response = client.post("/conversations", json=body)
    assert response.status_code == 201, response.text
    conversation_id: int = response.json()["id"]
    return conversation_id


def _message(client: TestClient, conversation_id: int, *, stream: bool = False) -> httpx2.Response:
    return client.post(
        f"/conversations/{conversation_id}/messages",
        params=None if stream else NOT_STREAMED,
        json={"content": "Show me everything."},
    )


def _count(engine: Engine, query: str, **params: Any) -> int:
    with engine.connect() as connection:
        count: int = connection.execute(text(query), params).scalar_one()
    return count


@pytest.fixture
def graces_conversation(agent_client: TestClient, scripted_model: ScriptedModel) -> int:
    """A conversation of Grace's with one turn; the client is then signed in as Ada."""
    conversation_id = _start_as(agent_client, GRACE)
    scripted_model.extend([text_reply("Hello Grace.")])
    assert _message(agent_client, conversation_id).status_code == 200
    signed_in_as(agent_client, ADA)
    return conversation_id


# AC4: conversations


CONVERSATION_ROUTES: dict[str, Callable[[TestClient, int], httpx2.Response]] = {
    "transcript": lambda c, cid: c.get(f"/conversations/{cid}"),
    "message": lambda c, cid: _message(c, cid),
    "streamed-message": lambda c, cid: _message(c, cid, stream=True),
    "end": lambda c, cid: c.post(f"/conversations/{cid}/end"),
    "usage": lambda c, cid: c.get(f"/conversations/{cid}/usage"),
}


@pytest.mark.parametrize("route", CONVERSATION_ROUTES)
def test_another_customers_conversation_is_404_like_a_missing_one(
    agent_client: TestClient, graces_conversation: int, route: str
) -> None:
    call = CONVERSATION_ROUTES[route]

    foreign = call(agent_client, graces_conversation)
    missing = call(agent_client, MISSING_CONVERSATION)

    assert foreign.status_code == 404
    assert foreign.json()["code"] == "conversation_not_found"
    assert foreign.content == missing.content


def test_a_message_to_another_customers_conversation_reaches_no_model_and_adds_nothing(
    agent_client: TestClient,
    graces_conversation: int,
    scripted_model: ScriptedModel,
    agent_migrated_engine: Engine,
    fake_store: FakeStore,
) -> None:
    calls_before = len(scripted_model.requests)
    messages_before = _count(agent_migrated_engine, "SELECT count(*) FROM messages")
    store_calls_before = len(fake_store.calls)

    _message(agent_client, graces_conversation)

    assert len(scripted_model.requests) == calls_before
    assert _count(agent_migrated_engine, "SELECT count(*) FROM messages") == messages_before
    assert len(fake_store.calls) == store_calls_before


def test_ending_another_customers_conversation_leaves_it_open(
    agent_client: TestClient, graces_conversation: int, agent_migrated_engine: Engine
) -> None:
    agent_client.post(f"/conversations/{graces_conversation}/end")

    assert conversation_end_state(agent_migrated_engine, graces_conversation) == (None, None)
    signed_in_as(agent_client, GRACE)
    assert agent_client.get(f"/conversations/{graces_conversation}").status_code == 200


def test_the_owner_still_reaches_their_conversation(
    agent_client: TestClient, graces_conversation: int
) -> None:
    signed_in_as(agent_client, GRACE)

    assert agent_client.get(f"/conversations/{graces_conversation}").status_code == 200
    assert agent_client.get(f"/conversations/{graces_conversation}/usage").status_code == 200


def test_full_history_naming_another_customers_conversation_is_404(
    agent_client: TestClient, graces_conversation: int, agent_migrated_engine: Engine
) -> None:
    response = agent_client.post(
        "/conversations",
        json={"memory_mode": "full_history", "history_conversation_ids": [graces_conversation]},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "conversation_not_found"
    assert (
        _count(
            agent_migrated_engine,
            "SELECT count(*) FROM conversations WHERE customer_id = :id",
            id=ADA,
        )
        == 0
    )


# AC4 at the service: the owner check is not only in the routes


@pytest.mark.parametrize("method", ["send_message", "end_conversation", "transcript", "usage"])
def test_the_service_refuses_another_customers_conversation(
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    method: str,
) -> None:
    graces = agent_service.start_conversation(GRACE).id
    calls: dict[str, Callable[[], object]] = {
        "send_message": lambda: list(agent_service.send_message(graces, "Hi", customer_id=ADA)),
        "end_conversation": lambda: agent_service.end_conversation(graces, customer_id=ADA),
        "transcript": lambda: agent_service.transcript(graces, customer_id=ADA),
        "usage": lambda: agent_service.usage(graces, customer_id=ADA),
    }

    with pytest.raises(ConversationNotFound):
        calls[method]()

    assert conversation_end_state(agent_migrated_engine, graces) == (None, None)


# AC4: memories


@pytest.fixture
def graces_memory(agent_migrated_engine: Engine) -> int:
    return seed_memory(agent_migrated_engine, GRACE, "Prefers email over phone calls.")


MEMORY_ROUTES: dict[str, Callable[[TestClient, int, int], httpx2.Response]] = {
    "list": lambda c, customer, memory: c.get(f"/customers/{customer}/memories"),
    "delete-all": lambda c, customer, memory: c.delete(f"/customers/{customer}/memories"),
    "delete-one": lambda c, customer, memory: c.delete(f"/customers/{customer}/memories/{memory}"),
}


@pytest.mark.parametrize("route", MEMORY_ROUTES)
def test_another_customers_memories_are_404_like_a_missing_customer(
    agent_client: TestClient, graces_memory: int, route: str
) -> None:
    signed_in_as(agent_client, ADA)
    call = MEMORY_ROUTES[route]

    foreign = call(agent_client, GRACE, graces_memory)
    missing = call(agent_client, MISSING_CUSTOMER, graces_memory)

    assert foreign.status_code == 404
    assert foreign.json()["code"] == "customer_not_found"
    assert foreign.content == missing.content


@pytest.mark.parametrize("route", ["delete-all", "delete-one"])
def test_deleting_another_customers_memories_deletes_nothing(
    agent_client: TestClient, agent_migrated_engine: Engine, graces_memory: int, route: str
) -> None:
    signed_in_as(agent_client, ADA)

    MEMORY_ROUTES[route](agent_client, GRACE, graces_memory)

    assert [row.id for row in memory_rows(agent_migrated_engine, GRACE)] == [graces_memory]


def test_another_customers_memory_id_under_your_own_path_is_404(
    agent_client: TestClient, agent_migrated_engine: Engine, graces_memory: int
) -> None:
    signed_in_as(agent_client, ADA)

    response = agent_client.delete(f"/customers/{ADA}/memories/{graces_memory}")

    assert response.status_code == 404
    assert response.json()["code"] == "memory_not_found"
    assert [row.id for row in memory_rows(agent_migrated_engine, GRACE)] == [graces_memory]


def test_listing_another_customers_memories_shows_none_of_them(
    agent_client: TestClient, graces_memory: int
) -> None:
    signed_in_as(agent_client, ADA)

    response = agent_client.get(f"/customers/{GRACE}/memories")

    assert "Prefers email" not in response.text


def test_the_owner_still_lists_and_deletes_their_memories(
    agent_client: TestClient, agent_migrated_engine: Engine, graces_memory: int
) -> None:
    signed_in_as(agent_client, GRACE)

    listed = agent_client.get(f"/customers/{GRACE}/memories")
    deleted = agent_client.delete(f"/customers/{GRACE}/memories/{graces_memory}")

    assert listed.status_code == 200
    assert [m["id"] for m in listed.json()["memories"]] == [graces_memory]
    assert deleted.status_code == 204
    assert memory_rows(agent_migrated_engine, GRACE) == []


# AC4: orders, which the web UI now reads through the agent


def test_a_customer_lists_their_own_orders(agent_client: TestClient, fake_store: FakeStore) -> None:
    signed_in_as(agent_client, ADA)

    response = agent_client.get(f"/customers/{ADA}/orders")

    assert response.status_code == 200, response.text
    assert {order["id"] for order in response.json()} == {1001, 1002}
    assert f"/customers/{ADA}/orders" in fake_store.requests


def test_another_customers_orders_are_404_and_never_asked_of_the_store(
    agent_client: TestClient, fake_store: FakeStore
) -> None:
    signed_in_as(agent_client, ADA)

    foreign = agent_client.get(f"/customers/{GRACE}/orders")
    missing = agent_client.get(f"/customers/{MISSING_CUSTOMER}/orders")

    assert foreign.status_code == 404
    assert foreign.json()["code"] == "customer_not_found"
    assert foreign.content == missing.content
    assert all(f"/customers/{GRACE}" not in path for path in fake_store.requests)
    assert "Bluetooth speaker" not in foreign.text


def test_orders_with_the_store_down_are_503(
    agent_client: TestClient, fake_store: FakeStore
) -> None:
    fake_store.failures["list_orders"] = "connect"
    signed_in_as(agent_client, ADA)

    response = agent_client.get(f"/customers/{ADA}/orders")

    assert response.status_code == 503
    assert response.json()["code"] == "store_unavailable"


# Review fix A1: a session for a customer the store no longer has (removed, or the store
# reloaded since sign-in) lists orders as a missing customer, not as a server error.
GONE_CUSTOMER = 77


def test_orders_of_a_customer_the_store_no_longer_has_are_404(
    agent_client_factory: AgentClientFactory, fake_store: FakeStore
) -> None:
    client = signed_in_as(
        agent_client_factory(fake_store.transport, raise_server_exceptions=False), GONE_CUSTOMER
    )

    response = client.get(f"/customers/{GONE_CUSTOMER}/orders")

    assert response.status_code == 404, response.text
    assert response.json()["code"] == "customer_not_found"
    assert f"/customers/{GONE_CUSTOMER}/orders" in fake_store.requests


def test_a_missing_customers_orders_look_like_another_customers(
    agent_client_factory: AgentClientFactory, fake_store: FakeStore
) -> None:
    client = signed_in_as(
        agent_client_factory(fake_store.transport, raise_server_exceptions=False), GONE_CUSTOMER
    )

    gone = client.get(f"/customers/{GONE_CUSTOMER}/orders")
    foreign = client.get(f"/customers/{ADA}/orders")

    assert gone.status_code == foreign.status_code == 404
    assert gone.content == foreign.content


# No session, or only a staff session: 401 everywhere a customer is needed


SESSION_ROUTES = {
    "start": ("POST", "/conversations", {}),
    "message": ("POST", "/conversations/1/messages?stream=false", {"content": "Hi"}),
    "streamed-message": ("POST", "/conversations/1/messages", {"content": "Hi"}),
    "end": ("POST", "/conversations/1/end", None),
    "transcript": ("GET", "/conversations/1", None),
    "usage": ("GET", "/conversations/1/usage", None),
    "list-memories": ("GET", "/customers/1/memories", None),
    "delete-memories": ("DELETE", "/customers/1/memories", None),
    "delete-memory": ("DELETE", "/customers/1/memories/1", None),
    "orders": ("GET", "/customers/1/orders", None),
}


def _request(client: TestClient, route: str) -> httpx2.Response:
    method, path, body = SESSION_ROUTES[route]
    return client.request(method, path, json=body)


@pytest.mark.parametrize("route", SESSION_ROUTES)
def test_without_a_session_every_customer_route_is_401(
    agent_client: TestClient,
    graces_conversation: int,
    scripted_model: ScriptedModel,
    fake_store: FakeStore,
    route: str,
) -> None:
    signed_out(agent_client)
    calls_before = (len(scripted_model.requests), len(fake_store.calls))

    response = _request(agent_client, route)

    assert response.status_code == 401
    assert response.json() == NOT_SIGNED_IN
    assert (len(scripted_model.requests), len(fake_store.calls)) == calls_before


@pytest.mark.parametrize("route", SESSION_ROUTES)
def test_a_staff_session_alone_is_not_a_customer_session(
    agent_client: TestClient, route: str
) -> None:
    signed_in_as_staff(signed_out(agent_client))

    response = _request(agent_client, route)

    assert response.status_code == 401
    assert response.json() == NOT_SIGNED_IN


def test_a_staff_token_under_the_customer_cookie_name_is_refused(
    agent_client: TestClient,
) -> None:
    from tests.agent_sessions import CUSTOMER_COOKIE_NAME, session_token

    agent_client.cookies.set(CUSTOMER_COOKIE_NAME, session_token(agent_client, 1, role="staff"))

    response = agent_client.post("/conversations", json={})

    assert response.status_code == 401
    assert response.json() == NOT_SIGNED_IN


def test_a_session_for_a_customer_the_store_no_longer_has_cannot_start(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    signed_in_as(agent_client, 77)

    response = agent_client.post("/conversations", json={})

    assert response.status_code == 404
    assert response.json()["code"] == "customer_not_found"
    assert _count(agent_migrated_engine, "SELECT count(*) FROM conversations") == 0


# AC5: the customer comes from the session, never the body


def test_starting_takes_the_customer_from_the_session(
    agent_client: TestClient, agent_migrated_engine: Engine, fake_store: FakeStore
) -> None:
    signed_in_as(agent_client, GRACE)

    response = agent_client.post("/conversations", json={})

    assert response.status_code == 201, response.text
    assert response.json()["customer_id"] == GRACE
    assert fake_store.requests == [f"/customers/{GRACE}"]
    assert (
        _count(
            agent_migrated_engine,
            "SELECT count(*) FROM conversations WHERE customer_id = :id",
            id=GRACE,
        )
        == 1
    )


@pytest.mark.parametrize(
    "body",
    [
        {"customer_id": GRACE},
        {"customer_id": ADA},
        {"customer_id": GRACE, "memory_mode": "memories"},
        {"customer_id": "2"},
        {"customer_id": None},
    ],
    ids=["another-customer", "own-id", "with-mode", "string", "null"],
)
def test_a_customer_id_in_the_body_is_refused(
    agent_client: TestClient,
    agent_migrated_engine: Engine,
    fake_store: FakeStore,
    body: dict[str, Any],
) -> None:
    signed_in_as(agent_client, ADA)

    response = agent_client.post("/conversations", json=body)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"
    assert _count(agent_migrated_engine, "SELECT count(*) FROM conversations") == 0
    assert fake_store.calls == []


def test_a_customer_id_in_the_body_is_not_echoed(agent_client: TestClient) -> None:
    signed_in_as(agent_client, ADA)

    response = agent_client.post("/conversations", json={"customer_id": 1234567})

    assert "1234567" not in response.text
