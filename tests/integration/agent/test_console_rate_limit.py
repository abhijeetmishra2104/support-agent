"""The console's write routes are rate limited per client address (feature 12, review fix A3).

The staff demo account is public, so anyone could sign in to the console and post replies or
close tickets in a loop. `POST /console/tickets/{id}/replies` and `POST .../close` share
one per-address allowance of their own, sized by MESSAGE_RATE_LIMIT_PER_MINUTE (unset means
no limit), like starting, sending and ending conversations each keep their own counts under
that setting: console writes never use up the allowance for new conversations, nor the other
way round. Past it they answer 429 `rate_limited` with a Retry-After and never reach the
store. The limit is checked before the staff session, so a flood without a session is
throttled too.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import httpx2
import pytest
from fastapi.testclient import TestClient

from agent.config import AgentSettings
from tests.agent_fakes import FakeStore
from tests.agent_sessions import signed_in_as, signed_in_as_staff
from tests.integration.agent.conftest import AgentClientFactory

LIMIT = 2
REPLY = {"body": "Thanks for waiting: a colleague is on it."}
OTHER_ADDRESS = ("203.0.113.9", 50001)


@pytest.fixture
def agent_settings(agent_settings: AgentSettings) -> AgentSettings:
    return dataclasses.replace(agent_settings, message_rate_limit_per_minute=LIMIT)


@pytest.fixture
def ticket(fake_store: FakeStore) -> int:
    return fake_store.seed_ticket(1, "Ada wants a person.")


@pytest.fixture
def staff_client(agent_client: TestClient) -> TestClient:
    return signed_in_as_staff(agent_client)


def _reply(client: TestClient, ticket_id: int) -> httpx2.Response:
    return client.post(f"/console/tickets/{ticket_id}/replies", json=REPLY)


def _close(client: TestClient, ticket_id: int) -> httpx2.Response:
    return client.post(f"/console/tickets/{ticket_id}/close")


def _store_writes(store: FakeStore, ticket_id: int) -> int:
    return len(store.posts_to(f"/tickets/{ticket_id}/replies")) + len(
        store.posts_to(f"/tickets/{ticket_id}/close")
    )


def _assert_rate_limited(response: httpx2.Response) -> None:
    assert response.status_code == 429, response.text
    body = response.json()
    assert set(body) == {"code", "message"}
    assert body["code"] == "rate_limited"
    assert int(response.headers["retry-after"]) >= 1


def test_replies_past_the_limit_are_429_and_never_reach_the_store(
    staff_client: TestClient, fake_store: FakeStore, ticket: int
) -> None:
    for _ in range(LIMIT):
        assert _reply(staff_client, ticket).is_success

    refused = _reply(staff_client, ticket)

    _assert_rate_limited(refused)
    assert len(fake_store.ticket(ticket)["replies"]) == LIMIT
    assert _store_writes(fake_store, ticket) == LIMIT


def test_closing_past_the_limit_is_429_and_leaves_the_ticket_open(
    staff_client: TestClient, fake_store: FakeStore, ticket: int
) -> None:
    for _ in range(LIMIT):
        assert _reply(staff_client, ticket).is_success

    refused = _close(staff_client, ticket)

    _assert_rate_limited(refused)
    assert fake_store.ticket(ticket)["status"] == "open"
    assert fake_store.posts_to(f"/tickets/{ticket}/close") == []


def test_replies_and_closes_share_one_allowance(
    staff_client: TestClient, fake_store: FakeStore, ticket: int
) -> None:
    other = fake_store.seed_ticket(2, "Grace wants a person.")
    assert _close(staff_client, other).is_success
    assert _reply(staff_client, ticket).is_success

    _assert_rate_limited(_reply(staff_client, ticket))
    _assert_rate_limited(_close(staff_client, ticket))


def test_starting_conversations_does_not_use_up_the_console_allowance(
    staff_client: TestClient, fake_store: FakeStore, ticket: int
) -> None:
    client = signed_in_as(staff_client, 1)
    for _ in range(LIMIT):
        assert client.post("/conversations", json={}).status_code == 201
    _assert_rate_limited(client.post("/conversations", json={}))

    for _ in range(LIMIT):
        response = _reply(client, ticket)
        assert response.is_success, response.text

    assert len(fake_store.ticket(ticket)["replies"]) == LIMIT


def test_console_writes_do_not_use_up_the_start_allowance(
    staff_client: TestClient, ticket: int
) -> None:
    for _ in range(LIMIT):
        assert _reply(staff_client, ticket).is_success
    _assert_rate_limited(_close(staff_client, ticket))

    client = signed_in_as(staff_client, 1)
    for _ in range(LIMIT):
        response = client.post("/conversations", json={})
        assert response.status_code == 201, response.text


def test_the_limit_is_checked_before_the_staff_session(
    agent_client: TestClient, fake_store: FakeStore, ticket: int
) -> None:
    for _ in range(LIMIT):
        assert _reply(agent_client, ticket).status_code == 401

    refused = _reply(agent_client, ticket)

    _assert_rate_limited(refused)
    assert _store_writes(fake_store, ticket) == 0


def test_a_close_without_a_session_past_the_limit_is_429(
    agent_client: TestClient, fake_store: FakeStore, ticket: int
) -> None:
    for _ in range(LIMIT):
        assert _close(agent_client, ticket).status_code == 401

    _assert_rate_limited(_close(agent_client, ticket))
    assert fake_store.ticket(ticket)["status"] == "open"


def test_another_address_keeps_its_own_allowance(
    staff_client: TestClient, fake_store: FakeStore, ticket: int
) -> None:
    for _ in range(LIMIT):
        _reply(staff_client, ticket)
    _assert_rate_limited(_reply(staff_client, ticket))

    with TestClient(staff_client.app, base_url="http://localhost", client=OTHER_ADDRESS) as other:
        response = _reply(signed_in_as_staff(other), ticket)

    assert response.is_success, response.text


@pytest.fixture
def unlimited_client(
    agent_client_factory: AgentClientFactory,
    agent_settings: AgentSettings,
    fake_store: FakeStore,
) -> Iterator[TestClient]:
    """The same service with MESSAGE_RATE_LIMIT_PER_MINUTE unset, signed in as staff."""
    from agent.api import create_app

    settings = dataclasses.replace(agent_settings, message_rate_limit_per_minute=None)
    service = agent_client_factory(fake_store.transport).app.state.service  # type: ignore[attr-defined]
    with TestClient(create_app(settings, service=service), base_url="http://localhost") as client:
        yield signed_in_as_staff(client)


def test_without_a_message_limit_console_writes_are_not_limited(
    unlimited_client: TestClient, fake_store: FakeStore, ticket: int
) -> None:
    statuses = {_reply(unlimited_client, ticket).status_code for _ in range(12)}
    statuses.add(_close(unlimited_client, ticket).status_code)

    assert all(200 <= status < 300 for status in statuses), statuses
    assert len(fake_store.ticket(ticket)["replies"]) == 12
