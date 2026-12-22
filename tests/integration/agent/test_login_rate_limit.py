"""Sign-in is rate limited per client address (feature 12, AC3).

LOGIN_RATE_LIMIT_PER_MINUTE gives each address that many sign-in attempts a minute, right
or wrong, shared between the customer and the staff sign-in, with an allowance of its own:
using it up leaves messages and conversations alone, and using those up leaves sign-in
alone. Unset (the dev default) means no limit. A refused attempt never reaches the store.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import httpx2
import pytest
from fastapi.testclient import TestClient

from agent.config import AgentSettings
from tests.agent_fakes import (
    CUSTOMER_PASSWORDS,
    STAFF_ACCOUNT,
    FakeStore,
    ScriptedModel,
    text_reply,
)
from tests.agent_sessions import signed_in_as
from tests.integration.agent.conftest import AgentClientFactory

LIMIT = 2
ADA = {"email": "ada@example.com", "password": CUSTOMER_PASSWORDS["ada@example.com"]}
WRONG = {"email": "ada@example.com", "password": "not-adas-password"}
STAFF = {"email": STAFF_ACCOUNT["email"], "password": STAFF_ACCOUNT["password"]}
OTHER_ADDRESS = ("203.0.113.9", 50001)


@pytest.fixture
def agent_settings(agent_settings: AgentSettings) -> AgentSettings:
    return dataclasses.replace(agent_settings, login_rate_limit_per_minute=LIMIT)


def _verifications(store: FakeStore) -> int:
    return len(store.posts_to("/auth/customers/verify")) + len(store.posts_to("/auth/staff/verify"))


def _assert_rate_limited(response: httpx2.Response) -> None:
    assert response.status_code == 429, response.text
    assert response.json()["code"] == "rate_limited"
    assert int(response.headers["retry-after"]) >= 1
    assert response.headers.get_list("set-cookie") == []


def test_sign_in_attempts_past_the_limit_are_429(
    agent_client: TestClient, fake_store: FakeStore
) -> None:
    answers = [agent_client.post("/auth/login", json=ADA) for _ in range(LIMIT)]

    refused = agent_client.post("/auth/login", json=ADA)

    assert [a.status_code for a in answers] == [200] * LIMIT
    _assert_rate_limited(refused)
    assert _verifications(fake_store) == LIMIT


def test_wrong_passwords_use_up_the_allowance(
    agent_client: TestClient, fake_store: FakeStore
) -> None:
    for _ in range(LIMIT):
        assert agent_client.post("/auth/login", json=WRONG).status_code == 401

    _assert_rate_limited(agent_client.post("/auth/login", json=ADA))
    assert _verifications(fake_store) == LIMIT


def test_customer_and_staff_sign_in_share_one_allowance(agent_client: TestClient) -> None:
    assert agent_client.post("/auth/login", json=WRONG).status_code == 401
    assert agent_client.post("/auth/staff/login", json=STAFF).status_code == 200

    _assert_rate_limited(agent_client.post("/auth/login", json=ADA))
    _assert_rate_limited(agent_client.post("/auth/staff/login", json=STAFF))


def test_another_address_keeps_its_own_allowance(agent_client: TestClient) -> None:
    for _ in range(LIMIT):
        agent_client.post("/auth/login", json=WRONG)
    app = agent_client.app

    with TestClient(app, base_url="http://localhost", client=OTHER_ADDRESS) as other:
        response = other.post("/auth/login", json=ADA)

    assert response.status_code == 200, response.text


def test_a_forwarded_for_header_does_not_get_a_new_allowance(agent_client: TestClient) -> None:
    for _ in range(LIMIT):
        agent_client.post("/auth/login", json=WRONG)

    response = agent_client.post(
        "/auth/login", json=ADA, headers={"x-forwarded-for": OTHER_ADDRESS[0]}
    )

    _assert_rate_limited(response)


def test_using_up_sign_in_leaves_conversations_and_messages_alone(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    for _ in range(LIMIT + 1):
        agent_client.post("/auth/login", json=WRONG)
    signed_in_as(agent_client, 1)
    scripted_model.extend([text_reply("Hello Ada.")])

    started = agent_client.post("/conversations", json={})
    conversation_id = started.json()["id"]
    sent = agent_client.post(
        f"/conversations/{conversation_id}/messages",
        params={"stream": "false"},
        json={"content": "Hi"},
    )

    assert started.status_code == 201, started.text
    assert sent.status_code == 200, sent.text


@pytest.fixture
def message_limited_client(
    agent_client_factory: AgentClientFactory,
    agent_settings: AgentSettings,
    fake_store: FakeStore,
) -> Iterator[TestClient]:
    """Sign-in unlimited, starting conversations limited to LIMIT a minute."""
    from agent.api import create_app

    settings = dataclasses.replace(
        agent_settings, login_rate_limit_per_minute=None, message_rate_limit_per_minute=LIMIT
    )
    service = agent_client_factory(fake_store.transport).app.state.service  # type: ignore[attr-defined]
    with TestClient(create_app(settings, service=service), base_url="http://localhost") as client:
        yield client


def test_using_up_conversations_leaves_sign_in_alone(message_limited_client: TestClient) -> None:
    client = signed_in_as(message_limited_client, 1)
    for _ in range(LIMIT):
        assert client.post("/conversations", json={}).status_code == 201
    assert client.post("/conversations", json={}).status_code == 429

    assert client.post("/auth/login", json=ADA).status_code == 200


def test_without_a_login_limit_sign_in_is_not_limited(
    message_limited_client: TestClient,
) -> None:
    statuses = {
        message_limited_client.post("/auth/login", json=WRONG).status_code for _ in range(12)
    }

    assert statuses == {401}
