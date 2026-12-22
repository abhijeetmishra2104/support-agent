"""The console's replies against the real store API and database (feature 12, review fix B3).

The agent's console routes run over the store's real routes and Postgres, so the reply cap
is the store's own (MAX_REPLIES_PER_TICKET, 20) and its 409 `reply_limit` must reach the
person at the console as a 409 with that code, never as 503 store_unavailable.
"""

import httpx2
import pytest
from fastapi.testclient import TestClient

from tests.agent_sessions import signed_in_as_staff
from tests.integration.agent.conftest import AgentClientFactory
from tests.integration.factories import FixtureBuilder, load

REPLY_LIMIT = 20
TICKET = 1


def _forwarding_to(store: TestClient) -> httpx2.MockTransport:
    """A transport that hands each of the agent's store calls to the real store app; the
    store's test client supplies its own host and service token."""

    def forward(request: httpx2.Request) -> httpx2.Response:
        headers = {"content-type": request.headers.get("content-type", "application/json")}
        answer = store.request(
            request.method,
            request.url.raw_path.decode(),
            content=request.content or None,
            headers=headers,
        )
        return httpx2.Response(
            answer.status_code,
            content=answer.content,
            headers={"content-type": answer.headers.get("content-type", "application/json")},
        )

    return httpx2.MockTransport(forward)


@pytest.fixture
def store(client: TestClient) -> TestClient:
    load(client, FixtureBuilder().customer(1).ticket(TICKET, 1, created_days_ago=2).build())
    return client


@pytest.fixture
def console(store: TestClient, agent_client_factory: AgentClientFactory) -> TestClient:
    return signed_in_as_staff(agent_client_factory(_forwarding_to(store)))


def test_the_21st_console_reply_is_409_reply_limit(console: TestClient, store: TestClient) -> None:
    path = f"/console/tickets/{TICKET}/replies"
    for number in range(REPLY_LIMIT):
        accepted = console.post(path, json={"body": f"Still looking into it #{number}"})
        assert accepted.is_success, (number, accepted.text)

    refused = console.post(path, json={"body": "One reply too many."})

    assert refused.status_code == 409, refused.text
    assert refused.json()["code"] == "reply_limit"
    assert len(store.get(f"/tickets/{TICKET}").json()["replies"]) == REPLY_LIMIT
