"""The origin check on the agent API's writes (feature 08).

CORS only stops a foreign page from reading a response; a simple POST without a body type
the browser preflights still reaches the route. So every POST, PUT, PATCH and DELETE that
carries an Origin header other than exactly WEB_ORIGIN (the literal "null" included) is
refused with 403 `origin_not_allowed` before it reaches the service. A request without an
Origin (curl, the eval runner, server-to-server calls) is allowed, and reads are never
refused for their Origin. With WEB_ORIGIN unset, any Origin on a write is refused.

No database is needed: the service is a spy that records what reached it.
"""

from collections.abc import Iterator
from datetime import datetime
from typing import Any, cast

import httpx2
import pytest
from fastapi.testclient import TestClient

from agent.config import AgentSettings
from agent.loop import ReplyEvent, TurnEvent
from agent.service import AgentService
from agent.tools.base import utc_now
from tests.agent_fakes import FAKE_MODEL
from tests.agent_sessions import signed_in_as
from tests.conftest import UNREACHABLE_DATABASE_URL

LOCAL = "http://localhost"
WEB_ORIGIN = "http://localhost:5173"
FOREIGN_ORIGIN = "http://evil.example"
ORIGIN_NOT_ALLOWED = {
    "code": "origin_not_allowed",
    "message": "Requests from this page are not allowed.",
}
ACAO = "access-control-allow-origin"
NOT_STREAMED = {"stream": "false"}
REPLY = "Your order is on its way."
MESSAGE = {"content": "Where is my order?"}


class SpyService:
    """Answers the routes these tests use, and records each call that reached it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def now(self) -> datetime:
        # The clock create_app reads from every service, as from the real one.
        return utc_now()

    def send_message(self, conversation_id: int, text: str, **_: Any) -> Iterator[TurnEvent]:
        self.calls.append(("send_message", conversation_id))
        return iter([ReplyEvent(text=REPLY, outcome="answered")])

    def list_memories(self, customer_id: int) -> list[Any]:
        self.calls.append(("list_memories", customer_id))
        return []

    def delete_memories(self, customer_id: int) -> int:
        self.calls.append(("delete_memories", customer_id))
        return 0

    def delete_memory(self, customer_id: int, memory_id: int) -> None:
        self.calls.append(("delete_memory", (customer_id, memory_id)))


def _client(spy: SpyService, web_origin: str | None = WEB_ORIGIN) -> TestClient:
    from agent.api import create_app

    settings = AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://store.test",
        agent_model=FAKE_MODEL,
        openai_api_key="test-key-not-real",
        web_origin=web_origin,
    )
    app = create_app(settings, service=cast(AgentService, spy))
    # Server errors become 500 responses, so a request that slips past the check fails the
    # assertion on its status instead of raising inside the test. Signed in as customer 1
    # (feature 12), so an allowed request reaches the spy.
    return signed_in_as(TestClient(app, base_url=LOCAL, raise_server_exceptions=False), 1)


@pytest.fixture
def spy() -> SpyService:
    return SpyService()


@pytest.fixture
def client(spy: SpyService) -> Iterator[TestClient]:
    with _client(spy) as client:
        yield client


@pytest.fixture
def client_without_origin(spy: SpyService) -> Iterator[TestClient]:
    with _client(spy, web_origin=None) as client:
        yield client


def _send(client: TestClient, origin: str | None = None) -> httpx2.Response:
    headers = {} if origin is None else {"origin": origin}
    return client.post(
        "/conversations/1/messages", params=NOT_STREAMED, json=MESSAGE, headers=headers
    )


def _assert_refused(response: httpx2.Response) -> None:
    assert response.status_code == 403, response.text
    assert response.json() == ORIGIN_NOT_ALLOWED


# Writes


def test_a_post_without_an_origin_is_allowed(client: TestClient, spy: SpyService) -> None:
    response = _send(client)

    assert response.status_code == 200
    assert spy.calls == [("send_message", 1)]


def test_a_post_from_the_web_origin_is_allowed(client: TestClient, spy: SpyService) -> None:
    response = _send(client, WEB_ORIGIN)

    assert response.status_code == 200
    assert response.headers[ACAO] == WEB_ORIGIN
    assert spy.calls == [("send_message", 1)]


@pytest.mark.parametrize(
    "origin",
    [
        FOREIGN_ORIGIN,
        "null",
        "http://localhost:5174",
        "https://localhost:5173",
        "http://localhost",
        "http://localhost:5173.evil.example",
    ],
    ids=["foreign", "null", "other-port", "other-scheme", "no-port", "suffixed"],
)
def test_a_post_from_any_other_origin_is_refused_before_the_service(
    client: TestClient, spy: SpyService, origin: str
) -> None:
    response = _send(client, origin)

    _assert_refused(response)
    assert spy.calls == []


def test_a_bodiless_post_from_a_foreign_origin_is_refused(
    client: TestClient, spy: SpyService
) -> None:
    response = client.post("/conversations/1/end", headers={"origin": FOREIGN_ORIGIN})

    _assert_refused(response)
    assert spy.calls == []


@pytest.mark.parametrize(
    "path", ["/customers/1/memories", "/customers/1/memories/5"], ids=["all", "one"]
)
def test_deleting_memories_from_a_foreign_origin_is_refused(
    client: TestClient, spy: SpyService, path: str
) -> None:
    response = client.delete(path, headers={"origin": FOREIGN_ORIGIN})

    _assert_refused(response)
    assert spy.calls == []


def test_deleting_memories_from_the_web_origin_is_allowed(
    client: TestClient, spy: SpyService
) -> None:
    response = client.delete("/customers/1/memories", headers={"origin": WEB_ORIGIN})

    assert response.status_code == 200
    assert spy.calls == [("delete_memories", 1)]


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_other_write_methods_from_a_foreign_origin_are_refused(
    client: TestClient, method: str
) -> None:
    response = client.request(
        method, "/conversations/1", json=MESSAGE, headers={"origin": FOREIGN_ORIGIN}
    )

    _assert_refused(response)


def test_the_refusal_does_not_echo_the_origin(client: TestClient) -> None:
    response = _send(client, "http://marker-6630.example")

    assert response.status_code == 403
    assert "6630" not in response.text


# Reads and preflights


def test_a_read_from_a_foreign_origin_is_not_refused(client: TestClient, spy: SpyService) -> None:
    response = client.get("/customers/1/memories", headers={"origin": FOREIGN_ORIGIN})

    assert response.status_code == 200
    assert ACAO not in response.headers
    assert spy.calls == [("list_memories", 1)]


def test_health_from_a_foreign_origin_is_not_refused(client: TestClient) -> None:
    response = client.get("/health", headers={"origin": FOREIGN_ORIGIN})

    assert response.status_code == 200


def test_a_preflight_from_the_web_origin_is_unchanged(client: TestClient) -> None:
    response = client.options(
        "/conversations/1/messages",
        headers={
            "origin": WEB_ORIGIN,
            "access-control-request-method": "POST",
            "access-control-request-headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers[ACAO] == WEB_ORIGIN


def test_a_preflight_from_a_foreign_origin_is_left_to_cors(client: TestClient) -> None:
    response = client.options(
        "/conversations/1/messages",
        headers={"origin": FOREIGN_ORIGIN, "access-control-request-method": "POST"},
    )

    assert response.status_code != 200
    assert response.status_code != 403
    assert ACAO not in response.headers


# Without WEB_ORIGIN


@pytest.mark.parametrize("origin", [WEB_ORIGIN, FOREIGN_ORIGIN, "null"])
def test_without_a_web_origin_any_origin_on_a_write_is_refused(
    client_without_origin: TestClient, spy: SpyService, origin: str
) -> None:
    response = _send(client_without_origin, origin)

    _assert_refused(response)
    assert spy.calls == []


def test_without_a_web_origin_a_write_without_an_origin_is_allowed(
    client_without_origin: TestClient, spy: SpyService
) -> None:
    response = _send(client_without_origin)

    assert response.status_code == 200
    assert spy.calls == [("send_message", 1)]


def test_without_a_web_origin_a_read_with_an_origin_is_not_refused(
    client_without_origin: TestClient,
) -> None:
    response = client_without_origin.get("/health", headers={"origin": FOREIGN_ORIGIN})

    assert response.status_code == 200


# The Host check still runs first


def test_a_foreign_host_is_refused_by_the_host_check_before_the_origin_check(
    client: TestClient, spy: SpyService
) -> None:
    response = client.post(
        "/conversations/1/messages",
        params=NOT_STREAMED,
        json=MESSAGE,
        headers={"origin": FOREIGN_ORIGIN, "host": "evil.example"},
    )

    assert response.status_code == 400
    assert spy.calls == []
