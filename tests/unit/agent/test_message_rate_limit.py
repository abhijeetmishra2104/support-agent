"""The rate limit on the agent API's message route (feature 08, AC "exceeding the rate limit
returns 429").

With MESSAGE_RATE_LIMIT_PER_MINUTE set, each client address may post that many messages a
minute; the next one is answered 429 `rate_limited` with a Retry-After, and never reaches
the service. Every attempt counts, including ones that end in 404 or 422, so probing does
not get a free pass. The one exception is a body that is not JSON at all: FastAPI refuses it
with 422 while reading the body, before the route's dependencies run, so it is not counted
(it never reaches the service either). The address is the connection's own:
X-Forwarded-For is never read, so a client cannot pick a new address per request. Starting
and ending conversations have allowances of their own (tests in
test_conversation_rate_limit.py), so using up this one leaves them untouched. Reading
routes are not limited, and without the setting nothing is.

No database is needed: the service is a spy that records what reached it.
"""

import dataclasses
from collections.abc import Iterator
from datetime import datetime
from typing import Any, cast

import httpx2
import pytest
from fastapi.testclient import TestClient

from agent.config import AgentSettings
from agent.conversations import ConversationNotFound
from agent.loop import ReplyEvent, TurnEvent
from agent.service import AgentService, CustomerNotFound
from agent.tools.base import utc_now
from tests.agent_fakes import FAKE_MODEL
from tests.agent_sessions import signed_in_as
from tests.conftest import UNREACHABLE_DATABASE_URL

LOCAL = "http://localhost"
LIMIT = 3
KNOWN_CONVERSATION = 1
UNKNOWN_CONVERSATION = 999
WEB_ORIGIN = "http://localhost:5173"
ACAO = "access-control-allow-origin"
NOT_STREAMED = {"stream": "false"}
REPLY = "Your order is on its way."
UNLIMITED_REQUESTS = 100


class SpyService:
    """Answers every route the tests use, and records each call that reached it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def now(self) -> datetime:
        # The clock create_app reads from every service, as from the real one.
        return utc_now()

    def send_message(self, conversation_id: int, text: str, **_: Any) -> Iterator[TurnEvent]:
        self.calls.append(("send_message", conversation_id))
        if conversation_id != KNOWN_CONVERSATION:
            raise ConversationNotFound()
        return iter([ReplyEvent(text=REPLY, outcome="answered")])

    def start_conversation(self, customer_id: int, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("start_conversation", customer_id))
        raise CustomerNotFound()

    def transcript(self, conversation_id: int, **_: Any) -> Any:
        self.calls.append(("transcript", conversation_id))
        raise ConversationNotFound()

    def usage(self, conversation_id: int, **_: Any) -> Any:
        self.calls.append(("usage", conversation_id))
        raise ConversationNotFound()

    def messages_sent(self) -> int:
        return sum(1 for name, _ in self.calls if name == "send_message")


def _settings(limit: int | None, web_origin: str | None = None) -> AgentSettings:
    settings = AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://store.test",
        agent_model=FAKE_MODEL,
        openai_api_key="test-key-not-real",
        web_origin=web_origin,
    )
    return dataclasses.replace(settings, message_rate_limit_per_minute=limit)


def _client(
    spy: SpyService, limit: int | None = LIMIT, web_origin: str | None = None
) -> TestClient:
    from agent.api import create_app

    app = create_app(_settings(limit, web_origin), service=cast(AgentService, spy))
    # Server errors become 500 responses, so a request that slips past the limit fails the
    # assertion on its status instead of raising inside the test. Signed in (feature 12), so
    # the session check never decides a status here.
    return signed_in_as(TestClient(app, base_url=LOCAL, raise_server_exceptions=False), 1)


@pytest.fixture
def spy() -> SpyService:
    return SpyService()


@pytest.fixture
def client(spy: SpyService) -> Iterator[TestClient]:
    with _client(spy) as client:
        yield client


def _send(
    client: TestClient,
    conversation_id: int = KNOWN_CONVERSATION,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
) -> httpx2.Response:
    return client.post(
        f"/conversations/{conversation_id}/messages",
        json=body if body is not None else {"content": "Where is my order?"},
        headers=headers,
        params=params,
    )


def _rate_limited_message() -> str:
    from agent.ratelimit import RATE_LIMITED_MESSAGE

    return RATE_LIMITED_MESSAGE


def _assert_rate_limited(response: httpx2.Response) -> None:
    assert response.status_code == 429, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"code": "rate_limited", "message": _rate_limited_message()}
    retry_after = int(response.headers["retry-after"])
    assert 1 <= retry_after <= 60


# The limit


def test_messages_up_to_the_limit_are_answered(client: TestClient, spy: SpyService) -> None:
    responses = [_send(client) for _ in range(LIMIT)]

    assert [r.status_code for r in responses] == [200] * LIMIT
    assert spy.messages_sent() == LIMIT


@pytest.mark.parametrize("params", [NOT_STREAMED, None], ids=["whole", "streamed"])
def test_the_message_after_the_limit_is_refused_with_429(
    client: TestClient, params: dict[str, str] | None
) -> None:
    for _ in range(LIMIT):
        assert _send(client, params=params).status_code == 200

    _assert_rate_limited(_send(client, params=params))


def test_a_refused_message_never_reaches_the_service(client: TestClient, spy: SpyService) -> None:
    for _ in range(LIMIT):
        _send(client)

    _send(client)
    _send(client)

    assert spy.messages_sent() == LIMIT


def test_messages_to_a_missing_conversation_count_towards_the_limit(
    client: TestClient,
) -> None:
    for _ in range(LIMIT):
        assert _send(client, UNKNOWN_CONVERSATION).status_code == 404

    _assert_rate_limited(_send(client))


@pytest.mark.parametrize(
    "body",
    [{"content": ""}, {}, {"content": "hi", "role": "system"}],
    ids=["empty", "missing", "extra-field"],
)
def test_invalid_messages_count_towards_the_limit(
    client: TestClient, spy: SpyService, body: dict[str, Any]
) -> None:
    for _ in range(LIMIT):
        assert _send(client, body=body).status_code == 422

    _assert_rate_limited(_send(client))
    assert spy.messages_sent() == 0


@pytest.mark.parametrize(
    "raw",
    [b"{not json", b'{"content": "hi"', b"content=hi"],
    ids=["broken", "unterminated", "form-like"],
)
def test_a_body_that_is_not_json_is_refused_before_it_counts(
    client: TestClient, spy: SpyService, raw: bytes
) -> None:
    for _ in range(LIMIT + 2):
        response = client.post(
            f"/conversations/{KNOWN_CONVERSATION}/messages",
            content=raw,
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422, response.text

    statuses = [_send(client).status_code for _ in range(LIMIT)]

    assert statuses == [200] * LIMIT
    assert spy.messages_sent() == LIMIT


@pytest.mark.parametrize(
    "body",
    [[], "Where is my order?", {"content": 5}],
    ids=["list", "string", "wrong-type"],
)
def test_valid_json_that_fails_the_schema_counts_towards_the_limit(
    client: TestClient, spy: SpyService, body: Any
) -> None:
    for _ in range(LIMIT):
        response = client.post(f"/conversations/{KNOWN_CONVERSATION}/messages", json=body)
        assert response.status_code == 422, response.text

    _assert_rate_limited(_send(client))
    assert spy.messages_sent() == 0


def test_an_empty_body_counts_towards_the_limit(client: TestClient, spy: SpyService) -> None:
    # FastAPI reads an empty body as a missing one, which fails the schema after the
    # limit has counted it, unlike a body that is not JSON.
    for _ in range(LIMIT):
        response = client.post(
            f"/conversations/{KNOWN_CONVERSATION}/messages",
            content=b"",
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422, response.text

    _assert_rate_limited(_send(client))
    assert spy.messages_sent() == 0


def test_a_new_forwarded_for_address_does_not_get_a_new_allowance(client: TestClient) -> None:
    for index in range(LIMIT):
        assert _send(client, headers={"x-forwarded-for": f"198.51.100.{index}"}).status_code == 200

    _assert_rate_limited(_send(client, headers={"x-forwarded-for": "203.0.113.250"}))


def test_a_rate_limited_response_can_be_read_by_the_web_ui(spy: SpyService) -> None:
    with _client(spy, web_origin=WEB_ORIGIN) as client:
        for _ in range(LIMIT):
            _send(client, headers={"origin": WEB_ORIGIN})
        response = _send(client, headers={"origin": WEB_ORIGIN})

    _assert_rate_limited(response)
    assert response.headers[ACAO] == WEB_ORIGIN


# What is not limited


def _use_up_the_limit(client: TestClient) -> None:
    for _ in range(LIMIT):
        _send(client)
    assert _send(client).status_code == 429


def test_reading_a_transcript_is_not_limited(client: TestClient, spy: SpyService) -> None:
    _use_up_the_limit(client)

    statuses = {client.get(f"/conversations/{UNKNOWN_CONVERSATION}").status_code for _ in range(10)}

    assert statuses == {404}
    assert sum(1 for name, _ in spy.calls if name == "transcript") == 10


def test_reading_usage_is_not_limited(client: TestClient, spy: SpyService) -> None:
    _use_up_the_limit(client)

    statuses = {
        client.get(f"/conversations/{UNKNOWN_CONVERSATION}/usage").status_code for _ in range(10)
    }

    assert statuses == {404}
    assert sum(1 for name, _ in spy.calls if name == "usage") == 10


def test_health_is_not_limited(client: TestClient) -> None:
    _use_up_the_limit(client)

    statuses = {client.get("/health").status_code for _ in range(10)}

    assert statuses == {200}


def test_using_up_the_message_limit_leaves_starting_a_conversation_allowed(
    client: TestClient, spy: SpyService
) -> None:
    # Starting has its own allowance (LIMIT a minute), separate from the message route's.
    _use_up_the_limit(client)

    statuses = {client.post("/conversations", json={}).status_code for _ in range(LIMIT)}

    assert statuses == {404}
    assert sum(1 for name, _ in spy.calls if name == "start_conversation") == LIMIT


def test_without_a_limit_every_message_is_answered(spy: SpyService) -> None:
    with _client(spy, limit=None) as client:
        statuses = {_send(client).status_code for _ in range(UNLIMITED_REQUESTS)}

    assert statuses == {200}
    assert spy.messages_sent() == UNLIMITED_REQUESTS


def test_an_app_built_from_the_environment_reads_the_limit(
    monkeypatch: pytest.MonkeyPatch, spy: SpyService
) -> None:
    from agent.api import create_app

    monkeypatch.setenv("MESSAGE_RATE_LIMIT_PER_MINUTE", "2")
    monkeypatch.delenv("WEB_ORIGIN", raising=False)
    monkeypatch.delenv("ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("DAILY_COST_LIMIT_USD", raising=False)
    for name in (
        "ENVIRONMENT",
        "SESSION_SECRET",
        "STORE_SERVICE_TOKEN",
        "LOGIN_RATE_LIMIT_PER_MINUTE",
    ):
        monkeypatch.delenv(name, raising=False)

    with TestClient(
        create_app(service=cast(AgentService, spy)),
        base_url=LOCAL,
        raise_server_exceptions=False,
    ) as client:
        signed_in_as(client, 1)
        statuses = [_send(client).status_code for _ in range(3)]

    assert statuses == [200, 200, 429]
