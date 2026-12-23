"""The rate limit on starting and ending conversations (feature 08 review: each start can
cost a store call and each end a memory extraction, so both are limited like messages).

With MESSAGE_RATE_LIMIT_PER_MINUTE=N set, `POST /conversations` and
`POST /conversations/{id}/end` each allow every client address N requests a minute, with
counters of their own: separate from the message route's and from each other. The next one
is answered 429 `rate_limited` with a Retry-After and never reaches the service. Every
attempt counts, including ones answered 404 or 422. The address is the connection's own, so
X-Forwarded-For does not buy a new allowance. Reading routes stay unlimited, and without
the setting nothing is limited.

Since feature 12 the customer comes from the session cookie: each request is signed in as
the customer it acts for, and the rate limit runs before the session check.

No database is needed: the service is a spy that records what reached it.
"""

import dataclasses
from collections.abc import Iterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, Literal, cast

import httpx2
import pytest
from fastapi.testclient import TestClient

from agent.config import AgentSettings
from agent.conversations import ConversationNotFound
from agent.loop import ReplyEvent, TurnEvent
from agent.service import AgentService, CustomerNotFound, EndResult
from agent.tools.base import utc_now
from tests.agent_fakes import FAKE_MODEL
from tests.agent_sessions import signed_in_as, signed_out
from tests.conftest import UNREACHABLE_DATABASE_URL

LOCAL = "http://localhost"
LIMIT = 3
KNOWN_CUSTOMER = 1
UNKNOWN_CUSTOMER = 999
KNOWN_CONVERSATION = 1
UNKNOWN_CONVERSATION = 999
WEB_ORIGIN = "http://localhost:5173"
ACAO = "access-control-allow-origin"
NOT_STREAMED = {"stream": "false"}
UNLIMITED_REQUESTS = 100
CREATED_AT = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)

Route = Literal["start", "end", "message"]
LIMITED_ROUTES: tuple[Route, ...] = ("start", "end")
SUCCESS: dict[Route, int] = {"start": 201, "end": 200, "message": 200}
SERVICE_METHOD: dict[Route, str] = {
    "start": "start_conversation",
    "end": "end_conversation",
    "message": "send_message",
}


class SpyService:
    """Answers every route the tests use, and records each call that reached it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        # The customer each conversation call was made for, as the route passed it.
        self.owners: list[tuple[str, Any]] = []

    def now(self) -> datetime:
        # The clock create_app reads from every service, as from the real one.
        return utc_now()

    def start_conversation(self, customer_id: int, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("start_conversation", customer_id))
        if customer_id != KNOWN_CUSTOMER:
            raise CustomerNotFound()
        return SimpleNamespace(
            id=KNOWN_CONVERSATION,
            customer_id=customer_id,
            created_at=CREATED_AT,
            memory_mode="memories",
            ended_at=None,
        )

    def end_conversation(self, conversation_id: int, **kwargs: Any) -> EndResult:
        self.calls.append(("end_conversation", conversation_id))
        self.owners.append(("end_conversation", kwargs.get("customer_id")))
        if conversation_id != KNOWN_CONVERSATION:
            raise ConversationNotFound()
        return EndResult(
            conversation_id=conversation_id,
            ended_at=CREATED_AT,
            reason="requested",
            already_ended=False,
            extraction="ok",
            memories=[],
        )

    def send_message(self, conversation_id: int, text: str, **kwargs: Any) -> Iterator[TurnEvent]:
        self.calls.append(("send_message", conversation_id))
        self.owners.append(("send_message", kwargs.get("customer_id")))
        if conversation_id != KNOWN_CONVERSATION:
            raise ConversationNotFound()
        return iter([ReplyEvent(text="Your order is on its way.", outcome="answered")])

    def transcript(self, conversation_id: int, **kwargs: Any) -> Any:
        self.calls.append(("transcript", conversation_id))
        self.owners.append(("transcript", kwargs.get("customer_id")))
        raise ConversationNotFound()

    def usage(self, conversation_id: int, **kwargs: Any) -> Any:
        self.calls.append(("usage", conversation_id))
        self.owners.append(("usage", kwargs.get("customer_id")))
        raise ConversationNotFound()

    def count(self, route: Route) -> int:
        return sum(1 for name, _ in self.calls if name == SERVICE_METHOD[route])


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
    # assertion on its status instead of raising inside the test.
    return TestClient(app, base_url=LOCAL, raise_server_exceptions=False)


@pytest.fixture
def spy() -> SpyService:
    return SpyService()


@pytest.fixture
def client(spy: SpyService) -> Iterator[TestClient]:
    with _client(spy) as client:
        yield client


def _call(
    client: TestClient,
    route: Route,
    *,
    known: bool = True,
    headers: dict[str, str] | None = None,
) -> httpx2.Response:
    """One request to the route: for a known customer or conversation unless `known` is
    False, which the spy answers 404."""
    if route == "start":
        customer_id = KNOWN_CUSTOMER if known else UNKNOWN_CUSTOMER
        return signed_in_as(client, customer_id).post("/conversations", json={}, headers=headers)
    signed_in_as(client, KNOWN_CUSTOMER)
    conversation_id = KNOWN_CONVERSATION if known else UNKNOWN_CONVERSATION
    if route == "end":
        return client.post(f"/conversations/{conversation_id}/end", headers=headers)
    return client.post(
        f"/conversations/{conversation_id}/messages",
        params=NOT_STREAMED,
        json={"content": "Where is my order?"},
        headers=headers,
    )


def _use_up(client: TestClient, route: Route) -> None:
    for _ in range(LIMIT):
        assert _call(client, route).status_code == SUCCESS[route]
    _assert_rate_limited(_call(client, route))


def _rate_limited_message() -> str:
    from agent.ratelimit import RATE_LIMITED_MESSAGE

    return RATE_LIMITED_MESSAGE


def _assert_rate_limited(response: httpx2.Response) -> None:
    assert response.status_code == 429, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"code": "rate_limited", "message": _rate_limited_message()}
    retry_after = int(response.headers["retry-after"])
    assert 1 <= retry_after <= 60


# The limit on each route


@pytest.mark.parametrize("route", LIMITED_ROUTES)
def test_requests_up_to_the_limit_are_answered(
    client: TestClient, spy: SpyService, route: Route
) -> None:
    statuses = [_call(client, route).status_code for _ in range(LIMIT)]

    assert statuses == [SUCCESS[route]] * LIMIT
    assert spy.count(route) == LIMIT


@pytest.mark.parametrize("route", LIMITED_ROUTES)
def test_the_request_after_the_limit_is_refused_with_429(client: TestClient, route: Route) -> None:
    for _ in range(LIMIT):
        assert _call(client, route).status_code == SUCCESS[route]

    _assert_rate_limited(_call(client, route))


@pytest.mark.parametrize("route", LIMITED_ROUTES)
def test_a_refused_request_never_reaches_the_service(
    client: TestClient, spy: SpyService, route: Route
) -> None:
    for _ in range(LIMIT):
        _call(client, route)

    _call(client, route)
    _call(client, route)

    assert spy.count(route) == LIMIT


@pytest.mark.parametrize("route", LIMITED_ROUTES)
def test_requests_answered_404_count_towards_the_limit(client: TestClient, route: Route) -> None:
    for _ in range(LIMIT):
        assert _call(client, route, known=False).status_code == 404

    _assert_rate_limited(_call(client, route))


@pytest.mark.parametrize(
    "body",
    [{"customer_id": 1}, {"memory_mode": "both"}, {"role": "admin"}],
    ids=["customer-id", "wrong-mode", "extra-field"],
)
def test_invalid_start_bodies_count_towards_the_limit(
    client: TestClient, spy: SpyService, body: dict[str, Any]
) -> None:
    signed_in_as(client, KNOWN_CUSTOMER)
    for _ in range(LIMIT):
        assert client.post("/conversations", json=body).status_code == 422

    _assert_rate_limited(_call(client, "start"))
    assert spy.count("start") == 0


def test_an_invalid_conversation_id_on_end_counts_towards_the_limit(
    client: TestClient, spy: SpyService
) -> None:
    signed_in_as(client, KNOWN_CUSTOMER)
    for _ in range(LIMIT):
        assert client.post("/conversations/not-a-number/end").status_code == 422

    _assert_rate_limited(_call(client, "end"))
    assert spy.count("end") == 0


@pytest.mark.parametrize("route", LIMITED_ROUTES)
def test_a_new_forwarded_for_address_does_not_get_a_new_allowance(
    client: TestClient, route: Route
) -> None:
    for index in range(LIMIT):
        response = _call(client, route, headers={"x-forwarded-for": f"198.51.100.{index}"})
        assert response.status_code == SUCCESS[route]

    _assert_rate_limited(_call(client, route, headers={"x-forwarded-for": "203.0.113.250"}))


@pytest.mark.parametrize("route", LIMITED_ROUTES)
def test_a_rate_limited_response_can_be_read_by_the_web_ui(spy: SpyService, route: Route) -> None:
    with _client(spy, web_origin=WEB_ORIGIN) as client:
        for _ in range(LIMIT):
            _call(client, route, headers={"origin": WEB_ORIGIN})
        response = _call(client, route, headers={"origin": WEB_ORIGIN})

    _assert_rate_limited(response)
    assert response.headers[ACAO] == WEB_ORIGIN


# Each route has its own counter


@pytest.mark.parametrize(
    ("used_up", "other"),
    [
        ("message", "start"),
        ("message", "end"),
        ("start", "end"),
        ("end", "start"),
        ("start", "message"),
        ("end", "message"),
    ],
    ids=str,
)
def test_using_up_one_route_leaves_another_routes_allowance_whole(
    client: TestClient, spy: SpyService, used_up: Route, other: Route
) -> None:
    _use_up(client, used_up)

    statuses = [_call(client, other).status_code for _ in range(LIMIT)]

    assert statuses == [SUCCESS[other]] * LIMIT
    assert spy.count(other) == LIMIT


def test_each_route_refuses_once_its_own_allowance_is_used_up(client: TestClient) -> None:
    routes: tuple[Route, ...] = ("start", "end", "message")
    for route in routes:
        _use_up(client, route)

    for route in routes:
        _assert_rate_limited(_call(client, route))


# What is not limited


def test_reading_routes_are_not_limited_after_starts_and_ends_are_used_up(
    client: TestClient, spy: SpyService
) -> None:
    _use_up(client, "start")
    _use_up(client, "end")

    transcripts = {
        client.get(f"/conversations/{UNKNOWN_CONVERSATION}").status_code for _ in range(10)
    }
    usages = {
        client.get(f"/conversations/{UNKNOWN_CONVERSATION}/usage").status_code for _ in range(10)
    }
    health = {client.get("/health").status_code for _ in range(10)}

    assert (transcripts, usages, health) == ({404}, {404}, {200})
    assert sum(1 for name, _ in spy.calls if name in ("transcript", "usage")) == 20


@pytest.mark.parametrize("route", LIMITED_ROUTES)
def test_without_a_limit_every_request_is_answered(spy: SpyService, route: Route) -> None:
    with _client(spy, limit=None) as client:
        statuses = {_call(client, route).status_code for _ in range(UNLIMITED_REQUESTS)}

    assert statuses == {SUCCESS[route]}
    assert spy.count(route) == UNLIMITED_REQUESTS


@pytest.mark.parametrize("route", LIMITED_ROUTES)
def test_an_app_built_from_the_environment_limits_the_route(
    monkeypatch: pytest.MonkeyPatch, spy: SpyService, route: Route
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
        statuses = [_call(client, route).status_code for _ in range(3)]

    assert statuses == [SUCCESS[route], SUCCESS[route], 429]


# Feature 12: the session, not the request, names the customer


def test_requests_without_a_session_count_towards_the_limit(
    client: TestClient, spy: SpyService
) -> None:
    signed_out(client)
    for _ in range(LIMIT):
        assert client.post("/conversations", json={}).status_code == 401

    _assert_rate_limited(_call(client, "start"))
    assert spy.count("start") == 0


def test_the_routes_pass_the_signed_in_customer_to_the_service(
    client: TestClient, spy: SpyService
) -> None:
    signed_in_as(client, KNOWN_CUSTOMER)

    client.post("/conversations", json={})
    client.post(
        f"/conversations/{KNOWN_CONVERSATION}/messages", params=NOT_STREAMED, json={"content": "Hi"}
    )
    client.post(f"/conversations/{KNOWN_CONVERSATION}/end")
    client.get(f"/conversations/{KNOWN_CONVERSATION}")
    client.get(f"/conversations/{KNOWN_CONVERSATION}/usage")

    assert ("start_conversation", KNOWN_CUSTOMER) in spy.calls
    assert spy.owners == [
        ("send_message", KNOWN_CUSTOMER),
        ("end_conversation", KNOWN_CUSTOMER),
        ("transcript", KNOWN_CUSTOMER),
        ("usage", KNOWN_CUSTOMER),
    ]
