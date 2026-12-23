"""The agent API lets the web UI's origin, and only that origin, call it from a browser
(feature 07).

The origin comes from WEB_ORIGIN. With it unset there is no CORS at all. With it set, one
exact origin is allowed, never as a wildcard. Since feature 12 the session lives in a cookie,
so that origin is allowed credentials. The Host check still
runs first, and the body cap's 413 still carries the CORS headers so the browser can read it.

No database is needed: every request here is answered before the database is touched. The
streamed reply comes from a stub service, because only the headers around the stream are
under test here; the stream itself is covered in test_sse.py and test_api.py.
"""

from collections.abc import Iterator
from datetime import datetime
from typing import cast

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from agent.config import AgentSettings, ConfigError, load_settings
from agent.db import make_engine, make_sessionmaker
from agent.loop import ReplyEvent, TurnEvent
from agent.service import AgentService
from agent.tools.base import utc_now
from tests.agent_fakes import FAKE_MODEL, ScriptedModel, default_store, store_client
from tests.agent_sessions import signed_in_as
from tests.conftest import UNREACHABLE_DATABASE_URL
from tests.unit.web_origin_cases import (
    ACCEPTED_ORIGINS,
    BLANK_ORIGINS,
    REFUSED_ORIGINS,
    SECRET_ORIGIN,
    SECRET_PARTS,
)

WEB_ORIGIN = "http://localhost:5173"
FOREIGN_ORIGIN = "http://evil.example"
LOCAL = "http://localhost"
MAX_BODY_BYTES = 64 * 1024
JSON_HEADERS = {"content-type": "application/json"}
ACAO = "access-control-allow-origin"
ACAC = "access-control-allow-credentials"
ACAM = "access-control-allow-methods"
STUB_REPLY = "Your order is on its way."


# check_web_origin: one exact origin or nothing. Imported inside the tests, so a missing
# name fails these tests alone instead of stopping the whole run at collection. The cases
# live in web_origin_cases.py, shared with the other service's check.


def check_web_origin(value: str | None) -> str | None:
    from agent.config import check_web_origin

    return check_web_origin(value)


@pytest.mark.parametrize(
    ("value", "expected"), ACCEPTED_ORIGINS.values(), ids=ACCEPTED_ORIGINS.keys()
)
def test_check_web_origin_accepts_an_http_or_https_origin(value: str, expected: str) -> None:
    assert check_web_origin(value) == expected


@pytest.mark.parametrize("value", BLANK_ORIGINS.values(), ids=BLANK_ORIGINS.keys())
def test_check_web_origin_treats_unset_or_blank_as_no_origin(value: str | None) -> None:
    assert check_web_origin(value) is None


@pytest.mark.parametrize("value", REFUSED_ORIGINS.values(), ids=REFUSED_ORIGINS.keys())
def test_check_web_origin_refuses_anything_but_one_exact_origin(value: str) -> None:
    with pytest.raises(ConfigError) as raised:
        check_web_origin(value)

    assert "WEB_ORIGIN" in str(raised.value)


def test_check_web_origin_never_echoes_the_refused_value() -> None:
    with pytest.raises(ConfigError) as raised:
        check_web_origin(SECRET_ORIGIN)

    for part in SECRET_PARTS:
        assert part not in str(raised.value)


# CORS on the agent app


class StubService:
    """Answers one message with a reply and nothing else; the only route it serves."""

    def now(self) -> datetime:
        # The clock create_app reads from every service, as from the real one.
        return utc_now()

    def send_message(
        self, conversation_id: int, text: str, *, customer_id: int | None = None
    ) -> Iterator[TurnEvent]:
        return iter([ReplyEvent(text=STUB_REPLY, outcome="answered")])


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = make_engine(UNREACHABLE_DATABASE_URL)
    yield engine
    engine.dispose()


def _settings(web_origin: str | None) -> AgentSettings:
    return AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://store.test",
        agent_model=FAKE_MODEL,
        openai_api_key="test-key-not-real",
        web_origin=web_origin,
    )


def _service(engine: Engine) -> AgentService:
    return AgentService(
        sessions=make_sessionmaker(engine),
        model=ScriptedModel(),
        store=store_client(default_store().transport),
    )


def _app(engine: Engine, web_origin: str | None = WEB_ORIGIN) -> FastAPI:
    from agent.api import create_app

    return create_app(_settings(web_origin), service=_service(engine))


def _client(app: FastAPI) -> TestClient:
    # Server errors become 500 responses, so a request that slips past a guard fails the
    # assertion on its status instead of raising inside the test.
    return TestClient(app, base_url=LOCAL, raise_server_exceptions=False)


@pytest.fixture
def client(engine: Engine) -> Iterator[TestClient]:
    with _client(_app(engine)) as client:
        yield client


@pytest.fixture
def client_without_origin(engine: Engine) -> Iterator[TestClient]:
    with _client(_app(engine, web_origin=None)) as client:
        yield client


def _preflight(
    client: TestClient,
    path: str,
    method: str,
    origin: str = WEB_ORIGIN,
    headers: str | None = None,
    host: str | None = None,
) -> httpx2.Response:
    request_headers = {"origin": origin, "access-control-request-method": method}
    if headers is not None:
        request_headers["access-control-request-headers"] = headers
    if host is not None:
        request_headers["host"] = host
    return client.options(path, headers=request_headers)


def _methods(response: httpx2.Response) -> set[str]:
    return {m.strip().upper() for m in response.headers.get(ACAM, "").split(",") if m.strip()}


def _padded_customer_body(size: int) -> bytes:
    start, end = b"{", b"}"
    return start + b" " * (size - len(start) - len(end)) + end


@pytest.mark.parametrize(
    ("path", "method"),
    [
        ("/conversations", "POST"),
        ("/conversations/1/messages", "POST"),
        ("/conversations/1/end", "POST"),
        ("/conversations/1", "GET"),
        ("/customers/1/memories", "GET"),
        # Feature 12: sign-in, the orders list and the console go through the agent.
        ("/auth/login", "POST"),
        ("/auth/logout", "POST"),
        ("/auth/me", "GET"),
        ("/auth/staff/login", "POST"),
        ("/customers/1/orders", "GET"),
        ("/console/tickets", "GET"),
        ("/console/tickets/1/replies", "POST"),
        ("/console/tickets/1/close", "POST"),
    ],
)
def test_preflight_from_the_web_origin_is_allowed(
    client: TestClient, path: str, method: str
) -> None:
    response = _preflight(client, path, method, headers="content-type")

    assert response.status_code == 200
    assert response.headers[ACAO] == WEB_ORIGIN
    assert method in _methods(response)


@pytest.mark.parametrize(
    "path", ["/customers/1/memories", "/customers/1/memories/5"], ids=["all", "one"]
)
def test_preflight_for_deleting_memories_is_allowed(client: TestClient, path: str) -> None:
    response = _preflight(client, path, "DELETE")

    assert response.status_code == 200
    assert response.headers[ACAO] == WEB_ORIGIN
    assert "DELETE" in _methods(response)


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_preflight_for_a_method_the_api_does_not_use_is_refused(
    client: TestClient, method: str
) -> None:
    response = _preflight(client, "/conversations/1", method)

    assert response.status_code != 200
    assert method not in _methods(response)


def test_preflight_asking_for_an_authorization_header_is_refused(client: TestClient) -> None:
    response = _preflight(client, "/conversations", "POST", headers="authorization")

    assert response.status_code != 200


def test_a_simple_request_from_the_web_origin_gets_the_origin_back(client: TestClient) -> None:
    response = client.get("/health", headers={"origin": WEB_ORIGIN})

    assert response.status_code == 200
    assert response.headers[ACAO] == WEB_ORIGIN


def test_preflight_from_a_foreign_origin_gets_no_allow_origin(client: TestClient) -> None:
    response = _preflight(client, "/conversations", "POST", origin=FOREIGN_ORIGIN)

    assert response.status_code != 200
    assert ACAO not in response.headers


def test_a_request_from_a_foreign_origin_gets_no_allow_origin(client: TestClient) -> None:
    response = client.get("/health", headers={"origin": FOREIGN_ORIGIN})

    assert ACAO not in response.headers


@pytest.mark.parametrize(
    "origin",
    ["http://localhost:5174", "https://localhost:5173", "http://localhost", "null"],
    ids=["other-port", "other-scheme", "no-port", "null"],
)
def test_origins_that_only_resemble_the_web_origin_get_no_allow_origin(
    client: TestClient, origin: str
) -> None:
    response = client.get("/health", headers={"origin": origin})

    assert ACAO not in response.headers


def test_without_a_web_origin_no_request_gets_cors_headers(
    client_without_origin: TestClient,
) -> None:
    preflight = _preflight(client_without_origin, "/conversations", "POST")
    simple = client_without_origin.get("/health", headers={"origin": WEB_ORIGIN})

    assert ACAO not in preflight.headers
    assert ACAO not in simple.headers


def test_credentials_are_allowed_for_the_web_origin_never_as_a_wildcard(
    client: TestClient,
) -> None:
    """The session cookie must travel with the web UI's requests (feature 12); a wildcard
    origin with credentials would hand every site the signed-in customer."""
    preflight = _preflight(client, "/conversations", "POST", headers="content-type")
    simple = client.get("/health", headers={"origin": WEB_ORIGIN})

    for response in (preflight, simple):
        assert response.headers[ACAC] == "true"
        assert response.headers[ACAO] == WEB_ORIGIN


def test_a_foreign_origin_is_never_allowed_credentials(client: TestClient) -> None:
    preflight = _preflight(client, "/auth/login", "POST", origin=FOREIGN_ORIGIN)
    simple = client.get("/auth/me", headers={"origin": FOREIGN_ORIGIN})

    # Without the origin echoed back the browser refuses the response, credentials or not.
    for response in (preflight, simple):
        assert ACAO not in response.headers


def test_a_streamed_reply_carries_the_allow_origin(engine: Engine) -> None:
    from agent.api import create_app

    app = create_app(_settings(WEB_ORIGIN), service=cast(AgentService, StubService()))
    with _client(app) as client:
        signed_in_as(client, 1)
        response = client.post(
            "/conversations/1/messages", json={"content": "hi"}, headers={"origin": WEB_ORIGIN}
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers[ACAO] == WEB_ORIGIN
    assert STUB_REPLY in response.text


def test_an_oversized_body_is_refused_with_413_that_the_browser_can_read(
    client: TestClient,
) -> None:
    response = client.post(
        "/conversations",
        content=_padded_customer_body(MAX_BODY_BYTES + 1),
        headers={**JSON_HEADERS, "origin": WEB_ORIGIN},
    )

    assert response.status_code == 413
    assert response.headers[ACAO] == WEB_ORIGIN


def test_a_foreign_host_is_refused_even_with_the_web_origin(client: TestClient) -> None:
    response = client.get("/health", headers={"origin": WEB_ORIGIN, "host": "evil.example"})

    assert response.status_code == 400
    assert ACAO not in response.headers


def test_a_preflight_to_a_foreign_host_is_refused_by_the_host_check(client: TestClient) -> None:
    response = _preflight(client, "/conversations", "POST", host="evil.example")

    assert response.status_code == 400
    assert ACAO not in response.headers


def test_an_app_built_with_a_service_reads_the_web_origin_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, engine: Engine
) -> None:
    from agent.api import create_app

    monkeypatch.setenv("WEB_ORIGIN", WEB_ORIGIN)
    with _client(create_app(service=_service(engine))) as client:
        response = client.get("/health", headers={"origin": WEB_ORIGIN})

    assert response.headers[ACAO] == WEB_ORIGIN


def test_the_environment_origin_is_normalised_before_it_is_compared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEB_ORIGIN", "http://LOCALHOST:5173/")

    assert load_settings().web_origin == WEB_ORIGIN
