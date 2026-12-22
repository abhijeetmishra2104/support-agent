"""Guards in front of the agent API's routes: the Host check, the request body cap, and a
liveness check that does not queue behind busy turns.

No database is needed: every request here is answered or refused before the database is
touched. Anything that did reach it would fail fast on the unreachable URL instead of
passing by accident.
"""

import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import anyio.to_thread
import httpx2
import pytest
from anyio import CapacityLimiter
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from agent.config import AgentSettings
from agent.db import make_engine, make_sessionmaker
from agent.service import AgentService
from tests.agent_fakes import FAKE_MODEL, FakeStore, ScriptedModel, default_store, store_client
from tests.agent_sessions import signed_in_as
from tests.conftest import UNREACHABLE_DATABASE_URL

LOCAL = "http://localhost"
MAX_BODY_BYTES = 64 * 1024
PAYLOAD_TOO_LARGE = {"code": "payload_too_large", "message": "The request body is too large."}
# Long enough for a stuck request to be obvious, short enough not to stall the run.
HEALTH_WAIT_SECONDS = 2.0


@dataclass
class Api:
    app: FastAPI
    store: FakeStore


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = make_engine(UNREACHABLE_DATABASE_URL)
    yield engine
    engine.dispose()


def _build(engine: Engine, **app_kwargs: Any) -> Api:
    from agent.api import create_app

    settings = AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://store.test",
        agent_model=FAKE_MODEL,
        openai_api_key="test-key-not-real",
    )
    store = default_store()
    service = AgentService(
        sessions=make_sessionmaker(engine),
        model=ScriptedModel(),
        store=store_client(store.transport),
    )
    return Api(create_app(settings, service=service, **app_kwargs), store)


@pytest.fixture
def api(engine: Engine) -> Api:
    return _build(engine)


@pytest.fixture
def client(api: Api) -> Iterator[TestClient]:
    # Server errors become 500 responses, so a request that slips past a guard fails the
    # assertion on its status instead of raising inside the test. Signed in (feature 12), so
    # a body that passes the guards reaches validation rather than the session check.
    with TestClient(api.app, base_url=LOCAL, raise_server_exceptions=False) as client:
        yield signed_in_as(client, 1)


# Host check: a page on another site cannot reach the API through DNS rebinding.


def test_foreign_host_header_is_rejected(client: TestClient) -> None:
    response = client.get("/health", headers={"host": "evil.example"})

    assert response.status_code == 400
    assert "evil.example" not in response.text


def test_foreign_host_cannot_start_a_conversation(client: TestClient, api: Api) -> None:
    response = client.post("/conversations", json={}, headers={"host": "evil.example"})

    assert response.status_code == 400
    assert api.store.requests == []


@pytest.mark.parametrize(
    "host", ["localhost.evil.example", "evil.example:8001", "127.0.0.2", "testserver"]
)
def test_hosts_that_only_resemble_allowed_ones_are_rejected(client: TestClient, host: str) -> None:
    assert client.get("/health", headers={"host": host}).status_code == 400


@pytest.mark.parametrize(
    "base_url",
    ["http://localhost", "http://localhost:8001", "http://127.0.0.1:8001", "http://agent:8001"],
    ids=["localhost", "localhost-port", "loopback", "compose-service"],
)
def test_health_answers_on_the_allowed_hosts(api: Api, base_url: str) -> None:
    with TestClient(api.app, base_url=base_url) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_default_allowed_hosts_are_localhost_loopback_and_the_compose_service() -> None:
    from agent.api import DEFAULT_ALLOWED_HOSTS

    assert tuple(DEFAULT_ALLOWED_HOSTS) == ("localhost", "127.0.0.1", "agent")


def test_allowed_hosts_can_be_set_when_building_the_app(engine: Engine) -> None:
    api = _build(engine, allowed_hosts=["chat.example"])

    with TestClient(api.app, base_url="http://chat.example") as client:
        allowed = client.get("/health")
        refused = client.get("/health", headers={"host": "localhost"})

    assert allowed.status_code == 200
    assert refused.status_code == 400


# Liveness: /health must answer while every worker thread is busy with a turn.


def _one_token_limiter() -> CapacityLimiter:
    # Runs on the app's event loop, where the default thread limiter lives.
    limiter = anyio.to_thread.current_default_thread_limiter()
    limiter.total_tokens = 1
    return limiter


def test_health_answers_while_the_thread_pool_is_full(api: Api) -> None:
    with TestClient(api.app, base_url=LOCAL) as client:
        portal = client.portal
        assert portal is not None
        limiter = portal.call(_one_token_limiter)
        borrower = object()
        portal.call(limiter.acquire_on_behalf_of, borrower)
        answers: list[httpx2.Response] = []
        request = threading.Thread(target=lambda: answers.append(client.get("/health")))
        request.start()
        request.join(timeout=HEALTH_WAIT_SECONDS)
        answered_while_full = not request.is_alive()
        # Free the thread pool either way, so a failing run does not hang.
        portal.call(limiter.release_on_behalf_of, borrower)
        request.join()

    assert answered_while_full, "/health waited for a worker thread"
    assert answers[0].status_code == 200


# Request body cap


def _padded_customer_body(size: int) -> bytes:
    """A valid conversation request padded with JSON whitespace to exactly `size` bytes, so
    only its size can make it fail."""
    start, end = b"{", b"}"
    return start + b" " * (size - len(start) - len(end)) + end


def _extra_field_body(size: int) -> bytes:
    """A body of exactly `size` bytes that validation refuses (an unknown field)."""
    start, end = b'{"pad": "', b'"}'
    return start + b"x" * (size - len(start) - len(end)) + end


def _chunks(body: bytes, chunk_size: int = 8192) -> Iterator[bytes]:
    for offset in range(0, len(body), chunk_size):
        yield body[offset : offset + chunk_size]


JSON_HEADERS = {"content-type": "application/json"}


def test_body_over_64_kib_is_rejected_with_413(client: TestClient, api: Api) -> None:
    response = client.post(
        "/conversations", content=_padded_customer_body(MAX_BODY_BYTES + 1), headers=JSON_HEADERS
    )

    assert response.status_code == 413
    assert response.json() == PAYLOAD_TOO_LARGE
    assert api.store.requests == []


def test_body_of_exactly_64_kib_is_not_rejected_for_its_size(client: TestClient) -> None:
    body = _extra_field_body(MAX_BODY_BYTES)
    assert len(body) == MAX_BODY_BYTES

    response = client.post("/conversations", content=body, headers=JSON_HEADERS)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"


def test_chunked_body_over_64_kib_without_content_length_is_rejected_with_413(
    client: TestClient, api: Api
) -> None:
    response = client.post(
        "/conversations",
        content=_chunks(_padded_customer_body(MAX_BODY_BYTES + 1)),
        headers=JSON_HEADERS,
    )

    assert "content-length" not in response.request.headers
    assert response.status_code == 413
    assert response.json() == PAYLOAD_TOO_LARGE
    assert api.store.requests == []


def test_chunked_body_within_the_limit_still_reaches_validation(client: TestClient) -> None:
    body = _extra_field_body(MAX_BODY_BYTES)

    response = client.post("/conversations", content=_chunks(body), headers=JSON_HEADERS)

    assert "content-length" not in response.request.headers
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"


@pytest.mark.parametrize("chunked", [False, True], ids=["content-length", "chunked"])
def test_oversized_message_body_is_rejected_with_413(client: TestClient, chunked: bool) -> None:
    padding = b" " * MAX_BODY_BYTES
    body = b'{"content": "Where is my order?"' + padding + b"}"
    content: bytes | Iterator[bytes] = _chunks(body) if chunked else body

    response = client.post("/conversations/1/messages", content=content, headers=JSON_HEADERS)

    assert response.status_code == 413
    assert response.json() == PAYLOAD_TOO_LARGE
