"""The store in production (feature 12, review fixes B1, B2 and B6).

B1: production never serves the admin routes, which load, reset and fault-inject the store
without the service token. ENVIRONMENT=production with ENABLE_ADMIN_ROUTES=true stops the
store at load_settings, and create_app refuses such settings too.

B2: production does not publish the API's map. /docs, /redoc, /openapi.json and
/docs/oauth2-redirect are not served there: 404 with the service token, and 401 without it,
since they are then off the token check's allow-list. Development is unchanged.

B6: the service token check refuses every connection that is not plain HTTP, such as a
websocket, rather than letting it through unchecked. Only the lifespan messages (start-up
and shutdown) pass.

Nothing here needs a database: the database URL is unreachable, and none of these answers
touches it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.config import ConfigError, Settings, load_settings
from backend.main import create_app
from tests.conftest import (
    STORE_TEST_SERVICE_TOKEN,
    STORE_TEST_URL,
    UNREACHABLE_DATABASE_URL,
    store_auth_headers,
)

STRONG_TOKEN = "prod-token-" + "f" * 40  # gitleaks:allow
DOC_PATHS = ("/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect")


def _settings(*, production: bool, enable_admin_routes: bool = False) -> Settings:
    return Settings(
        database_url=UNREACHABLE_DATABASE_URL,
        enable_admin_routes=enable_admin_routes,
        service_token=STORE_TEST_SERVICE_TOKEN,
        production=production,
    )


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    monkeypatch.setenv("STORE_DATABASE_URL", UNREACHABLE_DATABASE_URL)
    for name in (
        "ENVIRONMENT",
        "STORE_SERVICE_TOKEN",
        "WEB_ORIGIN",
        "ALLOWED_HOSTS",
        "ENABLE_ADMIN_ROUTES",
    ):
        monkeypatch.delenv(name, raising=False)
    yield monkeypatch


def _production(env: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    env.setenv("ENVIRONMENT", "production")
    env.setenv("STORE_SERVICE_TOKEN", STRONG_TOKEN)
    return env


# B1: no admin routes in production


def test_production_with_admin_routes_refuses_to_load(env: pytest.MonkeyPatch) -> None:
    _production(env).setenv("ENABLE_ADMIN_ROUTES", "true")

    with pytest.raises(ConfigError, match="ENABLE_ADMIN_ROUTES"):
        load_settings()


def test_production_with_admin_routes_stops_the_store_from_starting(
    env: pytest.MonkeyPatch,
) -> None:
    _production(env).setenv("ENABLE_ADMIN_ROUTES", "true")

    with pytest.raises(ConfigError):
        create_app()


def test_create_app_refuses_production_settings_with_admin_routes() -> None:
    with pytest.raises(ConfigError):
        create_app(_settings(production=True, enable_admin_routes=True))


@pytest.mark.parametrize("value", [None, "", "false", "TRUE"], ids=repr)
def test_production_without_admin_routes_starts(env: pytest.MonkeyPatch, value: str | None) -> None:
    production = _production(env)
    if value is not None:
        production.setenv("ENABLE_ADMIN_ROUTES", value)

    settings = load_settings()

    assert (settings.production, settings.enable_admin_routes) == (True, False)


def test_development_still_allows_admin_routes(env: pytest.MonkeyPatch) -> None:
    env.setenv("ENABLE_ADMIN_ROUTES", "true")

    settings = load_settings()

    assert (settings.production, settings.enable_admin_routes) == (False, True)


def test_the_admin_refusal_never_quotes_the_token(env: pytest.MonkeyPatch) -> None:
    _production(env).setenv("ENABLE_ADMIN_ROUTES", "true")

    with pytest.raises(ConfigError) as raised:
        load_settings()

    assert STRONG_TOKEN not in str(raised.value)


# B2: no docs in production


@pytest.fixture
def production_client() -> Iterator[TestClient]:
    with TestClient(
        create_app(_settings(production=True)),
        base_url=STORE_TEST_URL,
        raise_server_exceptions=False,
    ) as client:
        yield client


@pytest.fixture
def development_client() -> Iterator[TestClient]:
    with TestClient(
        create_app(_settings(production=False)),
        base_url=STORE_TEST_URL,
        raise_server_exceptions=False,
    ) as client:
        yield client


@pytest.mark.parametrize("path", DOC_PATHS)
def test_production_does_not_serve_the_docs_with_the_token(
    production_client: TestClient, path: str
) -> None:
    response = production_client.get(path, headers=store_auth_headers())

    assert response.status_code == 404


@pytest.mark.parametrize("path", DOC_PATHS)
def test_production_docs_without_the_token_are_401(
    production_client: TestClient, path: str
) -> None:
    response = production_client.get(path)

    assert response.status_code == 401
    assert response.json()["code"] == "service_token_required"


def test_production_still_answers_health_without_the_token(
    production_client: TestClient,
) -> None:
    response = production_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_production_publishes_no_schema_from_the_app_object() -> None:
    app = create_app(_settings(production=True))

    assert (app.docs_url, app.redoc_url, app.openapi_url) == (None, None, None)


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_development_still_serves_the_docs_without_the_token(
    development_client: TestClient, path: str
) -> None:
    assert development_client.get(path).status_code == 200


# B6: only HTTP and lifespan pass the token check


class _Inner:
    """The app behind the check; records every scope that reaches it."""

    def __init__(self) -> None:
        self.scopes: list[dict[str, Any]] = []

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        self.scopes.append(scope)


def _run(scope: dict[str, Any], inner: _Inner) -> list[dict[str, Any]]:
    """Call the check with `scope`; returns every message it sent."""
    from backend.service_token import ServiceTokenCheck

    sent: list[dict[str, Any]] = []
    incoming = [{"type": "websocket.connect"}]

    async def receive() -> dict[str, Any]:
        if incoming:
            return incoming.pop(0)
        await asyncio.sleep(3600)
        return {"type": "websocket.disconnect", "code": 1000}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    check = ServiceTokenCheck(inner, STORE_TEST_SERVICE_TOKEN)  # type: ignore[arg-type]
    asyncio.run(asyncio.wait_for(check(scope, receive, send), timeout=5))  # type: ignore[arg-type]
    return sent


def _websocket_scope(path: str, *, token: str | None = None) -> dict[str, Any]:
    headers = [(b"host", b"localhost")]
    if token is not None:
        headers.append((b"authorization", f"Bearer {token}".encode()))
    return {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "scheme": "ws",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("localhost", 8000),
        "subprotocols": [],
    }


def _refused(sent: list[dict[str, Any]]) -> bool:
    """A websocket refused at the handshake: a close, or an HTTP denial response."""
    if not sent:
        return False
    first: str = sent[0]["type"]
    return first in ("websocket.close", "websocket.http.response.start")


@pytest.mark.parametrize("path", ["/customers/1", "/health", "/docs", "/admin/reset"])
def test_a_websocket_without_the_token_never_reaches_the_app(path: str) -> None:
    inner = _Inner()

    sent = _run(_websocket_scope(path), inner)

    assert inner.scopes == []
    assert _refused(sent), sent


def test_a_websocket_is_refused_even_with_the_token() -> None:
    inner = _Inner()

    sent = _run(_websocket_scope("/customers/1", token=STORE_TEST_SERVICE_TOKEN), inner)

    assert inner.scopes == []
    assert _refused(sent), sent


def test_the_lifespan_passes_through_to_the_app() -> None:
    inner = _Inner()

    _run({"type": "lifespan", "asgi": {"version": "3.0"}}, inner)

    assert [scope["type"] for scope in inner.scopes] == ["lifespan"]
