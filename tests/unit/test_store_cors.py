"""The store API lets the web UI's origin, and only that origin, call it from a browser
(feature 07).

The console reads tickets and posts replies and closes from the browser, and the chat view
reads the customer list and orders. The origin comes from WEB_ORIGIN; with it unset there is
no CORS at all. With it set, one exact origin may use GET and POST, without credentials and
never as a wildcard. The store has no DELETE route, so DELETE is not allowed.

The app is built against an unreachable database: preflights and /health never need one.
"""

from collections.abc import Iterator

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.config import Settings, load_settings
from backend.main import create_app
from tests.conftest import UNREACHABLE_DATABASE_URL

WEB_ORIGIN = "http://localhost:5173"
FOREIGN_ORIGIN = "http://evil.example"
ACAO = "access-control-allow-origin"
ACAC = "access-control-allow-credentials"
ACAM = "access-control-allow-methods"


# check_web_origin: the same rules as the agent's. Imported inside the tests, so a missing
# name fails these tests alone instead of stopping the whole run at collection.


def check_web_origin(value: str | None) -> str | None:
    from backend.config import check_web_origin

    return check_web_origin(value)


def _config_error() -> type[Exception]:
    from backend.config import ConfigError

    return ConfigError


ACCEPTED_ORIGINS = {
    "localhost-port": ("http://localhost:5173", "http://localhost:5173"),
    "https-port": ("https://x.example:8443", "https://x.example:8443"),
    "trailing-slash": ("http://localhost:5173/", "http://localhost:5173"),
    "upper-case-host": ("http://LocalHost:5173", "http://localhost:5173"),
}
REFUSED_ORIGINS = {
    "wildcard": "*",
    "null": "null",
    "no-scheme": "localhost:5173",
    "ftp": "ftp://x.example",
    "path": "http://a.example/b",
    "query": "http://localhost:5173?q",
    "fragment": "http://localhost:5173#f",
    "userinfo": "http://user@host.example",
    "comma-list": "http://a.example,http://b.example",
    "no-host": "http://",
}
SECRET_ORIGIN = "http://user:pw-8841@private-8841.example/path"


@pytest.mark.parametrize(
    ("value", "expected"), ACCEPTED_ORIGINS.values(), ids=ACCEPTED_ORIGINS.keys()
)
def test_check_web_origin_accepts_an_http_or_https_origin(value: str, expected: str) -> None:
    assert check_web_origin(value) == expected


@pytest.mark.parametrize("value", [None, "", "   "], ids=["none", "empty", "blank"])
def test_check_web_origin_treats_unset_or_blank_as_no_origin(value: str | None) -> None:
    assert check_web_origin(value) is None


@pytest.mark.parametrize("value", REFUSED_ORIGINS.values(), ids=REFUSED_ORIGINS.keys())
def test_check_web_origin_refuses_anything_but_one_exact_origin(value: str) -> None:
    with pytest.raises(_config_error()) as raised:
        check_web_origin(value)

    assert "WEB_ORIGIN" in str(raised.value)


def test_check_web_origin_never_echoes_the_refused_value() -> None:
    with pytest.raises(_config_error()) as raised:
        check_web_origin(SECRET_ORIGIN)

    assert "8841" not in str(raised.value)
    assert "private" not in str(raised.value)


# CORS on the store app


def _app(web_origin: str | None = WEB_ORIGIN) -> FastAPI:
    settings = Settings(
        database_url=UNREACHABLE_DATABASE_URL, enable_admin_routes=False, web_origin=web_origin
    )
    return create_app(settings)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(_app(), raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def client_without_origin() -> Iterator[TestClient]:
    with TestClient(_app(web_origin=None), raise_server_exceptions=False) as client:
        yield client


def _preflight(
    client: TestClient,
    path: str,
    method: str,
    origin: str = WEB_ORIGIN,
    headers: str | None = None,
) -> httpx2.Response:
    request_headers = {"origin": origin, "access-control-request-method": method}
    if headers is not None:
        request_headers["access-control-request-headers"] = headers
    return client.options(path, headers=request_headers)


def _methods(response: httpx2.Response) -> set[str]:
    return {m.strip().upper() for m in response.headers.get(ACAM, "").split(",") if m.strip()}


@pytest.mark.parametrize(
    ("path", "method"),
    [
        ("/customers", "GET"),
        ("/customers/1/orders", "GET"),
        ("/tickets", "GET"),
        ("/tickets/1", "GET"),
        ("/tickets/1/replies", "POST"),
        ("/tickets/1/close", "POST"),
    ],
)
def test_preflight_from_the_web_origin_is_allowed(
    client: TestClient, path: str, method: str
) -> None:
    response = _preflight(client, path, method, headers="content-type")

    assert response.status_code == 200
    assert response.headers[ACAO] == WEB_ORIGIN
    assert method in _methods(response)


@pytest.mark.parametrize("method", ["DELETE", "PUT", "PATCH"])
def test_preflight_for_a_method_the_web_ui_does_not_use_is_refused(
    client: TestClient, method: str
) -> None:
    response = _preflight(client, "/tickets/1", method)

    assert response.status_code != 200
    assert method not in _methods(response)


def test_preflight_asking_for_an_authorization_header_is_refused(client: TestClient) -> None:
    response = _preflight(client, "/tickets/1/replies", "POST", headers="authorization")

    assert response.status_code != 200


def test_a_simple_request_from_the_web_origin_gets_the_origin_back(client: TestClient) -> None:
    response = client.get("/health", headers={"origin": WEB_ORIGIN})

    assert response.status_code == 200
    assert response.headers[ACAO] == WEB_ORIGIN


def test_preflight_from_a_foreign_origin_gets_no_allow_origin(client: TestClient) -> None:
    response = _preflight(client, "/tickets/1/replies", "POST", origin=FOREIGN_ORIGIN)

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
    preflight = _preflight(client_without_origin, "/tickets/1/replies", "POST")
    simple = client_without_origin.get("/health", headers={"origin": WEB_ORIGIN})

    assert ACAO not in preflight.headers
    assert ACAO not in simple.headers


def test_credentials_are_never_allowed_and_the_origin_is_never_a_wildcard(
    client: TestClient,
) -> None:
    preflight = _preflight(client, "/tickets/1/replies", "POST", headers="content-type")
    simple = client.get("/health", headers={"origin": WEB_ORIGIN})

    for response in (preflight, simple):
        assert ACAC not in response.headers
        assert response.headers.get(ACAO) != "*"


def test_an_error_response_still_carries_the_allow_origin(client: TestClient) -> None:
    # Unknown route: answered without the database, as an error the console must be able
    # to read rather than a CORS failure.
    response = client.get("/no-such-route", headers={"origin": WEB_ORIGIN})

    assert response.status_code == 404
    assert response.headers[ACAO] == WEB_ORIGIN


def test_cors_works_alongside_the_admin_routes(unreachable_database_url: str) -> None:
    # With admin routes on, WriteFaults is added too; CORS must still be outermost.
    settings = Settings(
        database_url=unreachable_database_url, enable_admin_routes=True, web_origin=WEB_ORIGIN
    )
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        preflight = _preflight(client, "/tickets/1/replies", "POST", headers="content-type")
        simple = client.get("/health", headers={"origin": WEB_ORIGIN})

    assert preflight.status_code == 200
    assert preflight.headers[ACAO] == WEB_ORIGIN
    assert simple.headers[ACAO] == WEB_ORIGIN


def test_an_app_built_from_the_environment_allows_the_web_origin(
    monkeypatch: pytest.MonkeyPatch, unreachable_database_url: str
) -> None:
    monkeypatch.setenv("STORE_DATABASE_URL", unreachable_database_url)
    monkeypatch.setenv("WEB_ORIGIN", WEB_ORIGIN)

    with TestClient(create_app()) as client:
        response = client.get("/health", headers={"origin": WEB_ORIGIN})

    assert response.headers[ACAO] == WEB_ORIGIN


def test_the_environment_origin_is_normalised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEB_ORIGIN", "http://LOCALHOST:5173/")

    assert load_settings().web_origin == WEB_ORIGIN
