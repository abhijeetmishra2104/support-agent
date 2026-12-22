"""The store API lets the web UI's origin, and only that origin, call it from a browser
(feature 07), and since feature 12 only to read.

Since feature 12 the browser calls the store for /health alone: everything a customer
could misuse goes through the agent, and the store's other routes need the agent's
service token, which a browser never has. So CORS allows GET only, from one exact origin,
without credentials and never as a wildcard. The origin comes from WEB_ORIGIN; with it
unset there is no CORS at all.

The store also refuses a Host header it does not know, even from the web origin: a page
on another domain whose name is re-pointed at 127.0.0.1 (DNS rebinding) would otherwise be
same-origin with the store and could read it without any CORS at all. It answers to
localhost, 127.0.0.1 and backend (the compose service name the agent uses), on any port.

The app is built against an unreachable database: preflights, /health and a refused Host
never need one.
"""

from collections.abc import Iterator

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.config import Settings, load_settings
from backend.main import create_app
from tests.conftest import (
    STORE_TEST_SERVICE_TOKEN,
    STORE_TEST_URL,
    UNREACHABLE_DATABASE_URL,
    store_auth_headers,
)
from tests.unit.web_origin_cases import (
    ACCEPTED_ORIGINS,
    BLANK_ORIGINS,
    REFUSED_ORIGINS,
    SECRET_ORIGIN,
    SECRET_PARTS,
)

WEB_ORIGIN = "http://localhost:5173"
FOREIGN_ORIGIN = "http://evil.example"
ACAO = "access-control-allow-origin"
ACAC = "access-control-allow-credentials"
ACAM = "access-control-allow-methods"


# check_web_origin: the same rules as the agent's. Imported inside the tests, so a missing
# name fails these tests alone instead of stopping the whole run at collection. The cases
# live in web_origin_cases.py, shared with the other service's check.


def check_web_origin(value: str | None) -> str | None:
    from backend.config import check_web_origin

    return check_web_origin(value)


def _config_error() -> type[Exception]:
    from backend.config import ConfigError

    return ConfigError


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
    with pytest.raises(_config_error()) as raised:
        check_web_origin(value)

    assert "WEB_ORIGIN" in str(raised.value)


def test_check_web_origin_never_echoes_the_refused_value() -> None:
    with pytest.raises(_config_error()) as raised:
        check_web_origin(SECRET_ORIGIN)

    for part in SECRET_PARTS:
        assert part not in str(raised.value)


# CORS on the store app


def _app(web_origin: str | None = WEB_ORIGIN) -> FastAPI:
    settings = Settings(
        database_url=UNREACHABLE_DATABASE_URL,
        enable_admin_routes=False,
        web_origin=web_origin,
        service_token=STORE_TEST_SERVICE_TOKEN,
    )
    return create_app(settings)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(_app(), base_url=STORE_TEST_URL, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def client_without_origin() -> Iterator[TestClient]:
    with TestClient(
        _app(web_origin=None), base_url=STORE_TEST_URL, raise_server_exceptions=False
    ) as client:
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


def test_a_get_preflight_from_the_web_origin_is_allowed(client: TestClient) -> None:
    response = _preflight(client, "/health", "GET")

    assert response.status_code == 200
    assert response.headers[ACAO] == WEB_ORIGIN
    assert _methods(response) == {"GET"}


@pytest.mark.parametrize("method", ["POST", "DELETE", "PUT", "PATCH"])
@pytest.mark.parametrize("path", ["/health", "/tickets/1/replies", "/orders/1/refunds"])
def test_a_preflight_for_any_write_method_is_refused(
    client: TestClient, path: str, method: str
) -> None:
    # The console's replies and closes go through the agent since feature 12, so no page
    # may write to the store from a browser at all.
    response = _preflight(client, path, method, headers="content-type")

    assert response.status_code != 200
    assert method not in _methods(response)


def test_preflight_asking_for_an_authorization_header_is_refused(client: TestClient) -> None:
    # A page cannot send the service token from a browser, even one it somehow learnt.
    response = _preflight(client, "/health", "GET", headers="authorization")

    assert response.status_code != 200


def test_a_store_read_from_the_web_origin_without_the_token_is_refused(
    client: TestClient,
) -> None:
    # The browser no longer reads customers, orders or tickets from the store directly.
    response = client.get("/customers", headers={"origin": WEB_ORIGIN})

    assert response.status_code == 401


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
    preflight = _preflight(client, "/health", "GET")
    simple = client.get("/health", headers={"origin": WEB_ORIGIN})

    for response in (preflight, simple):
        assert ACAC not in response.headers
        assert response.headers.get(ACAO) != "*"


def test_an_error_response_still_carries_the_allow_origin(client: TestClient) -> None:
    # Unknown route: answered without the database, as an error a page must be able to
    # read rather than a CORS failure. With the token, so the route lookup is reached.
    response = client.get("/no-such-route", headers={"origin": WEB_ORIGIN, **store_auth_headers()})

    assert response.status_code == 404
    assert response.headers[ACAO] == WEB_ORIGIN


def test_cors_works_alongside_the_admin_routes(unreachable_database_url: str) -> None:
    # With admin routes on, WriteFaults is added too; CORS must still be outermost.
    settings = Settings(
        database_url=unreachable_database_url,
        enable_admin_routes=True,
        web_origin=WEB_ORIGIN,
        service_token=STORE_TEST_SERVICE_TOKEN,
    )
    with TestClient(
        create_app(settings), base_url=STORE_TEST_URL, raise_server_exceptions=False
    ) as client:
        preflight = _preflight(client, "/health", "GET")
        simple = client.get("/health", headers={"origin": WEB_ORIGIN})

    assert preflight.status_code == 200
    assert preflight.headers[ACAO] == WEB_ORIGIN
    assert simple.headers[ACAO] == WEB_ORIGIN


def test_an_app_built_from_the_environment_allows_the_web_origin(
    monkeypatch: pytest.MonkeyPatch, unreachable_database_url: str
) -> None:
    monkeypatch.setenv("STORE_DATABASE_URL", unreachable_database_url)
    monkeypatch.setenv("WEB_ORIGIN", WEB_ORIGIN)
    monkeypatch.delenv("ENVIRONMENT", raising=False)

    with TestClient(create_app(), base_url=STORE_TEST_URL) as client:
        response = client.get("/health", headers={"origin": WEB_ORIGIN})

    assert response.headers[ACAO] == WEB_ORIGIN


def test_the_environment_origin_is_normalised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEB_ORIGIN", "http://LOCALHOST:5173/")

    assert load_settings().web_origin == WEB_ORIGIN


# The Host check (DNS rebinding defence)

FOREIGN_HOST = "attacker.example:8000"


def test_a_foreign_host_is_refused_even_with_the_web_origin(client: TestClient) -> None:
    response = client.get("/customers", headers={"origin": WEB_ORIGIN, "host": FOREIGN_HOST})

    assert response.status_code == 400
    assert ACAO not in response.headers


def test_a_foreign_host_is_refused_without_an_origin(client: TestClient) -> None:
    # A rebound page is same-origin with the store, so its browser sends no Origin at all.
    response = client.get("/tickets/1", headers={"host": FOREIGN_HOST})

    assert response.status_code == 400


def test_a_write_to_a_foreign_host_is_refused(client: TestClient) -> None:
    response = client.post("/tickets/1/close", headers={"origin": WEB_ORIGIN, "host": FOREIGN_HOST})

    assert response.status_code == 400
    assert ACAO not in response.headers


def test_a_preflight_to_a_foreign_host_is_refused(client: TestClient) -> None:
    response = client.options(
        "/tickets/1/replies",
        headers={
            "origin": WEB_ORIGIN,
            "access-control-request-method": "POST",
            "host": FOREIGN_HOST,
        },
    )

    assert response.status_code == 400
    assert ACAO not in response.headers


def test_a_foreign_host_is_refused_without_a_web_origin(
    client_without_origin: TestClient,
) -> None:
    response = client_without_origin.get("/health", headers={"host": FOREIGN_HOST})

    assert response.status_code == 400


@pytest.mark.parametrize(
    "host",
    ["localhost:8000", "localhost", "127.0.0.1:8000", "127.0.0.1", "backend:8000", "backend"],
)
def test_the_hosts_the_store_is_reached_by_are_accepted(client: TestClient, host: str) -> None:
    response = client.get("/health", headers={"origin": WEB_ORIGIN, "host": host})

    assert response.status_code == 200
    assert response.headers[ACAO] == WEB_ORIGIN


@pytest.mark.parametrize(
    "host",
    ["localhost.attacker.example", "backend.attacker.example", "127.0.0.1.nip.io:8000"],
    ids=["localhost-prefix", "backend-prefix", "loopback-prefix"],
)
def test_hosts_that_only_start_like_a_known_one_are_refused(client: TestClient, host: str) -> None:
    response = client.get("/health", headers={"host": host})

    assert response.status_code == 400


def test_an_app_built_from_the_environment_refuses_a_foreign_host(
    monkeypatch: pytest.MonkeyPatch, unreachable_database_url: str
) -> None:
    monkeypatch.setenv("STORE_DATABASE_URL", unreachable_database_url)
    monkeypatch.delenv("WEB_ORIGIN", raising=False)

    with TestClient(create_app(), base_url=STORE_TEST_URL) as client:
        response = client.get("/health", headers={"host": FOREIGN_HOST})

    assert response.status_code == 400
