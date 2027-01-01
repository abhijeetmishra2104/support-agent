"""The origin check on the store API's writes (feature 08): the same rule as the agent's.

Every POST, PUT, PATCH and DELETE with an Origin header other than exactly WEB_ORIGIN (the
literal "null" included) is refused with 403 `origin_not_allowed` before it reaches a
route. Requests without an Origin, such as the agent's own store calls, are allowed, and
reads are never refused for their Origin. With WEB_ORIGIN unset, any Origin on a write is
refused.

The app is built against an unreachable database: a refused write must be answered before
the database is touched. Writes that are let through are checked against the real database
in tests/integration/test_origin_check_writes.py.
"""

from collections.abc import Iterator

import httpx2
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from tests.conftest import (
    STORE_TEST_SERVICE_TOKEN,
    STORE_TEST_URL,
    UNREACHABLE_DATABASE_URL,
    store_auth_headers,
)
from tests.integration.factories import agent_refund_body

WEB_ORIGIN = "http://localhost:5173"
FOREIGN_ORIGIN = "http://evil.example"
ORIGIN_NOT_ALLOWED = {
    "code": "origin_not_allowed",
    "message": "Requests from this page are not allowed.",
}
ACAO = "access-control-allow-origin"
ADDRESS = {
    "line1": "1 Main Street",
    "line2": None,
    "city": "Springfield",
    "region": "IL",
    "postal_code": "62701",
    "country": "US",
}


def _client(web_origin: str | None, enable_admin_routes: bool = False) -> TestClient:
    settings = Settings(
        database_url=UNREACHABLE_DATABASE_URL,
        enable_admin_routes=enable_admin_routes,
        web_origin=web_origin,
        service_token=STORE_TEST_SERVICE_TOKEN,
    )
    # With the service token (feature 12), so a write that gets past the origin check
    # reaches the route instead of stopping at the token check.
    return TestClient(
        create_app(settings),
        base_url=STORE_TEST_URL,
        raise_server_exceptions=False,
        headers=store_auth_headers(),
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    with _client(WEB_ORIGIN) as client:
        yield client


@pytest.fixture
def client_without_origin() -> Iterator[TestClient]:
    with _client(None) as client:
        yield client


def _assert_refused(response: httpx2.Response) -> None:
    assert response.status_code == 403, response.text
    assert response.json() == ORIGIN_NOT_ALLOWED


@pytest.mark.parametrize(
    "origin",
    [FOREIGN_ORIGIN, "null", "http://localhost:5174", "https://localhost:5173"],
    ids=["foreign", "null", "other-port", "other-scheme"],
)
def test_closing_a_ticket_from_another_origin_is_refused(client: TestClient, origin: str) -> None:
    _assert_refused(client.post("/tickets/1/close", headers={"origin": origin}))


def test_replying_to_a_ticket_from_a_foreign_origin_is_refused(client: TestClient) -> None:
    response = client.post(
        "/tickets/1/replies", json={"body": "Refunded in full."}, headers={"origin": FOREIGN_ORIGIN}
    )

    _assert_refused(response)


def test_a_refund_from_a_foreign_origin_is_refused(client: TestClient) -> None:
    response = client.post(
        "/orders/1001/refunds",
        json=agent_refund_body(500, reason="damaged"),
        headers={"origin": FOREIGN_ORIGIN},
    )

    _assert_refused(response)


def test_an_address_change_from_a_foreign_origin_is_refused(client: TestClient) -> None:
    response = client.patch(
        "/orders/1001/shipping-address", json=ADDRESS, headers={"origin": FOREIGN_ORIGIN}
    )

    _assert_refused(response)


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
def test_other_write_methods_from_a_foreign_origin_are_refused(
    client: TestClient, method: str
) -> None:
    _assert_refused(client.request(method, "/tickets/1", headers={"origin": FOREIGN_ORIGIN}))


def test_admin_routes_from_a_foreign_origin_are_refused() -> None:
    with _client(WEB_ORIGIN, enable_admin_routes=True) as client:
        response = client.post("/admin/reset", headers={"origin": FOREIGN_ORIGIN})

    _assert_refused(response)


def test_the_refusal_does_not_echo_the_origin(client: TestClient) -> None:
    response = client.post("/tickets/1/close", headers={"origin": "http://marker-6630.example"})

    assert response.status_code == 403
    assert "6630" not in response.text


def test_a_write_without_an_origin_gets_past_the_check(client: TestClient) -> None:
    # The database is unreachable, so the route itself fails; what matters is that the
    # origin check did not answer.
    response = client.post("/tickets/1/close")

    assert response.status_code != 403


def test_a_write_from_the_web_origin_gets_past_the_check(client: TestClient) -> None:
    response = client.post("/tickets/1/close", headers={"origin": WEB_ORIGIN})

    assert response.status_code != 403


# Reads and preflights


@pytest.mark.parametrize("path", ["/health", "/no-such-route"])
def test_a_read_from_a_foreign_origin_is_not_refused(client: TestClient, path: str) -> None:
    response = client.get(path, headers={"origin": FOREIGN_ORIGIN})

    assert response.status_code != 403
    assert ACAO not in response.headers


def test_a_preflight_from_the_web_origin_is_unchanged(client: TestClient) -> None:
    # The web UI calls the store for /health only since feature 12, with GET.
    response = client.options(
        "/health",
        headers={"origin": WEB_ORIGIN, "access-control-request-method": "GET"},
    )

    assert response.status_code == 200
    assert response.headers[ACAO] == WEB_ORIGIN


def test_a_preflight_from_a_foreign_origin_is_left_to_cors(client: TestClient) -> None:
    response = client.options(
        "/tickets/1/replies",
        headers={"origin": FOREIGN_ORIGIN, "access-control-request-method": "POST"},
    )

    assert response.status_code != 200
    assert response.status_code != 403
    assert ACAO not in response.headers


# Without WEB_ORIGIN


@pytest.mark.parametrize("origin", [WEB_ORIGIN, FOREIGN_ORIGIN, "null"])
def test_without_a_web_origin_any_origin_on_a_write_is_refused(
    client_without_origin: TestClient, origin: str
) -> None:
    _assert_refused(client_without_origin.post("/tickets/1/close", headers={"origin": origin}))


def test_without_a_web_origin_a_read_with_an_origin_is_not_refused(
    client_without_origin: TestClient,
) -> None:
    response = client_without_origin.get("/health", headers={"origin": FOREIGN_ORIGIN})

    assert response.status_code == 200


# The Host check still runs first


def test_a_foreign_host_is_refused_by_the_host_check_before_the_origin_check(
    client: TestClient,
) -> None:
    response = client.post(
        "/tickets/1/close", headers={"origin": FOREIGN_ORIGIN, "host": "attacker.example"}
    )

    assert response.status_code == 400
