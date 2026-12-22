"""The store accepts only the agent (feature 12, AC6 store side).

Every store route needs `Authorization: Bearer <STORE_SERVICE_TOKEN>` except /health, the
API docs (/docs, /redoc, /openapi.json, /docs/oauth2-redirect) and the admin routes, which
behave as before (present only when ENABLE_ADMIN_ROUTES is on). Without the token, or with
any other value, the answer is 401 `service_token_required` with `WWW-Authenticate: Bearer`,
given before the body is read or validated and before anything is written. The refusal is
logged as a warning with the method and path, never the token.

The check is an allow-list: an unknown path or method without the token is also 401, so
the store does not say which routes exist to a caller who is not the agent.
"""

import logging
import re
from typing import Any

import pytest
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from tests.conftest import STORE_TEST_SERVICE_TOKEN, STORE_TEST_URL, store_auth_headers
from tests.integration.factories import (
    FixtureBuilder,
    address_fields,
    assert_error,
    count_rows,
    load,
)

TOKEN_REQUIRED = {
    "code": "service_token_required",
    "message": "This route needs the store's service token.",
}
OPEN_PATHS = frozenset({"/health", "/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"})
VALID_REFUND = {"amount_cents": 500, "reason": "Arrived damaged", "approved_by": "agent"}
UNSHIPPED_ORDER = 1002
VALID_TICKET = {"customer_id": 1, "order_id": 1001, "reason": "refund_above_limit", "summary": "S"}

# Every store route a caller other than the agent could misuse: the sweep below must find
# at least these, so it cannot pass by finding nothing.
KNOWN_PROTECTED: list[tuple[str, str]] = [
    ("GET", "/customers"),
    ("GET", "/customers/{customer_id}"),
    ("GET", "/customers/{customer_id}/orders"),
    ("GET", "/customers/{customer_id}/refunds"),
    ("GET", "/orders/{order_id}"),
    ("POST", "/orders/{order_id}/refunds"),
    ("PATCH", "/orders/{order_id}/shipping-address"),
    ("POST", "/tickets"),
    ("GET", "/tickets"),
    ("GET", "/tickets/{ticket_id}"),
    ("POST", "/tickets/{ticket_id}/replies"),
    ("POST", "/tickets/{ticket_id}/notes"),
    ("POST", "/tickets/{ticket_id}/close"),
    ("POST", "/auth/customers/verify"),
    ("POST", "/auth/staff/verify"),
]

WRONG_AUTHORIZATION = {
    "other-token": "Bearer some-other-token-that-is-long-enough-000",
    "token-minus-last-char": f"Bearer {STORE_TEST_SERVICE_TOKEN[:-1]}",
    "token-plus-a-char": f"Bearer {STORE_TEST_SERVICE_TOKEN}x",
    "no-scheme": STORE_TEST_SERVICE_TOKEN,
    "basic-scheme": f"Basic {STORE_TEST_SERVICE_TOKEN}",
    "empty-bearer": "Bearer ",
    "empty": "",
}


def _concrete(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "1", path)


def _is_open(path: str) -> bool:
    return path in OPEN_PATHS or path.startswith("/admin/")


def _protected_routes(client: TestClient) -> list[tuple[str, str]]:
    """Every (method, path template) the app serves that is not on the allow-list.

    Walks into included routers: `app.routes` holds the router, not its routes. Fails
    when the walk misses a known route, so no sweep below can pass by finding nothing.
    """
    routes: list[tuple[str, str]] = []
    for context in iter_route_contexts(client.app.routes):  # type: ignore[attr-defined]
        path = context.path
        if not isinstance(context.original_route, APIRoute) or path is None or _is_open(path):
            continue
        routes.extend(
            (method, path) for method in sorted(context.methods or ()) if method != "HEAD"
        )
    missing = set(KNOWN_PROTECTED) - set(routes)
    assert not missing, f"route sweep missed {sorted(missing)}"
    return routes


def _assert_token_required(response: Any) -> None:
    assert response.status_code == 401, response.text
    assert response.json() == TOKEN_REQUIRED
    assert response.headers.get("www-authenticate", "").lower().startswith("bearer")


@pytest.fixture
def seeded(client: TestClient) -> TestClient:
    # 1001 is delivered (refundable); 1002 is placed, so its address can still change.
    fixtures = (
        FixtureBuilder()
        .customer(1)
        .order(1001, 1)
        .order(UNSHIPPED_ORDER, 1, status="placed")
        .ticket(1, 1, order_id=1001)
    )
    load(client, fixtures.build())
    return client


# The route-table sweep


def test_the_sweep_finds_every_known_store_route(anonymous_client: TestClient) -> None:
    assert set(KNOWN_PROTECTED) <= set(_protected_routes(anonymous_client))


def test_every_route_off_the_allow_list_refuses_a_request_without_the_token(
    anonymous_client: TestClient,
) -> None:
    # An unreadable body too: the token is checked before the body is parsed.
    answered = {
        (method, path): anonymous_client.request(
            method,
            _concrete(path),
            content=b"{not json",
            headers={"content-type": "application/json"},
        )
        for method, path in _protected_routes(anonymous_client)
    }

    not_refused = {
        route: (r.status_code, r.text[:80])
        for route, r in answered.items()
        if r.status_code != 401 or r.json() != TOKEN_REQUIRED
    }
    assert not_refused == {}


@pytest.mark.parametrize("authorization", WRONG_AUTHORIZATION.values(), ids=WRONG_AUTHORIZATION)
def test_every_route_off_the_allow_list_refuses_a_wrong_token(
    anonymous_client: TestClient, authorization: str
) -> None:
    not_refused = []
    for method, path in _protected_routes(anonymous_client):
        response = anonymous_client.request(
            method, _concrete(path), json={}, headers={"authorization": authorization}
        )
        if response.status_code != 401:
            not_refused.append((method, path, response.status_code))

    assert not_refused == []


def test_every_route_off_the_allow_list_accepts_the_token(seeded: TestClient) -> None:
    # The same sweep with the token: nothing is refused for want of it (a 404 or 422 from
    # the route itself is fine).
    refused = []
    for method, path in _protected_routes(seeded):
        response = seeded.request(method, _concrete(path), json={})
        if response.status_code == 401 and response.json() == TOKEN_REQUIRED:
            refused.append((method, path))

    assert refused == []


# The refusal itself


@pytest.mark.parametrize(("method", "path"), KNOWN_PROTECTED)
def test_a_known_route_without_the_token_is_401(
    anonymous_client: TestClient, method: str, path: str
) -> None:
    _assert_token_required(anonymous_client.request(method, _concrete(path)))


def test_a_write_with_an_invalid_body_is_401_not_422(anonymous_client: TestClient) -> None:
    response = anonymous_client.post(
        "/orders/1/refunds", json={"amount_cents": "lots", "approved_by": "manager"}
    )

    _assert_token_required(response)


def test_an_unknown_path_without_the_token_is_401_not_404(anonymous_client: TestClient) -> None:
    _assert_token_required(anonymous_client.get("/no-such-route"))


def test_an_unknown_path_with_the_token_is_404(client: TestClient) -> None:
    assert_error(client.get("/no-such-route"), 404, "not_found")


def test_a_method_a_route_lacks_is_401_without_the_token(anonymous_client: TestClient) -> None:
    _assert_token_required(anonymous_client.delete("/customers/1"))


def test_a_token_in_the_query_string_is_not_accepted(anonymous_client: TestClient) -> None:
    response = anonymous_client.get("/customers/1", params={"token": STORE_TEST_SERVICE_TOKEN})

    _assert_token_required(response)


def test_the_refusal_never_echoes_the_token_sent(anonymous_client: TestClient) -> None:
    response = anonymous_client.get(
        "/customers/1", headers={"authorization": "Bearer echo-marker-4417-padding-padding"}
    )

    assert response.status_code == 401
    assert "4417" not in response.text
    assert "4417" not in str(response.headers)


# Nothing is written without the token


def test_a_refund_without_the_token_writes_nothing(
    seeded: TestClient, anonymous_client: TestClient, migrated_engine: Any
) -> None:
    _assert_token_required(anonymous_client.post("/orders/1001/refunds", json=VALID_REFUND))

    assert count_rows(migrated_engine, "refunds") == 0
    assert seeded.get("/orders/1001").json()["refunded_cents"] == 0


def test_an_address_change_without_the_token_writes_nothing(
    seeded: TestClient, anonymous_client: TestClient
) -> None:
    order_path = f"/orders/{UNSHIPPED_ORDER}"
    before = seeded.get(order_path).json()["shipping_address"]
    new_address = address_fields(line1="99 Attacker Road")

    response = anonymous_client.patch(f"{order_path}/shipping-address", json=new_address)

    _assert_token_required(response)
    assert seeded.get(order_path).json()["shipping_address"] == before


def test_a_ticket_without_the_token_is_not_opened(
    seeded: TestClient, anonymous_client: TestClient, migrated_engine: Any
) -> None:
    _assert_token_required(anonymous_client.post("/tickets", json=VALID_TICKET))

    assert count_rows(migrated_engine, "tickets") == 1


@pytest.mark.parametrize("action", ["close", "replies", "notes"])
def test_a_ticket_change_without_the_token_changes_nothing(
    seeded: TestClient, anonymous_client: TestClient, action: str
) -> None:
    before = seeded.get("/tickets/1").json()

    response = anonymous_client.post(f"/tickets/1/{action}", json={"body": "Sneaky"})

    _assert_token_required(response)
    assert seeded.get("/tickets/1").json() == before


def test_the_same_writes_with_the_token_succeed(seeded: TestClient) -> None:
    # The agent's path still works: the refusals above are about the token alone.
    assert seeded.post("/orders/1001/refunds", json=VALID_REFUND).status_code == 201
    assert seeded.post("/tickets", json=VALID_TICKET).status_code == 201
    address = address_fields(line1="2 New Street")
    changed = seeded.patch(f"/orders/{UNSHIPPED_ORDER}/shipping-address", json=address)
    assert changed.status_code == 200, changed.text
    assert seeded.get(f"/orders/{UNSHIPPED_ORDER}").json()["shipping_address"]["line1"] == (
        "2 New Street"
    )


# What stays open


@pytest.mark.parametrize("path", sorted(OPEN_PATHS - {"/docs/oauth2-redirect"}))
def test_health_and_the_docs_need_no_token(anonymous_client: TestClient, path: str) -> None:
    assert anonymous_client.get(path).status_code == 200


def test_health_answers_ok_without_a_token(anonymous_client: TestClient) -> None:
    response = anonymous_client.get("/health")

    assert response.json() == {"status": "ok"}


def test_admin_reset_works_without_the_token_when_enabled(anonymous_client: TestClient) -> None:
    response = anonymous_client.post("/admin/reset")

    assert response.status_code == 200, response.text
    assert response.json()["customers"] == 50


def test_admin_load_works_without_the_token_when_enabled(anonymous_client: TestClient) -> None:
    response = anonymous_client.post("/admin/load", json=FixtureBuilder().customer(1).build())

    assert response.status_code == 200, response.text
    assert response.json()["customers"] == 1


@pytest.mark.parametrize("path", ["/admin/reset", "/admin/load"])
def test_admin_routes_are_still_404_when_disabled(test_db_url: str, path: str) -> None:
    settings = Settings(
        database_url=test_db_url,
        enable_admin_routes=False,
        service_token=STORE_TEST_SERVICE_TOKEN,
    )
    app = create_app(settings)
    try:
        with TestClient(app, base_url=STORE_TEST_URL) as anonymous:
            assert_error(anonymous.post(path, json={}), 404, "not_found")
    finally:
        app.state.engine.dispose()


def test_the_token_is_the_one_the_app_was_given(test_db_url: str) -> None:
    other = "a-different-store-token-for-this-test-only-77"
    settings = Settings(database_url=test_db_url, enable_admin_routes=True, service_token=other)
    app = create_app(settings)
    try:
        with TestClient(app, base_url=STORE_TEST_URL) as store:
            with_test_token = store.get("/customers", headers=store_auth_headers())
            with_its_token = store.get("/customers", headers=store_auth_headers(other))
    finally:
        app.state.engine.dispose()

    _assert_token_required(with_test_token)
    assert with_its_token.status_code == 200


# Order of checks


def test_a_foreign_origin_write_is_refused_by_the_origin_check_first(
    anonymous_client: TestClient,
) -> None:
    response = anonymous_client.post("/tickets/1/close", headers={"origin": "http://evil.example"})

    assert_error(response, 403, "origin_not_allowed")


def test_a_foreign_host_is_refused_before_the_token_check(anonymous_client: TestClient) -> None:
    response = anonymous_client.get("/customers/1", headers={"host": "attacker.example"})

    assert response.status_code == 400


# Logging


def test_a_refusal_is_logged_as_a_warning_with_method_and_path(
    anonymous_client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)

    anonymous_client.post("/orders/1001/refunds", json=VALID_REFUND)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "POST" in r.getMessage() and "/orders/1001/refunds" in r.getMessage() for r in warnings
    ), [r.getMessage() for r in warnings]


def test_the_log_never_contains_a_token(
    anonymous_client: TestClient, client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    anonymous_client.get(
        "/customers/1", headers={"authorization": "Bearer log-marker-6203-padding-padding"}
    )
    anonymous_client.get("/customers/1", headers={"authorization": "log-marker-6203-bare"})
    client.get("/customers/1")

    assert "6203" not in caplog.text
    assert STORE_TEST_SERVICE_TOKEN not in caplog.text
