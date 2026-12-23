"""Signing in and out of the agent API (feature 12: AC2, AC8 and the session cookie).

`POST /auth/login` checks the email and password through the store and sets a signed
`customer_session` cookie; `POST /auth/staff/login` does the same for staff with
`staff_session`. Both logouts answer 204 and clear only their own cookie. `GET /auth/me`
says who is signed in: `{"customer": account or null, "staff": account or null}`.

A wrong email, a wrong password and an account without a password get one identical 401,
with no cookie. A tampered or expired cookie is treated as no cookie: 401 `not_signed_in`
on any route that needs a session. The store being down, or refusing the agent's token,
is the usual 503.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.cookies import SimpleCookie

import httpx2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from agent.config import AgentSettings
from tests.agent_fakes import (
    CUSTOMER_PASSWORDS,
    STAFF_ACCOUNT,
    FakeStore,
    UnavailableKind,
    unavailable_transport,
)
from tests.agent_sessions import (
    CUSTOMER_COOKIE_NAME,
    STAFF_COOKIE_NAME,
    TEST_SESSION_SECRET,
    signed_in_as,
)
from tests.integration.agent.conftest import AgentClientFactory

ADA = {"email": "ada@example.com", "password": CUSTOMER_PASSWORDS["ada@example.com"]}
STAFF = {"email": STAFF_ACCOUNT["email"], "password": STAFF_ACCOUNT["password"]}
NOT_SIGNED_IN = {"code": "not_signed_in", "message": "Please sign in."}
WEB_ORIGIN = "http://localhost:5173"
EIGHT_HOURS = 8 * 60 * 60
PASSWORD_MARKER = "pw-marker-5d1f9c-never-echo"  # gitleaks:allow


def _cookies(response: httpx2.Response) -> dict[str, SimpleCookie]:
    """Each Set-Cookie header, parsed, by cookie name."""
    parsed: dict[str, SimpleCookie] = {}
    for header in response.headers.get_list("set-cookie"):
        cookie: SimpleCookie = SimpleCookie()
        cookie.load(header)
        for name in cookie:
            parsed[name] = cookie
    return parsed


def _set_cookie_header(response: httpx2.Response, name: str) -> str:
    [header] = [h for h in response.headers.get_list("set-cookie") if h.startswith(f"{name}=")]
    return header


def _attributes(header: str) -> dict[str, str]:
    """Cookie attributes, lower-cased names; flags map to ""."""
    parts = [part.strip() for part in header.split(";")[1:]]
    attributes: dict[str, str] = {}
    for part in parts:
        name, _, value = part.partition("=")
        attributes[name.strip().lower()] = value.strip()
    return attributes


def _login(client: TestClient, body: object, *, staff: bool = False) -> httpx2.Response:
    return client.post("/auth/staff/login" if staff else "/auth/login", json=body)


@contextmanager
def _client_with(
    settings: AgentSettings, factory: AgentClientFactory, store: FakeStore
) -> Iterator[TestClient]:
    """A client for an app built with `settings` over the usual test service."""
    from agent.api import create_app

    service = factory(store.transport).app.state.service  # type: ignore[attr-defined]
    with TestClient(create_app(settings, service=service), base_url="http://localhost") as client:
        yield client


def _conversation_count(engine: Engine) -> int:
    with engine.connect() as connection:
        count: int = connection.execute(text("SELECT count(*) FROM conversations")).scalar_one()
    return count


# A customer signs in


def test_a_customer_signs_in_with_email_and_password(agent_client: TestClient) -> None:
    response = _login(agent_client, ADA)

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["id"], body["name"]) == (1, "Ada Lovelace")
    assert "password" not in body
    assert "password_hash" not in body
    assert ADA["password"] not in response.text


def test_sign_in_checks_the_password_with_the_store(
    agent_client: TestClient, fake_store: FakeStore
) -> None:
    _login(agent_client, ADA)

    assert fake_store.posts_to("/auth/customers/verify") == [ADA]


def test_sign_in_sets_an_http_only_lax_session_cookie_for_eight_hours(
    agent_client: TestClient,
) -> None:
    response = _login(agent_client, ADA)

    header = _set_cookie_header(response, CUSTOMER_COOKIE_NAME)
    attributes = _attributes(header)
    assert "httponly" in attributes
    assert attributes["samesite"].lower() == "lax"
    assert attributes["path"] == "/"
    assert attributes["max-age"] == str(EIGHT_HOURS)
    assert "secure" not in attributes
    assert STAFF_COOKIE_NAME not in _cookies(response)


def test_the_cookie_is_secure_when_the_web_ui_is_served_over_https(
    agent_client_factory: AgentClientFactory,
    agent_settings: AgentSettings,
    fake_store: FakeStore,
) -> None:
    settings = dataclasses.replace(agent_settings, web_origin="https://shop.example")
    with _client_with(settings, agent_client_factory, fake_store) as client:
        response = _login(client, ADA)

    assert response.status_code == 200, response.text
    assert "secure" in _attributes(_set_cookie_header(response, CUSTOMER_COOKIE_NAME))


def test_the_session_cookie_signs_the_customer_into_later_requests(
    agent_client: TestClient,
) -> None:
    _login(agent_client, ADA)

    response = agent_client.post("/conversations", json={})

    assert response.status_code == 201, response.text
    assert response.json()["customer_id"] == 1


def test_me_says_who_is_signed_in(agent_client: TestClient) -> None:
    _login(agent_client, ADA)

    response = agent_client.get("/auth/me")

    assert response.status_code == 200
    body = response.json()
    assert (body["customer"]["id"], body["customer"]["name"]) == (1, "Ada Lovelace")
    assert body["staff"] is None


def test_me_without_a_session_says_nobody(agent_client: TestClient) -> None:
    response = agent_client.get("/auth/me")

    assert response.status_code == 200
    assert response.json() == {"customer": None, "staff": None}


def test_me_never_asks_the_store(agent_client: TestClient, fake_store: FakeStore) -> None:
    signed_in_as(agent_client, 1)

    agent_client.get("/auth/me")

    assert fake_store.calls == []


# AC2: one answer for every wrong credential


WRONG_CREDENTIALS = {
    "wrong-password": {"email": "ada@example.com", "password": "not-adas-password"},
    "unknown-email": {"email": "nobody@example.com", "password": ADA["password"]},
    "no-password-set": {"email": "alan@example.com", "password": "anything-at-all-1"},
    "staff-on-customer-login": STAFF,
}


@pytest.mark.parametrize("body", WRONG_CREDENTIALS.values(), ids=WRONG_CREDENTIALS.keys())
def test_wrong_credentials_are_401_without_a_cookie(
    agent_client: TestClient, body: dict[str, str]
) -> None:
    response = _login(agent_client, body)

    assert response.status_code == 401
    assert response.json()["code"] == "invalid_credentials"
    assert response.headers.get_list("set-cookie") == []
    assert agent_client.get("/auth/me").json() == {"customer": None, "staff": None}


def test_a_wrong_email_and_a_wrong_password_get_the_same_response(
    agent_client: TestClient,
) -> None:
    answers = [_login(agent_client, body) for body in WRONG_CREDENTIALS.values()]

    assert {a.status_code for a in answers} == {401}
    assert len({a.content for a in answers}) == 1
    assert len({tuple(sorted(a.headers.keys())) for a in answers}) == 1


def test_the_wrong_password_is_never_in_the_answer(agent_client: TestClient) -> None:
    response = _login(agent_client, {"email": "ada@example.com", "password": PASSWORD_MARKER})

    assert PASSWORD_MARKER not in response.text


def test_a_failed_sign_in_keeps_an_existing_session(agent_client: TestClient) -> None:
    signed_in_as(agent_client, 1)

    _login(agent_client, WRONG_CREDENTIALS["wrong-password"])

    assert agent_client.get("/auth/me").json()["customer"]["id"] == 1


# Bad input never echoes the password


BAD_BODIES = {
    "missing-password": {"email": "ada@example.com"},
    "missing-email": {"password": PASSWORD_MARKER},
    "empty-password": {"email": "ada@example.com", "password": ""},
    "number-password": {"email": "ada@example.com", "password": 12345678},
    "too-long-password": {"email": "ada@example.com", "password": PASSWORD_MARKER * 10},
    "nul-in-password": {"email": "ada@example.com", "password": f"{PASSWORD_MARKER}\x00"},
    "extra-field": {"email": "ada@example.com", "password": PASSWORD_MARKER, "role": "staff"},
    "customer-id": {"email": "ada@example.com", "password": PASSWORD_MARKER, "customer_id": 2},
    "list": [PASSWORD_MARKER],
    "too-long-email": {"email": "a" * 321, "password": PASSWORD_MARKER},
}


@pytest.mark.parametrize("body", BAD_BODIES.values(), ids=BAD_BODIES.keys())
def test_a_malformed_login_is_422_and_never_echoes_the_password(
    agent_client: TestClient, fake_store: FakeStore, body: object
) -> None:
    response = _login(agent_client, body)

    assert response.status_code == 422
    assert PASSWORD_MARKER not in response.text
    assert fake_store.calls == []
    assert response.headers.get_list("set-cookie") == []


@pytest.mark.parametrize("body", BAD_BODIES.values(), ids=BAD_BODIES.keys())
def test_a_malformed_staff_login_is_422_and_never_echoes_the_password(
    agent_client: TestClient, fake_store: FakeStore, body: object
) -> None:
    response = _login(agent_client, body, staff=True)

    assert response.status_code == 422
    assert PASSWORD_MARKER not in response.text
    assert fake_store.calls == []


def test_a_password_of_128_characters_is_checked_with_the_store(
    agent_client: TestClient, fake_store: FakeStore
) -> None:
    response = _login(agent_client, {"email": "ada@example.com", "password": "p" * 128})

    assert response.status_code == 401
    assert len(fake_store.posts_to("/auth/customers/verify")) == 1


def test_a_password_of_129_characters_never_reaches_the_store(
    agent_client: TestClient, fake_store: FakeStore
) -> None:
    response = _login(agent_client, {"email": "ada@example.com", "password": "p" * 129})

    assert response.status_code == 422
    assert fake_store.calls == []


# Origin: a page on another site cannot sign anyone in


@pytest.fixture
def origin_client(
    agent_client_factory: AgentClientFactory,
    agent_settings: AgentSettings,
    fake_store: FakeStore,
) -> Iterator[TestClient]:
    settings = dataclasses.replace(agent_settings, web_origin=WEB_ORIGIN)
    with _client_with(settings, agent_client_factory, fake_store) as client:
        yield client


@pytest.mark.parametrize("path", ["/auth/login", "/auth/staff/login"])
def test_a_login_from_a_foreign_origin_is_403(
    origin_client: TestClient, fake_store: FakeStore, path: str
) -> None:
    body = STAFF if "staff" in path else ADA
    response = origin_client.post(path, json=body, headers={"origin": "http://evil.example"})

    assert response.status_code == 403
    assert response.headers.get_list("set-cookie") == []
    assert fake_store.calls == []


@pytest.mark.parametrize("path", ["/auth/logout", "/auth/staff/logout"])
def test_a_logout_from_a_foreign_origin_is_403(origin_client: TestClient, path: str) -> None:
    response = origin_client.post(path, headers={"origin": "http://evil.example"})

    assert response.status_code == 403


def test_a_login_from_the_web_origin_is_allowed(origin_client: TestClient) -> None:
    response = origin_client.post("/auth/login", json=ADA, headers={"origin": WEB_ORIGIN})

    assert response.status_code == 200, response.text
    assert response.headers["access-control-allow-credentials"] == "true"


# Store failures at sign-in


@pytest.mark.parametrize("kind", ["connect", "timeout", "500", "bad_json"])
def test_sign_in_with_the_store_down_is_503(
    agent_client_factory: AgentClientFactory, kind: UnavailableKind
) -> None:
    client = agent_client_factory(unavailable_transport(kind))

    response = _login(client, ADA)

    assert response.status_code == 503
    assert response.json()["code"] == "store_unavailable"
    assert response.headers.get_list("set-cookie") == []


def test_sign_in_when_the_store_refuses_the_agents_token_is_503_not_401(
    agent_client: TestClient, fake_store: FakeStore
) -> None:
    fake_store.service_token = "the-store-expects-another-token-000000"

    response = _login(agent_client, ADA)

    assert response.status_code == 503
    assert response.json()["code"] == "store_unavailable"
    assert response.headers.get_list("set-cookie") == []


def _busy_store(request: httpx2.Request) -> httpx2.Response:
    # Review fix B4: the store answers 503 `busy` when no password-check slot frees up.
    return httpx2.Response(
        503, json={"code": "busy", "message": "The store is busy. Try again in a moment."}
    )


@pytest.mark.parametrize("staff", [False, True], ids=["customer", "staff"])
def test_sign_in_while_the_store_is_busy_is_503(
    agent_client_factory: AgentClientFactory, staff: bool
) -> None:
    client = agent_client_factory(httpx2.MockTransport(_busy_store))

    response = _login(client, STAFF if staff else ADA, staff=staff)

    assert response.status_code == 503, response.text
    assert response.json()["code"] == "store_unavailable"
    assert response.headers.get_list("set-cookie") == []


# Sign out


def test_sign_out_clears_the_customer_cookie(agent_client: TestClient) -> None:
    _login(agent_client, ADA)

    response = agent_client.post("/auth/logout")

    assert response.status_code == 204
    attributes = _attributes(_set_cookie_header(response, CUSTOMER_COOKIE_NAME))
    assert attributes.get("max-age") == "0" or "1970" in attributes.get("expires", "")
    assert agent_client.get("/auth/me").json()["customer"] is None
    assert agent_client.post("/conversations", json={}).status_code == 401


def test_sign_out_without_a_session_is_204(agent_client: TestClient) -> None:
    assert agent_client.post("/auth/logout").status_code == 204
    assert agent_client.post("/auth/staff/logout").status_code == 204


def test_a_customer_sign_out_leaves_the_staff_session(agent_client: TestClient) -> None:
    _login(agent_client, ADA)
    _login(agent_client, STAFF, staff=True)

    agent_client.post("/auth/logout")

    me = agent_client.get("/auth/me").json()
    assert me["customer"] is None
    assert me["staff"]["id"] == STAFF_ACCOUNT["id"]


def test_a_staff_sign_out_leaves_the_customer_session(agent_client: TestClient) -> None:
    _login(agent_client, ADA)
    _login(agent_client, STAFF, staff=True)

    response = agent_client.post("/auth/staff/logout")

    assert response.status_code == 204
    assert STAFF_COOKIE_NAME in _cookies(response)
    assert CUSTOMER_COOKIE_NAME not in _cookies(response)
    me = agent_client.get("/auth/me").json()
    assert me["customer"]["id"] == 1
    assert me["staff"] is None


# Staff sign in


def test_staff_sign_in_sets_the_staff_cookie(
    agent_client: TestClient, fake_store: FakeStore
) -> None:
    response = _login(agent_client, STAFF, staff=True)

    assert response.status_code == 200, response.text
    assert response.json()["id"] == STAFF_ACCOUNT["id"]
    assert fake_store.posts_to("/auth/staff/verify") == [STAFF]
    attributes = _attributes(_set_cookie_header(response, STAFF_COOKIE_NAME))
    assert "httponly" in attributes
    assert attributes["samesite"].lower() == "lax"
    assert attributes["max-age"] == str(EIGHT_HOURS)
    assert CUSTOMER_COOKIE_NAME not in _cookies(response)


@pytest.mark.parametrize(
    "body",
    [
        {"email": STAFF["email"], "password": "not-the-staff-password"},
        {"email": "nobody@example.com", "password": STAFF["password"]},
        ADA,
    ],
    ids=["wrong-password", "unknown-email", "customer-credentials"],
)
def test_wrong_staff_credentials_get_the_same_401_as_a_customer(
    agent_client: TestClient, body: dict[str, str]
) -> None:
    customer_answer = _login(agent_client, WRONG_CREDENTIALS["wrong-password"])

    response = _login(agent_client, body, staff=True)

    assert response.status_code == 401
    assert response.content == customer_answer.content
    assert response.headers.get_list("set-cookie") == []


def test_customer_and_staff_sessions_coexist(agent_client: TestClient) -> None:
    _login(agent_client, ADA)
    _login(agent_client, STAFF, staff=True)

    me = agent_client.get("/auth/me").json()

    assert me["customer"]["id"] == 1
    assert me["staff"]["id"] == STAFF_ACCOUNT["id"]


def test_a_staff_session_alone_cannot_start_a_conversation(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    _login(agent_client, STAFF, staff=True)

    response = agent_client.post("/conversations", json={})

    assert response.status_code == 401
    assert response.json() == NOT_SIGNED_IN
    assert _conversation_count(agent_migrated_engine) == 0


# AC8 through the API: a tampered or expired cookie is no session


def _forged_cookies() -> dict[str, str]:
    from agent.auth import SESSION_TTL_SECONDS, Account, SessionSigner

    ada = Account(id=1, name="Ada Lovelace", role="customer")
    other = SessionSigner(
        "a-different-secret-entirely-0123456789abcdef",
        ttl_seconds=SESSION_TTL_SECONDS,
        clock=time.time,
    )
    nine_hours_ago = SessionSigner(
        TEST_SESSION_SECRET,
        ttl_seconds=SESSION_TTL_SECONDS,
        clock=lambda: time.time() - 9 * 60 * 60,
    )
    good = SessionSigner(TEST_SESSION_SECRET, ttl_seconds=SESSION_TTL_SECONDS, clock=time.time)
    version, payload, mac = good.issue(ada).split(".")
    flipped = mac[:-1] + ("A" if mac[-1] != "A" else "B")
    return {
        "other-secret": other.issue(ada),
        "expired": nine_hours_ago.issue(ada),
        "flipped-mac": f"{version}.{payload}.{flipped}",
        "garbage": "not-a-session",
        "empty": "",
    }


@pytest.mark.parametrize("kind", ["other-secret", "expired", "flipped-mac", "garbage", "empty"])
def test_a_tampered_or_expired_cookie_is_401_and_starts_nothing(
    agent_client: TestClient, agent_migrated_engine: Engine, fake_store: FakeStore, kind: str
) -> None:
    agent_client.cookies.set(CUSTOMER_COOKIE_NAME, _forged_cookies()[kind])

    response = agent_client.post("/conversations", json={})

    assert response.status_code == 401
    assert response.json() == NOT_SIGNED_IN
    assert _conversation_count(agent_migrated_engine) == 0
    assert fake_store.calls == []


@pytest.mark.parametrize("kind", ["other-secret", "expired", "flipped-mac"])
def test_me_with_a_tampered_or_expired_cookie_says_nobody(
    agent_client: TestClient, kind: str
) -> None:
    agent_client.cookies.set(CUSTOMER_COOKIE_NAME, _forged_cookies()[kind])

    assert agent_client.get("/auth/me").json() == {"customer": None, "staff": None}


def test_a_cookie_from_the_apps_own_signer_signs_in(agent_client: TestClient) -> None:
    """The cookie the tests' helper issues is the one the login route would set."""
    signed_in_as(agent_client, 2, name="Grace Hopper")

    assert agent_client.get("/auth/me").json()["customer"]["id"] == 2
