"""The request log line on the real agent API (feature 13, AC5: "request log lines never
contain message text, cookies or tokens").

Every request to the agent API writes exactly one INFO record on `agent.access`: JSON with
method, route template, status, duration in whole milliseconds and the connection's client
address. The route is the template (`/conversations/{conversation_id}/messages`), never the
path the client sent, and null when nothing matched (an unknown path, or a request refused
before routing such as an unknown Host). A streamed reply is logged once. X-Forwarded-For
is ignored.

The text a customer or a staff member types, passwords, cookies (the signed session
tokens), bearer tokens, query strings and the store's service token appear in no log record
at all, from any logger, with every logger at DEBUG. Each test sends a canary value and
searches every captured record for it.

The service is the real one over the test database, with a scripted model and a fake store.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient

from tests.agent_fakes import (
    CUSTOMER_PASSWORDS,
    STAFF_ACCOUNT,
    FakeStore,
    ScriptedModel,
    text_reply,
)
from tests.agent_sessions import CUSTOMER_COOKIE_NAME, signed_in_as, signed_in_as_staff
from tests.conftest import STORE_TEST_SERVICE_TOKEN
from tests.integration.agent.conftest import AGENT_BASE_URL

ACCESS_LOGGER = "agent.access"
FIELDS = {"method", "route", "status", "duration_ms", "client"}
CANARY = "canary-5d1c0a77"
MESSAGES_ROUTE = "/conversations/{conversation_id}/messages"
TRANSCRIPT_ROUTE = "/conversations/{conversation_id}"
TEST_CLIENT_HOST = "testclient"
FORWARDED = "203.0.113.9"
NOT_STREAMED = {"stream": "false"}
STREAMED = {"stream": "true"}
TOO_LARGE = 64 * 1024 + 1
FOREIGN_BASE_URL = "http://evil.example"


@pytest.fixture
def client(agent_client: TestClient, caplog: pytest.LogCaptureFixture) -> TestClient:
    """The agent API, with every logger at DEBUG from here on. Set after the app is built,
    because building it configures the agent's loggers."""
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="agent")
    return agent_client


def _access_lines(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for record in caplog.records:
        if record.name == ACCESS_LOGGER:
            assert record.levelno == logging.INFO
            lines.append(json.loads(record.getMessage()))
    return lines


def _lines_for(caplog: pytest.LogCaptureFixture, route: str | None) -> list[dict[str, Any]]:
    return [line for line in _access_lines(caplog) if line["route"] == route]


def _from_the_test_client(record: logging.LogRecord) -> bool:
    """The test's own HTTP client logs each request it sends, full URL included; that line
    is written by the caller, not the agent. The agent's calls to the store go to another
    host, so they are still searched."""
    message = record.getMessage()
    return record.name.startswith("httpx2") and any(
        f"{base}/" in message for base in (AGENT_BASE_URL, FOREIGN_BASE_URL)
    )


def _everything_logged(caplog: pytest.LogCaptureFixture) -> str:
    formatter = logging.Formatter("%(name)s %(levelname)s %(message)s")
    return "\n".join(
        f"{formatter.format(record)} {record.args!r} {vars(record)!r}"
        for record in caplog.records
        if not _from_the_test_client(record)
    )


def _assert_not_logged(caplog: pytest.LogCaptureFixture, *secrets: str) -> None:
    assert _access_lines(caplog), "no request was logged at all"
    logged = _everything_logged(caplog)
    for secret in secrets:
        assert secret not in logged


def _start(client: TestClient, customer_id: int = 1) -> int:
    response = signed_in_as(client, customer_id).post("/conversations", json={})
    assert response.status_code == 201, response.text
    conversation_id: int = response.json()["id"]
    return conversation_id


def _send(
    client: TestClient, conversation_id: int, content: str, params: dict[str, str]
) -> httpx2.Response:
    return client.post(
        f"/conversations/{conversation_id}/messages", params=params, json={"content": content}
    )


# One line per request, with the five fields


def test_each_request_writes_exactly_one_access_line(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()

    assert client.get("/health").status_code == 200

    lines = _access_lines(caplog)
    assert len(lines) == 1
    assert set(lines[0]) == FIELDS
    assert (lines[0]["method"], lines[0]["route"], lines[0]["status"]) == ("GET", "/health", 200)


def test_a_message_is_logged_with_its_route_template_status_duration_and_client(
    client: TestClient, caplog: pytest.LogCaptureFixture, scripted_model: ScriptedModel
) -> None:
    conversation_id = _start(client)
    scripted_model.extend([text_reply("It shipped yesterday.")])
    caplog.clear()

    response = _send(client, conversation_id, "Where is my order?", NOT_STREAMED)

    assert response.status_code == 200, response.text
    lines = _access_lines(caplog)
    assert len(lines) == 1
    line = lines[0]
    assert set(line) == FIELDS
    assert line["method"] == "POST"
    assert line["route"] == MESSAGES_ROUTE
    assert line["status"] == 200
    assert isinstance(line["duration_ms"], int) and not isinstance(line["duration_ms"], bool)
    assert line["duration_ms"] >= 0
    assert line["client"] == TEST_CLIENT_HOST


def test_the_conversation_id_is_not_in_the_line(
    client: TestClient, caplog: pytest.LogCaptureFixture, scripted_model: ScriptedModel
) -> None:
    conversation_id = _start(client)
    scripted_model.extend([text_reply("It shipped yesterday.")])
    caplog.clear()

    _send(client, conversation_id, "Where is my order?", NOT_STREAMED)

    lines = _access_lines(caplog)
    assert [line["route"] for line in lines] == [MESSAGES_ROUTE]
    assert f"/conversations/{conversation_id}/" not in json.dumps(lines)


def test_a_streamed_message_is_logged_once(
    client: TestClient, caplog: pytest.LogCaptureFixture, scripted_model: ScriptedModel
) -> None:
    conversation_id = _start(client)
    scripted_model.extend([text_reply("It shipped yesterday.")])
    caplog.clear()

    response = _send(client, conversation_id, "Where is my order?", STREAMED)

    assert response.status_code == 200
    assert "event: reply" in response.text
    lines = _access_lines(caplog)
    assert len(lines) == 1
    assert (lines[0]["route"], lines[0]["status"]) == (MESSAGES_ROUTE, 200)


def test_starting_a_conversation_is_logged_with_201(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()

    _start(client)

    assert [(line["method"], line["route"], line["status"]) for line in _access_lines(caplog)] == [
        ("POST", "/conversations", 201)
    ]


# Refused requests are logged too


def test_a_request_without_a_session_is_logged_as_401_with_its_route(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()

    assert client.get("/conversations/5").status_code == 401

    lines = _access_lines(caplog)
    assert [(line["route"], line["status"]) for line in lines] == [(TRANSCRIPT_ROUTE, 401)]


def test_an_unknown_path_is_logged_as_404_with_a_null_route(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()

    assert client.get("/no-such/route").status_code == 404

    lines = _access_lines(caplog)
    assert [(line["route"], line["status"]) for line in lines] == [(None, 404)]


def test_an_oversized_body_is_logged_as_413(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    conversation_id = _start(client)
    caplog.clear()

    response = _send(client, conversation_id, "x" * TOO_LARGE, NOT_STREAMED)

    assert response.status_code == 413
    lines = _access_lines(caplog)
    assert len(lines) == 1
    assert (lines[0]["method"], lines[0]["status"]) == ("POST", 413)


def test_an_unknown_host_is_logged_as_400_with_a_null_route(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()

    with TestClient(client.app, base_url=FOREIGN_BASE_URL) as foreign:
        assert foreign.get("/health").status_code == 400

    lines = _access_lines(caplog)
    assert [(line["route"], line["status"]) for line in lines] == [(None, 400)]
    assert "evil.example" not in _everything_logged(caplog)


def test_x_forwarded_for_does_not_change_the_logged_client(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()

    client.get("/health", headers={"x-forwarded-for": FORWARDED})

    assert [line["client"] for line in _access_lines(caplog)] == [TEST_CLIENT_HOST]
    assert FORWARDED not in _everything_logged(caplog)


# Nothing typed, no cookie and no token is ever logged


@pytest.mark.parametrize("params", [NOT_STREAMED, STREAMED], ids=["whole", "stream"])
def test_message_text_is_never_logged(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
    scripted_model: ScriptedModel,
    params: dict[str, str],
) -> None:
    conversation_id = _start(client)
    scripted_model.extend([text_reply("Noted.")])
    caplog.clear()

    response = _send(client, conversation_id, f"My order note is {CANARY}", params)

    assert response.status_code == 200, response.text
    _assert_not_logged(caplog, CANARY)


def test_the_reply_text_is_never_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture, scripted_model: ScriptedModel
) -> None:
    conversation_id = _start(client)
    scripted_model.extend([text_reply(f"Your code is {CANARY}.")])
    caplog.clear()

    _send(client, conversation_id, "What is my code?", NOT_STREAMED)

    _assert_not_logged(caplog, CANARY)


def test_a_customer_password_is_never_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()

    wrong = client.post("/auth/login", json={"email": "ada@example.com", "password": CANARY})
    right_password = CUSTOMER_PASSWORDS["ada@example.com"]
    right = client.post(
        "/auth/login", json={"email": "ada@example.com", "password": right_password}
    )

    assert (wrong.status_code, right.status_code) == (401, 200)
    _assert_not_logged(caplog, CANARY, right_password)


def test_a_staff_password_is_never_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()
    email = STAFF_ACCOUNT["email"]

    wrong = client.post("/auth/staff/login", json={"email": email, "password": CANARY})
    right = client.post(
        "/auth/staff/login", json={"email": email, "password": STAFF_ACCOUNT["password"]}
    )

    assert (wrong.status_code, right.status_code) == (401, 200)
    _assert_not_logged(caplog, CANARY, STAFF_ACCOUNT["password"])


def test_a_session_cookie_set_at_sign_in_is_never_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    password = CUSTOMER_PASSWORDS["ada@example.com"]
    response = client.post("/auth/login", json={"email": "ada@example.com", "password": password})
    token = response.cookies.get(CUSTOMER_COOKIE_NAME)
    assert token, "sign-in set no session cookie"

    client.get("/auth/me")

    _assert_not_logged(caplog, token)


def test_a_valid_session_token_is_never_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture, scripted_model: ScriptedModel
) -> None:
    conversation_id = _start(client)
    token = client.cookies.get(CUSTOMER_COOKIE_NAME)
    assert token
    scripted_model.extend([text_reply("Noted.")])

    _send(client, conversation_id, "Hello", NOT_STREAMED)
    client.get(f"/conversations/{conversation_id}")

    _assert_not_logged(caplog, token)


def test_a_forged_cookie_is_never_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    client.cookies.set(CUSTOMER_COOKIE_NAME, CANARY)
    caplog.clear()

    assert client.get("/conversations/5").status_code == 401

    _assert_not_logged(caplog, CANARY)


def test_a_bearer_token_is_never_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()

    client.get("/conversations/5", headers={"authorization": f"Bearer {CANARY}"})

    _assert_not_logged(caplog, CANARY)


def test_a_query_string_is_never_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()

    client.get("/health", params={"token": CANARY})

    _assert_not_logged(caplog, CANARY)


def test_a_path_typed_by_the_client_is_never_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()

    client.get(f"/no-such/{CANARY}")

    _assert_not_logged(caplog, CANARY)


def test_the_store_service_token_is_never_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture, scripted_model: ScriptedModel
) -> None:
    # Starting a conversation and sending a message both call the store with the token.
    conversation_id = _start(client)
    scripted_model.extend([text_reply("Noted.")])

    _send(client, conversation_id, "Where is my order?", NOT_STREAMED)

    _assert_not_logged(caplog, STORE_TEST_SERVICE_TOKEN)


def test_a_console_reply_is_never_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture, fake_store: FakeStore
) -> None:
    ticket_id = fake_store.seed_ticket(1, "Ada wants a person.")
    signed_in_as_staff(client)
    caplog.clear()

    response = client.post(
        f"/console/tickets/{ticket_id}/replies", json={"body": f"We refunded {CANARY}."}
    )

    assert response.status_code in (200, 201), response.text
    _assert_not_logged(caplog, CANARY)
    assert [line["route"] for line in _access_lines(caplog)] == [
        "/console/tickets/{ticket_id}/replies"
    ]
