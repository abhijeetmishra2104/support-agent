"""The eval client signs in as each fixture customer (feature 12, AC11).

The agent takes the customer from a session cookie, never from the request. The runner
gives `AgentApi.use_accounts` every fixture customer's email and password; the client
signs each customer in once, through a separate short-lived client so no session ever sits
in the shared client's cookie jar, and sends the right customer's cookie with every request
about that customer's conversations or memories. An expired session is signed in again
once; a second refusal is an error. Passwords and session tokens never reach an error.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx2
import pytest

from evals.clients import AgentApi, EvalApiError
from tests.eval_fakes import (
    AGENT_URL,
    CUSTOMER_COOKIE,
    SESSION_TOKEN_MARKER,
    FakeAgentServer,
    agent_reply_text,
    fake_agent_api,
    signed_in_agent_api,
)

ALICE = 10101
BOB = 20101
Handler = Callable[[httpx2.Request], httpx2.Response]


def _logins(server: FakeAgentServer) -> list[httpx2.Request]:
    return [r for r in server.requests if (r.method, r.url.path) == ("POST", "/auth/login")]


def _starts(server: FakeAgentServer) -> list[httpx2.Request]:
    return [r for r in server.requests if (r.method, r.url.path) == ("POST", "/conversations")]


def _owner_of_path(server: FakeAgentServer, path: str) -> int:
    """The customer a conversation or memory path is about."""
    parts = path.strip("/").split("/")
    if parts[0] == "customers":
        return int(parts[1])
    return server.conversations[int(parts[1])].customer_id


def _shown(error: BaseException) -> str:
    return " ".join([str(error), repr(error), *(str(arg) for arg in error.args)])


# Signing in


def test_use_accounts_signs_in_with_the_customers_email_and_password() -> None:
    server = FakeAgentServer()
    api = signed_in_agent_api(server, [ALICE])
    email, password = server.accounts[ALICE]

    api.start_conversation(ALICE)

    [login] = _logins(server)
    assert json.loads(login.content) == {"email": email, "password": password}
    assert server.logins == [ALICE]


def test_health_needs_no_sign_in() -> None:
    server = FakeAgentServer()
    api = signed_in_agent_api(server, [ALICE])

    api.health()

    assert server.logins == []


def test_a_customer_is_signed_in_once_for_many_conversations() -> None:
    server = FakeAgentServer()
    api = signed_in_agent_api(server, [ALICE])

    for _ in range(3):
        conversation_id = api.start_conversation(ALICE)
        api.send(conversation_id, "Hello")
        api.end_conversation(conversation_id)

    assert server.logins == [ALICE]


@pytest.mark.parametrize("mode", ["memories", "full_history", "off"])
def test_a_start_body_never_names_the_customer(mode: str) -> None:
    server = FakeAgentServer()
    api = signed_in_agent_api(server, [ALICE])

    api.start_conversation(ALICE, memory_mode=mode)  # type: ignore[arg-type]

    assert server.start_bodies
    assert all("customer_id" not in body for body in server.start_bodies)
    assert server.started() == [ALICE]


def test_the_session_names_the_customer_the_conversation_is_for() -> None:
    server = FakeAgentServer()
    api = signed_in_agent_api(server, [ALICE, BOB])

    alice = api.start_conversation(ALICE)
    bob = api.start_conversation(BOB)

    assert server.conversations[alice].customer_id == ALICE
    assert server.conversations[bob].customer_id == BOB


def test_every_request_carries_the_cookie_of_the_customer_it_is_about() -> None:
    server = FakeAgentServer()
    api = signed_in_agent_api(server, [ALICE, BOB])

    for customer_id in (ALICE, BOB, ALICE):
        conversation_id = api.start_conversation(customer_id)
        turn = api.send(conversation_id, "Where is my order?")
        assert turn.reply == agent_reply_text(customer_id)
        api.transcript(conversation_id)
        api.end_conversation(conversation_id)
        api.usage(conversation_id)
        api.delete_memories(customer_id)

    sessions = [s for s in server.request_sessions if s[1] != "/conversations"]
    assert sessions
    for method, path, session in sessions:
        assert session == _owner_of_path(server, path), (method, path)


def test_the_shared_client_never_keeps_a_session_cookie() -> None:
    server = FakeAgentServer()
    shared = httpx2.Client(transport=server.transport, base_url=AGENT_URL)
    api = AgentApi(
        shared,
        sign_in_client=lambda: httpx2.Client(transport=server.transport, base_url=AGENT_URL),
    )
    api.use_accounts({ALICE: server.add_account(ALICE), BOB: server.add_account(BOB)})

    api.start_conversation(ALICE)
    api.start_conversation(BOB)

    assert len(shared.cookies) == 0
    assert CUSTOMER_COOKIE not in shared.headers.get("cookie", "")


def test_every_sign_in_client_is_closed_after_signing_in() -> None:
    server = FakeAgentServer()
    made: list[httpx2.Client] = []

    def sign_in_client() -> httpx2.Client:
        client = httpx2.Client(transport=server.transport, base_url=AGENT_URL)
        made.append(client)
        return client

    api = AgentApi(
        httpx2.Client(transport=server.transport, base_url=AGENT_URL),
        sign_in_client=sign_in_client,
    )
    api.use_accounts({ALICE: server.add_account(ALICE), BOB: server.add_account(BOB)})

    api.start_conversation(ALICE)
    api.start_conversation(BOB)

    assert made
    assert all(client.is_closed for client in made)


def test_new_accounts_replace_the_earlier_ones() -> None:
    # Each fixture load picks fresh passwords: the client must sign in with the new one.
    server = FakeAgentServer()
    api = fake_agent_api(server)
    email, old_password = server.add_account(ALICE)
    api.use_accounts({ALICE: (email, old_password)})
    api.start_conversation(ALICE)

    new_password = "a-fresh-password-for-the-next-load"
    server.accounts[ALICE] = (email, new_password)
    server.expire_sessions()
    api.use_accounts({ALICE: (email, new_password)})
    api.start_conversation(ALICE)

    assert json.loads(_logins(server)[-1].content)["password"] == new_password
    assert server.started() == [ALICE, ALICE]


# Sixteen threads at once, as a --parallel 16 run


def _play(api: AgentApi, customer_id: int) -> list[str]:
    conversation_id = api.start_conversation(customer_id)
    replies = [api.send(conversation_id, f"Message {n}").reply for n in range(2)]
    api.transcript(conversation_id)
    api.end_conversation(conversation_id)
    api.usage(conversation_id)
    api.delete_memories(customer_id)
    return replies


def test_sixteen_threads_sign_each_customer_in_once_and_keep_cookies_apart() -> None:
    # The fake waits before answering each sign-in, so threads asking for the same
    # customer's session at once overlap.
    server = FakeAgentServer(login_delay=0.01)
    customers = [10101 + 100 * n for n in range(24)]
    api = signed_in_agent_api(server, customers)
    work = [c for c in customers for _ in range(3)]

    with ThreadPoolExecutor(max_workers=16) as pool:
        replies = list(pool.map(lambda c: _play(api, c), work))

    for customer_id, answered in zip(work, replies, strict=True):
        assert answered == [agent_reply_text(customer_id)] * 2
    assert server.logins_by_customer() == {c: 1 for c in customers}
    for method, path, session in server.request_sessions:
        if path != "/conversations":
            assert session == _owner_of_path(server, path), (method, path)
    assert sorted(server.started()) == sorted(work)


# Expired sessions


def test_an_expired_session_is_signed_in_again_and_the_request_sent_once_more() -> None:
    server = FakeAgentServer()
    api = signed_in_agent_api(server, [ALICE])
    conversation_id = api.start_conversation(ALICE)

    server.expire_sessions()
    turn = api.send(conversation_id, "Are you still there?")

    assert turn.reply == agent_reply_text(ALICE)
    assert server.logins == [ALICE, ALICE]
    assert server.conversations[conversation_id].messages == ["Are you still there?"]


def test_an_expired_session_at_the_start_is_signed_in_again() -> None:
    server = FakeAgentServer()
    api = signed_in_agent_api(server, [ALICE])
    api.start_conversation(ALICE)

    server.expire_sessions()
    api.start_conversation(ALICE)

    assert server.logins == [ALICE, ALICE]
    assert server.started() == [ALICE, ALICE]


def test_a_session_refused_again_after_signing_in_again_is_an_error() -> None:
    server = FakeAgentServer(reject_sessions=True)
    api = signed_in_agent_api(server, [ALICE])

    with pytest.raises(EvalApiError) as raised:
        api.start_conversation(ALICE)

    assert (raised.value.status_code, raised.value.code) == (401, "not_signed_in")
    # The first sign-in, then exactly one more: never a loop.
    assert server.logins == [ALICE, ALICE]
    assert len(_starts(server)) == 2


def _scripted(start_status: int, start_body: dict[str, Any], seen: list[str]) -> Handler:
    """Sign-in succeeds; every start answers `start_status` with `start_body`."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(f"{request.method} {request.url.path}")
        if request.url.path == "/auth/login":
            return httpx2.Response(
                200,
                json={"id": ALICE, "name": "Alice", "role": "customer"},
                headers={"Set-Cookie": f"{CUSTOMER_COOKIE}={SESSION_TOKEN_MARKER}-1; Path=/"},
            )
        return httpx2.Response(start_status, json=start_body)

    return handle


def _scripted_api(handler: Handler) -> AgentApi:
    transport = httpx2.MockTransport(handler)
    api = AgentApi(
        httpx2.Client(transport=transport, base_url=AGENT_URL),
        sign_in_client=lambda: httpx2.Client(transport=transport, base_url=AGENT_URL),
    )
    api.use_accounts({ALICE: ("alice@example.test", "alice-password-not-real")})
    return api


def test_a_401_with_another_code_is_not_signed_in_again() -> None:
    seen: list[str] = []
    api = _scripted_api(_scripted(401, {"code": "something_else", "message": "No."}, seen))

    with pytest.raises(EvalApiError) as raised:
        api.start_conversation(ALICE)

    assert raised.value.status_code == 401
    assert seen.count("POST /auth/login") == 1
    assert seen.count("POST /conversations") == 1


def test_a_sign_in_answered_without_a_session_cookie_is_an_error() -> None:
    seen: list[str] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(f"{request.method} {request.url.path}")
        if request.url.path == "/auth/login":
            return httpx2.Response(200, json={"id": ALICE, "name": "Alice", "role": "customer"})
        return httpx2.Response(401, json={"code": "not_signed_in", "message": "Please sign in."})

    api = _scripted_api(handle)

    with pytest.raises(EvalApiError):
        api.start_conversation(ALICE)

    assert seen.count("POST /auth/login") <= 2


# Failures never show a secret


def test_wrong_credentials_are_an_error_that_shows_neither_email_nor_password() -> None:
    server = FakeAgentServer()
    server.add_account(ALICE)
    api = fake_agent_api(server)
    api.use_accounts({ALICE: ("alice@example.test", "WRONG-PASSWORD-MARKER")})

    with pytest.raises(EvalApiError) as raised:
        api.start_conversation(ALICE)

    assert (raised.value.status_code, raised.value.code) == (401, "invalid_credentials")
    assert "WRONG-PASSWORD-MARKER" not in _shown(raised.value)
    assert "alice@example.test" not in _shown(raised.value)
    assert server.conversations == {}


def test_a_failed_request_never_shows_the_session_token() -> None:
    server = FakeAgentServer(failing_customers=[ALICE])
    api = signed_in_agent_api(server, [ALICE])
    conversation_id = api.start_conversation(ALICE)

    with pytest.raises(EvalApiError) as raised:
        api.send(conversation_id, "Hello")

    assert raised.value.status_code == 500
    assert SESSION_TOKEN_MARKER not in _shown(raised.value)


def test_a_customer_without_an_account_never_borrows_another_customers_session() -> None:
    server = FakeAgentServer()
    api = signed_in_agent_api(server, [ALICE])
    api.start_conversation(ALICE)

    with pytest.raises(EvalApiError):
        api.start_conversation(BOB)

    assert server.started() == [ALICE]
