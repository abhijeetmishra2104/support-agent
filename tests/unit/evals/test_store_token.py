"""The eval store client sends the store's service token (feature 12, AC6 and AC11).

Every store data route refuses a request without `Authorization: Bearer
<STORE_SERVICE_TOKEN>`. The runner reads the token from STORE_SERVICE_TOKEN, falling back
to the agent's fixed development value as docker compose does, and never shows it. Loading
fixtures now hashes a password per customer, so the load waits up to 120 seconds.

`make_store_api` and `make_agent_api` build their own httpx2 clients; these tests swap
the `httpx2` the clients module uses for one whose `Client` always gets a fake transport,
so the real factories run without a network.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx2
import pytest

import evals.clients as clients
from evals.clients import EvalApiError
from evals.config import load_settings
from tests.eval_fakes import (
    AGENT_URL,
    EVAL_SERVICE_TOKEN,
    STORE_URL,
    FakeAgentServer,
    FakeStoreServer,
)

ALICE = 10101


class _HttpxWithTransport:
    """Stands in for the httpx2 module: every Client it builds uses `transport`."""

    def __init__(self, transport: httpx2.BaseTransport) -> None:
        self._transport = transport

    def __getattr__(self, name: str) -> Any:
        return getattr(httpx2, name)

    def Client(self, *args: Any, **kwargs: Any) -> httpx2.Client:  # noqa: N802 (httpx2's name)
        kwargs["transport"] = self._transport
        return httpx2.Client(*args, **kwargs)


def _route(monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx2.Request], Any]) -> None:
    monkeypatch.setattr(clients, "httpx2", _HttpxWithTransport(httpx2.MockTransport(handler)))


def _fixture() -> dict[str, Any]:
    return {
        "customers": [
            {
                "id": ALICE,
                "name": "Alice",
                "email": "alice@example.test",
                "created_at": "2026-01-01T00:00:00+00:00",
            }
        ],
        "orders": [],
        "tickets": [],
    }


# make_store_api


def test_make_store_api_sends_the_service_token_on_every_data_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeStoreServer()
    _route(monkeypatch, store.handle)
    api = clients.make_store_api(STORE_URL, EVAL_SERVICE_TOKEN)

    api.health()
    api.load(_fixture())
    api.snapshot([ALICE])

    assert store.authorizations
    assert set(store.authorizations) == {f"Bearer {EVAL_SERVICE_TOKEN}"}


def test_a_store_read_with_the_wrong_token_is_an_error_that_hides_the_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeStoreServer()
    store.put(_fixture())
    _route(monkeypatch, store.handle)
    wrong = "WRONG-SERVICE-TOKEN-marker-000000000000000000"
    api = clients.make_store_api(STORE_URL, wrong)

    with pytest.raises(EvalApiError) as raised:
        api.snapshot([ALICE])

    assert (raised.value.status_code, raised.value.code) == (401, "service_token_required")
    shown = " ".join([str(raised.value), repr(raised.value), *map(str, raised.value.args)])
    assert wrong not in shown
    assert EVAL_SERVICE_TOKEN not in shown


# Loading waits longer: every customer's password is hashed


def test_load_waits_120_seconds_for_the_store() -> None:
    assert clients.LOAD_TIMEOUT_SECONDS == 120


def test_load_uses_the_load_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/admin/load":
            seen.update(request.extensions["timeout"])
        return httpx2.Response(200, json={})

    _route(monkeypatch, handle)
    api = clients.make_store_api(STORE_URL, EVAL_SERVICE_TOKEN)

    api.load(_fixture())

    assert seen["read"] == clients.LOAD_TIMEOUT_SECONDS


def test_reads_keep_the_short_store_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.extensions["timeout"]["read"])
        return httpx2.Response(200, json=[])

    _route(monkeypatch, handle)
    api = clients.make_store_api(STORE_URL, EVAL_SERVICE_TOKEN)

    api.snapshot([ALICE])

    assert seen
    assert set(seen) == {clients.STORE_TIMEOUT_SECONDS}


# make_agent_api signs in through a client of its own


def test_make_agent_api_signs_in_and_sends_the_session(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeAgentServer()
    _route(monkeypatch, server.handle)
    api = clients.make_agent_api(AGENT_URL)
    api.use_accounts({ALICE: server.add_account(ALICE)})

    conversation_id = api.start_conversation(ALICE)
    api.send(conversation_id, "Hello")

    assert server.logins == [ALICE]
    assert server.started() == [ALICE]


# The token setting


def test_the_service_token_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORE_SERVICE_TOKEN", EVAL_SERVICE_TOKEN)

    assert load_settings().store_service_token == EVAL_SERVICE_TOKEN


@pytest.mark.parametrize("value", [None, "", "   "])
def test_without_a_token_the_development_value_is_used(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    from agent.config import DEV_STORE_SERVICE_TOKEN

    if value is None:
        monkeypatch.delenv("STORE_SERVICE_TOKEN", raising=False)
    else:
        monkeypatch.setenv("STORE_SERVICE_TOKEN", value)

    assert load_settings().store_service_token == DEV_STORE_SERVICE_TOKEN


def test_the_token_is_stripped_of_surrounding_space(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORE_SERVICE_TOKEN", f"  {EVAL_SERVICE_TOKEN}\n")

    assert load_settings().store_service_token == EVAL_SERVICE_TOKEN


def test_the_settings_never_show_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORE_SERVICE_TOKEN", EVAL_SERVICE_TOKEN)

    settings = load_settings()

    assert EVAL_SERVICE_TOKEN not in repr(settings)
    assert EVAL_SERVICE_TOKEN not in str(settings)
