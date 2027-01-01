"""The refund request carries the agent's limits and a key, and is sent once more when its
answer never came (feature 24).

A refund whose connection broke or that timed out may have been made, so the store client
sends the same body again: the store knows the key and answers with the refund it already
made. Exactly one retry, only for a transport failure, and only for refunds; the other
writes are pinned to one request in test_store_client_retry.py.
"""

import json
import logging
from typing import Any

import httpx2
import pytest

from agent.policy.decisions import Allowed
from agent.policy.limits import (
    AGENT_REFUND_LIMIT_CENTS,
    AGENT_REFUNDS_WINDOW_DAYS,
    MAX_AGENT_REFUNDS_IN_WINDOW,
)
from agent.tools.schemas import RefundView
from agent.tools.store_client import StoreClient, StoreConflict, StoreNotFound, StoreUnavailable
from tests.agent_fakes import LostAnswers, sent_key
from tests.unit.agent.test_store_client_retry import (
    BODY_TEXT,
    ERROR_DETAIL,
    LOGGER,
    ORDER_ID,
    RETRIED,
    TIMEOUTS,
    assert_nothing_private,
    client_for,
    failure_lines,
    field,
    store,
)

RETRIED_FOR_A_REFUND = {**RETRIED, **TIMEOUTS}
# The other transport errors: a fault in our own request, a proxy that is not there, and a
# connection that failed while closing.
NOT_RETRIED = {
    "local-protocol": httpx2.LocalProtocolError,
    "proxy": httpx2.ProxyError,
    "close": httpx2.CloseError,
}
EACH_RETRIED = pytest.mark.parametrize(
    "error", RETRIED_FOR_A_REFUND.values(), ids=RETRIED_FOR_A_REFUND.keys()
)


class Scripted:
    """A transport that plays one step per request: an error to raise before the store sees
    the request, a response to answer with, or None to let the fake store answer. The fake
    store answers once the steps run out."""

    def __init__(self, *steps: type[httpx2.TransportError] | httpx2.Response | None) -> None:
        self.steps = list(steps)
        self.store = store()
        self.paths: list[str] = []
        self.bodies: list[dict[str, Any]] = []
        self.transport = httpx2.MockTransport(self._handle)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.paths.append(f"{request.method} {request.url.path}")
        self.bodies.append(json.loads(request.content))
        step = self.steps.pop(0) if self.steps else None
        if isinstance(step, httpx2.Response):
            return step
        if step is not None:
            raise step(ERROR_DETAIL, request=request)
        return self.store.transport.handle_request(request)


def refund(client: StoreClient, amount_cents: int = 4000) -> RefundView:
    allowed = Allowed(
        code="allowed",
        reason="The request meets every rule.",
        action="refund",
        order_id=ORDER_ID,
        amount_cents=amount_cents,
    )
    return client.create_refund(
        ORDER_ID, amount_cents=amount_cents, reason=BODY_TEXT, allowed=allowed
    )


def refusal(status: int, code: str) -> httpx2.Response:
    return httpx2.Response(status, json={"code": code, "message": "x"})


# The limits and the key


def test_the_limits_sent_are_the_policys_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    scripted = Scripted()

    refund(client_for(scripted.transport, monkeypatch))

    [body] = scripted.bodies
    assert body["agent_limits"] == {
        "max_cents_per_order": AGENT_REFUND_LIMIT_CENTS,
        "max_refunds_in_window": MAX_AGENT_REFUNDS_IN_WINDOW,
        "window_days": AGENT_REFUNDS_WINDOW_DAYS,
    }


def test_each_refund_gets_its_own_key(monkeypatch: pytest.MonkeyPatch) -> None:
    scripted = Scripted()
    client = client_for(scripted.transport, monkeypatch)

    refund(client)
    refund(client)

    first, second = (sent_key(body) for body in scripted.bodies)
    assert first != second


# One retry, with the same body


@EACH_RETRIED
def test_a_refund_that_got_no_answer_is_sent_once_more_and_succeeds(
    error: type[httpx2.TransportError], monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted = Scripted(error)

    made = refund(client_for(scripted.transport, monkeypatch))

    assert (made.order_id, made.amount_cents) == (ORDER_ID, 4000)
    assert scripted.paths == [f"POST /orders/{ORDER_ID}/refunds"] * 2
    assert sent_key(scripted.bodies[0])
    assert scripted.bodies[0] == scripted.bodies[1]


@EACH_RETRIED
def test_a_refund_that_gets_no_answer_twice_is_unavailable_after_two_requests(
    error: type[httpx2.TransportError], monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted = Scripted(error, error)

    with pytest.raises(StoreUnavailable) as raised:
        refund(client_for(scripted.transport, monkeypatch))

    assert len(scripted.bodies) == 2
    assert scripted.bodies[0] == scripted.bodies[1]
    assert raised.value.__cause__ is None
    assert ERROR_DETAIL not in str(raised.value)


def test_two_different_failures_still_allow_only_one_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted = Scripted(httpx2.ReadTimeout, httpx2.ConnectError)

    with pytest.raises(StoreUnavailable):
        refund(client_for(scripted.transport, monkeypatch))

    assert len(scripted.bodies) == 2


def test_a_refund_made_before_its_answer_was_lost_is_returned_by_the_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = store()
    lost = LostAnswers(fake.transport.handle_request, httpx2.ReadTimeout)

    made = refund(client_for(lost, monkeypatch))

    assert lost.committed == [201, 201]
    assert [r["id"] for r in fake.refunds] == [made.id]


# What the retry is told


def test_the_retry_reports_the_limit_the_store_found_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted = Scripted(httpx2.ReadTimeout, refusal(409, "refund_above_agent_limit"))

    with pytest.raises(StoreConflict) as raised:
        refund(client_for(scripted.transport, monkeypatch))

    assert raised.value.code == "refund_above_agent_limit"
    assert len(scripted.bodies) == 2


def test_a_retry_answered_with_a_server_error_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted = Scripted(httpx2.ReadTimeout, refusal(503, "service_unavailable"))

    with pytest.raises(StoreUnavailable):
        refund(client_for(scripted.transport, monkeypatch))

    assert len(scripted.bodies) == 2


# What is never retried


@pytest.mark.parametrize(
    ("status", "code", "raises"),
    [
        (500, "internal_error", StoreUnavailable),
        (503, "service_unavailable", StoreUnavailable),
        (422, "invalid_input", StoreUnavailable),
        (404, "order_not_found", StoreNotFound),
        (409, "agent_refund_limit_reached", StoreConflict),
        (409, "idempotency_key_reused", StoreUnavailable),
    ],
    ids=["500", "503", "422", "404", "409-limit", "409-key"],
)
def test_a_refund_the_store_answered_is_sent_once(
    status: int, code: str, raises: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted = Scripted(refusal(status, code))

    with pytest.raises(raises):
        refund(client_for(scripted.transport, monkeypatch))

    [body] = scripted.bodies
    assert sent_key(body)


@pytest.mark.parametrize("error", NOT_RETRIED.values(), ids=NOT_RETRIED.keys())
def test_a_refund_that_failed_for_another_reason_is_sent_once(
    error: type[httpx2.TransportError], monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted = Scripted(error)

    with pytest.raises(StoreUnavailable):
        refund(client_for(scripted.transport, monkeypatch))

    [body] = scripted.bodies
    assert sent_key(body)


# The log


@pytest.mark.parametrize("error", [httpx2.ReadTimeout, httpx2.RemoteProtocolError])
def test_each_failed_attempt_logs_one_line_without_the_key(
    error: type[httpx2.TransportError],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    scripted = Scripted(error, error)

    with pytest.raises(StoreUnavailable):
        refund(client_for(scripted.transport, monkeypatch))

    first, second = failure_lines(caplog)
    assert (field(first, "attempt"), field(first, "retry").lower()) == ("1", "true")
    assert (field(second, "attempt"), field(second, "retry").lower()) == ("2", "false")
    for record in (first, second):
        assert field(record, "method") == "POST"
        assert field(record, "route") == "/orders/{id}/refunds"
        assert field(record, "error") == error.__name__
        assert_nothing_private(record, sent_key(scripted.bodies[0]))
