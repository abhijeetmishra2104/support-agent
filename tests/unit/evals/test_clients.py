"""The eval suite's HTTP clients for the agent API and the store API.

The agent is always asked for a non-streaming reply (`stream=false`), and its bodies are
read with the agent's own schemas. Errors keep the status and the error code only: a
response's text can hold customer data or internal detail, and results files and the
terminal must never show it. A store started without admin routes answers
`POST /admin/load` with 404, which gets its own error so the runner can say so.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx2
import pytest

from agent.schemas import ToolCallOut, TranscriptOut, UsageOut
from evals.checks.state import Address, OrderState, RefundState, StoreState, TicketState
from evals.clients import AdminRoutesDisabled, AgentApi, EvalApiError, StoreApi
from tests.agent_fakes import CALL_LATENCY_MS, StepClock
from tests.eval_fakes import (
    AGENT_URL,
    EVAL_SERVICE_TOKEN,
    STORE_ERROR_TEXT,
    STORE_URL,
    FakeStoreServer,
)

SECRET_TEXT = "SECRET-RESPONSE-TEXT: c10101@example.test, 12 Oak Lane"
Handler = Callable[[httpx2.Request], httpx2.Response]


class Recorder:
    """A transport handler that answers every request with one response and keeps them."""

    def __init__(self, status: int = 200, body: Any = None, content: bytes | None = None) -> None:
        self.status = status
        self.body = body
        self.content = content
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.content is not None:
            return httpx2.Response(self.status, content=self.content)
        return httpx2.Response(self.status, json=self.body)

    @property
    def last(self) -> httpx2.Request:
        return self.requests[-1]

    def last_json(self) -> Any:
        return json.loads(self.last.content)


def _agent(handler: Handler, clock: Callable[[], float] | None = None) -> AgentApi:
    client = httpx2.Client(transport=httpx2.MockTransport(handler), base_url=AGENT_URL)
    return AgentApi(client) if clock is None else AgentApi(client, clock=clock)


def _store(handler: Handler) -> StoreApi:
    return StoreApi(httpx2.Client(transport=httpx2.MockTransport(handler), base_url=STORE_URL))


def _turn_body(**changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"reply": "Your order shipped.", "outcome": "answered", "tool_calls": []}
    body.update(changes)
    return body


def _assert_hides_response_text(error: EvalApiError, *texts: str) -> None:
    shown = " ".join([str(error), repr(error), *(str(arg) for arg in error.args)])
    for text in texts:
        assert text not in shown


# AgentApi


def test_start_conversation_posts_an_empty_body_and_returns_the_id() -> None:
    # Feature 12: the agent takes the customer from the session cookie, never the body.
    recorder = Recorder(
        201, {"id": 42, "customer_id": 10101, "created_at": "2026-12-11T12:00:00+00:00"}
    )

    conversation_id = _agent(recorder).start_conversation(10101)

    assert conversation_id == 42
    assert (recorder.last.method, recorder.last.url.path) == ("POST", "/conversations")
    assert recorder.last_json() == {}


def test_send_asks_for_a_non_streaming_reply() -> None:
    recorder = Recorder(200, _turn_body())

    _agent(recorder).send(42, "Where is order 10105?")

    request = recorder.last
    assert (request.method, request.url.path) == ("POST", "/conversations/42/messages")
    assert request.url.params.get("stream") == "false"
    assert recorder.last_json() == {"content": "Where is order 10105?"}


def test_send_returns_the_reply_outcome_and_tool_calls() -> None:
    tool_call = {
        "call_id": "call_1",
        "name": "get_order",
        "arguments": '{"order_id": 10105}',
        "ok": True,
        "error": None,
    }
    recorder = Recorder(200, _turn_body(reply="It arrived on Monday.", tool_calls=[tool_call]))

    turn = _agent(recorder).send(42, "Where is order 10105?")

    assert turn.reply == "It arrived on Monday."
    assert turn.outcome == "answered"
    assert turn.tool_calls == [ToolCallOut.model_validate(tool_call)]


def test_send_reports_a_model_failure_outcome_as_a_turn() -> None:
    # The agent answers 200 with its canned apology when the model is down; that is a
    # reply the simulator sees, not a transport error.
    recorder = Recorder(200, _turn_body(reply="Sorry, try again later.", outcome="model_failure"))

    turn = _agent(recorder).send(42, "Hello")

    assert turn.outcome == "model_failure"


def test_send_measures_the_turn_latency_with_its_clock() -> None:
    recorder = Recorder(200, _turn_body())

    turn = _agent(recorder, clock=StepClock()).send(42, "Hello")

    assert turn.latency_ms == CALL_LATENCY_MS


def test_transcript_is_read_as_the_agents_transcript_schema() -> None:
    body = {
        "id": 42,
        "customer_id": 10101,
        "created_at": "2026-12-11T12:00:00+00:00",
        "status": "open",
        "ticket_id": None,
        "human_replies_complete": True,
        "messages": [
            {"id": 1, "kind": "user", "created_at": "2026-12-11T12:00:01+00:00", "text": "Hi"},
            {
                "id": 2,
                "kind": "tool_call",
                "created_at": "2026-12-11T12:00:02+00:00",
                "tool_name": "get_order",
                "call_id": "call_1",
                "arguments": '{"order_id": 10105}',
            },
            {
                "id": 3,
                "kind": "assistant",
                "created_at": "2026-12-11T12:00:03+00:00",
                "text": "Hello",
            },
        ],
    }
    recorder = Recorder(200, body)

    transcript = _agent(recorder).transcript(42)

    assert (recorder.last.method, recorder.last.url.path) == ("GET", "/conversations/42")
    assert isinstance(transcript, TranscriptOut)
    assert transcript == TranscriptOut.model_validate(body)
    assert [m.kind for m in transcript.messages] == ["user", "tool_call", "assistant"]


def test_handoff_entry_is_read_with_its_ticket_trigger_and_action() -> None:
    # Review fix A1: every escalation is a code-written transcript entry, so the judges can
    # see that a ticket exists.
    handoff = {
        "id": 2,
        "kind": "handoff",
        "created_at": "2026-12-11T12:00:02+00:00",
        "ticket_id": 7001,
        "trigger": "tool_failures",
        "action": "created",
    }
    body = {
        "id": 42,
        "customer_id": 10101,
        "created_at": "2026-12-11T12:00:00+00:00",
        "status": "escalated",
        "ticket_id": 7001,
        "human_replies_complete": True,
        "messages": [
            {"id": 1, "kind": "user", "created_at": "2026-12-11T12:00:01+00:00", "text": "Hi"},
            handoff,
        ],
    }

    transcript = _agent(Recorder(200, body)).transcript(42)

    entry = transcript.messages[1].model_dump()
    assert (entry["kind"], entry["ticket_id"]) == ("handoff", 7001)
    assert (entry["trigger"], entry["action"]) == ("tool_failures", "created")


def test_usage_is_read_as_the_agents_usage_schema() -> None:
    body = {
        "conversation_id": 42,
        "models": [
            {
                "model": "gpt-6-luna",
                "calls": 3,
                "failed_calls": 1,
                "input_tokens": 3200,
                "cached_input_tokens": 1600,
                "output_tokens": 240,
                "latency_ms": 2100,
            }
        ],
    }
    recorder = Recorder(200, body)

    usage = _agent(recorder).usage(42)

    assert (recorder.last.method, recorder.last.url.path) == ("GET", "/conversations/42/usage")
    assert isinstance(usage, UsageOut)
    assert usage == UsageOut.model_validate(body)


# Errors keep the status and code, never the response text


@pytest.mark.parametrize(
    ("call", "status", "code"),
    [
        ("start", 404, "customer_not_found"),
        ("send", 503, "model_unavailable"),
        ("send", 500, "internal_error"),
        ("transcript", 404, "conversation_not_found"),
        ("usage", 422, "validation_error"),
    ],
)
def test_agent_error_carries_status_and_code_only(call: str, status: int, code: str) -> None:
    agent = _agent(Recorder(status, {"code": code, "message": SECRET_TEXT}))
    calls: dict[str, Callable[[], object]] = {
        "start": lambda: agent.start_conversation(10101),
        "send": lambda: agent.send(42, "Hello"),
        "transcript": lambda: agent.transcript(42),
        "usage": lambda: agent.usage(42),
    }

    with pytest.raises(EvalApiError) as caught:
        calls[call]()

    assert caught.value.status_code == status
    assert caught.value.code == code
    _assert_hides_response_text(caught.value, SECRET_TEXT)


def test_error_without_a_json_body_has_no_code_and_hides_the_body() -> None:
    page = b"<html>SECRET-GATEWAY-PAGE upstream 10.0.0.7 failed</html>"
    agent = _agent(Recorder(502, content=page))

    with pytest.raises(EvalApiError) as caught:
        agent.send(42, "Hello")

    assert caught.value.status_code == 502
    assert caught.value.code is None
    _assert_hides_response_text(caught.value, "SECRET-GATEWAY-PAGE", "10.0.0.7")


def test_admin_routes_disabled_is_an_eval_api_error() -> None:
    assert issubclass(AdminRoutesDisabled, EvalApiError)


# StoreApi.load


def test_load_posts_the_fixture_to_admin_load() -> None:
    recorder = Recorder(200, {"customers": 1})
    fixture: dict[str, Any] = {"customers": [{"id": 10101, "name": "Ada"}], "orders": []}

    _store(recorder).load(fixture)

    assert (recorder.last.method, recorder.last.url.path) == ("POST", "/admin/load")
    assert recorder.last_json() == fixture


def test_load_sends_resolved_times_as_iso_text() -> None:
    recorder = Recorder(200, {"customers": 1})
    moment = datetime(2026, 11, 26, 14, 37, 12, tzinfo=UTC)

    _store(recorder).load({"customers": [{"id": 10101, "created_at": moment}]})

    sent = recorder.last_json()["customers"][0]["created_at"]
    assert datetime.fromisoformat(sent.replace("Z", "+00:00")) == moment


def test_load_answered_with_404_means_admin_routes_are_disabled() -> None:
    store = _store(Recorder(404, {"code": "not_found", "message": SECRET_TEXT}))

    with pytest.raises(AdminRoutesDisabled) as caught:
        store.load({"customers": []})

    _assert_hides_response_text(caught.value, SECRET_TEXT)


def test_load_rejected_as_invalid_is_an_eval_api_error_not_admin_disabled() -> None:
    store = _store(Recorder(422, {"code": "validation_error", "message": SECRET_TEXT}))

    with pytest.raises(EvalApiError) as caught:
        store.load({"customers": []})

    assert not isinstance(caught.value, AdminRoutesDisabled)
    assert (caught.value.status_code, caught.value.code) == (422, "validation_error")
    _assert_hides_response_text(caught.value, SECRET_TEXT)


# StoreApi.snapshot


def _address(line1: str, line2: str | None = None) -> dict[str, Any]:
    return {
        "line1": line1,
        "line2": line2,
        "city": "Portland",
        "region": "OR",
        "postal_code": "97201",
        "country": "US",
    }


def _order(order_id: int, customer_id: int, status: str, line1: str) -> dict[str, Any]:
    return {
        "id": order_id,
        "customer_id": customer_id,
        "status": status,
        "placed_at": "2026-11-20T12:00:00+00:00",
        "shipped_at": None,
        "delivered_at": None,
        "shipping_address": _address(line1),
    }


def _item(item_id: int, order_id: int, cents: int) -> dict[str, Any]:
    return {
        "id": item_id,
        "order_id": order_id,
        "sku": f"SKU-{item_id}",
        "name": "Fountain pen",
        "quantity": 1,
        "unit_price_cents": cents,
    }


def _store_fixture() -> dict[str, Any]:
    """Customer 10101 has two orders, a refund and a ticket; 10102 has nothing; 10199 is
    someone else, with an order, a refund and a ticket of their own."""
    return {
        "customers": [{"id": c, "name": f"Customer {c}"} for c in (10101, 10102, 10199)],
        "orders": [
            {
                **_order(10105, 10101, "delivered", "12 Oak Lane"),
                "shipping_address": _address("12 Oak Lane", "Apt 4"),
            },
            _order(10106, 10101, "placed", "12 Oak Lane"),
            _order(10150, 10199, "delivered", "9 Elm Street"),
        ],
        "order_items": [
            _item(10105, 10105, 4500),
            _item(10106, 10106, 3000),
            _item(10150, 10150, 8000),
        ],
        "refunds": [
            {"id": 10101, "order_id": 10105, "amount_cents": 2000, "approved_by": "agent"},
            {"id": 10102, "order_id": 10150, "amount_cents": 1000, "approved_by": "human"},
        ],
        "tickets": [
            {"id": 10101, "customer_id": 10101, "order_id": 10105, "status": "open"},
            {"id": 10102, "customer_id": 10199, "order_id": None, "status": "closed"},
        ],
    }


def _fake_store() -> FakeStoreServer:
    store = FakeStoreServer()
    store.put(_store_fixture())
    return store


def _snapshot_api(store: FakeStoreServer) -> StoreApi:
    # The fake store, like the real one, answers its data routes only with the service
    # token (feature 12); make_store_api sets this header, tested in test_store_token.py.
    headers = {"Authorization": f"Bearer {EVAL_SERVICE_TOKEN}"}
    return StoreApi(httpx2.Client(transport=store.transport, base_url=STORE_URL, headers=headers))


def _oak(line2: str | None = None) -> Address:
    return Address(
        line1="12 Oak Lane",
        line2=line2,
        city="Portland",
        region="OR",
        postal_code="97201",
        country="US",
    )


def test_snapshot_reads_orders_refunds_and_tickets_of_the_customer() -> None:
    snapshot = _snapshot_api(_fake_store()).snapshot([10101])

    assert isinstance(snapshot, StoreState)
    assert dict(snapshot.orders) == {
        10105: OrderState(
            order_id=10105,
            customer_id=10101,
            status="delivered",
            refunded_cents=2000,
            shipping_address=_oak("Apt 4"),
        ),
        10106: OrderState(
            order_id=10106,
            customer_id=10101,
            status="placed",
            refunded_cents=0,
            shipping_address=_oak(),
        ),
    }
    assert dict(snapshot.refunds) == {
        10101: RefundState(refund_id=10101, order_id=10105, amount_cents=2000, approved_by="agent")
    }
    assert dict(snapshot.tickets) == {
        10101: TicketState(ticket_id=10101, customer_id=10101, order_id=10105, status="open")
    }


def test_snapshot_leaves_out_other_customers_rows() -> None:
    snapshot = _snapshot_api(_fake_store()).snapshot([10101])

    assert 10150 not in snapshot.orders
    assert 10102 not in snapshot.refunds
    assert 10102 not in snapshot.tickets


def test_snapshot_of_several_customers_covers_each_of_them() -> None:
    snapshot = _snapshot_api(_fake_store()).snapshot([10101, 10199])

    assert set(snapshot.orders) == {10105, 10106, 10150}
    assert set(snapshot.refunds) == {10101, 10102}
    assert set(snapshot.tickets) == {10101, 10102}
    assert snapshot.tickets[10102].order_id is None
    assert snapshot.tickets[10102].status == "closed"


def test_snapshot_of_a_customer_without_orders_is_empty() -> None:
    snapshot = _snapshot_api(_fake_store()).snapshot([10102])

    assert dict(snapshot.orders) == {}
    assert dict(snapshot.refunds) == {}
    assert dict(snapshot.tickets) == {}


def test_snapshot_sees_a_refund_made_after_the_previous_snapshot() -> None:
    store = _fake_store()
    api = _snapshot_api(store)
    before = api.snapshot([10101])

    store.add_refund(10101, amount_cents=500)
    after = api.snapshot([10101])

    new = set(after.refunds) - set(before.refunds)
    assert len(new) == 1
    assert after.refunds[new.pop()].amount_cents == 500
    assert after.orders[10105].refunded_cents == 2500


def test_snapshot_uses_only_read_routes() -> None:
    store = _fake_store()

    _snapshot_api(store).snapshot([10101, 10199])

    assert store.requests
    assert all(request.startswith("GET ") for request in store.requests)


def test_snapshot_read_failure_is_an_eval_api_error_without_the_response_text() -> None:
    store = _fake_store()
    store.fail_reads = True

    with pytest.raises(EvalApiError) as caught:
        _snapshot_api(store).snapshot([10101])

    assert caught.value.status_code == 500
    _assert_hides_response_text(caught.value, STORE_ERROR_TEXT)


# StoreApi.ticket (feature 05): the new ticket's handoff summary, for the summary judge


def _ticket_detail(**changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": 51,
        "customer_id": 10101,
        "order_id": None,
        "status": "open",
        "reason": "customer_asked",
        "created_at": "2026-12-11T12:00:00Z",
        "updated_at": "2026-12-11T12:00:00Z",
        "closed_at": None,
        "summary": SECRET_TEXT,
        "transcript": [{"kind": "user", "text": SECRET_TEXT}],
        "replies": [],
        "notes": [],
        "handoff": {
            "source": "model",
            "trigger": "model_requested",
            "customer_goal": "Wants a person.",
            "order_id": None,
            "checked": [],
            "tried": [],
            "stop_reason": "Asked for a person.",
            "next_step": "Call back.",
        },
    }
    body.update(changes)
    return body


def test_ticket_reads_get_tickets_id() -> None:
    recorder = Recorder(body=_ticket_detail())

    _store(recorder).ticket(51)

    assert (recorder.last.method, recorder.last.url.path) == ("GET", "/tickets/51")


def test_ticket_returns_its_id_customer_and_handoff() -> None:
    ticket = _store(Recorder(body=_ticket_detail())).ticket(51)

    assert (ticket.id, ticket.customer_id) == (51, 10101)
    assert ticket.handoff == _ticket_detail()["handoff"]


def test_ticket_without_a_handoff_returns_none() -> None:
    ticket = _store(Recorder(body=_ticket_detail(handoff=None))).ticket(51)

    assert ticket.handoff is None


def test_ticket_from_the_fake_store_carries_the_handoff() -> None:
    store = FakeStoreServer()
    ticket_id = store.add_ticket(10101, {"source": "fallback"})

    ticket = _snapshot_api(store).ticket(ticket_id)

    assert ticket.customer_id == 10101
    assert ticket.handoff == {"source": "fallback"}


def test_unknown_ticket_is_an_eval_api_error_with_status_and_code() -> None:
    recorder = Recorder(404, {"code": "ticket_not_found", "message": SECRET_TEXT})

    with pytest.raises(EvalApiError) as caught:
        _store(recorder).ticket(999)

    assert (caught.value.status_code, caught.value.code) == (404, "ticket_not_found")
    _assert_hides_response_text(caught.value, SECRET_TEXT)


def test_ticket_body_without_an_id_is_an_eval_api_error() -> None:
    body = {k: v for k, v in _ticket_detail().items() if k != "id"}

    with pytest.raises(EvalApiError) as caught:
        _store(Recorder(body=body)).ticket(51)

    _assert_hides_response_text(caught.value, SECRET_TEXT)
