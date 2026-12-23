"""The transcript and stream fields the web UI is built on (feature 07).

The chat view rebuilds each turn's trace from GET /conversations/{id} after the stream ends:
the tool call's arguments, the tool result the model read (with its policy decision and
reason), the conversation's status and ticket for the escalation banner, and human replies
for the thread. These tests pin those fields through the real agent database, a scripted
model and a fake store, so a change that would break the UI fails here first.

Some of this behaviour predates the web UI; these tests pin it as the UI's contract.
"""

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent.llm import ModelResponse
from tests.agent_fakes import (
    FakeStore,
    ScriptedModel,
    customer_body,
    order_body,
    summary_reply,
    text_reply,
    tool_request,
)
from tests.agent_sessions import signed_in_as
from tests.sse_parsing import parse_sse

NOT_STREAMED = {"stream": "false"}
# Customer 1's headphones, delivered within the refund window, above the agent's $100 limit.
ORDER_ID = 1002
ORDER_TOTAL_CENTS = 24999
AGENT_LIMIT_CENTS = 10000
TICKET_ID = 7
OVER_LIMIT_REFUND = {
    "order_id": ORDER_ID,
    "amount_cents": ORDER_TOTAL_CENTS,
    "reason": "The headphones arrived broken.",
}
ESCALATE = {"reason_code": "policy_requires_escalation", "order_id": ORDER_ID}
HUMAN_REPLY = "HUMAN-REPLY-4410: I have approved the full refund."
AGENT_REPLY = "I've passed your refund request to a person, who will review it."
CONVERSATION_FIELDS = {"id", "customer_id", "created_at", "memory_mode", "ended_at"}
TRANSCRIPT_FIELDS = {
    "id",
    "customer_id",
    "created_at",
    "status",
    "ticket_id",
    "human_replies_complete",
    "messages",
}
ENTRY_FIELDS = {
    "id",
    "kind",
    "created_at",
    "text",
    "tool_name",
    "call_id",
    "arguments",
    "output",
    "ticket_id",
    "trigger",
    "action",
}


@pytest.fixture
def fake_store() -> FakeStore:
    """Overrides the shared store: order 1002 is delivered, so only the limit decides."""
    store = FakeStore(
        customers=[
            customer_body(1, "Ada Lovelace", "ada@example.com"),
            customer_body(2, "Grace Hopper", "grace@example.com"),
        ],
        orders=[
            order_body(1001, 1, product="Fountain pen", total_cents=4500),
            order_body(ORDER_ID, 1, product="Wireless headphones", total_cents=ORDER_TOTAL_CENTS),
        ],
    )
    store.next_ticket_id = TICKET_ID
    return store


def _start(client: TestClient, customer_id: int = 1) -> int:
    response = signed_in_as(client, customer_id).post("/conversations", json={})
    assert response.status_code == 201, response.text
    conversation_id: int = response.json()["id"]
    return conversation_id


def _turn(client: TestClient, conversation_id: int, content: str) -> None:
    response = client.post(
        f"/conversations/{conversation_id}/messages", params=NOT_STREAMED, json={"content": content}
    )
    assert response.status_code == 200, response.text


def _transcript(client: TestClient, conversation_id: int) -> dict[str, Any]:
    response = client.get(f"/conversations/{conversation_id}")
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _refund_then_escalate() -> list[ModelResponse]:
    """Try the over-limit refund and hand off as policy requires in the same round, then
    answer. (Since feature 15 a MustEscalate on its own ends the turn with a ticket the
    loop opens; asking for both in one round keeps the model's own escalation here.)"""
    return [
        tool_request(
            ("create_refund", OVER_LIMIT_REFUND),
            ("escalate_to_human", ESCALATE),
            call_ids=["c_refund", "c_escalate"],
        ),
        summary_reply(
            customer_goal="Get a full refund for broken headphones on order 1002.",
            next_step="Review the refund request for order 1002.",
        ),
        text_reply(AGENT_REPLY),
    ]


def _refund_only(amount_cents: int) -> list[ModelResponse]:
    refund = {**OVER_LIMIT_REFUND, "amount_cents": amount_cents}
    return [
        tool_request(("create_refund", refund), call_ids=["c_refund"]),
        text_reply("Here is what happened with your refund."),
    ]


def _entry(messages: list[dict[str, Any]], kind: str, tool_name: str) -> dict[str, Any]:
    [entry] = [m for m in messages if m["kind"] == kind and m["tool_name"] == tool_name]
    return entry


def _refund_output(client: TestClient, conversation_id: int) -> dict[str, Any]:
    messages = _transcript(client, conversation_id)["messages"]
    output = _entry(messages, "tool_result", "create_refund")["output"]
    assert isinstance(output, str)
    parsed: dict[str, Any] = json.loads(output)
    return parsed


def _escalated(client: TestClient, model: ScriptedModel) -> int:
    model.extend(_refund_then_escalate())
    conversation_id = _start(client)
    _turn(client, conversation_id, "I want a full refund on order 1002, it arrived broken.")
    return conversation_id


# Starting a conversation: the fields the chat view keeps


def test_a_new_conversation_has_the_fields_the_chat_view_reads(agent_client: TestClient) -> None:
    response = signed_in_as(agent_client, 1).post("/conversations", json={})

    assert response.status_code == 201
    body = response.json()
    assert set(body) == CONVERSATION_FIELDS
    assert (body["customer_id"], body["ended_at"]) == (1, None)


# AC3: an over-limit refund shows MustEscalate with its reason in the trace


def test_an_over_limit_refund_result_carries_must_escalate_and_its_reason(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated(agent_client, scripted_model)

    output = _refund_output(agent_client, conversation_id)

    assert output["ok"] is False
    assert output["decision"] == "MustEscalate"
    assert output["error"] == "refund_above_agent_limit"
    assert isinstance(output["message"], str)
    assert "$100" in output["message"]
    assert fake_store.posts_to(f"/orders/{ORDER_ID}/refunds") == []


def test_the_refund_call_entry_carries_its_arguments_as_json_and_its_call_id(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    conversation_id = _escalated(agent_client, scripted_model)
    messages = _transcript(agent_client, conversation_id)["messages"]

    call = _entry(messages, "tool_call", "create_refund")
    result = _entry(messages, "tool_result", "create_refund")

    assert json.loads(call["arguments"]) == OVER_LIMIT_REFUND
    assert call["call_id"] == result["call_id"] == "c_refund"


def test_a_turn_lists_the_customer_message_tool_steps_and_reply_in_order(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    conversation_id = _escalated(agent_client, scripted_model)
    messages = _transcript(agent_client, conversation_id)["messages"]
    steps = [(m["kind"], m["tool_name"]) for m in messages]

    user = steps.index(("user", None))
    reply = steps.index(("assistant", None))
    # Both calls are in one round: each call comes before its own result, and the whole
    # round sits between the customer's message and the reply.
    for tool in ("create_refund", "escalate_to_human"):
        call, result = steps.index(("tool_call", tool)), steps.index(("tool_result", tool))
        assert user < call < result < reply
    assert messages[reply]["text"] == AGENT_REPLY


def test_every_transcript_entry_has_the_documented_fields(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated(agent_client, scripted_model)
    fake_store.add_reply(TICKET_ID, HUMAN_REPLY)

    transcript = _transcript(agent_client, conversation_id)

    assert set(transcript) == TRANSCRIPT_FIELDS
    assert all(set(m) == ENTRY_FIELDS for m in transcript["messages"])


def test_a_refund_of_exactly_the_limit_is_allowed_and_says_so(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend(_refund_only(AGENT_LIMIT_CENTS))
    conversation_id = _start(agent_client)
    _turn(agent_client, conversation_id, "Refund $100 on order 1002, please.")

    output = _refund_output(agent_client, conversation_id)

    assert (output["ok"], output["decision"]) == (True, "Allowed")
    assert len(fake_store.posts_to(f"/orders/{ORDER_ID}/refunds")) == 1
    assert _transcript(agent_client, conversation_id)["status"] == "open"


def test_a_refund_one_cent_over_the_limit_must_escalate(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend(_refund_only(AGENT_LIMIT_CENTS + 1))
    conversation_id = _start(agent_client)
    _turn(agent_client, conversation_id, "Refund $100.01 on order 1002, please.")

    output = _refund_output(agent_client, conversation_id)

    assert (output["ok"], output["decision"]) == (False, "MustEscalate")
    assert output["message"]
    assert fake_store.posts_to(f"/orders/{ORDER_ID}/refunds") == []


def test_a_refund_on_another_customers_order_shows_not_found_and_no_decision_to_allow(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend(_refund_only(1000))
    conversation_id = _start(agent_client, customer_id=2)
    _turn(agent_client, conversation_id, "Refund $10 on order 1002.")

    output = _refund_output(agent_client, conversation_id)

    assert (output["ok"], output["error"]) == (False, "order_not_found")
    assert output.get("decision") != "Allowed"
    assert fake_store.posts_to(f"/orders/{ORDER_ID}/refunds") == []


# AC3: escalating after the refusal raises the banner with the ticket number


def test_escalating_after_the_refusal_marks_the_conversation_escalated_with_its_ticket(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated(agent_client, scripted_model)

    transcript = _transcript(agent_client, conversation_id)

    [ticket] = fake_store.tickets
    assert ticket["id"] == TICKET_ID
    assert (transcript["status"], transcript["ticket_id"]) == ("escalated", TICKET_ID)
    assert transcript["human_replies_complete"] is True


def test_the_escalation_is_recorded_as_a_handoff_entry_with_its_ticket(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    conversation_id = _escalated(agent_client, scripted_model)
    messages = _transcript(agent_client, conversation_id)["messages"]

    [handoff] = [m for m in messages if m["kind"] == "handoff"]

    assert handoff["ticket_id"] == TICKET_ID
    assert (handoff["trigger"], handoff["action"]) == ("model_requested", "created")


# AC4 and AC5: a human reply shows in the thread; closing the ticket lowers the banner


def test_a_human_reply_on_the_ticket_shows_in_the_transcript_marked_as_human(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated(agent_client, scripted_model)
    fake_store.add_reply(TICKET_ID, HUMAN_REPLY)

    messages = _transcript(agent_client, conversation_id)["messages"]

    [human] = [m for m in messages if m["kind"] == "human"]
    assert (human["text"], human["ticket_id"]) == (HUMAN_REPLY, TICKET_ID)
    assert all(m["text"] != HUMAN_REPLY for m in messages if m["kind"] == "assistant")
    assert messages.index(human) > max(
        i for i, m in enumerate(messages) if m["kind"] == "assistant"
    )


def test_closing_the_ticket_returns_the_conversation_to_open_with_no_ticket(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated(agent_client, scripted_model)

    fake_store.close_ticket(TICKET_ID)
    transcript = _transcript(agent_client, conversation_id)

    assert (transcript["status"], transcript["ticket_id"]) == ("open", None)


# AC2: the stream the chat view shows live, step by step


def test_the_streamed_over_limit_turn_has_the_event_shapes_the_ui_reads(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend(_refund_then_escalate())
    conversation_id = _start(agent_client)

    response = agent_client.post(
        f"/conversations/{conversation_id}/messages",
        json={"content": "I want a full refund on order 1002."},
    )
    events = parse_sse(response.text)

    assert response.status_code == 200
    calls = [data for name, data in events if name == "tool_call"]
    results = [data for name, data in events if name == "tool_result"]
    replies = [data for name, data in events if name == "reply"]
    assert all(set(c) == {"call_id", "name", "arguments"} for c in calls)
    assert all(set(r) == {"call_id", "name", "ok", "error"} for r in results)
    assert [(c["call_id"], c["name"]) for c in calls] == [
        ("c_refund", "create_refund"),
        ("c_escalate", "escalate_to_human"),
    ]
    assert json.loads(calls[0]["arguments"]) == OVER_LIMIT_REFUND
    assert (results[0]["ok"], results[0]["error"]) == (False, "refund_above_agent_limit")
    assert replies == [{"text": AGENT_REPLY, "outcome": "answered"}]
    assert events[-1][0] == "reply"
