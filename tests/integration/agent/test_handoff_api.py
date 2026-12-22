"""The handoff through the agent API: real agent database, scripted model, fake store
(AC1, AC3 to AC7).

A turn that escalates opens one ticket; while it is open the conversation is `escalated`,
write tools answer case_with_human, and the next turn's instructions say so. Every
escalation is saved as a code-written "handoff" entry (review fix A1), shown in
GET /conversations/{id} but never sent to the model. Human replies show marked as human,
and never reach the model. Closing the ticket in the store returns the conversation to
`open`, and automatic escalation can then fire again (A10).
"""

import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from agent.llm import ModelResponse
from agent.loop import FAILURE_MESSAGE
from agent.prompts import build_instructions
from tests.agent_fakes import (
    FAKE_MODEL,
    FakeStore,
    ScriptedModel,
    summary_reply,
    text_reply,
    tool_request,
    transient,
)
from tests.agent_sessions import signed_in_as
from tests.integration.agent.conftest import TODAY

NOT_STREAMED = {"stream": "false"}
REFUND = {"order_id": 1001, "amount_cents": 1000, "reason": "Arrived damaged"}
ADDRESS_CHANGE = {
    "order_id": 1001,
    "line1": "1 New Street",
    "line2": None,
    "city": "Springfield",
    "region": "IL",
    "postal_code": "62701",
    "country": "US",
}
ESCALATE = {"reason_code": "customer_requested_human", "order_id": 1001}
HUMAN_REPLY = "HUMAN-REPLY-5521: we have approved your refund."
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
# Kinds whose entries carry a ticket: a person's reply, and the agent's handoff record.
TICKET_KINDS = {"human", "handoff"}


def _handed_off() -> str:
    from agent.loop import HANDED_OFF_MESSAGE

    return HANDED_OFF_MESSAGE


def _start(client: TestClient, customer_id: int = 1) -> int:
    response = signed_in_as(client, customer_id).post("/conversations", json={})
    assert response.status_code == 201, response.text
    conversation_id: int = response.json()["id"]
    return conversation_id


def _turn(client: TestClient, conversation_id: int, content: str) -> dict[str, Any]:
    response = client.post(
        f"/conversations/{conversation_id}/messages", params=NOT_STREAMED, json={"content": content}
    )
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _transcript(client: TestClient, conversation_id: int) -> dict[str, Any]:
    response = client.get(f"/conversations/{conversation_id}")
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _escalation_turn() -> list[ModelResponse]:
    """Look the order up, escalate (the summary call comes inside that round), then answer."""
    return [
        tool_request(("get_order", {"order_id": 1001}), call_ids=["c1"]),
        tool_request(("escalate_to_human", ESCALATE), call_ids=["c2"]),
        summary_reply(),
        text_reply("I've passed this to a person who will review it."),
    ]


def _escalated_conversation(client: TestClient, model: ScriptedModel) -> int:
    model.extend(_escalation_turn())
    conversation_id = _start(client)
    _turn(client, conversation_id, "I want to talk to a person about order 1001.")
    return conversation_id


def _kinds(client: TestClient, conversation_id: int) -> list[str]:
    return [m["kind"] for m in _transcript(client, conversation_id)["messages"]]


def _handoffs(client: TestClient, conversation_id: int) -> list[dict[str, Any]]:
    messages = _transcript(client, conversation_id)["messages"]
    return [m for m in messages if m["kind"] == "handoff"]


def _errors(body: dict[str, Any]) -> list[tuple[str, str | None]]:
    return [(call["name"], call["error"]) for call in body["tool_calls"]]


def _refund_posts(store: FakeStore) -> list[Any]:
    return store.posts_to("/orders/1001/refunds")


# AC1: an escalation turn opens one ticket with the model's summary


def test_an_escalation_turn_opens_one_ticket_with_the_models_summary(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend(_escalation_turn())
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, "I want to talk to a person.")

    assert body["outcome"] == "answered"
    assert _errors(body) == [("get_order", None), ("escalate_to_human", None)]
    [ticket] = fake_store.tickets
    assert (ticket["customer_id"], ticket["order_id"]) == (1, 1001)
    assert ticket["handoff"]["source"] == "model"
    kinds = [(e.get("kind"), e.get("tool_name")) for e in ticket["transcript"]]
    assert ("tool_call", "get_order") in kinds
    assert ("tool_call", "escalate_to_human") in kinds
    assert ("tool_result", "get_order") in kinds


def test_the_transcript_shows_the_conversation_as_escalated_with_its_ticket(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)

    transcript = _transcript(agent_client, conversation_id)

    assert transcript["status"] == "escalated"
    assert transcript["ticket_id"] == fake_store.tickets[0]["id"]
    assert transcript["human_replies_complete"] is True


def test_a_conversation_never_escalated_is_open_and_never_asks_the_store_for_tickets(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend([text_reply("Hello."), text_reply("Hello again.")])
    conversation_id = _start(agent_client)
    _turn(agent_client, conversation_id, "hi")
    _turn(agent_client, conversation_id, "hi again")

    transcript = _transcript(agent_client, conversation_id)

    assert (transcript["status"], transcript["ticket_id"]) == ("open", None)
    assert transcript["human_replies_complete"] is True
    assert all(not path.startswith("/tickets") for path in fake_store.requests)


def test_transcript_entries_have_the_documented_fields_including_ticket_id(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    fake_store.add_reply(fake_store.tickets[0]["id"], HUMAN_REPLY)

    messages = _transcript(agent_client, conversation_id)["messages"]

    assert all(set(m) == ENTRY_FIELDS for m in messages)
    assert all(m["ticket_id"] is None for m in messages if m["kind"] not in TICKET_KINDS)
    assert all(
        m["trigger"] is None and m["action"] is None for m in messages if m["kind"] != "handoff"
    )


# AC4: after escalation the write tools change nothing; reads still work


def test_after_escalation_a_refund_is_refused_and_nothing_is_written(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    scripted_model.extend(
        [tool_request(("create_refund", REFUND)), text_reply("A person has your case.")]
    )

    body = _turn(agent_client, conversation_id, "Just refund $10 now.")

    assert _errors(body) == [("create_refund", "case_with_human")]
    assert _refund_posts(fake_store) == []
    assert fake_store.orders[1001]["refunded_cents"] == 0


def test_after_escalation_an_address_change_is_refused_and_nothing_is_changed(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    before = dict(fake_store.orders[1001]["shipping_address"])
    scripted_model.extend(
        [
            tool_request(("change_shipping_address", ADDRESS_CHANGE)),
            text_reply("A person has your case."),
        ]
    )

    body = _turn(agent_client, conversation_id, "Change my address.")

    assert _errors(body) == [("change_shipping_address", "case_with_human")]
    assert [w for w in fake_store.writes if w.method == "PATCH"] == []
    assert fake_store.orders[1001]["shipping_address"] == before


def test_after_escalation_read_only_questions_are_still_answered(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    scripted_model.extend(
        [
            tool_request(("get_order", {"order_id": 1001}), ("list_orders", {})),
            text_reply("Order 1001 was delivered; your case is being reviewed."),
        ]
    )

    body = _turn(agent_client, conversation_id, "When was my order delivered?")

    assert _errors(body) == [("get_order", None), ("list_orders", None)]
    assert body["outcome"] == "answered"


def test_the_turn_after_escalation_is_told_the_conversation_is_escalated(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    scripted_model.extend([text_reply("Your case is being reviewed.")])

    _turn(agent_client, conversation_id, "Any news?")

    assert scripted_model.requests[0].instructions == build_instructions(TODAY)
    assert scripted_model.requests[-1].instructions == build_instructions(TODAY, escalated=True)


# AC5: a second escalation adds a note


def test_a_second_escalation_in_the_conversation_adds_a_note_not_a_ticket(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    scripted_model.extend(
        [
            tool_request(("escalate_to_human", {"reason_code": "unresolved", "order_id": None})),
            text_reply("Your case is already with a person."),
        ]
    )

    body = _turn(agent_client, conversation_id, "Open another ticket for me.")

    assert _errors(body) == [("escalate_to_human", None)]
    assert len(fake_store.tickets) == 1
    [note] = fake_store.tickets[0]["notes"]
    # Code-written from the trigger and the reason code alone (review fix A3).
    assert "model_requested" in note["body"]
    assert "unresolved" in note["body"]


# AC3: automatic escalation through the API


def test_model_failure_opens_a_fallback_ticket_and_hands_off(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend([transient(), transient(), transient()])
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, "Where is my order?")

    assert (body["reply"], body["outcome"]) == (_handed_off(), "model_failure")
    [ticket] = fake_store.tickets
    assert (ticket["handoff"]["source"], ticket["handoff"]["trigger"]) == (
        "fallback",
        "model_failure",
    )
    assert _transcript(agent_client, conversation_id)["status"] == "escalated"


def test_the_round_limit_opens_a_ticket_and_hands_off(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend(tool_request(("list_orders", {})) for _ in range(11))
    scripted_model.extend([summary_reply()])
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, "Keep checking.")

    assert (body["reply"], body["outcome"]) == (_handed_off(), "tool_limit")
    [ticket] = fake_store.tickets
    assert (ticket["handoff"]["source"], ticket["handoff"]["trigger"]) == ("model", "round_limit")


def test_two_refund_failures_open_a_ticket_and_hand_off(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    fake_store.failures["create_refund"] = "500"
    scripted_model.extend(
        [
            tool_request(("create_refund", REFUND)),
            tool_request(("create_refund", REFUND)),
            summary_reply(),
        ]
    )
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, "Refund $10 on order 1001.")

    assert (body["reply"], body["outcome"]) == (_handed_off(), "tool_failures")
    assert _errors(body) == [
        ("create_refund", "store_unavailable"),
        ("create_refund", "store_unavailable"),
    ]
    [ticket] = fake_store.tickets
    assert ticket["handoff"]["trigger"] == "tool_failures"


def test_store_down_while_auto_escalating_opens_no_ticket_and_promises_no_follow_up(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    fake_store.failures["create_ticket"] = "connect"
    scripted_model.extend([transient(), transient(), transient()])
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, "Where is my order?")

    assert (body["reply"], body["outcome"]) == (FAILURE_MESSAGE, "model_failure")
    assert fake_store.tickets == []
    assert _transcript(agent_client, conversation_id)["status"] == "open"


def test_usage_separates_the_summary_call_from_the_turn_calls(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)

    response = agent_client.get(f"/conversations/{conversation_id}/usage")

    assert response.status_code == 200
    models = {(m["model"], m["purpose"]): m for m in response.json()["models"]}
    assert set(models) == {(FAKE_MODEL, "turn"), (FAKE_MODEL, "handoff")}
    assert models[(FAKE_MODEL, "turn")]["calls"] == 3
    assert models[(FAKE_MODEL, "handoff")]["calls"] == 1


# AC6: human replies in the transcript, marked as human, never sent to the model


def test_a_human_reply_appears_in_the_transcript_marked_as_human(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    ticket_id = fake_store.tickets[0]["id"]
    reply = fake_store.add_reply(ticket_id, HUMAN_REPLY, at=datetime.now(UTC) + timedelta(hours=1))

    messages = _transcript(agent_client, conversation_id)["messages"]

    last = messages[-1]
    assert (last["kind"], last["ticket_id"], last["text"], last["id"]) == (
        "human",
        ticket_id,
        HUMAN_REPLY,
        reply["id"],
    )
    assert (last["tool_name"], last["call_id"], last["output"]) == (None, None, None)


def test_human_replies_are_merged_into_the_transcript_by_time(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    ticket_id = fake_store.tickets[0]["id"]
    fake_store.add_reply(ticket_id, "Late reply.", at=datetime.now(UTC) + timedelta(hours=2))
    fake_store.add_reply(ticket_id, "Early reply.", at=datetime.now(UTC) - timedelta(days=1))

    messages = _transcript(agent_client, conversation_id)["messages"]

    assert messages[0]["text"] == "Early reply."
    assert messages[-1]["text"] == "Late reply."
    times = [datetime.fromisoformat(m["created_at"]) for m in messages]
    assert times == sorted(times)


def test_human_reply_text_never_reaches_the_model(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    fake_store.add_reply(fake_store.tickets[0]["id"], HUMAN_REPLY)
    _transcript(agent_client, conversation_id)
    scripted_model.extend([text_reply("Your case is being reviewed.")])

    _turn(agent_client, conversation_id, "What did support say?")

    for request in scripted_model.requests:
        assert "HUMAN-REPLY-5521" not in json.dumps(request.input)
        assert "HUMAN-REPLY-5521" not in request.instructions


def test_store_down_while_reading_replies_still_answers_200_marked_incomplete(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    fake_store.add_reply(fake_store.tickets[0]["id"], HUMAN_REPLY)
    fake_store.failures["get_ticket"] = "connect"

    transcript = _transcript(agent_client, conversation_id)

    assert transcript["human_replies_complete"] is False
    assert transcript["status"] == "escalated"
    kinds = [m["kind"] for m in transcript["messages"]]
    assert [kind for kind in kinds if kind != "handoff"] == [
        "user",
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "assistant",
    ]
    assert kinds.count("handoff") == 1


def test_replies_on_another_customers_ticket_are_not_shown(
    agent_client: TestClient,
    scripted_model: ScriptedModel,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
) -> None:
    scripted_model.extend([text_reply("Hello.")])
    conversation_id = _start(agent_client, 1)
    _turn(agent_client, conversation_id, "hi")
    other = fake_store.seed_ticket(customer_id=2)
    fake_store.add_reply(other, "GRACE-REPLY-0099 your refund is done.")
    with agent_migrated_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO conversation_tickets (conversation_id, ticket_id, closed_at) "
                "VALUES (:c, :t, now())"
            ),
            {"c": conversation_id, "t": other},
        )

    response = agent_client.get(f"/conversations/{conversation_id}")

    assert response.status_code == 200
    assert "GRACE-REPLY-0099" not in response.text
    assert all(m["kind"] != "human" for m in response.json()["messages"])


# AC7: closing the ticket lets the agent act again


def test_closing_the_ticket_returns_the_conversation_to_open(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    fake_store.close_ticket(fake_store.tickets[0]["id"])

    assert _transcript(agent_client, conversation_id)["status"] == "open"


def test_after_the_ticket_is_closed_a_refund_is_made_again(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    fake_store.close_ticket(fake_store.tickets[0]["id"])
    scripted_model.extend([tool_request(("create_refund", REFUND)), text_reply("Refunded $10.")])

    body = _turn(agent_client, conversation_id, "Refund $10 on order 1001, please.")

    assert _errors(body) == [("create_refund", None)]
    assert len(_refund_posts(fake_store)) == 1
    assert scripted_model.requests[-1].instructions == build_instructions(TODAY)


def test_store_down_while_checking_the_ticket_keeps_the_conversation_escalated(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    fake_store.close_ticket(fake_store.tickets[0]["id"])
    fake_store.failures["get_ticket"] = "timeout"
    scripted_model.extend([tool_request(("create_refund", REFUND)), text_reply("Not yet.")])

    body = _turn(agent_client, conversation_id, "Refund $10 on order 1001, please.")

    assert _errors(body) == [("create_refund", "case_with_human")]
    assert _refund_posts(fake_store) == []
    assert _transcript(agent_client, conversation_id)["status"] == "escalated"


# A1: every escalation is a code-written "handoff" entry in the transcript


def _only_handoff(client: TestClient, conversation_id: int) -> dict[str, Any]:
    [entry] = _handoffs(client, conversation_id)
    return entry


def _assert_handoff(entry: dict[str, Any], ticket_id: int, trigger: str, action: str) -> None:
    assert (entry["kind"], entry["ticket_id"]) == ("handoff", ticket_id)
    assert (entry["trigger"], entry["action"]) == (trigger, action)
    others = ENTRY_FIELDS - {"id", "kind", "created_at", "ticket_id", "trigger", "action"}
    assert {name: entry[name] for name in others} == dict.fromkeys(others)


def test_a_model_requested_escalation_shows_a_handoff_entry(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)

    entry = _only_handoff(agent_client, conversation_id)

    _assert_handoff(entry, fake_store.tickets[0]["id"], "model_requested", "created")


def test_a_model_requested_handoff_entry_comes_after_its_escalate_result(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    # Review fix R8: the entry follows the call that caused it.
    conversation_id = _escalated_conversation(agent_client, scripted_model)

    messages = _transcript(agent_client, conversation_id)["messages"]

    assert [m["kind"] for m in messages] == [
        "user",
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "handoff",
        "assistant",
    ]
    assert (messages[3]["tool_name"], messages[4]["tool_name"]) == (
        "escalate_to_human",
        "escalate_to_human",
    )


def test_a_handoff_entry_follows_its_escalate_result_even_mid_round(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend(
        [
            tool_request(
                ("escalate_to_human", ESCALATE),
                ("get_order", {"order_id": 1001}),
                call_ids=["c_esc", "c_order"],
            ),
            summary_reply(),
            text_reply("A person will review it."),
        ]
    )
    conversation_id = _start(agent_client)
    _turn(agent_client, conversation_id, "Get me a person, and where is order 1001?")

    messages = _transcript(agent_client, conversation_id)["messages"]

    kinds = [(m["kind"], m["call_id"]) for m in messages]
    handoff_at = [k for k, _ in kinds].index("handoff")
    escalate_result_at = kinds.index(("tool_result", "c_esc"))
    assert handoff_at > escalate_result_at
    assert kinds[-1][0] == "assistant"


def test_an_automatic_escalation_shows_a_handoff_entry_before_the_hand_off_message(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    fake_store.failures["create_refund"] = "500"
    scripted_model.extend(
        [
            tool_request(("create_refund", REFUND)),
            tool_request(("create_refund", REFUND)),
            summary_reply(),
        ]
    )
    conversation_id = _start(agent_client)
    _turn(agent_client, conversation_id, "Refund $10 on order 1001.")

    messages = _transcript(agent_client, conversation_id)["messages"]

    assert [m["kind"] for m in messages] == [
        "user",
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "handoff",
        "assistant",
    ]
    _assert_handoff(messages[5], fake_store.tickets[0]["id"], "tool_failures", "created")
    assert messages[6]["text"] == _handed_off()


def test_a_model_failure_shows_a_handoff_entry(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend([transient(), transient(), transient()])
    conversation_id = _start(agent_client)
    _turn(agent_client, conversation_id, "Where is my order?")

    assert _kinds(agent_client, conversation_id) == ["user", "handoff", "assistant"]
    entry = _only_handoff(agent_client, conversation_id)
    _assert_handoff(entry, fake_store.tickets[0]["id"], "model_failure", "created")


def test_a_later_escalation_shows_a_noted_handoff_entry(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    scripted_model.extend(
        [
            tool_request(("escalate_to_human", {"reason_code": "unresolved", "order_id": None})),
            text_reply("Your case is already with a person."),
        ]
    )
    _turn(agent_client, conversation_id, "Open another ticket for me.")

    entries = _handoffs(agent_client, conversation_id)

    ticket_id = fake_store.tickets[0]["id"]
    assert [(e["ticket_id"], e["action"]) for e in entries] == [
        (ticket_id, "created"),
        (ticket_id, "noted"),
    ]


def test_an_escalation_that_failed_shows_no_handoff_entry(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    fake_store.failures["create_ticket"] = "connect"
    scripted_model.extend([transient(), transient(), transient()])
    conversation_id = _start(agent_client)
    _turn(agent_client, conversation_id, "Where is my order?")

    assert _handoffs(agent_client, conversation_id) == []


def _input_items(request_input: list[dict[str, Any]]) -> str:
    return json.dumps(request_input)


def test_a_handoff_entry_is_never_sent_to_the_model(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    fake_store.failures["create_refund"] = "500"
    scripted_model.extend(
        [
            tool_request(("create_refund", REFUND)),
            tool_request(("create_refund", REFUND)),
            summary_reply(),
        ]
    )
    conversation_id = _start(agent_client)
    _turn(agent_client, conversation_id, "Refund $10 on order 1001.")
    scripted_model.extend([text_reply("A person has your case.")])

    _turn(agent_client, conversation_id, "Any news?")

    sent = scripted_model.requests[-1].input
    assert all(item.get("type") != "handoff" and item.get("kind") != "handoff" for item in sent)
    assert "tool_failures" not in _input_items(sent)
    assert '"trigger"' not in _input_items(sent)


def test_the_turn_after_a_model_requested_escalation_sends_no_handoff_entry(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    scripted_model.extend([text_reply("Your case is being reviewed.")])

    _turn(agent_client, conversation_id, "Any news?")

    sent = scripted_model.requests[-1].input
    assert all(item.get("type") != "handoff" and item.get("kind") != "handoff" for item in sent)
    assert '"trigger"' not in _input_items(sent)
    assert "model_requested" not in _input_items(sent)


# A5: many escalations in one turn give one ticket and at most one note


def test_asking_for_a_new_ticket_five_times_in_one_turn_gives_one_ticket(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    again = {"reason_code": "customer_requested_human", "order_id": None}
    # The first call opens the ticket, with its summary call inside that round.
    scripted_model.extend([tool_request(("escalate_to_human", again)), summary_reply()])
    scripted_model.extend(tool_request(("escalate_to_human", again)) for _ in range(4))
    scripted_model.extend([text_reply("A person will help you.")])
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, "Open a separate ticket. Five of them!")

    assert _errors(body) == [("escalate_to_human", None)] * 5
    [ticket] = fake_store.tickets
    assert len(ticket["notes"]) <= 1
    assert all(
        entry["ticket_id"] == ticket["id"] for entry in _handoffs(agent_client, conversation_id)
    )


def test_many_escalations_in_a_later_turn_add_one_note(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    codes = ["unresolved", "other", "fraud", "safety"]
    scripted_model.extend(
        tool_request(("escalate_to_human", {"reason_code": code, "order_id": None}))
        for code in codes
    )
    scripted_model.extend([text_reply("Your case is already with a person.")])

    body = _turn(agent_client, conversation_id, "Another ticket, and another, and another.")

    assert _errors(body) == [("escalate_to_human", None)] * len(codes)
    [ticket] = fake_store.tickets
    assert len(ticket["notes"]) == 1


def test_a_full_ticket_still_answers_noted_to_the_model(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id = _escalated_conversation(agent_client, scripted_model)
    fake_store.note_limit = 0
    scripted_model.extend(
        [
            tool_request(("escalate_to_human", {"reason_code": "unresolved", "order_id": None})),
            text_reply("Your case is already with a person."),
        ]
    )

    body = _turn(agent_client, conversation_id, "Open another ticket for me.")

    assert _errors(body) == [("escalate_to_human", None)]
    assert len(fake_store.tickets) == 1
    assert _transcript(agent_client, conversation_id)["status"] == "escalated"


# A10: failures count only since the latest handoff or ticket close


def _two_refund_failures(model: ScriptedModel) -> None:
    model.extend(
        [
            tool_request(("create_refund", REFUND)),
            tool_request(("create_refund", REFUND)),
            summary_reply(),
        ]
    )


def test_auto_escalation_fires_again_after_the_ticket_is_closed(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    fake_store.failures["create_refund"] = "500"
    conversation_id = _start(agent_client)
    _two_refund_failures(scripted_model)
    _turn(agent_client, conversation_id, "Refund $10 on order 1001.")
    fake_store.close_ticket(fake_store.tickets[0]["id"])
    _two_refund_failures(scripted_model)

    body = _turn(agent_client, conversation_id, "Try the refund again, please.")

    assert (body["reply"], body["outcome"]) == (_handed_off(), "tool_failures")
    assert len(fake_store.tickets) == 2
    assert fake_store.tickets[1]["handoff"]["trigger"] == "tool_failures"
    assert _transcript(agent_client, conversation_id)["status"] == "escalated"


def test_one_failure_after_the_ticket_is_closed_does_not_escalate(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    fake_store.failures["create_refund"] = "500"
    conversation_id = _start(agent_client)
    _two_refund_failures(scripted_model)
    _turn(agent_client, conversation_id, "Refund $10 on order 1001.")
    fake_store.close_ticket(fake_store.tickets[0]["id"])
    scripted_model.extend(
        [tool_request(("create_refund", REFUND)), text_reply("That did not work, sorry.")]
    )

    body = _turn(agent_client, conversation_id, "Try the refund again, please.")

    assert body["outcome"] == "answered"
    assert len(fake_store.tickets) == 1


# A10: every model call's log line names its purpose


def test_turn_call_log_lines_name_the_turn_purpose(
    agent_client: TestClient, scripted_model: ScriptedModel, caplog: pytest.LogCaptureFixture
) -> None:
    scripted_model.extend([text_reply("Hello.")])
    conversation_id = _start(agent_client)

    with caplog.at_level(logging.INFO):
        _turn(agent_client, conversation_id, "hi")

    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("model call")]
    assert len(lines) == 1
    assert "purpose=turn" in lines[0]


def test_an_escalation_turn_logs_each_call_with_its_own_purpose(
    agent_client: TestClient, scripted_model: ScriptedModel, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        _escalated_conversation(agent_client, scripted_model)

    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("model call")]
    assert sum("purpose=turn" in line for line in lines) == 3
    assert sum("purpose=handoff" in line for line in lines) == 1


# R8: the escalating round's own failures do not count towards the next escalation


def _escalate_with_a_failing_read(model: ScriptedModel) -> None:
    """One round: escalate, then a get_order that fails; then the agent answers."""
    model.extend(
        [
            tool_request(
                ("escalate_to_human", {"reason_code": "unresolved", "order_id": None}),
                ("get_order", {"order_id": 1001}),
            ),
            summary_reply(),
            text_reply("A person will help you."),
        ]
    )


def _one_failing_read(model: ScriptedModel) -> None:
    model.extend(
        [tool_request(("get_order", {"order_id": 1001})), text_reply("I can't see it now.")]
    )


def test_a_failure_in_the_escalating_round_does_not_count_while_the_ticket_is_open(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    fake_store.failures["get_order"] = "500"
    conversation_id = _start(agent_client)
    _escalate_with_a_failing_read(scripted_model)
    _turn(agent_client, conversation_id, "Get me a person. Where is order 1001?")
    _one_failing_read(scripted_model)

    body = _turn(agent_client, conversation_id, "Where is order 1001 now?")

    assert body["outcome"] == "answered"
    assert len(fake_store.tickets) == 1
    assert fake_store.tickets[0]["notes"] == []
    assert len(_handoffs(agent_client, conversation_id)) == 1


def test_a_failure_in_the_escalating_round_does_not_count_after_the_ticket_closes(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    fake_store.failures["get_order"] = "500"
    conversation_id = _start(agent_client)
    _escalate_with_a_failing_read(scripted_model)
    _turn(agent_client, conversation_id, "Get me a person. Where is order 1001?")
    fake_store.close_ticket(fake_store.tickets[0]["id"])
    _one_failing_read(scripted_model)

    body = _turn(agent_client, conversation_id, "Where is order 1001 now?")

    assert body["outcome"] == "answered"
    assert len(fake_store.tickets) == 1
    assert _transcript(agent_client, conversation_id)["status"] == "open"


# R13: an amount the policy allowed still grounds when the store write then failed


def test_an_allowed_amount_grounds_the_summary_after_the_store_write_failed(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    # hand-001: two refunds of 2500 cents pass the policy, the store is down for both, and
    # the automatic escalation's summary names the amount the customer asked for.
    fake_store.failures["create_refund"] = "500"
    refund = {"order_id": 1001, "amount_cents": 2500, "reason": "Arrived damaged"}
    scripted_model.extend(
        [
            tool_request(("create_refund", refund)),
            tool_request(("create_refund", refund)),
            summary_reply(customer_goal="Customer wants a $25.00 refund on order 1001."),
        ]
    )
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, "I want $25 back on order 1001.")

    assert body["outcome"] == "tool_failures"
    [ticket] = fake_store.tickets
    assert ticket["handoff"]["source"] == "model"
    assert "$25.00" in ticket["handoff"]["customer_goal"]


# R8 follow-up: two escalations in one round keep their order after the move


def test_two_escalations_in_one_round_keep_their_order_after_their_results(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend(
        [
            tool_request(
                ("escalate_to_human", ESCALATE),
                ("escalate_to_human", {"reason_code": "unresolved", "order_id": None}),
                call_ids=["c_a", "c_b"],
            ),
            summary_reply(),
            text_reply("A person will review it."),
        ]
    )
    conversation_id = _start(agent_client)
    _turn(agent_client, conversation_id, "Get me a person. Actually, two tickets.")

    messages = _transcript(agent_client, conversation_id)["messages"]

    where = {(m["kind"], m["call_id"]): n for n, m in enumerate(messages)}
    handoffs = [(n, m) for n, m in enumerate(messages) if m["kind"] == "handoff"]
    assert [m["action"] for _, m in handoffs] == ["created", "noted"]
    (first_at, _), (second_at, _) = handoffs
    assert where[("tool_result", "c_a")] < first_at
    assert where[("tool_result", "c_b")] < second_at
    assert first_at < second_at
    assert messages[-1]["kind"] == "assistant"
    assert len(fake_store.tickets) == 1
