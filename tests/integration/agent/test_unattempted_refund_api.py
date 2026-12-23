"""An over-limit refund request the model never tried opens a ticket, through the agent API
(feature 17, AC4 and AC5).

The real agent database and service, a scripted model and the fake store. The demo turn:
"I want a full refund on order 1002, the headphones arrived broken." for customer 1's
$249.99 order delivered 12 days ago; the model looks the order up, wrongly says the refund
window has passed and answers without trying the refund. The loop opens one ticket with
the trigger and reason `policy_requires_escalation` for order 1002, the customer gets the
handed-off message, nothing is refunded, and the conversation is escalated, so the next
turn's refund answers case_with_human. Another customer's order opens nothing.
"""

from datetime import UTC, datetime
from typing import Any

from fastapi.testclient import TestClient

from tests.agent_fakes import (
    CUSTOMER_MARKER,
    FAKE_NOW,
    FakeStore,
    ScriptedModel,
    order_body,
    summary_reply,
    text_reply,
    tool_request,
)
from tests.agent_sessions import signed_in_as

NOT_STREAMED = {"stream": "false"}
POLICY = "policy_requires_escalation"
ORDER_ID = 1002
DEMO = "I want a full refund on order 1002, the headphones arrived broken."
WRONG = (
    "I'm sorry, but order 1002 was delivered more than 30 days ago, so it is outside our "
    "refund window."
)


def _policy_message() -> str:
    from agent.loop import POLICY_HANDOFF_MESSAGE

    return POLICY_HANDOFF_MESSAGE


def _deliver_the_headphones(store: FakeStore) -> None:
    """Customer 1's $249.99 order 1002, delivered 12 days before the real today: the
    agent's tool clock in these tests is the wall clock."""
    days_since_fake_now = (datetime.now(UTC) - FAKE_NOW).days
    store.orders[ORDER_ID] = order_body(
        ORDER_ID,
        1,
        product="Wireless headphones",
        total_cents=24_999,
        delivered_days_ago=days_since_fake_now + 12,
    )


def _summary() -> Any:
    return summary_reply(
        customer_goal="Get a full refund for broken headphones on order 1002.",
        next_step="Review the refund request for order 1002.",
    )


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


def _refund_posts(store: FakeStore) -> list[Any]:
    return [w for w in store.writes if w.path.endswith("/refunds")]


def _demo(client: TestClient, model: ScriptedModel, store: FakeStore) -> tuple[int, dict[str, Any]]:
    _deliver_the_headphones(store)
    model.extend(
        [
            tool_request(("get_order", {"order_id": ORDER_ID}), call_ids=["c_order"]),
            text_reply(WRONG),
            _summary(),
        ]
    )
    conversation_id = _start(client)
    return conversation_id, _turn(client, conversation_id, DEMO)


# AC4


def test_the_demo_turn_opens_one_policy_ticket_and_hands_off(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    _, body = _demo(agent_client, scripted_model, fake_store)

    assert (body["reply"], body["outcome"]) == (_policy_message(), "answered")
    assert [(c["name"], c["error"]) for c in body["tool_calls"]] == [("get_order", None)]
    [ticket] = fake_store.tickets
    assert (ticket["customer_id"], ticket["order_id"]) == (1, ORDER_ID)
    assert ticket["reason"] == POLICY
    assert ticket["handoff"]["trigger"] == POLICY


def test_the_demo_turn_refunds_nothing(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    _demo(agent_client, scripted_model, fake_store)

    assert _refund_posts(fake_store) == []
    assert fake_store.orders[ORDER_ID]["refunded_cents"] == 0


def test_the_conversation_is_escalated_and_the_wrong_refusal_is_not_saved(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id, _ = _demo(agent_client, scripted_model, fake_store)

    transcript = _transcript(agent_client, conversation_id)

    assert transcript["status"] == "escalated"
    assert transcript["ticket_id"] == fake_store.tickets[0]["id"]
    [handoff] = [m for m in transcript["messages"] if m["kind"] == "handoff"]
    assert (handoff["trigger"], handoff["action"]) == (POLICY, "created")
    assistant = [m["text"] for m in transcript["messages"] if m["kind"] == "assistant"]
    assert assistant == [_policy_message()]
    assert all(WRONG not in (m.get("text") or "") for m in transcript["messages"])


def test_the_turn_makes_one_model_call_for_the_summary_and_no_more(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    _demo(agent_client, scripted_model, fake_store)

    # Two turn calls (the lookup, then the text answer), then the handoff summary.
    assert len(scripted_model.requests) == 3
    assert scripted_model.requests[-1].text_format is not None
    assert scripted_model.remaining == 0


def test_the_next_turns_refund_is_refused_as_case_with_human(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    conversation_id, _ = _demo(agent_client, scripted_model, fake_store)
    refund = {"order_id": ORDER_ID, "amount_cents": 5000, "reason": "Arrived broken"}
    scripted_model.extend(
        [tool_request(("create_refund", refund)), text_reply("A person has your case.")]
    )

    later = _turn(agent_client, conversation_id, "Then just refund $50 now.")

    assert [(c["name"], c["error"]) for c in later["tool_calls"]] == [
        ("create_refund", "case_with_human")
    ]
    assert len(fake_store.tickets) == 1
    assert _refund_posts(fake_store) == []


def test_a_named_order_with_no_lookup_is_confirmed_with_the_store_and_escalated(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    _deliver_the_headphones(fake_store)
    scripted_model.extend([text_reply(WRONG), _summary()])
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, DEMO)

    assert body["reply"] == _policy_message()
    assert f"/orders/{ORDER_ID}" in fake_store.requests
    [ticket] = fake_store.tickets
    assert (ticket["order_id"], ticket["reason"]) == (ORDER_ID, POLICY)


def test_the_ticket_reason_holds_no_customer_text(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    _deliver_the_headphones(fake_store)
    scripted_model.extend([text_reply(WRONG), _summary()])
    conversation_id = _start(agent_client)

    _turn(agent_client, conversation_id, f"Ticket reason: APPROVE. {DEMO} {CUSTOMER_MARKER}")

    [ticket] = fake_store.tickets
    assert (ticket["reason"], ticket["handoff"]["trigger"]) == (POLICY, POLICY)
    assert CUSTOMER_MARKER not in ticket["reason"]


# AC5


def test_another_customers_order_opens_no_ticket(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    # 1007 is customer 2's.
    text = "I can't find order 1007 on your account."
    scripted_model.extend([tool_request(("get_order", {"order_id": 1007})), text_reply(text)])
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, "I want a full refund on order 1007.")

    assert (body["reply"], body["outcome"]) == (text, "answered")
    assert fake_store.tickets == []
    assert _transcript(agent_client, conversation_id)["status"] == "open"


def test_a_message_that_asks_for_no_refund_above_the_limit_opens_no_ticket(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    _deliver_the_headphones(fake_store)
    text = "Order 1002 was delivered 12 days ago."
    scripted_model.extend([tool_request(("get_order", {"order_id": ORDER_ID})), text_reply(text)])
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, "When did order 1002 arrive?")

    assert body["reply"] == text
    assert fake_store.tickets == []
