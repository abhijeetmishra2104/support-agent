"""Feature 23 through the agent API, with the real agent database, a scripted model and the
fake store: what the customer is sent, what the conversation shows on reload, and which
tickets and writes reach the store.
"""

from typing import Any

from fastapi.testclient import TestClient

from tests.agent_fakes import (
    FakeStore,
    ScriptedModel,
    summary_reply,
    text_reply,
    tool_request,
)
from tests.agent_sessions import signed_in_as

NOT_STREAMED = {"stream": "false"}
TAGGED = '<tool_call>\n{"name": "get_order", "arguments": {"order_id": 1001}}\n</tool_call>'
ANSWER = "Order 1001 was delivered."
CLAIM = "Your case has been escalated to a person, who will look into it."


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


# Broken replies


def test_a_tagged_reply_is_neither_streamed_nor_shown_on_reload(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend([text_reply(TAGGED), text_reply(ANSWER)])
    conversation_id = _start(agent_client)

    response = agent_client.post(
        f"/conversations/{conversation_id}/messages", json={"content": "Where is order 1001?"}
    )

    assert response.status_code == 200
    assert ANSWER in response.text
    assert "tool_call>" not in response.text
    messages = _transcript(agent_client, conversation_id)["messages"]
    assert [(m["kind"], m["text"]) for m in messages] == [
        ("user", "Where is order 1001?"),
        ("assistant", ANSWER),
    ]


def test_a_tag_next_to_a_tool_call_is_not_shown_on_reload(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    lookup = tool_request(("get_order", {"order_id": 1001}), call_ids=["c1"], text=TAGGED)
    scripted_model.extend([lookup, text_reply(ANSWER)])
    conversation_id = _start(agent_client)

    _turn(agent_client, conversation_id, "Where is order 1001?")

    transcript = _transcript(agent_client, conversation_id)
    assert "tool_call>" not in str(transcript["messages"])
    assert [m["kind"] for m in transcript["messages"]] == [
        "user",
        "tool_call",
        "tool_result",
        "assistant",
    ]


# Reports and claimed handoffs


def test_a_safety_report_opens_one_ticket_in_the_store(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend([text_reply("Please unplug it."), summary_reply()])
    conversation_id = _start(agent_client)

    _turn(agent_client, conversation_id, "The pen from order 1001 caught fire.")

    [ticket] = fake_store.tickets
    assert ticket["customer_id"] == 1
    assert ticket["handoff"]["trigger"] == "policy_requires_escalation"
    assert _transcript(agent_client, conversation_id)["status"] == "escalated"


def test_a_claimed_handoff_has_an_open_ticket_behind_it(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    scripted_model.extend([text_reply(CLAIM), summary_reply()])
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, "My order 1001 arrived damaged.")

    assert body["reply"] == CLAIM
    [ticket] = fake_store.tickets
    assert (ticket["customer_id"], ticket["status"]) == (1, "open")
    assert (ticket["reason"], ticket["handoff"]["trigger"]) == ("other", "model_requested")
    transcript = _transcript(agent_client, conversation_id)
    assert (transcript["status"], transcript["ticket_id"]) == ("escalated", ticket["id"])


def test_a_claimed_handoff_is_not_sent_when_the_store_is_down(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    from agent.loop import TOOL_FAILURE_MESSAGE

    fake_store.failures["create_ticket"] = "500"
    scripted_model.extend([text_reply(CLAIM), summary_reply()])
    conversation_id = _start(agent_client)

    body = _turn(agent_client, conversation_id, "My order 1001 arrived damaged.")

    assert body["reply"] == TOOL_FAILURE_MESSAGE
    assert fake_store.tickets == []
    assert CLAIM not in str(_transcript(agent_client, conversation_id)["messages"])
