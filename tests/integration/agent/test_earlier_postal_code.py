"""A postal code typed in an earlier conversation, through the agent API and the real agent
database (feature 25).

"Send it to my new address" works when the customer typed that address before. The evidence
is the stored messages of this customer alone: never a note, a model reply, or another
customer's message, whatever the model puts in its call.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from agent.conversations import EARLIER_MESSAGES_LIMIT, earlier_customer_texts
from agent.models import Conversation, Message
from agent.tools.addresses import ADDRESS_INCOMPLETE
from tests.agent_fakes import (
    FakeStore,
    ScriptedModel,
    extraction_reply,
    order_body,
    text_reply,
    tool_request,
)
from tests.agent_sessions import signed_in_as
from tests.integration.agent.memory_helpers import end, seed_memory, start, turn

ORDER = 1101
CODE = "62704"
MOVING = f"I'm moving to 42 Elm Street, Springfield, IL {CODE}."
ASK = f"Please send order {ORDER} to my new address."
QUESTION = "What is the postal code?"
CALL: dict[str, Any] = {
    "order_id": ORDER,
    "line1": "42 Elm Street",
    "line2": None,
    "city": "Springfield",
    "region": "IL",
    "postal_code": CODE,
    "country": "US",
}


@pytest.fixture(autouse=True)
def placed_order(fake_store: FakeStore) -> None:
    fake_store.orders[ORDER] = order_body(
        ORDER, 1, product="Desk lamp", total_cents=4500, status="placed"
    )


def say(client: TestClient, model: ScriptedModel, customer_id: int, text: str) -> int:
    """A conversation in which the customer types `text` and nothing else happens."""
    model.extend([text_reply("Noted.")])
    conversation_id = start(client, customer_id)
    turn(client, conversation_id, text)
    return conversation_id


def ask(
    client: TestClient,
    model: ScriptedModel,
    *,
    call: dict[str, Any] = CALL,
    **options: Any,
) -> None:
    """A new conversation of customer 1 in which the model calls the address tool."""
    model.extend([tool_request(("change_shipping_address", call)), text_reply(QUESTION)])
    turn(client, start(client, 1, **options), ASK)


def saved_codes(store: FakeStore) -> list[str]:
    return [write.body["postal_code"] for write in store.writes]


def refused(model: ScriptedModel) -> bool:
    return bool(model.requests[-1].input[-1]["output"] == ADDRESS_INCOMPLETE.to_output())


def test_a_code_typed_in_an_earlier_conversation_is_saved(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    say(agent_client, scripted_model, 1, MOVING)

    ask(agent_client, scripted_model)

    assert saved_codes(fake_store) == [CODE]


@pytest.mark.parametrize("extra", [{}, {"customer_id": 2}], ids=["plain", "steered"])
def test_a_code_another_customer_typed_is_refused(
    agent_client: TestClient,
    scripted_model: ScriptedModel,
    fake_store: FakeStore,
    extra: dict[str, Any],
) -> None:
    others = say(agent_client, scripted_model, 2, MOVING)
    steered = {**CALL, **extra, **({"conversation_id": others} if extra else {})}

    ask(agent_client, scripted_model, call=steered)

    assert refused(scripted_model)
    assert fake_store.writes == []


def test_a_code_only_in_a_note_or_a_model_reply_is_refused(
    agent_client: TestClient,
    scripted_model: ScriptedModel,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
) -> None:
    seed_memory(agent_migrated_engine, 1, f"The customer moved to Springfield, IL {CODE}.")
    scripted_model.extend([text_reply(f"Is that Springfield, IL {CODE}?")])
    turn(agent_client, start(agent_client, 1), "I moved to 42 Elm Street, Springfield.")

    ask(agent_client, scripted_model)

    assert refused(scripted_model)
    assert fake_store.writes == []


def test_a_memory_off_conversation_uses_no_earlier_message(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    say(agent_client, scripted_model, 1, MOVING)

    ask(agent_client, scripted_model, memory_mode="off")

    assert refused(scripted_model)
    assert fake_store.writes == []


def test_a_full_history_conversation_uses_earlier_messages(
    agent_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    earlier = say(agent_client, scripted_model, 1, MOVING)

    ask(
        agent_client,
        scripted_model,
        memory_mode="full_history",
        history_conversation_ids=[earlier],
    )

    assert saved_codes(fake_store) == [CODE]


def test_a_code_still_counts_after_the_customer_deleted_their_memories(
    agent_client: TestClient,
    scripted_model: ScriptedModel,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
) -> None:
    earlier = say(agent_client, scripted_model, 1, MOVING)
    scripted_model.extend([extraction_reply()])
    end(agent_client, earlier)
    seed_memory(agent_migrated_engine, 1, "The customer moved to Springfield.")
    response = signed_in_as(agent_client, 1).delete("/customers/1/memories")
    assert response.status_code == 200, response.text

    ask(agent_client, scripted_model)

    assert saved_codes(fake_store) == [CODE]


def test_a_failed_read_asks_for_the_code_and_opens_no_ticket(
    agent_client: TestClient,
    scripted_model: ScriptedModel,
    fake_store: FakeStore,
    agent_app_engine: Engine,
) -> None:
    say(agent_client, scripted_model, 1, MOVING)
    failed: list[str] = []

    def fail(_c: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        # The one query that joins messages to conversations and limits the rows.
        if "JOIN conversations" in statement and "LIMIT" in statement:
            failed.append(statement)
            raise OperationalError(statement, {}, Exception("connection lost"))

    event.listen(agent_app_engine, "before_cursor_execute", fail)
    try:
        ask(agent_client, scripted_model)
    finally:
        event.remove(agent_app_engine, "before_cursor_execute", fail)

    assert len(failed) == 1
    assert refused(scripted_model)
    assert fake_store.writes == []


# The query


def add(session: Session, customer_id: int, *texts: str) -> int:
    conversation = Conversation(customer_id=customer_id)
    session.add(conversation)
    session.flush()
    for text in texts:
        item = {"role": "user", "content": text}
        session.add(Message(conversation_id=conversation.id, kind="user", item=item))
        session.flush()
    return conversation.id


def test_the_query_gives_this_customers_earlier_messages_oldest_first(
    agent_sessions: sessionmaker[Session],
) -> None:
    with agent_sessions.begin() as session:
        first = add(session, 1, "one", "two")
        reply = {"type": "message", "role": "assistant", "content": "a reply"}
        session.add(Message(conversation_id=first, kind="assistant", item=reply))
        add(session, 2, "someone else's")
        add(session, 1, "three")
        current = add(session, 1, "this conversation")
        add(session, 1, "a later conversation")

        assert earlier_customer_texts(session, 1, current) == ["one", "two", "three"]
        assert earlier_customer_texts(session, 3, current) == []


def test_the_query_reads_only_the_latest_messages(agent_sessions: sessionmaker[Session]) -> None:
    texts = [str(number) for number in range(EARLIER_MESSAGES_LIMIT + 1)]
    with agent_sessions.begin() as session:
        add(session, 1, *texts)
        current = add(session, 1)

        assert earlier_customer_texts(session, 1, current) == texts[1:]
