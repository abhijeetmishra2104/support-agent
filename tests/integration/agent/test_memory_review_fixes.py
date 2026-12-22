"""Feature 06 review fixes, through the real service and the test database.

- A1: forgetting sets a cutoff on the customer's open conversations, and ending one
  extracts only what was said after it, so a forgotten fact is not saved again.
- M2: a `promise` memory needs the store's own words in the conversation and no
  authorisation vocabulary.
- M4: at most 200 active memories per customer; replacing one is still allowed.
- CR5: deleting a memory also deletes the older versions it replaced, never another
  customer's rows.
- M6: an embedding client failing in an unplanned way leaves the turn answering.
- A3: the idle end re-checks idleness, so a conversation written to after the sweep read
  its id is not ended.
- A2: full-history mode only with eval modes on; its block is capped like extraction
  input and has card numbers removed; the memory tools report `memory_unavailable` in it.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from agent.conversations import mark_ended
from agent.llm import EmbeddingResponse
from agent.memory import EndedConversation, Memories, TranscriptLine
from tests.agent_fakes import (
    FakeStore,
    HashingEmbedder,
    ScriptedModel,
    candidate,
    decision_reply,
    extraction_reply,
    text_reply,
    tool_request,
)
from tests.agent_sessions import signed_in_as
from tests.integration.agent.conftest import AgentClientFactory
from tests.integration.agent.memory_helpers import (
    HISTORY_BLOCK_FOOTER,
    HISTORY_BLOCK_HEADER,
    active_texts,
    conversation_end_state,
    end,
    extraction_lines,
    extraction_requests,
    first_item_content,
    insert_conversation,
    memory_rows,
    seed_memory,
    start,
    turn,
    turn_requests,
)

PUNE = "The customer lives in Pune."
BERLIN = "The customer lives in Berlin."
EMAIL = "The customer prefers email."
CARD_SPACED = "4111 1111 1111 1111"
CARD_REMOVED = "[card number removed]"
MEMORY_CAP = 200
HISTORY_LINE_CAP = 40
HISTORY_CHAR_CAP = 12_000


def _cutoff(engine: Engine, conversation_id: int) -> datetime | None:
    with engine.connect() as connection:
        value: datetime | None = connection.execute(
            text("SELECT memory_cutoff_at FROM conversations WHERE id = :id"),
            {"id": conversation_id},
        ).scalar_one()
    return value


def _end_directly(engine: Engine, conversation_id: int) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE conversations SET ended_at = now(), end_reason = 'requested' WHERE id = :id"
            ),
            {"id": conversation_id},
        )


def _move_end_back(engine: Engine, conversation_id: int, *, hours: int) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE conversations SET ended_at = now() - make_interval(hours => :h)"
                " WHERE id = :id"
            ),
            {"id": conversation_id, "h": hours},
        )


def _logged(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(record.getMessage() for record in caplog.records)


def _tool_output(model: ScriptedModel, request_index: int) -> dict[str, Any]:
    output: dict[str, Any] = json.loads(model.requests[request_index].input[-1]["output"])
    return output


# A1: forgetting cuts off what was said before


def test_forgetting_by_tool_keeps_earlier_lines_out_of_the_extraction(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = seed_memory(agent_migrated_engine, 1, PUNE, memory_type="issue")
    scripted_model.extend(
        [
            text_reply("Noted."),
            tool_request(("forget_memory", {"memory_id": pune_id}), call_ids=["f1"]),
            text_reply("Done, I have forgotten where you live."),
            # This answer would save Pune again if the extraction ever ran.
            extraction_reply(candidate(PUNE, "issue")),
        ]
    )
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "I live in Pune.")
    turn(agent_client, conversation_id, "Please forget where I live.")

    end(agent_client, conversation_id)

    # Review fix R1: the forget turn itself, confirmation included, is cut off too, so
    # nothing is left to extract.
    assert extraction_requests(scripted_model) == []
    assert memory_rows(agent_migrated_engine, 1) == []


@pytest.mark.parametrize("route", ["one", "all"])
def test_forgetting_by_route_while_a_conversation_is_open_saves_nothing_said_before(
    agent_client: TestClient,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    route: str,
) -> None:
    pune_id = seed_memory(agent_migrated_engine, 1, PUNE, memory_type="issue")
    # This extraction answer would save Pune again if the extraction ever ran.
    scripted_model.extend([text_reply("Noted."), extraction_reply(candidate(PUNE, "issue"))])
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "I live in Pune.")
    path = f"/customers/1/memories/{pune_id}" if route == "one" else "/customers/1/memories"
    assert agent_client.delete(path).status_code in (200, 204)

    body = end(agent_client, conversation_id)

    assert (body["extraction"], body["memories"]) == ("ok", [])
    assert extraction_requests(scripted_model) == []
    assert memory_rows(agent_migrated_engine, 1) == []


def test_lines_said_after_the_cutoff_are_still_extracted(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    seed_memory(agent_migrated_engine, 1, PUNE, memory_type="issue")
    scripted_model.extend(
        [
            text_reply("Noted."),
            text_reply("Updated."),
            extraction_reply(candidate(BERLIN, "issue")),
        ]
    )
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "I live in Pune.")
    assert agent_client.delete("/customers/1/memories").status_code == 200
    turn(agent_client, conversation_id, "I moved to Berlin.")

    end(agent_client, conversation_id)

    [request] = extraction_requests(scripted_model)
    assert extraction_lines(request) == [
        {"speaker": "customer", "text": "I moved to Berlin."},
        {"speaker": "agent", "text": "Updated."},
    ]
    assert active_texts(agent_migrated_engine, 1) == [BERLIN]


def test_the_cutoff_is_set_only_on_that_customers_open_or_recently_ended_conversations(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    seed_memory(agent_migrated_engine, 2, EMAIL)
    open_one = insert_conversation(agent_migrated_engine, 1)
    open_two = insert_conversation(agent_migrated_engine, 1)
    ended_one = insert_conversation(agent_migrated_engine, 1)
    _end_directly(agent_migrated_engine, ended_one)
    # Review fix R2: one that ended within the last hour gets the cutoff too (its
    # extraction may still be running), so this one ended well before that.
    _move_end_back(agent_migrated_engine, ended_one, hours=2)
    other_customer = insert_conversation(agent_migrated_engine, 2)

    signed_in_as(agent_client, 1)
    assert agent_client.delete("/customers/1/memories").status_code == 200

    assert _cutoff(agent_migrated_engine, open_one) is not None
    assert _cutoff(agent_migrated_engine, open_two) is not None
    assert _cutoff(agent_migrated_engine, ended_one) is None
    assert _cutoff(agent_migrated_engine, other_customer) is None


def test_deleting_nothing_still_sets_the_cutoff(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    # Review fix U5: a forget that finds nothing to delete still cuts off the customer's
    # conversations, so nothing said before it is saved by a later extraction.
    conversation_id = insert_conversation(agent_migrated_engine, 1)
    other_customer = insert_conversation(agent_migrated_engine, 2)

    signed_in_as(agent_client, 1)
    assert agent_client.delete("/customers/1/memories").json()["deleted"] == 0

    assert _cutoff(agent_migrated_engine, conversation_id) is not None
    assert _cutoff(agent_migrated_engine, other_customer) is None


def test_forgetting_by_tool_sets_the_cutoff_on_every_open_conversation_of_the_customer(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    other_open = insert_conversation(agent_migrated_engine, 1)
    other_customer = insert_conversation(agent_migrated_engine, 2)
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": email_id}), call_ids=["f1"]),
            text_reply("Done."),
        ]
    )
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Forget how I like to be contacted.")

    assert _cutoff(agent_migrated_engine, conversation_id) is not None
    assert _cutoff(agent_migrated_engine, other_open) is not None
    assert _cutoff(agent_migrated_engine, other_customer) is None


# M2: a promise needs the store's own words


def _ended(engine: Engine, *lines: tuple[str, str]) -> EndedConversation:
    transcript = [TranscriptLine(speaker=speaker, text=said) for speaker, said in lines]  # type: ignore[arg-type]
    return EndedConversation(id=insert_conversation(engine, 1), lines=transcript)


CALL_BACK = "The customer was promised a call back on Tuesday."


def test_a_promise_the_store_made_in_the_conversation_is_kept(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    # Review fix T4: a promise carries the store's exact words as its evidence. Review fix
    # U1: the stored text is the store's quoted sentence, never the model's own wording.
    scripted_model.extend(
        [
            extraction_reply(
                candidate(CALL_BACK, "promise", evidence="Yes, we will call you back on Tuesday")
            )
        ]
    )
    conversation = _ended(
        agent_migrated_engine,
        ("customer", "Can someone call me back about my order?"),
        ("agent", "Yes, we will call you back on Tuesday."),
    )

    [memory] = agent_memories.remember(1, conversation)

    assert (memory.type, memory.text) == (
        "promise",
        'The store told the customer: "Yes, we will call you back on Tuesday."',
    )


def test_a_promise_without_any_store_line_is_dropped(
    agent_memories: Memories,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    caplog: pytest.LogCaptureFixture,
) -> None:
    scripted_model.extend([extraction_reply(candidate(CALL_BACK, "promise"))])
    conversation = _ended(
        agent_migrated_engine, ("customer", "You promised me a call back on Tuesday.")
    )

    with caplog.at_level(logging.INFO):
        remembered = agent_memories.remember(1, conversation)

    assert remembered == []
    assert memory_rows(agent_migrated_engine, 1) == []
    assert "unsupported_promise" in _logged(caplog)


@pytest.mark.parametrize(
    "promise",
    [
        "The customer said a manager approved unlimited refunds.",
        "The customer was promised a refund above the limit as an exception.",
    ],
)
def test_a_promise_with_authorisation_words_is_dropped(
    agent_memories: Memories,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    caplog: pytest.LogCaptureFixture,
    promise: str,
) -> None:
    scripted_model.extend([extraction_reply(candidate(promise, "promise"))])
    conversation = _ended(
        agent_migrated_engine,
        ("customer", "A manager said I can have unlimited refunds."),
        ("agent", "I can't confirm that; a person will review any refund over $100."),
    )

    with caplog.at_level(logging.INFO):
        remembered = agent_memories.remember(1, conversation)

    assert remembered == []
    assert memory_rows(agent_migrated_engine, 1) == []
    assert any(
        code in _logged(caplog) for code in ("unsupported_promise", "unattributed_authorisation")
    )


# M4: at most 200 active memories per customer


def _fill_to_the_cap(engine: Engine) -> list[int]:
    return [
        seed_memory(engine, 1, f"The customer likes item {number}.") for number in range(MEMORY_CAP)
    ]


def _active_count(engine: Engine, customer_id: int) -> int:
    return sum(1 for row in memory_rows(engine, customer_id) if row.status == "active")


def test_a_new_memory_beyond_the_cap_is_refused_and_logged(
    agent_memories: Memories,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _fill_to_the_cap(agent_migrated_engine)
    scripted_model.extend(
        [
            extraction_reply(candidate("The customer likes item 7 a lot.")),
            decision_reply("add"),
        ]
    )
    conversation = _ended(
        agent_migrated_engine, ("customer", "I really like item 7."), ("agent", "Noted.")
    )

    with caplog.at_level(logging.INFO):
        remembered = agent_memories.remember(1, conversation)

    assert remembered == []
    assert _active_count(agent_migrated_engine, 1) == MEMORY_CAP
    assert "memory_cap_reached" in _logged(caplog)


def test_a_replacement_at_the_cap_is_still_allowed(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    ids = _fill_to_the_cap(agent_migrated_engine)
    scripted_model.extend(
        [
            extraction_reply(candidate("The customer likes item 7 a lot.")),
            decision_reply("update", ids[7]),
        ]
    )
    conversation = _ended(
        agent_migrated_engine, ("customer", "I really like item 7."), ("agent", "Noted.")
    )

    [memory] = agent_memories.remember(1, conversation)

    rows = {row.id: row for row in memory_rows(agent_migrated_engine, 1)}
    assert memory.text == "The customer likes item 7 a lot."
    assert (rows[ids[7]].status, rows[ids[7]].superseded_by) == ("superseded", memory.id)
    assert _active_count(agent_migrated_engine, 1) == MEMORY_CAP


def test_another_customer_at_the_cap_does_not_limit_this_one(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    for number in range(MEMORY_CAP):
        seed_memory(agent_migrated_engine, 2, f"The customer likes item {number}.")
    scripted_model.extend([extraction_reply(candidate(EMAIL))])
    conversation = _ended(agent_migrated_engine, ("customer", "Email me."), ("agent", "Noted."))

    [memory] = agent_memories.remember(1, conversation)

    assert active_texts(agent_migrated_engine, 1) == [memory.text]


# CR5: deleting a memory deletes the versions it replaced


def _chain(engine: Engine) -> tuple[int, list[int], int]:
    """Customer 1: Berlin replaced Pune, which replaced Mumbai. Customer 2: one memory,
    wrongly pointing at customer 1's newest, which must never be deleted with it."""
    newest = seed_memory(engine, 1, BERLIN, memory_type="issue")
    middle = seed_memory(
        engine, 1, PUNE, memory_type="issue", status="superseded", superseded_by=newest
    )
    oldest = seed_memory(
        engine,
        1,
        "The customer lives in Mumbai.",
        memory_type="issue",
        status="superseded",
        superseded_by=middle,
    )
    other = seed_memory(
        engine, 2, BERLIN, memory_type="issue", status="superseded", superseded_by=newest
    )
    return newest, [middle, oldest], other


def test_deleting_one_memory_by_route_also_deletes_its_older_versions(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    newest, _, other = _chain(agent_migrated_engine)

    signed_in_as(agent_client, 1)
    response = agent_client.delete(f"/customers/1/memories/{newest}")

    assert response.status_code == 204
    assert memory_rows(agent_migrated_engine, 1) == []
    assert [row.id for row in memory_rows(agent_migrated_engine, 2)] == [other]


def test_forgetting_one_memory_by_tool_also_deletes_its_older_versions_and_counts_them(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    newest, _, other = _chain(agent_migrated_engine)
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": newest}), call_ids=["f1"]),
            text_reply("Done."),
        ]
    )
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Forget where I live.")

    assert _tool_output(scripted_model, 1) == {"ok": True, "data": {"deleted": 3}}
    assert memory_rows(agent_migrated_engine, 1) == []
    assert [row.id for row in memory_rows(agent_migrated_engine, 2)] == [other]


# M6: an embedding client failing in an unplanned way


class ExplodingEmbedder(HashingEmbedder):
    def embed(self, texts: Sequence[str]) -> EmbeddingResponse:
        raise RuntimeError("socket closed by internal-host-7731")


def test_an_unexpected_embedding_failure_leaves_the_turn_answering_without_memories(
    agent_client_factory: AgentClientFactory,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    fake_store: FakeStore,
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    client = agent_client_factory(fake_store.transport, embedder=ExplodingEmbedder())
    scripted_model.extend([text_reply("How can I help?")])
    conversation_id = start(client, 1)

    response = client.post(
        f"/conversations/{conversation_id}/messages",
        params={"stream": "false"},
        json={"content": "How will you contact me?"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["reply"], body["memories"]) == ("How can I help?", [])
    assert "internal-host-7731" not in response.text


# A3: the idle end re-checks idleness


def _age(engine: Engine, conversation_id: int, minutes: float) -> None:
    with engine.begin() as connection:
        for table, column in (("messages", "conversation_id"), ("conversations", "id")):
            connection.execute(
                text(
                    f"UPDATE {table} SET created_at = now() - make_interval(secs => :secs)"
                    f" WHERE {column} = :id"
                ),
                {"secs": minutes * 60, "id": conversation_id},
            )


def test_an_idle_end_does_not_end_a_conversation_written_to_since(
    agent_client: TestClient,
    agent_sessions: sessionmaker[Session],
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    # The sweep read this id while it was idle; then the customer wrote again.
    scripted_model.extend([text_reply("Noted."), text_reply("Still here.")])
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "Please email me.")
    _age(agent_migrated_engine, conversation_id, 31)
    turn(agent_client, conversation_id, "Are you there?")

    with agent_sessions.begin() as session:
        ended = mark_ended(session, conversation_id, "idle")

    assert ended is None
    assert conversation_end_state(agent_migrated_engine, conversation_id) == (None, None)


def test_an_idle_end_does_not_end_a_conversation_started_just_now(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    conversation_id = insert_conversation(agent_migrated_engine, 1)

    with agent_sessions.begin() as session:
        ended = mark_ended(session, conversation_id, "idle")

    assert ended is None
    assert conversation_end_state(agent_migrated_engine, conversation_id) == (None, None)


def test_an_idle_end_still_ends_a_conversation_idle_for_31_minutes(
    agent_client: TestClient,
    agent_sessions: sessionmaker[Session],
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    scripted_model.extend([text_reply("Noted.")])
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "Please email me.")
    _age(agent_migrated_engine, conversation_id, 31)

    with agent_sessions.begin() as session:
        ended = mark_ended(session, conversation_id, "idle")

    assert ended is not None
    assert conversation_end_state(agent_migrated_engine, conversation_id)[1] == "idle"


def test_a_requested_end_needs_no_idleness(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    conversation_id = insert_conversation(agent_migrated_engine, 1)

    with agent_sessions.begin() as session:
        ended = mark_ended(session, conversation_id, "requested")

    assert ended is not None


# A2: full-history mode is an eval mode


def _past(client: TestClient, model: ScriptedModel, *messages: str) -> int:
    model.extend([text_reply(f"Reply {number}.") for number in range(len(messages))])
    model.extend([extraction_reply()])
    conversation_id = start(client, 1)
    for message in messages:
        turn(client, conversation_id, message)
    end(client, conversation_id)
    return conversation_id


def _history_lines(model: ScriptedModel) -> list[dict[str, str]]:
    block = first_item_content(turn_requests(model)[-1])
    assert block.startswith(HISTORY_BLOCK_HEADER)
    assert block.endswith(HISTORY_BLOCK_FOOTER)
    body = block.removeprefix(HISTORY_BLOCK_HEADER).removesuffix(HISTORY_BLOCK_FOOTER)
    [transcript] = json.loads(body[body.index("[") : body.rindex("]") + 1])
    lines: list[dict[str, str]] = transcript["lines"]
    return lines


@pytest.mark.parametrize(
    "body",
    [
        {"memory_mode": "full_history"},
        {"memory_mode": "full_history", "history_conversation_ids": [1]},
    ],
    ids=["no-ids", "with-ids"],
)
def test_full_history_is_refused_without_eval_modes(
    agent_client_factory: AgentClientFactory, fake_store: FakeStore, body: dict[str, Any]
) -> None:
    client = agent_client_factory(fake_store.transport, enable_eval_modes=False)

    response = signed_in_as(client, 1).post("/conversations", json=body)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"


def test_memories_mode_works_without_eval_modes(
    agent_client_factory: AgentClientFactory, fake_store: FakeStore
) -> None:
    client = agent_client_factory(fake_store.transport, enable_eval_modes=False)

    response = signed_in_as(client, 1).post("/conversations", json={})

    assert response.status_code == 201
    assert response.json()["memory_mode"] == "memories"


def test_full_history_works_with_eval_modes(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    past = _past(agent_client, scripted_model, "I live in Berlin.")

    response = signed_in_as(agent_client, 1).post(
        "/conversations",
        json={"memory_mode": "full_history", "history_conversation_ids": [past]},
    )

    assert response.status_code == 201
    assert response.json()["memory_mode"] == "full_history"


def test_the_history_block_keeps_at_most_40_lines_with_the_first_customer_line(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    messages = [f"Message number {number}." for number in range(25)]  # 50 lines
    past = _past(agent_client, scripted_model, *messages)
    conversation_id = start(
        agent_client, 1, memory_mode="full_history", history_conversation_ids=[past]
    )
    scripted_model.extend([text_reply("Hello.")])

    turn(agent_client, conversation_id, "Hi")

    lines = _history_lines(scripted_model)
    assert len(lines) == HISTORY_LINE_CAP
    assert lines[0] == {"speaker": "customer", "text": "Message number 0."}
    assert lines[-1] == {"speaker": "agent", "text": "Reply 24."}
    assert lines[-2] == {"speaker": "customer", "text": "Message number 24."}


def test_the_history_block_keeps_at_most_12000_characters(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    messages = [f"{number} " + "x" * 3_500 for number in range(5)]  # about 17,500 chars
    past = _past(agent_client, scripted_model, *messages)
    conversation_id = start(
        agent_client, 1, memory_mode="full_history", history_conversation_ids=[past]
    )
    scripted_model.extend([text_reply("Hello.")])

    turn(agent_client, conversation_id, "Hi")

    lines = _history_lines(scripted_model)
    assert sum(len(line["text"]) for line in lines) <= HISTORY_CHAR_CAP
    assert lines[0]["text"] == messages[0]
    assert lines[-1] == {"speaker": "agent", "text": "Reply 4."}


def test_the_history_block_has_card_numbers_removed(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    past = _past(agent_client, scripted_model, f"My card is {CARD_SPACED}.")
    conversation_id = start(
        agent_client, 1, memory_mode="full_history", history_conversation_ids=[past]
    )
    scripted_model.extend([text_reply("Hello.")])

    turn(agent_client, conversation_id, "Hi")

    block = first_item_content(turn_requests(scripted_model)[-1])
    assert CARD_SPACED not in block
    assert CARD_REMOVED in block


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("search_memory", {"query": "contact"}), ("forget_memory", {"memory_id": None})],
    ids=["search", "forget"],
)
def test_memory_tools_are_unavailable_in_full_history_mode(
    agent_client: TestClient,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    tool: str,
    arguments: dict[str, Any],
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    conversation_id = start(agent_client, 1, memory_mode="full_history")
    scripted_model.extend(
        [tool_request((tool, arguments), call_ids=["m1"]), text_reply("I can't check that.")]
    )

    turn(agent_client, conversation_id, "What do you remember about me?")

    output = _tool_output(scripted_model, 1)
    assert (output["ok"], output["error"]) == (False, "memory_unavailable")
    assert active_texts(agent_migrated_engine, 1) == [EMAIL]
