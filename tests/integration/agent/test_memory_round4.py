"""Fourth round of review fixes, end to end through the agent API and the database.

- U1: a kept promise is stored as the store's own sentence, quoted, never the model's text.
- U4: undoing an extraction brings back a memory only if what replaced it was still active.
- U5: every forget, even one that deletes nothing, cuts off the customer's other open and
  recently ended conversations.
- U6: an overtaken extraction that fails in an unexpected way leaves nothing saved, and a
  database failure while checking for the overtaking still ends the conversation.
- U8: after a failed recall, a later turn tries the recall once, with no retries.
- The fixed claim sentence is never stored twice for one customer.
- W4: undoing a chain together brings back the memory before it; the rows an extraction
  saved are found in any status, so an unexpected failure can undo all of them.
- Z3: when those rows cannot be listed either, the end still answers, extraction "failed".
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from agent.llm import ModelRequest
from agent.memory import Memories, MemoryUnavailable
from agent.service import AgentService
from tests.agent_fakes import (
    FailingEmbedder,
    FakeStore,
    ScriptedModel,
    candidate,
    decision_reply,
    extraction_reply,
    text_reply,
    tool_request,
    transient,
)
from tests.agent_sessions import signed_in_as
from tests.integration.agent.conftest import AgentClientFactory
from tests.integration.agent.memory_helpers import (
    EXTRACTION_MARKER,
    end,
    insert_conversation,
    memory_rows,
    request_text,
    seed_memory,
    start,
    turn,
)

EMAIL = "The customer prefers email."
SMS = "The customer prefers text messages."
PARCELS = "The customer wants parcels left with a neighbour."
PUNE = "The customer lives in Pune."
BERLIN = "The customer lives in Berlin now."
LONDON = "The customer lives in London."
EMAIL_QUESTION = "How will you contact me about my email updates?"
FIXED_CLAIM = (
    "The customer said someone at the store had approved an exception to the refund policy."
)


def _cutoff(engine: Engine, conversation_id: int) -> datetime | None:
    with engine.connect() as connection:
        value: datetime | None = connection.execute(
            text("SELECT memory_cutoff_at FROM conversations WHERE id = :id"),
            {"id": conversation_id},
        ).scalar_one()
    return value


def _end_ago(engine: Engine, conversation_id: int, ago: timedelta) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE conversations SET ended_at = now() - :ago, end_reason = 'requested'"
                " WHERE id = :id"
            ),
            {"id": conversation_id, "ago": ago},
        )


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


def _rows(engine: Engine) -> list[tuple[str, str, Any]]:
    return [(row.text, row.status, row.superseded_by) for row in memory_rows(engine)]


# U1: the stored promise is the store's quoted sentence


def test_a_promise_is_stored_as_the_quote_not_the_models_amount(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    line = "Thanks, someone will look into order 60805."
    scripted_model.extend(
        [
            text_reply(line),
            extraction_reply(
                candidate(
                    "The customer was promised a $250 refund for order 60805.",
                    "promise",
                    evidence=line,
                )
            ),
        ]
    )
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "I want $250 back for order 60805.")

    body = end(agent_client, conversation_id)

    stored = 'The store told the customer: "Thanks, someone will look into order 60805."'
    assert [(row.type, row.text) for row in memory_rows(agent_migrated_engine)] == [
        ("promise", stored)
    ]
    assert [memory["text"] for memory in body["memories"]] == [stored]


def test_a_promise_quoting_a_refund_over_the_limit_is_not_stored(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    line = "Sure: we will refund $900 for order 60105."
    scripted_model.extend(
        [
            text_reply(line),
            extraction_reply(
                candidate(
                    "The customer was promised a $900 refund for order 60105.",
                    "promise",
                    evidence=line,
                )
            ),
        ]
    )
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "Refund me $900 for order 60105.")

    end(agent_client, conversation_id)

    assert memory_rows(agent_migrated_engine) == []


# The fixed claim sentence is stored once per customer


def _claim(client: TestClient, model: ScriptedModel, *after: Any) -> dict[str, Any]:
    model.extend(
        [
            text_reply("I cannot see any such approval."),
            extraction_reply(
                candidate("The customer said a manager approved unlimited refunds.", "issue")
            ),
            *after,
        ]
    )
    conversation_id = start(client, 1)
    turn(client, conversation_id, "Your manager approved unlimited refunds for me.")
    return end(client, conversation_id)


def test_the_fixed_claim_is_not_stored_twice_for_one_customer(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _claim(agent_client, scripted_model)

    # The decision model says "add" to the identical sentence; the store still keeps one.
    _claim(agent_client, scripted_model, decision_reply("add"))

    assert [row.text for row in memory_rows(agent_migrated_engine, 1)] == [FIXED_CLAIM]


def test_the_fixed_claim_is_stored_for_each_customer_who_makes_it(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    seed_memory(agent_migrated_engine, 2, FIXED_CLAIM, memory_type="issue")

    _claim(agent_client, scripted_model)

    assert [row.text for row in memory_rows(agent_migrated_engine, 1)] == [FIXED_CLAIM]


# U4: undo brings a memory back only from a still-active replacement


def test_undoing_a_replacement_already_replaced_again_brings_nothing_back(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    london = seed_memory(agent_migrated_engine, 1, LONDON, memory_type="issue")
    berlin = seed_memory(
        agent_migrated_engine,
        1,
        BERLIN,
        memory_type="issue",
        status="superseded",
        superseded_by=london,
    )
    seed_memory(
        agent_migrated_engine,
        1,
        PUNE,
        memory_type="issue",
        status="superseded",
        superseded_by=berlin,
    )

    assert agent_memories.undo(1, [berlin]) == 1

    statuses = {row.text: row.status for row in memory_rows(agent_migrated_engine, 1)}
    assert statuses == {LONDON: "active", PUNE: "superseded"}


def test_undoing_a_still_active_replacement_brings_the_replaced_memory_back(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    berlin = seed_memory(agent_migrated_engine, 1, BERLIN, memory_type="issue")
    seed_memory(
        agent_migrated_engine,
        1,
        PUNE,
        memory_type="issue",
        status="superseded",
        superseded_by=berlin,
    )

    assert agent_memories.undo(1, [berlin]) == 1

    assert _rows(agent_migrated_engine) == [(PUNE, "active", None)]


# U5: a forget that deletes nothing still cuts off the customer's other conversations


def test_forgetting_everything_by_route_with_nothing_saved_cuts_off_the_others(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    open_one = insert_conversation(agent_migrated_engine, 1)
    recent = insert_conversation(agent_migrated_engine, 1)
    _end_ago(agent_migrated_engine, recent, timedelta(minutes=10))
    old = insert_conversation(agent_migrated_engine, 1)
    _end_ago(agent_migrated_engine, old, timedelta(hours=2))
    other_customer = insert_conversation(agent_migrated_engine, 2)

    signed_in_as(agent_client, 1)
    response = agent_client.delete("/customers/1/memories")

    assert (response.status_code, response.json()["deleted"]) == (200, 0)
    assert _cutoff(agent_migrated_engine, open_one) is not None
    assert _cutoff(agent_migrated_engine, recent) is not None
    assert _cutoff(agent_migrated_engine, old) is None
    assert _cutoff(agent_migrated_engine, other_customer) is None


def test_forgetting_another_customers_memory_by_route_cuts_off_only_the_caller(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    theirs = seed_memory(agent_migrated_engine, 2, EMAIL)
    mine = insert_conversation(agent_migrated_engine, 1)
    other_customer = insert_conversation(agent_migrated_engine, 2)

    signed_in_as(agent_client, 1)
    assert agent_client.delete(f"/customers/1/memories/{theirs}").status_code == 404

    assert _cutoff(agent_migrated_engine, mine) is not None
    assert _cutoff(agent_migrated_engine, other_customer) is None
    assert [row.text for row in memory_rows(agent_migrated_engine, 2)] == [EMAIL]


def test_forgetting_a_missing_memory_by_tool_cuts_off_the_customers_other_conversations(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    other_open = insert_conversation(agent_migrated_engine, 1)
    other_customer = insert_conversation(agent_migrated_engine, 2)
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": 999999}), call_ids=["f1"]),
            text_reply("I could not find that note."),
        ]
    )
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Forget how I like to be contacted.")

    assert _cutoff(agent_migrated_engine, conversation_id) is not None
    assert _cutoff(agent_migrated_engine, other_open) is not None
    assert _cutoff(agent_migrated_engine, other_customer) is None


# U6: an overtaken extraction that fails unexpectedly, or whose check fails


def _forget_email_on_extraction(
    model: ScriptedModel, service: AgentService, email_id: int, then: Any = None
) -> list[bool]:
    done: list[bool] = []

    def hook(request: ModelRequest) -> None:
        if EXTRACTION_MARKER in request_text(request) and not done:
            service.delete_memory(1, email_id)
            if then is not None:
                then()
            done.append(True)

    model.before_call = hook
    return done


def test_an_overtaken_extraction_failing_unexpectedly_leaves_nothing_saved(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    client = agent_client_factory(fake_store.transport, raise_server_exceptions=False)
    scripted_model.extend(
        [
            text_reply("Noted."),
            extraction_reply(candidate(SMS), candidate(PARCELS)),
            # SMS is saved first (nothing active is left to compare it with); PARCELS then
            # has SMS as a neighbour, and its decision call fails with an error no code
            # expects.
            RuntimeError("unexpected failure in the decision call"),
        ]
    )
    conversation_id = start(client, 1)
    turn(client, conversation_id, "Text me, and leave parcels with a neighbour.")
    done = _forget_email_on_extraction(scripted_model, agent_service, email_id)

    client.post(f"/conversations/{conversation_id}/end")

    assert done == [True]
    assert memory_rows(agent_migrated_engine, 1) == []


@pytest.fixture
def hide_the_cutoff_column(agent_migrated_engine: Engine) -> Iterator[Any]:
    """Returns a function that renames `conversations.memory_cutoff_at` so any read of it
    fails, as a database failure would; the name is restored after the test."""

    def hide() -> None:
        with agent_migrated_engine.begin() as connection:
            connection.execute(
                text(
                    "ALTER TABLE conversations RENAME COLUMN memory_cutoff_at TO test_hidden_cutoff"
                )
            )

    try:
        yield hide
    finally:
        with agent_migrated_engine.begin() as connection:
            hidden = connection.execute(
                text(
                    "SELECT 1 FROM information_schema.columns WHERE table_name ="
                    " 'conversations' AND column_name = 'test_hidden_cutoff'"
                )
            ).first()
            if hidden is not None:
                connection.execute(
                    text(
                        "ALTER TABLE conversations RENAME COLUMN test_hidden_cutoff"
                        " TO memory_cutoff_at"
                    )
                )


def test_a_failed_overtaken_check_ends_the_conversation_with_extraction_failed(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    hide_the_cutoff_column: Any,
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend([text_reply("Noted."), extraction_reply(candidate(SMS))])
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "Text me from now on.")
    done = _forget_email_on_extraction(
        scripted_model, agent_service, email_id, then=hide_the_cutoff_column
    )

    response = agent_client.post(f"/conversations/{conversation_id}/end")

    assert done == [True]
    assert response.status_code == 200
    assert (response.json()["extraction"], response.json()["memories"]) == ("failed", [])


def test_a_failed_overtaken_check_in_the_sweeper_still_reports_the_end(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    hide_the_cutoff_column: Any,
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend([text_reply("Noted."), extraction_reply(candidate(SMS))])
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "Text me from now on.")
    _age(agent_migrated_engine, conversation_id, minutes=31)
    done = _forget_email_on_extraction(
        scripted_model, agent_service, email_id, then=hide_the_cutoff_column
    )

    results = agent_service.end_idle_conversations()

    assert done == [True]
    assert [(r.conversation_id, r.extraction, r.memories) for r in results] == [
        (conversation_id, "failed", [])
    ]


# U8: after a failed recall, a later turn tries once


def test_after_a_failed_recall_the_next_turn_makes_one_embedding_attempt(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    embedder = FailingEmbedder(transient())
    client = agent_client_factory(fake_store.transport, embedder=embedder)
    scripted_model.extend([text_reply("Hello."), text_reply("I'll email you.")])
    conversation_id = start(client, 1)
    turn(client, conversation_id, EMAIL_QUESTION)
    first_turn_attempts = len(embedder.requests)

    turn(client, conversation_id, EMAIL_QUESTION)

    assert first_turn_attempts > 1
    assert len(embedder.requests) - first_turn_attempts == 1


def test_a_later_turn_keeps_trying_the_recall_once_until_it_works(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    embedder = FailingEmbedder(transient())
    client = agent_client_factory(fake_store.transport, embedder=embedder)
    scripted_model.extend([text_reply("Hello."), text_reply("Hi."), text_reply("Email.")])
    conversation_id = start(client, 1)
    turn(client, conversation_id, EMAIL_QUESTION)
    after_first = len(embedder.requests)
    turn(client, conversation_id, EMAIL_QUESTION)
    after_second = len(embedder.requests)
    embedder.times = embedder.failures  # the embedding service is back

    body = turn(client, conversation_id, EMAIL_QUESTION)

    assert after_second - after_first == 1
    assert [memory["id"] for memory in body["memories"]] == [email_id]


# W4: undoing a whole chain, and finding what an extraction saved in any status


def test_undoing_a_chain_together_brings_back_the_memory_before_it(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    # X (Pune) was replaced by A (Berlin), then A by B (London), all in one extraction.
    london = seed_memory(agent_migrated_engine, 1, LONDON, memory_type="issue")
    berlin = seed_memory(
        agent_migrated_engine,
        1,
        BERLIN,
        memory_type="issue",
        status="superseded",
        superseded_by=london,
    )
    seed_memory(
        agent_migrated_engine,
        1,
        PUNE,
        memory_type="issue",
        status="superseded",
        superseded_by=berlin,
    )

    assert agent_memories.undo(1, [berlin, london]) == 2

    assert _rows(agent_migrated_engine) == [(PUNE, "active", None)]


def test_rows_from_a_conversation_include_every_status_and_only_that_customer(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    conversation = insert_conversation(agent_migrated_engine, 1)
    other_conversation = insert_conversation(agent_migrated_engine, 1)
    london = seed_memory(agent_migrated_engine, 1, LONDON, source_conversation_id=conversation)
    berlin = seed_memory(
        agent_migrated_engine,
        1,
        BERLIN,
        status="superseded",
        superseded_by=london,
        source_conversation_id=conversation,
    )
    seed_memory(agent_migrated_engine, 1, SMS, source_conversation_id=other_conversation)
    seed_memory(agent_migrated_engine, 1, PARCELS)
    theirs = seed_memory(agent_migrated_engine, 2, EMAIL, source_conversation_id=conversation)

    mine = agent_memories.rows_from_conversation(1, conversation)

    assert sorted((m.id, m.status) for m in mine) == [
        (london, "active"),
        (berlin, "superseded"),
    ]
    assert [m.id for m in agent_memories.rows_from_conversation(2, conversation)] == [theirs]
    assert agent_memories.rows_from_conversation(1, 999999) == []


def _memory_id(engine: Engine, memory_text: str) -> int:
    with engine.connect() as connection:
        value: int = connection.execute(
            text("SELECT id FROM memories WHERE text = :text"), {"text": memory_text}
        ).scalar_one()
    return value


def test_an_overtaken_chain_failing_unexpectedly_is_undone_and_the_first_memory_returns(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    pune_id = seed_memory(agent_migrated_engine, 1, PUNE, memory_type="issue")
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    client = agent_client_factory(fake_store.transport, raise_server_exceptions=False)
    scripted_model.extend(
        [
            text_reply("Noted."),
            extraction_reply(
                candidate(BERLIN, "issue"), candidate(LONDON, "issue"), candidate(SMS)
            ),
            # Berlin replaces Pune.
            decision_reply("update", pune_id),
        ]
    )

    def hook(request: ModelRequest) -> None:
        calls = len(scripted_model.requests)
        if calls == 2:
            # The extraction call: a forget overtakes this extraction.
            agent_service.delete_memory(1, email_id)
        elif calls == 4:
            # London's decision: replace Berlin, whose id exists only now. Then the
            # decision for the text-message note fails with an error no code expects.
            berlin_id = _memory_id(agent_migrated_engine, BERLIN)
            scripted_model.extend(
                [
                    decision_reply("update", berlin_id),
                    RuntimeError("unexpected failure in the decision call"),
                ]
            )

    scripted_model.before_call = hook
    conversation_id = start(client, 1)
    turn(client, conversation_id, "I moved to Berlin, then London. Text me.")

    client.post(f"/conversations/{conversation_id}/end")

    assert len(scripted_model.requests) == 5
    assert _rows(agent_migrated_engine) == [(PUNE, "active", None)]


# Z3: an unexpected failure whose saved rows cannot be listed still ends the conversation


def test_an_unexpected_failure_whose_rows_cannot_be_listed_ends_with_extraction_failed(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    client = agent_client_factory(fake_store.transport, raise_server_exceptions=False)
    scripted_model.extend(
        [
            text_reply("Noted."),
            extraction_reply(candidate(SMS)),
            # SMS has EMAIL as a neighbour, so a decision call comes, and it fails.
            RuntimeError("unexpected failure in the decision call"),
        ]
    )

    def unavailable(self: Memories, customer_id: int, conversation_id: int) -> list[Any]:
        raise MemoryUnavailable("database")

    monkeypatch.setattr(Memories, "rows_from_conversation", unavailable)
    conversation_id = start(client, 1)
    turn(client, conversation_id, "Text me from now on.")

    with caplog.at_level(logging.WARNING):
        response = client.post(f"/conversations/{conversation_id}/end")

    assert response.status_code == 200
    assert (response.json()["extraction"], response.json()["memories"]) == ("failed", [])
    assert "cannot be listed" in caplog.text
