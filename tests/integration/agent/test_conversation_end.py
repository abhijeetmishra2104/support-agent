"""Ending conversations: on request, after 30 idle minutes, and only once (feature 06).

A conversation ends once. Marking it ended is a conditional update, so of two concurrent
ends exactly one wins and only the winner extracts. The idle sweep ends conversations whose
last message (or, with no messages, whose start) is more than 30 minutes old, at most five
per sweep, oldest first. The sweep is driven directly here by backdating rows.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta
from typing import Literal

from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from agent.conversations import mark_ended
from agent.service import AgentService
from tests.agent_fakes import ScriptedModel, candidate, extraction_reply, text_reply
from tests.integration.agent.memory_helpers import (
    conversation_end_state,
    end,
    extraction_requests,
    insert_conversation,
    memory_rows,
    start,
    turn,
)


def _age_messages(engine: Engine, conversation_id: int, minutes: float) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE messages SET created_at = now() - make_interval(secs => :secs)"
                " WHERE conversation_id = :id"
            ),
            {"secs": minutes * 60, "id": conversation_id},
        )
        connection.execute(
            text(
                "UPDATE conversations SET created_at = now() - make_interval(secs => :secs)"
                " WHERE id = :id"
            ),
            {"secs": (minutes + 5) * 60, "id": conversation_id},
        )


def _age_conversation(engine: Engine, conversation_id: int, minutes: float) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE conversations SET created_at = now() - make_interval(secs => :secs)"
                " WHERE id = :id"
            ),
            {"secs": minutes * 60, "id": conversation_id},
        )


def _with_one_turn(client: TestClient, model: ScriptedModel, customer_id: int = 1) -> int:
    model.extend([text_reply("Noted.")])
    conversation_id = start(client, customer_id)
    turn(client, conversation_id, "Please email me order updates.")
    return conversation_id


# Idle sweep


def test_a_conversation_idle_for_29_minutes_is_not_ended(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    conversation_id = _with_one_turn(agent_client, scripted_model)
    _age_messages(agent_migrated_engine, conversation_id, 29)

    agent_service.end_idle_conversations(minutes=30, limit=5)

    assert conversation_end_state(agent_migrated_engine, conversation_id) == (None, None)


def test_a_conversation_idle_for_31_minutes_is_ended_as_idle_and_extracted(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    conversation_id = _with_one_turn(agent_client, scripted_model)
    _age_messages(agent_migrated_engine, conversation_id, 31)
    scripted_model.extend([extraction_reply(candidate("The customer prefers email."))])

    agent_service.end_idle_conversations(minutes=30, limit=5)

    ended_at, reason = conversation_end_state(agent_migrated_engine, conversation_id)
    assert ended_at is not None
    assert reason == "idle"
    assert [row.text for row in memory_rows(agent_migrated_engine, 1)] == [
        "The customer prefers email."
    ]


def test_the_last_message_not_the_start_decides_idleness(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    conversation_id = _with_one_turn(agent_client, scripted_model)
    # Started two hours ago, but its messages are recent.
    _age_conversation(agent_migrated_engine, conversation_id, 120)

    agent_service.end_idle_conversations(minutes=30, limit=5)

    assert conversation_end_state(agent_migrated_engine, conversation_id) == (None, None)


def test_an_idle_conversation_without_messages_ends_without_a_model_call(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    conversation_id = start(agent_client, 1)
    _age_conversation(agent_migrated_engine, conversation_id, 31)

    agent_service.end_idle_conversations(minutes=30, limit=5)

    assert conversation_end_state(agent_migrated_engine, conversation_id)[1] == "idle"
    assert scripted_model.requests == []


def test_one_sweep_ends_at_most_five_conversations_oldest_first(
    agent_service: AgentService, agent_migrated_engine: Engine
) -> None:
    ids = [insert_conversation(agent_migrated_engine, 1) for _ in range(7)]
    for age, conversation_id in enumerate(ids):
        _age_conversation(agent_migrated_engine, conversation_id, 100 - age)

    agent_service.end_idle_conversations(minutes=30, limit=5)

    ended = [
        cid for cid in ids if conversation_end_state(agent_migrated_engine, cid)[0] is not None
    ]
    assert ended == ids[:5]


def test_an_ended_conversation_is_not_ended_again_by_the_sweep(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    conversation_id = _with_one_turn(agent_client, scripted_model)
    scripted_model.extend([extraction_reply()])
    first = end(agent_client, conversation_id)
    _age_messages(agent_migrated_engine, conversation_id, 60)

    agent_service.end_idle_conversations(minutes=30, limit=5)

    ended_at, reason = conversation_end_state(agent_migrated_engine, conversation_id)
    assert reason == "requested"
    assert ended_at is not None and first["ended_at"] is not None
    assert len(extraction_requests(scripted_model)) == 1


def test_ending_an_idle_ended_conversation_reports_it_already_ended_as_idle(
    agent_client: TestClient, agent_service: AgentService, agent_migrated_engine: Engine
) -> None:
    conversation_id = start(agent_client, 1)
    _age_conversation(agent_migrated_engine, conversation_id, 31)
    agent_service.end_idle_conversations(minutes=30, limit=5)

    body = end(agent_client, conversation_id)

    assert (body["already_ended"], body["reason"], body["extraction"]) == (True, "idle", "skipped")


def test_the_sweep_goes_on_after_one_conversation_fails_to_extract(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    failing = _with_one_turn(agent_client, scripted_model)
    working = _with_one_turn(agent_client, scripted_model, customer_id=2)
    _age_messages(agent_migrated_engine, failing, 50)
    _age_messages(agent_migrated_engine, working, 40)
    scripted_model.extend(
        [
            text_reply("not json"),
            extraction_reply(candidate("The customer prefers email.")),
        ]
    )

    agent_service.end_idle_conversations(minutes=30, limit=5)

    assert conversation_end_state(agent_migrated_engine, failing)[1] == "idle"
    assert conversation_end_state(agent_migrated_engine, working)[1] == "idle"
    assert [row.customer_id for row in memory_rows(agent_migrated_engine)] == [2]


# Ending once


def test_end_conversation_through_the_service_matches_the_route(
    agent_client: TestClient, agent_service: AgentService, scripted_model: ScriptedModel
) -> None:
    conversation_id = _with_one_turn(agent_client, scripted_model)
    scripted_model.extend([extraction_reply()])

    result = agent_service.end_conversation(conversation_id, customer_id=1)

    assert (result.conversation_id, result.reason) == (conversation_id, "requested")
    assert (result.already_ended, result.extraction, result.memories) == (False, "ok", [])
    assert isinstance(result.ended_at, datetime)


def test_mark_ended_succeeds_once(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    conversation_id = insert_conversation(agent_migrated_engine, 1)

    with agent_sessions.begin() as session:
        first = mark_ended(session, conversation_id, "requested")
    with agent_sessions.begin() as session:
        second = mark_ended(session, conversation_id, "idle")

    assert first is not None
    assert second is None
    assert conversation_end_state(agent_migrated_engine, conversation_id)[1] == "requested"


def test_two_concurrent_ends_have_exactly_one_winner(
    agent_sessions: sessionmaker[Session], agent_migrated_engine: Engine
) -> None:
    conversation_id = insert_conversation(agent_migrated_engine, 1)
    barrier = threading.Barrier(2)
    winners: list[bool] = []
    lock = threading.Lock()

    def end_it(reason: Literal["requested", "idle"]) -> None:
        barrier.wait(timeout=5)
        with agent_sessions.begin() as session:
            won = mark_ended(session, conversation_id, reason) is not None
        with lock:
            winners.append(won)

    threads = [threading.Thread(target=end_it, args=(r,)) for r in ("requested", "idle")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert sorted(winners) == [False, True]


def test_an_unknown_conversation_cannot_be_marked_ended(
    agent_sessions: sessionmaker[Session],
) -> None:
    with agent_sessions.begin() as session:
        assert mark_ended(session, 999_999, "requested") is None


def test_ended_at_is_set_by_the_database_clock(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    conversation_id = start(agent_client, 1)

    end(agent_client, conversation_id)

    ended_at, _ = conversation_end_state(agent_migrated_engine, conversation_id)
    with agent_migrated_engine.connect() as connection:
        now = connection.execute(text("SELECT now()")).scalar_one()
    assert now - ended_at < timedelta(minutes=1)
