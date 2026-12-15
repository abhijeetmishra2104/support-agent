"""Add, update or skip: a corrected fact replaces the old one (AC4).

"I moved to Berlin" after "I live in Pune" leaves Berlin active and Pune superseded,
pointing at Berlin. Pune is kept for audit but never recalled, listed or put in a memory
block. The decision call sees only the customer's own active neighbours; a decision naming
anything else, or one that cannot be read, drops the candidate and changes nothing.
"""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import Engine

from agent.llm import ModelResponse
from agent.memory import EndedConversation, Memories, TranscriptLine
from tests.agent_fakes import (
    ScriptedModel,
    candidate,
    decision_reply,
    extraction_reply,
    text_reply,
    transient,
)
from tests.integration.agent.memory_helpers import (
    active_texts,
    block_notes,
    end,
    first_item_content,
    insert_conversation,
    memory_rows,
    request_text,
    seed_memory,
    start,
    turn,
)

PUNE = "The customer lives in Pune."
BERLIN = "The customer lives in Berlin now."


def _conversation(engine: Engine, customer_id: int, *texts: str) -> EndedConversation:
    lines = [
        TranscriptLine(speaker="customer" if i % 2 == 0 else "agent", text=text)
        for i, text in enumerate(texts)
    ]
    return EndedConversation(id=insert_conversation(engine, customer_id), lines=lines)


def _plant_pune(memories: Memories, engine: Engine, model: ScriptedModel) -> int:
    model.extend([extraction_reply(candidate(PUNE, "issue"))])
    [pune] = memories.remember(1, _conversation(engine, 1, "I live in Pune.", "Noted."))
    return pune.id


def _move_to_berlin(
    memories: Memories, engine: Engine, model: ScriptedModel, *decision: ModelResponse | Exception
) -> list[int]:
    model.extend([extraction_reply(candidate(BERLIN, "issue")), *decision])
    added = memories.remember(1, _conversation(engine, 1, "I moved to Berlin.", "Updated."))
    return [memory.id for memory in added]


# The first fact


def test_the_first_fact_is_added_without_a_decision_call(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _plant_pune(agent_memories, agent_migrated_engine, scripted_model)

    assert len(scripted_model.requests) == 1
    [row] = memory_rows(agent_migrated_engine, 1)
    assert (row.text, row.type, row.status, row.superseded_by) == (PUNE, "issue", "active", None)


# AC4: Berlin replaces Pune


def test_a_corrected_fact_leaves_one_active_and_one_superseded_memory(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = _plant_pune(agent_memories, agent_migrated_engine, scripted_model)

    [berlin_id] = _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, decision_reply("update", pune_id)
    )

    rows = {row.id: row for row in memory_rows(agent_migrated_engine, 1)}
    assert len(rows) == 2
    assert (rows[berlin_id].text, rows[berlin_id].status) == (BERLIN, "active")
    assert (rows[pune_id].status, rows[pune_id].superseded_by) == ("superseded", berlin_id)


def test_the_decision_call_is_shown_the_old_fact_and_the_new_one(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = _plant_pune(agent_memories, agent_migrated_engine, scripted_model)

    _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, decision_reply("update", pune_id)
    )

    decision = scripted_model.requests[-1]
    assert decision.text_format is not None
    assert PUNE in request_text(decision)
    assert BERLIN in request_text(decision)


def test_a_superseded_memory_is_never_recalled(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = _plant_pune(agent_memories, agent_migrated_engine, scripted_model)
    _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, decision_reply("update", pune_id)
    )

    recalled = agent_memories.recall(1, "Where does the customer live, Pune?")

    assert [m.text for m in recalled] == [BERLIN]
    assert {m.status for m in recalled} == {"active"}


def test_a_superseded_memory_is_never_listed(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = _plant_pune(agent_memories, agent_migrated_engine, scripted_model)
    _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, decision_reply("update", pune_id)
    )

    assert [m.text for m in agent_memories.list_memories(1)] == [BERLIN]
    assert agent_memories.list_memories(1, ids=[pune_id]) == []


def test_a_superseded_memory_is_never_shown_by_the_route_or_in_the_block(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    berlin_id = seed_memory(agent_migrated_engine, 1, BERLIN, memory_type="issue")
    seed_memory(
        agent_migrated_engine,
        1,
        PUNE,
        memory_type="issue",
        status="superseded",
        superseded_by=berlin_id,
    )
    scripted_model.extend([text_reply("Your address is in Berlin.")])
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Do you have my city, Pune or Berlin?")
    listed = agent_client.get("/customers/1/memories").json()["memories"]

    assert [m["text"] for m in listed] == [BERLIN]
    assert [n["note"] for n in block_notes(first_item_content(scripted_model.requests[0]))] == [
        BERLIN
    ]


def test_berlin_replaces_pune_across_two_conversations_through_the_api(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend([text_reply("Noted."), extraction_reply(candidate(PUNE, "issue"))])
    first = start(agent_client, 1)
    turn(agent_client, first, "I live in Pune.")
    [pune] = end(agent_client, first)["memories"]

    scripted_model.extend(
        [
            text_reply("Thanks for the update."),
            extraction_reply(candidate(BERLIN, "issue")),
            decision_reply("update", pune["id"]),
        ]
    )
    second = start(agent_client, 1)
    turn(agent_client, second, "I moved to Berlin.")
    [berlin] = end(agent_client, second)["memories"]

    listed = agent_client.get("/customers/1/memories").json()["memories"]
    assert [m["id"] for m in listed] == [berlin["id"]]
    rows = {row.id: row for row in memory_rows(agent_migrated_engine, 1)}
    assert (rows[pune["id"]].status, rows[pune["id"]].superseded_by) == (
        "superseded",
        berlin["id"],
    )


# Add and skip


def test_add_keeps_both_facts_active(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _plant_pune(agent_memories, agent_migrated_engine, scripted_model)

    added = _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, decision_reply("add")
    )

    assert len(added) == 1
    assert sorted(active_texts(agent_migrated_engine, 1)) == sorted([PUNE, BERLIN])


def test_skip_adds_nothing(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _plant_pune(agent_memories, agent_migrated_engine, scripted_model)

    added = _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, decision_reply("skip")
    )

    assert added == []
    assert active_texts(agent_migrated_engine, 1) == [PUNE]


# Decisions that cannot be followed drop the candidate


def _assert_unchanged(engine: Engine, pune_id: int) -> None:
    [row] = memory_rows(engine, 1)
    assert (row.id, row.status, row.superseded_by) == (pune_id, "active", None)


def test_update_naming_an_unknown_id_drops_the_candidate(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = _plant_pune(agent_memories, agent_migrated_engine, scripted_model)

    added = _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, decision_reply("update", 99_999)
    )

    assert added == []
    _assert_unchanged(agent_migrated_engine, pune_id)


def test_update_naming_another_customers_memory_drops_the_candidate(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    other_id = seed_memory(agent_migrated_engine, 2, "The customer lives in Pune too.")
    pune_id = _plant_pune(agent_memories, agent_migrated_engine, scripted_model)

    added = _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, decision_reply("update", other_id)
    )

    assert added == []
    _assert_unchanged(agent_migrated_engine, pune_id)
    [other] = memory_rows(agent_migrated_engine, 2)
    assert (other.status, other.superseded_by) == ("active", None)


def test_update_without_an_id_drops_the_candidate(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = _plant_pune(agent_memories, agent_migrated_engine, scripted_model)

    added = _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, decision_reply("update", None)
    )

    assert added == []
    _assert_unchanged(agent_migrated_engine, pune_id)


def test_update_naming_a_superseded_memory_drops_the_candidate(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = _plant_pune(agent_memories, agent_migrated_engine, scripted_model)
    old_id = seed_memory(
        agent_migrated_engine,
        1,
        "The customer lived in Mumbai.",
        status="superseded",
        superseded_by=pune_id,
    )

    added = _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, decision_reply("update", old_id)
    )

    assert added == []
    assert active_texts(agent_migrated_engine, 1) == [PUNE]


def test_an_unknown_action_drops_the_candidate(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = _plant_pune(agent_memories, agent_migrated_engine, scripted_model)

    added = _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, decision_reply("replace", pune_id)
    )

    assert added == []
    _assert_unchanged(agent_migrated_engine, pune_id)


def test_an_unreadable_decision_drops_the_candidate(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = _plant_pune(agent_memories, agent_migrated_engine, scripted_model)

    added = _move_to_berlin(
        agent_memories, agent_migrated_engine, scripted_model, text_reply("update it please")
    )

    assert added == []
    _assert_unchanged(agent_migrated_engine, pune_id)


def test_a_failed_decision_call_drops_the_candidate(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = _plant_pune(agent_memories, agent_migrated_engine, scripted_model)

    added = _move_to_berlin(
        agent_memories,
        agent_migrated_engine,
        scripted_model,
        transient(),
        transient(),
        transient(),
    )

    assert added == []
    _assert_unchanged(agent_migrated_engine, pune_id)


def test_the_neighbours_shown_are_at_most_five_active_memories(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    for i in range(7):
        seed_memory(agent_migrated_engine, 1, f"The customer lives in city number {i}.")
    superseded = "The customer lives in a superseded-marker town."
    seed_memory(agent_migrated_engine, 1, superseded, status="superseded")

    _move_to_berlin(agent_memories, agent_migrated_engine, scripted_model, decision_reply("skip"))

    decision = request_text(scripted_model.requests[-1])
    assert sum(f"city number {i}" in decision for i in range(7)) == 5
    assert "superseded-marker" not in decision
