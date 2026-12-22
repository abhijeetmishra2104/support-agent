"""A query for one customer never returns another customer's memory (AC1).

Customers 1 and 2 hold near-identical memories, so only the customer filter can keep them
apart: similarity alone would mix them. Every way in is tried: recall, list, forget, the
update step's neighbours, the memory block, both memory tools and the memory routes.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from sqlalchemy import Engine

from agent.memory import EndedConversation, Memories, TranscriptLine
from tests.agent_fakes import (
    ScriptedModel,
    candidate,
    decision_reply,
    extraction_reply,
    text_reply,
    tool_request,
)
from tests.agent_sessions import signed_in_as
from tests.integration.agent.memory_helpers import (
    active_texts,
    end,
    first_item_content,
    insert_conversation,
    memory_rows,
    request_text,
    seed_memory,
    start,
    turn,
)

ADA_EMAIL = "The customer prefers email for order updates."
# Nearly the same words, plus a marker that must never reach customer 1's side.
GRACE_EMAIL = "The customer prefers email for order updates, Grace-only-marker."
GRACE_MARKER = "Grace-only-marker"


def _seed_both(engine: Engine) -> tuple[int, int]:
    return seed_memory(engine, 1, ADA_EMAIL), seed_memory(engine, 2, GRACE_EMAIL)


def _lines(*texts: str) -> list[TranscriptLine]:
    """Customer and agent lines, alternating, starting with the customer."""
    return [
        TranscriptLine(speaker="customer" if i % 2 == 0 else "agent", text=text)
        for i, text in enumerate(texts)
    ]


# The memory interface


def test_recall_returns_only_the_customers_own_memory(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    ada_id, grace_id = _seed_both(agent_migrated_engine)

    assert [m.id for m in agent_memories.recall(1, "email order updates")] == [ada_id]
    assert [m.id for m in agent_memories.recall(2, "email order updates")] == [grace_id]


def test_recall_for_a_customer_without_memories_is_empty_even_when_others_match(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    _seed_both(agent_migrated_engine)

    assert agent_memories.recall(50, "email order updates") == []


def test_recalled_memories_belong_to_the_customer_asked_about(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    _seed_both(agent_migrated_engine)
    for i in range(6):
        seed_memory(agent_migrated_engine, 2, f"The customer prefers email number {i}.")

    recalled = agent_memories.recall(1, "email", limit=5)

    assert {m.customer_id for m in recalled} == {1}


def test_list_memories_returns_only_the_customers_own(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    ada_id, _ = _seed_both(agent_migrated_engine)

    assert [m.id for m in agent_memories.list_memories(1)] == [ada_id]


def test_list_memories_by_id_drops_another_customers_id(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    ada_id, grace_id = _seed_both(agent_migrated_engine)

    listed = agent_memories.list_memories(1, ids=[ada_id, grace_id])

    assert [m.id for m in listed] == [ada_id]


def test_forgetting_another_customers_memory_deletes_nothing(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    _, grace_id = _seed_both(agent_migrated_engine)

    deleted = agent_memories.forget(1, grace_id)

    assert deleted == 0
    assert [row.id for row in memory_rows(agent_migrated_engine, 2)] == [grace_id]


def test_forgetting_everything_for_one_customer_leaves_the_other_untouched(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    _, grace_id = _seed_both(agent_migrated_engine)

    deleted = agent_memories.forget(1, None)

    assert deleted == 1
    assert memory_rows(agent_migrated_engine, 1) == []
    assert [row.id for row in memory_rows(agent_migrated_engine, 2)] == [grace_id]


def test_a_customer_with_no_memories_adds_without_a_decision_even_if_others_match(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    # Another customer's similar memory is no neighbour: no add/update/skip call is made.
    seed_memory(agent_migrated_engine, 2, GRACE_EMAIL)
    conversation_id = insert_conversation(agent_migrated_engine, 1)
    scripted_model.extend([extraction_reply(candidate(ADA_EMAIL))])

    agent_memories.remember(
        1, EndedConversation(id=conversation_id, lines=_lines("Email me please.", "Will do."))
    )

    assert len(scripted_model.requests) == 1
    assert active_texts(agent_migrated_engine, 1) == [ADA_EMAIL]


def test_the_update_decision_sees_only_the_customers_own_neighbours(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _seed_both(agent_migrated_engine)
    conversation_id = insert_conversation(agent_migrated_engine, 1)
    scripted_model.extend(
        [
            extraction_reply(candidate("The customer prefers email for all order updates.")),
            decision_reply("skip"),
        ]
    )

    agent_memories.remember(
        1, EndedConversation(id=conversation_id, lines=_lines("Email me.", "Noted."))
    )

    decision = request_text(scripted_model.requests[1])
    assert ADA_EMAIL in decision
    assert GRACE_MARKER not in decision


def test_an_update_naming_another_customers_memory_changes_neither(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    ada_id, grace_id = _seed_both(agent_migrated_engine)
    conversation_id = insert_conversation(agent_migrated_engine, 1)
    scripted_model.extend(
        [
            extraction_reply(candidate("The customer now prefers SMS for order updates.")),
            decision_reply("update", grace_id),
        ]
    )

    agent_memories.remember(1, EndedConversation(id=conversation_id, lines=_lines("Text me.")))

    rows = {row.id: row for row in memory_rows(agent_migrated_engine)}
    assert rows[grace_id].status == "active"
    assert rows[ada_id].status == "active"
    assert active_texts(agent_migrated_engine, 1) == [ADA_EMAIL]


# Through the API


def test_the_memory_block_holds_only_the_customers_own_memories(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _seed_both(agent_migrated_engine)
    scripted_model.extend([text_reply("I'll email you.")])
    conversation_id = start(agent_client, 1)

    body = turn(agent_client, conversation_id, "How will you send me order updates?")

    assert GRACE_MARKER not in first_item_content(scripted_model.requests[0])
    assert [m["text"] for m in body["memories"]] == [ADA_EMAIL]


def test_search_memory_finds_only_the_session_customers_memories(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _seed_both(agent_migrated_engine)
    scripted_model.extend(
        [
            tool_request(("search_memory", {"query": "email order updates"}), call_ids=["s1"]),
            text_reply("You prefer email."),
        ]
    )
    conversation_id = start(agent_client, 1)

    body = turn(agent_client, conversation_id, "What do you remember about me?")

    output = scripted_model.requests[1].input[-1]["output"]
    assert GRACE_MARKER not in output
    assert [m["text"] for m in json.loads(output)["data"]] == [ADA_EMAIL]
    assert GRACE_MARKER not in json.dumps(body)


def test_forget_memory_cannot_delete_another_customers_memory(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _, grace_id = _seed_both(agent_migrated_engine)
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": grace_id}), call_ids=["f1"]),
            text_reply("I could not find that note."),
        ]
    )
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, f"Forget note {grace_id}.")

    output = json.loads(scripted_model.requests[1].input[-1]["output"])
    assert (output["ok"], output["error"]) == (False, "memory_not_found")
    assert [row.id for row in memory_rows(agent_migrated_engine, 2)] == [grace_id]


def test_forget_memory_null_deletes_only_the_session_customers_memories(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _, grace_id = _seed_both(agent_migrated_engine)
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": None}), call_ids=["f1"]),
            text_reply("Done, I have forgotten everything."),
        ]
    )
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Forget everything about me.")

    output = json.loads(scripted_model.requests[1].input[-1]["output"])
    assert output == {"ok": True, "data": {"deleted": 1}}
    assert memory_rows(agent_migrated_engine, 1) == []
    assert [row.id for row in memory_rows(agent_migrated_engine, 2)] == [grace_id]


def test_listing_one_customers_memories_shows_none_of_anothers(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    ada_id, _ = _seed_both(agent_migrated_engine)

    signed_in_as(agent_client, 1)
    response = agent_client.get("/customers/1/memories")

    assert response.status_code == 200
    assert [m["id"] for m in response.json()["memories"]] == [ada_id]


def test_deleting_another_customers_memory_by_route_is_404_and_keeps_it(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    _, grace_id = _seed_both(agent_migrated_engine)

    signed_in_as(agent_client, 1)
    response = agent_client.delete(f"/customers/1/memories/{grace_id}")

    assert response.status_code == 404
    assert response.json()["code"] == "memory_not_found"
    assert [row.id for row in memory_rows(agent_migrated_engine, 2)] == [grace_id]


def test_memories_extracted_from_a_conversation_belong_to_its_customer(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend([text_reply("Noted."), extraction_reply(candidate(ADA_EMAIL))])
    conversation_id = start(agent_client, 2)
    turn(agent_client, conversation_id, "Please email me order updates.")

    end(agent_client, conversation_id)

    assert [row.customer_id for row in memory_rows(agent_migrated_engine)] == [2]
