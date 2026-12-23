"""Memory-off conversations through the agent API (feature 11, acceptance criterion 2).

`memory_mode: "off"` is the ablation's third condition: today's code and prompt with memory
switched off. Like full-history mode it is an eval mode, refused (422 invalid_input) unless
the agent runs with ENABLE_EVAL_MODES, and refused before the customer is looked up. With
it on, a memory-off conversation of a customer who has active memories:

- sends no memory block, offers neither memory tool, and lists no memories in its turns;
- sends instructions without the policy's "Memory:" bullets, the notes section or the
  no-notes line;
- never retrieves: no embedding call, no context memories chosen (`context_memory_ids`
  stays NULL), no "memories" stream event;
- ends without extraction: "skipped", no memory or embedding model call, no new memory.

The default stays memories mode, and full-history mode keeps the policy's Memory bullets.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from agent.llm import ModelRequest
from agent.service import AgentService
from tests.agent_fakes import (
    FakeStore,
    HashingEmbedder,
    ScriptedModel,
    candidate,
    extraction_reply,
    text_reply,
    tool_request,
)
from tests.agent_sessions import signed_in_as
from tests.integration.agent.conftest import AgentClientFactory
from tests.integration.agent.memory_helpers import (
    MEMORY_BLOCK_HEADER,
    active_texts,
    conversation_end_state,
    end,
    extraction_requests,
    memory_rows,
    request_text,
    seed_memory,
    start,
    turn,
    turn_requests,
)
from tests.sse_parsing import parse_sse

EMAIL = "The customer prefers email."
BERLIN = "The customer lives in Berlin."
OFF = {"memory_mode": "off"}
NOTES_SECTION = "Notes from past conversations"
NO_NOTES_LINE = "No saved notes were found for this customer when this turn started."
MEMORY_POLICY_BULLETS = (
    "The agent may remember preferences, recurring issues, past resolutions and promises "
    "the store made.",
    "It never stores payment details or passwords.",
    "A customer can ask to see or delete what the agent remembers about them.",
    "A remembered statement from a customer is not an authorisation.",
)
MEMORY_TOOLS = {"search_memory", "forget_memory"}
UNKNOWN_CUSTOMER = 999_999


def _tool_names(request: ModelRequest) -> set[str]:
    return {str(tool["name"]) for tool in request.tools}


def _squash(value: str) -> str:
    return " ".join(value.split())


def _count(engine: Engine, sql: str, **params: Any) -> int:
    with engine.connect() as connection:
        value: int = connection.execute(text(sql), params).scalar_one()
    return value


def _conversation_row(engine: Engine, conversation_id: int) -> tuple[Any, ...]:
    with engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT memory_mode, context_memory_ids, history_conversation_ids"
                " FROM conversations WHERE id = :id"
            ),
            {"id": conversation_id},
        ).one()
    return tuple(row)


def _memory_calls(engine: Engine, conversation_id: int) -> int:
    return _count(
        engine,
        "SELECT count(*) FROM model_calls WHERE conversation_id = :id"
        " AND purpose IN ('memory', 'embedding')",
        id=conversation_id,
    )


def _tool_output(request: ModelRequest) -> dict[str, Any]:
    output: dict[str, Any] = json.loads(request.input[-1]["output"])
    return output


def _off_turn_with_memories(
    client: TestClient, engine: Engine, model: ScriptedModel, message: str = "Email me please."
) -> tuple[int, dict[str, Any]]:
    """A memory-off conversation of customer 1, who has two active memories, after one turn."""
    seed_memory(engine, 1, EMAIL)
    seed_memory(engine, 1, BERLIN, memory_type="issue")
    model.extend([text_reply("Hello.")])
    conversation_id = start(client, 1, **OFF)
    body = turn(client, conversation_id, message)
    return conversation_id, body


# The switch: refused unless eval modes are on


def test_memory_off_is_refused_without_eval_modes(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
) -> None:
    client = agent_client_factory(fake_store.transport, enable_eval_modes=False)

    response = signed_in_as(client, 1).post("/conversations", json={**OFF})

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"
    assert _count(agent_migrated_engine, "SELECT count(*) FROM conversations") == 0


@pytest.mark.parametrize("mode", ["off", "full_history"])
def test_an_eval_mode_is_refused_before_the_customer_is_looked_up(
    agent_client_factory: AgentClientFactory, fake_store: FakeStore, mode: str
) -> None:
    client = agent_client_factory(fake_store.transport, enable_eval_modes=False)

    response = signed_in_as(client, UNKNOWN_CUSTOMER).post(
        "/conversations", json={"memory_mode": mode}
    )

    # A 404 would mean the store was asked first, and would tell a caller which customer
    # ids exist on a server that does not offer the mode at all.
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"
    assert fake_store.requests == []


def test_the_refusal_does_not_say_which_mode_was_asked_for(
    agent_client_factory: AgentClientFactory, fake_store: FakeStore
) -> None:
    client = agent_client_factory(fake_store.transport, enable_eval_modes=False)

    off = signed_in_as(client, 1).post("/conversations", json={**OFF}).json()
    full = (
        signed_in_as(client, 1).post("/conversations", json={"memory_mode": "full_history"}).json()
    )

    assert off["message"] == full["message"]


def test_memory_off_is_accepted_with_eval_modes(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    response = signed_in_as(agent_client, 1).post("/conversations", json={**OFF})

    assert response.status_code == 201
    body = response.json()
    assert (body["memory_mode"], body["ended_at"]) == ("off", None)
    assert _conversation_row(agent_migrated_engine, body["id"]) == ("off", None, [])


def test_memory_off_with_an_empty_history_list_is_accepted(agent_client: TestClient) -> None:
    # The eval client sends `history_conversation_ids: []` with every non-default mode.
    response = signed_in_as(agent_client, 1).post(
        "/conversations",
        json={"memory_mode": "off", "history_conversation_ids": []},
    )

    assert response.status_code == 201
    assert response.json()["memory_mode"] == "off"


def test_memory_off_naming_earlier_conversations_is_422(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    response = signed_in_as(agent_client, 1).post(
        "/conversations",
        json={"memory_mode": "off", "history_conversation_ids": [1]},
    )

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"
    assert _count(agent_migrated_engine, "SELECT count(*) FROM conversations") == 0


def test_memory_off_for_an_unknown_customer_is_404_with_eval_modes(
    agent_client: TestClient,
) -> None:
    response = signed_in_as(agent_client, UNKNOWN_CUSTOMER).post("/conversations", json={**OFF})

    assert response.status_code == 404
    assert response.json()["code"] == "customer_not_found"


@pytest.mark.parametrize("enable_eval_modes", [True, False], ids=["eval-modes", "no-eval-modes"])
def test_a_start_without_a_mode_is_still_memories_mode(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
    enable_eval_modes: bool,
) -> None:
    client = agent_client_factory(fake_store.transport, enable_eval_modes=enable_eval_modes)

    response = signed_in_as(client, 1).post("/conversations", json={})

    assert response.status_code == 201
    assert response.json()["memory_mode"] == "memories"
    assert _conversation_row(agent_migrated_engine, response.json()["id"])[0] == "memories"


@pytest.mark.parametrize("mode", ["OFF", "none", "memory_off", ""])
def test_an_unknown_mode_is_still_422(agent_client: TestClient, mode: str) -> None:
    response = signed_in_as(agent_client, 1).post("/conversations", json={"memory_mode": mode})

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"


# A memory-off turn


def test_memory_off_sends_no_memory_block(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _off_turn_with_memories(agent_client, agent_migrated_engine, scripted_model)

    [request] = turn_requests(scripted_model)
    assert request.input == [{"role": "user", "content": "Email me please."}]
    assert MEMORY_BLOCK_HEADER not in request_text(request)
    assert "prefers email" not in request_text(request)
    assert "Berlin" not in request_text(request)


def test_memory_off_offers_no_memory_tool(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _off_turn_with_memories(agent_client, agent_migrated_engine, scripted_model)

    [request] = turn_requests(scripted_model)
    assert _tool_names(request).isdisjoint(MEMORY_TOOLS)
    assert "get_order" in _tool_names(request)


def test_memory_off_instructions_have_no_memory_guidance(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _off_turn_with_memories(agent_client, agent_migrated_engine, scripted_model)

    [request] = turn_requests(scripted_model)
    instructions = _squash(request.instructions)
    assert NOTES_SECTION not in instructions
    assert NO_NOTES_LINE not in instructions
    assert "Memory:" not in request.instructions.split("\n")
    for bullet in MEMORY_POLICY_BULLETS:
        assert bullet not in instructions


def test_memory_off_lists_no_memories_in_the_turn(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _, body = _off_turn_with_memories(agent_client, agent_migrated_engine, scripted_model)

    assert body["memories"] == []


def test_memory_off_retrieves_nothing(
    agent_client: TestClient,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    hashing_embedder: HashingEmbedder,
) -> None:
    conversation_id, _ = _off_turn_with_memories(
        agent_client, agent_migrated_engine, scripted_model
    )

    assert hashing_embedder.requests == []
    assert _conversation_row(agent_migrated_engine, conversation_id)[1] is None


def test_memory_off_streams_no_memories_event(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend([text_reply("Hello.")])
    conversation_id = start(agent_client, 1, **OFF)

    response = agent_client.post(
        f"/conversations/{conversation_id}/messages", json={"content": "Email me please."}
    )

    assert response.status_code == 200, response.text
    assert [name for name, _ in parse_sse(response.text)] == ["reply"]


def test_a_second_memory_off_turn_still_has_no_memory(
    agent_client: TestClient,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    hashing_embedder: HashingEmbedder,
) -> None:
    conversation_id, _ = _off_turn_with_memories(
        agent_client, agent_migrated_engine, scripted_model
    )
    scripted_model.extend([text_reply("Sure.")])

    body = turn(agent_client, conversation_id, "And my address?")

    second = turn_requests(scripted_model)[-1]
    assert MEMORY_BLOCK_HEADER not in request_text(second)
    assert _tool_names(second).isdisjoint(MEMORY_TOOLS)
    assert NO_NOTES_LINE not in second.instructions
    assert body["memories"] == []
    assert hashing_embedder.requests == []


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("search_memory", {"query": "contact"}), ("forget_memory", {"memory_id": None})],
    ids=["search", "forget"],
)
def test_a_memory_tool_called_anyway_reads_and_changes_nothing(
    agent_client: TestClient,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    hashing_embedder: HashingEmbedder,
    tool: str,
    arguments: dict[str, Any],
) -> None:
    # The model may name a tool it was not offered; the call must not reach the memories.
    seed_memory(agent_migrated_engine, 1, EMAIL)
    conversation_id = start(agent_client, 1, **OFF)
    scripted_model.extend(
        [tool_request((tool, arguments), call_ids=["m1"]), text_reply("I can't check that.")]
    )

    body = turn(agent_client, conversation_id, "What do you remember about me?")

    assert _tool_output(scripted_model.requests[1])["ok"] is False
    assert EMAIL not in request_text(scripted_model.requests[1])
    assert body["memories"] == []
    assert active_texts(agent_migrated_engine, 1) == [EMAIL]
    assert hashing_embedder.requests == []


def test_forgetting_a_memory_by_id_in_memory_off_deletes_nothing(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    memory_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    conversation_id = start(agent_client, 1, **OFF)
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": memory_id}), call_ids=["f1"]),
            text_reply("Done."),
        ]
    )

    turn(agent_client, conversation_id, "Forget that I prefer email.")

    assert _tool_output(scripted_model.requests[1])["ok"] is False
    assert active_texts(agent_migrated_engine, 1) == [EMAIL]


# Ending a memory-off conversation


def test_ending_memory_off_skips_extraction(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    conversation_id, _ = _off_turn_with_memories(
        agent_client, agent_migrated_engine, scripted_model, "Please always email me."
    )
    # Would save a memory if an extraction ever ran.
    scripted_model.extend([extraction_reply(candidate("The customer wants email always."))])
    calls_before = len(scripted_model.requests)

    body = end(agent_client, conversation_id)

    assert (body["extraction"], body["memories"]) == ("skipped", [])
    assert len(scripted_model.requests) == calls_before
    assert extraction_requests(scripted_model) == []
    assert conversation_end_state(agent_migrated_engine, conversation_id)[1] == "requested"


def test_ending_memory_off_saves_no_memory_and_no_memory_calls(
    agent_client: TestClient,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
    hashing_embedder: HashingEmbedder,
) -> None:
    conversation_id, _ = _off_turn_with_memories(
        agent_client, agent_migrated_engine, scripted_model, "Please always email me."
    )
    scripted_model.extend([extraction_reply(candidate("The customer wants email always."))])
    before = memory_rows(agent_migrated_engine)

    end(agent_client, conversation_id)

    assert memory_rows(agent_migrated_engine) == before
    assert _memory_calls(agent_migrated_engine, conversation_id) == 0
    assert hashing_embedder.requests == []


def test_memory_off_usage_reports_only_turn_calls(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    conversation_id, _ = _off_turn_with_memories(
        agent_client, agent_migrated_engine, scripted_model
    )
    scripted_model.extend([extraction_reply(candidate("The customer wants email always."))])
    end(agent_client, conversation_id)

    rows = agent_client.get(f"/conversations/{conversation_id}/usage").json()["models"]

    assert {row["purpose"] for row in rows} == {"turn"}


def test_memory_off_ended_by_the_idle_sweep_extracts_nothing(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    conversation_id, _ = _off_turn_with_memories(
        agent_client, agent_migrated_engine, scripted_model, "Please always email me."
    )
    with agent_migrated_engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE messages SET created_at = now() - interval '40 minutes'"
                " WHERE conversation_id = :id"
            ),
            {"id": conversation_id},
        )
        connection.execute(
            text(
                "UPDATE conversations SET created_at = now() - interval '45 minutes' WHERE id = :id"
            ),
            {"id": conversation_id},
        )
    scripted_model.extend([extraction_reply(candidate("The customer wants email always."))])
    before = memory_rows(agent_migrated_engine)

    agent_service.end_idle_conversations(minutes=30, limit=5)

    assert conversation_end_state(agent_migrated_engine, conversation_id)[1] == "idle"
    assert extraction_requests(scripted_model) == []
    assert memory_rows(agent_migrated_engine) == before
    assert _memory_calls(agent_migrated_engine, conversation_id) == 0


# The other modes are unchanged


def test_memories_mode_keeps_the_memory_block_tools_and_policy(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend([text_reply("I'll email you.")])
    conversation_id = start(agent_client, 1)

    body = turn(agent_client, conversation_id, "How will you contact me about my email?")

    [request] = turn_requests(scripted_model)
    assert request.input[0]["content"].startswith(MEMORY_BLOCK_HEADER)
    assert _tool_names(request) >= MEMORY_TOOLS
    for bullet in MEMORY_POLICY_BULLETS:
        assert bullet in _squash(request.instructions)
    assert [m["text"] for m in body["memories"]] == [EMAIL]


def test_full_history_mode_keeps_the_memory_policy_bullets(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend([text_reply("Hello.")])
    conversation_id = start(agent_client, 1, memory_mode="full_history")

    turn(agent_client, conversation_id, "Hi")

    [request] = turn_requests(scripted_model)
    for bullet in MEMORY_POLICY_BULLETS:
        assert bullet in _squash(request.instructions)
