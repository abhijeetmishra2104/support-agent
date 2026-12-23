"""Feature 06, second round of review fixes, through the real service and the test database.

- P1: the "Notes from past conversations" section and `search_memory` are sent only when
  the customer has notes (since review fix T6: at least one active memory when the turn
  starts, whether or not a block was chosen);
  `forget_memory` is offered in every memories-mode turn. Full-history conversations are
  offered neither memory tool. The policy's Memory bullets are always in the instructions.
- R1: a turn that called `forget_memory` successfully (any count, none included) cuts this
  conversation off after its own lines, so neither the request nor the confirmation, which
  may name the forgotten fact, reaches the extraction.
- R2 and R9: the delete and the cutoffs happen in one transaction (`Memories.forget` takes
  an `after_delete` hook that runs inside it); conversations that ended within the last
  hour get the cutoff too; and an extraction that read its transcript before a forget
  deletes what it just saved and reports "skipped" with no memories.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from agent.llm import ModelRequest
from agent.memory import Memories
from agent.service import AgentService
from tests.agent_fakes import (
    FailingEmbedder,
    FakeStore,
    ScriptedModel,
    candidate,
    extraction_reply,
    permanent,
    text_reply,
    tool_request,
)
from tests.agent_sessions import signed_in_as
from tests.integration.agent.conftest import AgentClientFactory
from tests.integration.agent.memory_helpers import (
    EXTRACTION_MARKER,
    MEMORY_BLOCK_HEADER,
    end,
    extraction_lines,
    extraction_requests,
    first_item_content,
    insert_conversation,
    memory_rows,
    request_text,
    seed_memory,
    start,
    turn,
    turn_requests,
)

POLICY_FILE = Path(__file__).resolve().parents[3] / "docs" / "policy.md"
SECTION = "Notes from past conversations"
NO_NOTES_LINE = "No saved notes were found for this customer when this turn started."
PUNE = "The customer lives in Pune."
EMAIL = "The customer prefers email."
EMAIL_QUESTION = "How will you contact me about my email updates?"
FORGET_CONFIRMATION = "I've deleted the note that you live in Pune."


def _tool_names(request: ModelRequest) -> list[str]:
    return [str(tool["name"]) for tool in request.tools]


def _memory_bullets() -> list[str]:
    """The bullets under `## Memory` in docs/policy.md, whitespace collapsed."""
    policy = POLICY_FILE.read_text(encoding="utf-8")
    match = re.search(r"^## Memory\n(.*?)(?=^## |\Z)", policy, re.M | re.S)
    assert match, "docs/policy.md has no Memory section"
    bullets = re.findall(r"^- (.+(?:\n(?!- |\n).+)*)", match.group(1), re.M)
    assert bullets
    return [" ".join(bullet.split()) for bullet in bullets]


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


# P1: the notes section and search_memory only with a memory block


def test_without_notes_the_turn_offers_forget_memory_but_not_search_memory(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend([text_reply("Hello.")])
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Hi")

    [request] = turn_requests(scripted_model)
    assert "forget_memory" in _tool_names(request)
    assert "search_memory" not in _tool_names(request)


def test_without_notes_the_instructions_have_no_notes_section(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend([text_reply("Hello.")])
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Hi")

    [request] = turn_requests(scripted_model)
    assert SECTION not in request.instructions


def test_without_notes_the_instructions_keep_the_policy_memory_bullets(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend([text_reply("Hello.")])
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Hi")

    [request] = turn_requests(scripted_model)
    instructions = " ".join(request.instructions.split())
    for bullet in _memory_bullets():
        assert bullet in instructions, bullet


def test_a_memory_saved_after_the_first_turn_offers_search_memory_on_the_next(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend([text_reply("Hello."), text_reply("Sure.")])
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "Hi")
    # Saved after the first turn chose no notes. Review fix T6: what is offered follows
    # whether the customer has a memory when each turn starts, so search_memory and the
    # section now come; the block, chosen once on the first turn, stays empty.
    seed_memory(agent_migrated_engine, 1, EMAIL)

    turn(agent_client, conversation_id, EMAIL_QUESTION)

    second = turn_requests(scripted_model)[1]
    assert {"search_memory", "forget_memory"} <= set(_tool_names(second))
    assert SECTION in second.instructions
    assert NO_NOTES_LINE not in second.instructions
    assert not first_item_content(second).startswith(MEMORY_BLOCK_HEADER)


def test_with_notes_the_turn_offers_both_memory_tools_and_the_section(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend([text_reply("I'll email you.")])
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, EMAIL_QUESTION)

    [request] = turn_requests(scripted_model)
    assert first_item_content(request).startswith(MEMORY_BLOCK_HEADER)
    assert {"search_memory", "forget_memory"} <= set(_tool_names(request))
    assert SECTION in request.instructions


def test_with_notes_the_instructions_keep_the_policy_memory_bullets(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend([text_reply("I'll email you.")])
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, EMAIL_QUESTION)

    [request] = turn_requests(scripted_model)
    instructions = " ".join(request.instructions.split())
    for bullet in _memory_bullets():
        assert bullet in instructions, bullet


def test_with_notes_every_turn_keeps_both_tools_and_the_section(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend([text_reply("I'll email you."), text_reply("Yes.")])
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, EMAIL_QUESTION)

    turn(agent_client, conversation_id, "Thanks, anything else?")

    second = turn_requests(scripted_model)[1]
    assert {"search_memory", "forget_memory"} <= set(_tool_names(second))
    assert SECTION in second.instructions


def test_memories_that_cannot_be_recalled_still_offer_search_memory_and_the_section(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    # Review fix T6: the customer has a memory, so the turn must not claim there are none;
    # search_memory and the section are offered even though recall failed.
    seed_memory(agent_migrated_engine, 1, EMAIL)
    client = agent_client_factory(fake_store.transport, embedder=FailingEmbedder(permanent()))
    scripted_model.extend([text_reply("Hello.")])
    conversation_id = start(client, 1)

    turn(client, conversation_id, EMAIL_QUESTION)

    [request] = turn_requests(scripted_model)
    assert {"search_memory", "forget_memory"} <= set(_tool_names(request))
    assert SECTION in request.instructions
    assert NO_NOTES_LINE not in request.instructions
    assert not first_item_content(request).startswith(MEMORY_BLOCK_HEADER)


def test_a_full_history_conversation_is_offered_no_memory_tool(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend([text_reply("Hello.")])
    conversation_id = start(agent_client, 1, memory_mode="full_history")

    turn(agent_client, conversation_id, "Hi")

    [request] = turn_requests(scripted_model)
    assert "search_memory" not in _tool_names(request)
    assert "forget_memory" not in _tool_names(request)


# R1: the forget turn never reaches the extraction


def test_a_forget_confirmation_naming_the_fact_never_reaches_the_extraction(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = seed_memory(agent_migrated_engine, 1, PUNE, memory_type="issue")
    scripted_model.extend(
        [
            text_reply("Noted."),
            tool_request(("forget_memory", {"memory_id": pune_id}), call_ids=["f1"]),
            text_reply(FORGET_CONFIRMATION),
            # This answer would save Pune again if the extraction ever ran.
            extraction_reply(candidate(PUNE, "issue")),
        ]
    )
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "I live in Pune.")
    turn(agent_client, conversation_id, "Please forget that I live in Pune.")

    body = end(agent_client, conversation_id)

    assert (body["extraction"], body["memories"]) == ("ok", [])
    assert extraction_requests(scripted_model) == []
    assert memory_rows(agent_migrated_engine, 1) == []


def test_lines_after_the_forget_turn_are_still_extracted(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = seed_memory(agent_migrated_engine, 1, PUNE, memory_type="issue")
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": pune_id}), call_ids=["f1"]),
            text_reply(FORGET_CONFIRMATION),
            text_reply("Will do."),
            extraction_reply(candidate(EMAIL)),
        ]
    )
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "Please forget that I live in Pune.")
    turn(agent_client, conversation_id, "Please send updates by email.")

    end(agent_client, conversation_id)

    [request] = extraction_requests(scripted_model)
    assert extraction_lines(request) == [
        {"speaker": "customer", "text": "Please send updates by email."},
        {"speaker": "agent", "text": "Will do."},
    ]
    assert "Pune" not in request_text(request)
    assert [row.text for row in memory_rows(agent_migrated_engine, 1)] == [EMAIL]


def test_forgetting_everything_with_nothing_saved_still_cuts_off_this_conversation(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    other_open = insert_conversation(agent_migrated_engine, 1)
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": None}), call_ids=["f1"]),
            text_reply("There was nothing saved about you."),
        ]
    )
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Forget everything about me. I live in Pune.")

    assert _cutoff(agent_migrated_engine, conversation_id) is not None
    # Review fix U5: even with nothing deleted, the customer's other conversations are cut
    # off too.
    assert _cutoff(agent_migrated_engine, other_open) is not None


def test_forgetting_with_nothing_saved_keeps_that_turn_out_of_the_extraction(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": None}), call_ids=["f1"]),
            text_reply("Nothing is saved about you, and nothing from this chat will be."),
            extraction_reply(candidate(PUNE, "issue")),
        ]
    )
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "Forget everything about me. I live in Pune.")

    body = end(agent_client, conversation_id)

    assert (body["extraction"], body["memories"]) == ("ok", [])
    assert extraction_requests(scripted_model) == []
    assert memory_rows(agent_migrated_engine, 1) == []


def test_deleting_a_missing_memory_by_route_still_sets_the_cutoff(
    agent_client: TestClient, agent_migrated_engine: Engine
) -> None:
    # Review fix U5: the route still answers 404, and still cuts off the conversation.
    conversation_id = insert_conversation(agent_migrated_engine, 1)
    other_customer = insert_conversation(agent_migrated_engine, 2)

    signed_in_as(agent_client, 1)
    assert agent_client.delete("/customers/1/memories/999999").status_code == 404

    assert _cutoff(agent_migrated_engine, conversation_id) is not None
    assert _cutoff(agent_migrated_engine, other_customer) is None


# R2: recently ended conversations get the cutoff too


@pytest.mark.parametrize("route", ["one", "all"])
def test_forgetting_by_route_cuts_off_conversations_ended_within_the_hour(
    agent_client: TestClient, agent_migrated_engine: Engine, route: str
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    recent = insert_conversation(agent_migrated_engine, 1)
    _end_ago(agent_migrated_engine, recent, timedelta(minutes=10))
    old = insert_conversation(agent_migrated_engine, 1)
    _end_ago(agent_migrated_engine, old, timedelta(hours=2))
    other_customer = insert_conversation(agent_migrated_engine, 2)
    _end_ago(agent_migrated_engine, other_customer, timedelta(minutes=10))
    path = f"/customers/1/memories/{email_id}" if route == "one" else "/customers/1/memories"
    signed_in_as(agent_client, 1)

    assert agent_client.delete(path).status_code in (200, 204)

    assert _cutoff(agent_migrated_engine, recent) is not None
    assert _cutoff(agent_migrated_engine, old) is None
    assert _cutoff(agent_migrated_engine, other_customer) is None


def test_forgetting_by_tool_cuts_off_conversations_ended_within_the_hour(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    recent = insert_conversation(agent_migrated_engine, 1)
    _end_ago(agent_migrated_engine, recent, timedelta(minutes=10))
    old = insert_conversation(agent_migrated_engine, 1)
    _end_ago(agent_migrated_engine, old, timedelta(hours=2))
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": email_id}), call_ids=["f1"]),
            text_reply("Done."),
        ]
    )
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Forget how I like to be contacted.")

    assert _cutoff(agent_migrated_engine, recent) is not None
    assert _cutoff(agent_migrated_engine, old) is None


# R2: the delete and the cutoff in one transaction


@pytest.fixture
def cutoff_writes_fail(agent_migrated_engine: Engine) -> Iterator[None]:
    """Makes every change to `memory_cutoff_at` fail in the database, for one test."""
    with agent_migrated_engine.begin() as connection:
        connection.execute(
            text(
                "CREATE OR REPLACE FUNCTION test_refuse_cutoff() RETURNS trigger"
                " LANGUAGE plpgsql AS $$ BEGIN"
                " IF NEW.memory_cutoff_at IS DISTINCT FROM OLD.memory_cutoff_at THEN"
                " RAISE EXCEPTION 'cutoff refused by the test'; END IF;"
                " RETURN NEW; END $$"
            )
        )
        connection.execute(
            text(
                "CREATE TRIGGER test_refuse_cutoff BEFORE UPDATE ON conversations"
                " FOR EACH ROW EXECUTE FUNCTION test_refuse_cutoff()"
            )
        )
    try:
        yield
    finally:
        with agent_migrated_engine.begin() as connection:
            connection.execute(text("DROP TRIGGER IF EXISTS test_refuse_cutoff ON conversations"))
            connection.execute(text("DROP FUNCTION IF EXISTS test_refuse_cutoff()"))


@pytest.mark.usefixtures("cutoff_writes_fail")
@pytest.mark.parametrize("route", ["one", "all"])
def test_a_route_delete_whose_cutoff_fails_deletes_nothing(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
    route: str,
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    insert_conversation(agent_migrated_engine, 1)  # open, so a cutoff must be written
    client = signed_in_as(
        agent_client_factory(fake_store.transport, raise_server_exceptions=False), 1
    )
    path = f"/customers/1/memories/{email_id}" if route == "one" else "/customers/1/memories"

    response = client.delete(path)

    assert response.status_code >= 500
    assert [row.text for row in memory_rows(agent_migrated_engine, 1)] == [EMAIL]


@pytest.mark.usefixtures("cutoff_writes_fail")
def test_a_tool_forget_whose_cutoff_fails_deletes_nothing(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    client = agent_client_factory(fake_store.transport, raise_server_exceptions=False)
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": email_id}), call_ids=["f1"]),
            text_reply("I could not delete that right now."),
        ]
    )
    conversation_id = start(client, 1)

    client.post(
        f"/conversations/{conversation_id}/messages",
        params={"stream": "false"},
        json={"content": "Forget how I like to be contacted."},
    )

    assert [row.text for row in memory_rows(agent_migrated_engine, 1)] == [EMAIL]


# R9: Memories.forget runs a hook inside the delete's transaction


@pytest.mark.parametrize("memory_id", ["one", "all"])
def test_after_delete_runs_inside_the_delete_transaction(
    agent_memories: Memories, agent_migrated_engine: Engine, memory_id: str
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    seen: list[tuple[int, int]] = []

    def hook(session: Session) -> None:
        inside = session.execute(
            text("SELECT count(*) FROM memories WHERE customer_id = 1")
        ).scalar_one()
        # Another connection still sees the row: the delete is not committed yet.
        outside = len(memory_rows(agent_migrated_engine, 1))
        seen.append((inside, outside))

    deleted = agent_memories.forget(1, email_id if memory_id == "one" else None, after_delete=hook)

    assert deleted == 1
    assert seen == [(0, 1)]
    assert memory_rows(agent_migrated_engine, 1) == []


def test_a_failing_after_delete_hook_leaves_the_memories_in_place(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    calls: list[Session] = []

    def hook(session: Session) -> None:
        calls.append(session)
        raise RuntimeError("the cutoff could not be written")

    with pytest.raises(Exception):  # noqa: B017 (the error type is the service's choice)
        agent_memories.forget(1, email_id, after_delete=hook)

    assert len(calls) == 1
    assert [row.text for row in memory_rows(agent_migrated_engine, 1)] == [EMAIL]


def test_writes_made_by_the_after_delete_hook_commit_with_the_delete(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    conversation_id = insert_conversation(agent_migrated_engine, 1)

    def hook(session: Session) -> None:
        session.execute(
            text("UPDATE conversations SET memory_cutoff_at = now() WHERE id = :id"),
            {"id": conversation_id},
        )

    agent_memories.forget(1, email_id, after_delete=hook)

    assert _cutoff(agent_migrated_engine, conversation_id) is not None
    assert memory_rows(agent_migrated_engine, 1) == []


# R2: an extraction already under way when memories are forgotten


def test_an_extraction_overtaken_by_a_forget_keeps_nothing_it_saved(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend([text_reply("Noted."), extraction_reply(candidate(PUNE, "issue"))])
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "I live in Pune.")
    forgotten: list[int] = []

    def forget_while_extracting(request: ModelRequest) -> None:
        # The transcript has been read; the extraction is waiting on the model.
        if EXTRACTION_MARKER in request_text(request) and not forgotten:
            forgotten.append(agent_service.delete_memories(1))

    scripted_model.before_call = forget_while_extracting

    body = end(agent_client, conversation_id)

    assert forgotten == [1]
    assert (body["extraction"], body["memories"]) == ("skipped", [])
    assert memory_rows(agent_migrated_engine, 1) == []


def test_an_extraction_not_overtaken_by_a_forget_keeps_what_it_saved(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    # Guard: the re-check after the extraction must not drop memories without a forget.
    scripted_model.extend([text_reply("Noted."), extraction_reply(candidate(PUNE, "issue"))])
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "I live in Pune.")

    body = end(agent_client, conversation_id)

    assert body["extraction"] == "ok"
    assert [memory["text"] for memory in body["memories"]] == [PUNE]
    assert [row.text for row in memory_rows(agent_migrated_engine, 1)] == [PUNE]
