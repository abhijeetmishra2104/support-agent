"""Feature 06, third round of review fixes, through the real service and the test database.

- T5: `Memories.remember` reports what it saved even when it then fails
  (`ExtractionFailed.saved`), and `Memories.undo(customer_id, memory_ids, *, after=None)`
  deletes exactly those rows, reactivating the memory each one replaced, in one
  transaction and only for that customer.
- T6: search_memory and the notes section follow `Memories.has_active` at the start of
  each turn; a failed first-turn recall stores no choice, so the next turn recalls again;
  "No saved notes were found for this customer when this turn started." is sent only when
  there really are none.
- T7: a turn that asked to forget is cut off even when the forget failed, and at once when
  nothing was deleted.
- T8: an extraction overtaken by a forget undoes what it saved, a replacement included
  (the replaced memory comes back) and a partial save before a failure included.
- A non-streamed turn that asked to forget has its cutoff written before the response
  goes out, and a failure writing it is an `internal_error` response, as the streamed
  turn's closing `error` event already is; nothing is left to garbage collection.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from agent.llm import ModelRequest
from agent.memory import EndedConversation, ExtractionFailed, Memories, TranscriptLine
from agent.service import AgentService
from tests.agent_fakes import (
    FailingEmbedder,
    FakeStore,
    ScriptedModel,
    candidate,
    decision_reply,
    extraction_reply,
    permanent,
    text_reply,
    tool_request,
)
from tests.integration.agent.conftest import AgentClientFactory
from tests.integration.agent.memory_helpers import (
    EXTRACTION_MARKER,
    MEMORY_BLOCK_HEADER,
    block_notes,
    end,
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
from tests.sse_parsing import parse_sse

SECTION = "Notes from past conversations"
NO_NOTES_LINE = "No saved notes were found for this customer when this turn started."
OLD_NO_NOTES_LINE = "Saved notes about this customer: none."
EMAIL = "The customer prefers email."
EMAIL_QUESTION = "How will you contact me about my email updates?"
SMS = "The customer prefers text messages."
PUNE = "The customer lives in Pune."
BERLIN = "The customer lives in Berlin now."
LONDON = "The customer lives in London."
REFUSED_TEXT = "The customer wants parcels left at the back door."


def _tool_names(request: ModelRequest) -> list[str]:
    return [str(tool["name"]) for tool in request.tools]


def _cutoff(engine: Engine, conversation_id: int) -> datetime | None:
    with engine.connect() as connection:
        value: datetime | None = connection.execute(
            text("SELECT memory_cutoff_at FROM conversations WHERE id = :id"),
            {"id": conversation_id},
        ).scalar_one()
    return value


def _context_ids(engine: Engine, conversation_id: int) -> Any:
    with engine.connect() as connection:
        return connection.execute(
            text("SELECT context_memory_ids FROM conversations WHERE id = :id"),
            {"id": conversation_id},
        ).scalar_one()


def _rows(engine: Engine, customer_id: int = 1) -> list[tuple[str, str, int | None]]:
    return [(row.text, row.status, row.superseded_by) for row in memory_rows(engine, customer_id)]


def _ended(engine: Engine, *lines: tuple[str, str]) -> EndedConversation:
    transcript = [TranscriptLine(speaker=speaker, text=said) for speaker, said in lines]  # type: ignore[arg-type]
    return EndedConversation(id=insert_conversation(engine, 1), lines=transcript)


@pytest.fixture
def inserts_of_refused_text_fail(agent_migrated_engine: Engine) -> Iterator[None]:
    """Makes the database refuse to insert a memory whose text is REFUSED_TEXT."""
    with agent_migrated_engine.begin() as connection:
        connection.execute(
            text(
                "CREATE OR REPLACE FUNCTION test_refuse_memory() RETURNS trigger"
                " LANGUAGE plpgsql AS $$ BEGIN"
                " RAISE EXCEPTION 'memory insert refused by the test'; END $$"
            )
        )
        connection.execute(
            text(
                "CREATE TRIGGER test_refuse_memory BEFORE INSERT ON memories FOR EACH ROW"
                f" WHEN (NEW.text = '{REFUSED_TEXT}') EXECUTE FUNCTION test_refuse_memory()"
            )
        )
    try:
        yield
    finally:
        with agent_migrated_engine.begin() as connection:
            connection.execute(text("DROP TRIGGER IF EXISTS test_refuse_memory ON memories"))
            connection.execute(text("DROP FUNCTION IF EXISTS test_refuse_memory()"))


@pytest.fixture
def memory_deletes_fail(agent_migrated_engine: Engine) -> Iterator[None]:
    """Makes every delete from `memories` fail, for one test."""
    with agent_migrated_engine.begin() as connection:
        connection.execute(
            text(
                "CREATE OR REPLACE FUNCTION test_refuse_delete() RETURNS trigger"
                " LANGUAGE plpgsql AS $$ BEGIN"
                " RAISE EXCEPTION 'memory delete refused by the test'; END $$"
            )
        )
        connection.execute(
            text(
                "CREATE TRIGGER test_refuse_delete BEFORE DELETE ON memories FOR EACH ROW"
                " EXECUTE FUNCTION test_refuse_delete()"
            )
        )
    try:
        yield
    finally:
        with agent_migrated_engine.begin() as connection:
            connection.execute(text("DROP TRIGGER IF EXISTS test_refuse_delete ON memories"))
            connection.execute(text("DROP FUNCTION IF EXISTS test_refuse_delete()"))


# T5: remember reports a partial save


@pytest.mark.usefixtures("inserts_of_refused_text_fail")
def test_a_failed_extraction_reports_what_it_saved_before_failing(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    # Once SMS is saved it is REFUSED_TEXT's neighbour, so the second candidate needs an
    # add/update/skip decision before its insert is refused.
    scripted_model.extend(
        [extraction_reply(candidate(SMS), candidate(REFUSED_TEXT)), decision_reply("add")]
    )
    conversation = _ended(
        agent_migrated_engine,
        ("customer", "Text me, and leave parcels at the back."),
        ("agent", "OK."),
    )

    with pytest.raises(ExtractionFailed) as raised:
        agent_memories.remember(1, conversation)

    assert [memory.text for memory in raised.value.saved] == [SMS]
    assert [row.text for row in memory_rows(agent_migrated_engine, 1)] == [SMS]


def test_an_extraction_that_fails_before_saving_reports_nothing_saved(
    agent_memories: Memories, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend([text_reply("not json")])
    conversation = _ended(agent_migrated_engine, ("customer", "Text me."), ("agent", "OK."))

    with pytest.raises(ExtractionFailed) as raised:
        agent_memories.remember(1, conversation)

    assert raised.value.saved == []


# T5: Memories.undo


def test_undo_deletes_an_added_memory(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    sms_id = seed_memory(agent_migrated_engine, 1, SMS)

    agent_memories.undo(1, [sms_id])

    assert [row.id for row in memory_rows(agent_migrated_engine, 1)] == [email_id]


def test_undo_brings_back_the_memory_a_replacement_superseded(
    agent_memories: Memories, agent_migrated_engine: Engine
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

    agent_memories.undo(1, [berlin_id])

    assert _rows(agent_migrated_engine) == [(PUNE, "active", None)]


def test_undo_deletes_no_chain_and_reactivates_only_the_direct_predecessor(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    berlin_id = seed_memory(agent_migrated_engine, 1, BERLIN, memory_type="issue")
    pune_id = seed_memory(
        agent_migrated_engine,
        1,
        PUNE,
        memory_type="issue",
        status="superseded",
        superseded_by=berlin_id,
    )
    seed_memory(
        agent_migrated_engine,
        1,
        LONDON,
        memory_type="issue",
        status="superseded",
        superseded_by=pune_id,
    )

    agent_memories.undo(1, [berlin_id])

    assert _rows(agent_migrated_engine) == [
        (PUNE, "active", None),
        (LONDON, "superseded", pune_id),
    ]


def test_undo_of_a_memory_whose_predecessor_is_gone_still_deletes_it(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    berlin_id = seed_memory(agent_migrated_engine, 1, BERLIN, memory_type="issue")

    agent_memories.undo(1, [berlin_id])

    assert memory_rows(agent_migrated_engine, 1) == []


def test_undo_never_touches_another_customers_rows(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    theirs_new = seed_memory(agent_migrated_engine, 2, BERLIN, memory_type="issue")
    seed_memory(
        agent_migrated_engine,
        2,
        PUNE,
        memory_type="issue",
        status="superseded",
        superseded_by=theirs_new,
    )

    agent_memories.undo(1, [theirs_new])

    assert _rows(agent_migrated_engine, 2) == [
        (BERLIN, "active", None),
        (PUNE, "superseded", theirs_new),
    ]


def test_undo_runs_its_hook_inside_the_same_transaction(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    sms_id = seed_memory(agent_migrated_engine, 1, SMS)
    seen: list[tuple[int, int]] = []

    def after(session: Session) -> None:
        inside = session.execute(
            text("SELECT count(*) FROM memories WHERE customer_id = 1")
        ).scalar_one()
        seen.append((inside, len(memory_rows(agent_migrated_engine, 1))))

    agent_memories.undo(1, [sms_id], after=after)

    assert seen == [(0, 1)]


def test_a_failing_undo_hook_leaves_every_row_as_it_was(
    agent_memories: Memories, agent_migrated_engine: Engine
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
    calls: list[Session] = []

    def after(session: Session) -> None:
        calls.append(session)
        raise RuntimeError("the hook failed")

    with pytest.raises(Exception):  # noqa: B017 (the error type is the service's choice)
        agent_memories.undo(1, [berlin_id], after=after)

    assert len(calls) == 1
    assert _rows(agent_migrated_engine) == [
        (BERLIN, "active", None),
        (PUNE, "superseded", berlin_id),
    ]


# T6: Memories.has_active


def test_has_active_is_false_for_a_customer_with_no_memories(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    seed_memory(agent_migrated_engine, 2, EMAIL)

    assert agent_memories.has_active(1) is False


def test_has_active_is_true_with_one_active_memory(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)

    assert agent_memories.has_active(1) is True


def test_has_active_ignores_superseded_memories(
    agent_memories: Memories, agent_migrated_engine: Engine
) -> None:
    other = seed_memory(agent_migrated_engine, 2, BERLIN)
    seed_memory(agent_migrated_engine, 1, PUNE, status="superseded", superseded_by=other)

    assert agent_memories.has_active(1) is False


# T6: what each turn is offered


def test_a_customer_with_no_memories_gets_the_new_no_notes_line(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    scripted_model.extend([text_reply("Hello.")])
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Hi")

    [request] = turn_requests(scripted_model)
    assert NO_NOTES_LINE in request.instructions
    assert OLD_NO_NOTES_LINE not in request.instructions


def test_a_customer_with_notes_gets_no_no_notes_line(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend([text_reply("I'll email you.")])
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, EMAIL_QUESTION)

    [request] = turn_requests(scripted_model)
    assert NO_NOTES_LINE not in request.instructions


def test_a_failed_first_turn_recall_stores_no_choice(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    client = agent_client_factory(fake_store.transport, embedder=FailingEmbedder(permanent()))
    scripted_model.extend([text_reply("Hello.")])
    conversation_id = start(client, 1)

    turn(client, conversation_id, EMAIL_QUESTION)

    assert _context_ids(agent_migrated_engine, conversation_id) is None


def test_after_a_failed_first_turn_recall_the_next_turn_recalls_again(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    embedder = FailingEmbedder(permanent(), times=1)
    client = agent_client_factory(fake_store.transport, embedder=embedder)
    scripted_model.extend([text_reply("Hello."), text_reply("I'll email you.")])
    conversation_id = start(client, 1)
    turn(client, conversation_id, EMAIL_QUESTION)

    body = turn(client, conversation_id, EMAIL_QUESTION)

    second = turn_requests(scripted_model)[1]
    block = first_item_content(second)
    assert block.startswith(MEMORY_BLOCK_HEADER)
    assert [note["id"] for note in block_notes(block)] == [email_id]
    assert [memory["id"] for memory in body["memories"]] == [email_id]
    assert _context_ids(agent_migrated_engine, conversation_id) == [email_id]


def test_once_every_memory_is_deleted_the_next_turn_offers_no_search(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend([text_reply("I'll email you."), text_reply("Sure.")])
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, EMAIL_QUESTION)
    assert agent_client.delete("/customers/1/memories").status_code == 200

    turn(agent_client, conversation_id, "Anything else?")

    second = turn_requests(scripted_model)[1]
    assert "search_memory" not in _tool_names(second)
    assert "forget_memory" in _tool_names(second)
    assert SECTION not in second.instructions
    assert NO_NOTES_LINE in second.instructions


# T7: the forget turn is cut off whatever the forget did


@pytest.mark.usefixtures("memory_deletes_fail")
def test_a_turn_whose_forget_failed_is_still_cut_off(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = seed_memory(agent_migrated_engine, 1, PUNE, memory_type="issue")
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": pune_id}), call_ids=["f1"]),
            text_reply("I can't reach your saved notes right now."),
        ]
    )
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Please forget that I live in Pune.")

    assert _cutoff(agent_migrated_engine, conversation_id) is not None


@pytest.mark.usefixtures("memory_deletes_fail")
def test_a_turn_whose_forget_failed_never_reaches_the_extraction(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    pune_id = seed_memory(agent_migrated_engine, 1, PUNE, memory_type="issue")
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": pune_id}), call_ids=["f1"]),
            text_reply("I can't reach your saved notes right now."),
            extraction_reply(candidate("The customer wants Pune forgotten.", "issue")),
        ]
    )
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "Please forget that I live in Pune.")

    end(agent_client, conversation_id)

    assert extraction_requests(scripted_model) == []


def test_forgetting_with_nothing_deleted_cuts_off_before_the_turn_ends(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    conversation_id = start(agent_client, 1)
    seen: list[datetime | None] = []

    def after_the_tool(request: ModelRequest) -> None:
        # The request after the tool ran carries its output; the turn is not over yet.
        if any(item.get("type") == "function_call_output" for item in request.input):
            seen.append(_cutoff(agent_migrated_engine, conversation_id))

    scripted_model.before_call = after_the_tool
    scripted_model.extend(
        [
            tool_request(("forget_memory", {"memory_id": None}), call_ids=["f1"]),
            text_reply("Nothing was saved about you."),
        ]
    )

    turn(agent_client, conversation_id, "Forget everything about me.")

    assert len(seen) == 1
    assert seen[0] is not None


# T8: an overtaken extraction undoes what it saved


def _forget_email_while_extracting(
    model: ScriptedModel, service: AgentService, email_id: int
) -> list[bool]:
    done: list[bool] = []

    def hook(request: ModelRequest) -> None:
        if EXTRACTION_MARKER in request_text(request) and not done:
            service.delete_memory(1, email_id)
            done.append(True)

    model.before_call = hook
    return done


def test_an_overtaken_replacement_brings_the_replaced_memory_back(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    pune_id = seed_memory(agent_migrated_engine, 1, PUNE, memory_type="issue")
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend(
        [
            text_reply("Updated."),
            extraction_reply(candidate(BERLIN, "issue")),
            decision_reply("update", pune_id),
        ]
    )
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "I moved to Berlin.")
    done = _forget_email_while_extracting(scripted_model, agent_service, email_id)

    body = end(agent_client, conversation_id)

    assert done == [True]
    assert (body["extraction"], body["memories"]) == ("skipped", [])
    assert _rows(agent_migrated_engine) == [(PUNE, "active", None)]


@pytest.mark.usefixtures("inserts_of_refused_text_fail")
def test_an_overtaken_partial_save_is_undone(
    agent_client: TestClient,
    agent_service: AgentService,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    email_id = seed_memory(agent_migrated_engine, 1, EMAIL)
    scripted_model.extend(
        [
            text_reply("Noted."),
            extraction_reply(candidate(SMS), candidate(REFUSED_TEXT)),
            # SMS is REFUSED_TEXT's neighbour by then, so a decision call comes first.
            decision_reply("add"),
        ]
    )
    conversation_id = start(agent_client, 1)
    turn(agent_client, conversation_id, "Text me, and leave parcels at the back.")
    done = _forget_email_while_extracting(scripted_model, agent_service, email_id)

    body = end(agent_client, conversation_id)

    assert done == [True]
    # Review fix N10: the database failure is reported, not hidden as a skip.
    assert body["extraction"] == "failed"
    assert body["memories"] == []
    assert memory_rows(agent_migrated_engine, 1) == []


# The cutoff after a forget is written before a non-streamed reply goes out


@pytest.fixture
def conversation_cutoffs_fail(agent_migrated_engine: Engine) -> Iterator[None]:
    """Makes every change to `conversations.memory_cutoff_at` fail, for one test."""
    with agent_migrated_engine.begin() as connection:
        connection.execute(
            text(
                "CREATE OR REPLACE FUNCTION test_refuse_turn_cutoff() RETURNS trigger"
                " LANGUAGE plpgsql AS $$ BEGIN"
                " IF NEW.memory_cutoff_at IS DISTINCT FROM OLD.memory_cutoff_at THEN"
                " RAISE EXCEPTION 'cutoff refused by the test'; END IF;"
                " RETURN NEW; END $$"
            )
        )
        connection.execute(
            text(
                "CREATE TRIGGER test_refuse_turn_cutoff BEFORE UPDATE ON conversations"
                " FOR EACH ROW EXECUTE FUNCTION test_refuse_turn_cutoff()"
            )
        )
    try:
        yield
    finally:
        with agent_migrated_engine.begin() as connection:
            connection.execute(
                text("DROP TRIGGER IF EXISTS test_refuse_turn_cutoff ON conversations")
            )
            connection.execute(text("DROP FUNCTION IF EXISTS test_refuse_turn_cutoff()"))


def _forget_everything_script(model: ScriptedModel) -> None:
    model.extend(
        [
            tool_request(("forget_memory", {"memory_id": None}), call_ids=["f1"]),
            text_reply("Nothing was saved about you."),
        ]
    )


def test_a_non_streamed_forget_turn_has_its_cutoff_when_the_reply_returns(
    agent_client: TestClient, agent_migrated_engine: Engine, scripted_model: ScriptedModel
) -> None:
    _forget_everything_script(scripted_model)
    conversation_id = start(agent_client, 1)

    turn(agent_client, conversation_id, "Forget everything about me.")

    assert _cutoff(agent_migrated_engine, conversation_id) is not None


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.usefixtures("conversation_cutoffs_fail")
def test_a_non_streamed_turn_whose_cutoff_fails_answers_with_an_error(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    scripted_model: ScriptedModel,
) -> None:
    client = agent_client_factory(fake_store.transport, raise_server_exceptions=False)
    _forget_everything_script(scripted_model)
    conversation_id = start(client, 1)

    response = client.post(
        f"/conversations/{conversation_id}/messages",
        params={"stream": "false"},
        json={"content": "Forget everything about me."},
    )

    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert "cutoff refused" not in response.text


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.usefixtures("conversation_cutoffs_fail")
def test_a_streamed_turn_whose_cutoff_fails_ends_with_an_error_event(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    scripted_model: ScriptedModel,
) -> None:
    # The streamed path already reports this; the non-streamed one must match it.
    client = agent_client_factory(fake_store.transport, raise_server_exceptions=False)
    _forget_everything_script(scripted_model)
    conversation_id = start(client, 1)

    response = client.post(
        f"/conversations/{conversation_id}/messages",
        json={"content": "Forget everything about me."},
    )

    events = parse_sse(response.text)
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "internal_error"
    assert "cutoff refused" not in response.text
