"""Fitting requests into the model's context changes only what is sent (feature 16, AC6 and
AC7), end to end through the agent API, its database and a scripted model.

With the context size set to 4,096 tokens, a long conversation's later requests leave out
its oldest turns and carry the fixed note instead. Nothing else changes: every message is
still saved, the transcript route still shows every customer message, memory extraction
still reads the conversation from the start, and a ticket opened late in the conversation
still carries the whole transcript. The handoff summary request is fitted the same way, by
the service and by a ConversationHandoff built with a context size.
"""

import dataclasses
import json
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from agent.config import AgentSettings
from agent.conversations import DbTurnRecorder, create_conversation
from agent.llm import ModelRequest, assistant_item, user_item
from agent.service import AgentService
from agent.tools.base import EscalationRequest
from tests.agent_fakes import (
    FakeStore,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    extraction_reply,
    function_call_item,
    store_client,
    summary_reply,
    text_reply,
    tool_request,
)
from tests.integration.agent.conftest import AGENT_BASE_URL
from tests.integration.agent.memory_helpers import end, start, turn

CONTEXT = 4096
NOTE = {"role": "user", "content": "Earlier messages in this conversation are not shown."}
FILLER = (
    "The parcel came on a rainy afternoon and the box was soft at one corner. I opened it "
    "slowly, checked every item against the packing slip, and wrote it all down for you. "
)
REASON = "policy_requires_escalation"
ESCALATE = {"reason_code": REASON, "order_id": 1001}
DATA_PREFIX = "Conversation data (JSON):\n"


def marker(number: int) -> str:
    return f"TURN-{number}-MARK-61c2"


def long_message(number: int, length: int = 1200) -> str:
    """A customer message about order 1001 with its turn's marker at the start."""
    head = f"{marker(number)} About order 1001. "
    return (head + FILLER * (length // len(FILLER) + 1))[:length]


def strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for key, inner in value.items() for s in [str(key), *strings(inner)]]
    if isinstance(value, list | tuple):
        return [s for inner in value for s in strings(inner)]
    return [str(value)]


def holds(request: ModelRequest, needle: str) -> bool:
    return any(needle in s for s in strings(request.input))


def summary_requests(model: ScriptedModel) -> list[ModelRequest]:
    """The handoff summary calls: the only ones with a structured output format here."""
    return [request for request in model.requests if request.text_format is not None]


def summary_data(request: ModelRequest) -> dict[str, Any]:
    [item] = request.input
    data: dict[str, Any] = json.loads(item["content"][len(DATA_PREFIX) :])
    return data


@pytest.fixture
def fitted_service(agent_service: AgentService) -> AgentService:
    return dataclasses.replace(agent_service, context_tokens=CONTEXT)


@pytest.fixture
def fitted_client(
    fitted_service: AgentService, agent_settings: AgentSettings
) -> Iterator[TestClient]:
    from agent.api import create_app

    app = create_app(agent_settings, service=fitted_service)
    with TestClient(app, base_url=AGENT_BASE_URL) as client:
        yield client


def four_long_turns(client: TestClient, model: ScriptedModel) -> int:
    model.extend([text_reply(f"Answer {number}.") for number in range(1, 5)])
    conversation_id = start(client)
    for number in range(1, 5):
        turn(client, conversation_id, long_message(number))
    return conversation_id


def saved_items(engine: Engine, conversation_id: int, kind: str) -> list[dict[str, Any]]:
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT item FROM messages WHERE conversation_id = :id AND kind = :kind ORDER BY id"
            ),
            {"id": conversation_id, "kind": kind},
        )
        return [row[0] for row in rows]


# AC6: the request is trimmed, nothing saved is


def test_the_last_turns_request_leaves_out_the_first_turn(
    fitted_client: TestClient, scripted_model: ScriptedModel
) -> None:
    import math

    from agent.context_fit import ESTIMATE_MIN_OVERCOUNT, estimate_request_tokens

    four_long_turns(fitted_client, scripted_model)

    last = scripted_model.requests[-1]
    assert not holds(last, marker(1))
    assert NOTE in last.input
    assert last.input[-1] == user_item(long_message(4)).item
    # The first request is the likely fit; the conservative fit is sent only after a rejection.
    assert math.ceil(estimate_request_tokens(last) / ESTIMATE_MIN_OVERCOUNT) <= CONTEXT


def test_every_message_is_still_saved(
    fitted_client: TestClient, scripted_model: ScriptedModel, agent_migrated_engine: Engine
) -> None:
    conversation_id = four_long_turns(fitted_client, scripted_model)

    customer = saved_items(agent_migrated_engine, conversation_id, "user")
    replies = saved_items(agent_migrated_engine, conversation_id, "assistant")
    assert customer == [user_item(long_message(n)).item for n in range(1, 5)]
    assert len(replies) == 4
    assert NOTE not in customer


def test_the_transcript_route_shows_every_customer_message(
    fitted_client: TestClient, scripted_model: ScriptedModel
) -> None:
    conversation_id = four_long_turns(fitted_client, scripted_model)

    response = fitted_client.get(f"/conversations/{conversation_id}")

    assert response.status_code == 200, response.text
    messages = response.json()["messages"]
    said = [m["text"] for m in messages if m["kind"] == "user"]
    assert said == [long_message(n) for n in range(1, 5)]
    assert all(NOTE["content"] not in (m.get("text") or "") for m in messages)


def test_memory_extraction_still_reads_a_left_out_turn(
    fitted_client: TestClient, scripted_model: ScriptedModel
) -> None:
    conversation_id = four_long_turns(fitted_client, scripted_model)
    assert not holds(scripted_model.requests[-1], marker(1))  # left out of the last turn
    sent_before = len(scripted_model.requests)
    scripted_model.extend([extraction_reply()])

    body = end(fitted_client, conversation_id)

    assert body["extraction"] == "ok"
    extraction = scripted_model.requests[sent_before:]
    assert extraction
    assert holds(extraction[0], marker(1))
    assert not holds(extraction[0], NOTE["content"])


# AC6 and AC7: an escalation late in a long conversation


def escalate_after_long_turns(client: TestClient, model: ScriptedModel, turns: int = 6) -> int:
    model.extend([text_reply(f"Answer {number}.") for number in range(1, turns + 1)])
    model.extend(
        [
            tool_request(("escalate_to_human", ESCALATE), call_ids=["c_escalate"]),
            summary_reply(),
            text_reply("I've passed this on for review."),
        ]
    )
    conversation_id = start(client)
    for number in range(1, turns + 1):
        turn(client, conversation_id, long_message(number, 2500))
    turn(client, conversation_id, "Please pass this on for review.")
    return conversation_id


def test_the_ticket_carries_the_whole_transcript(
    fitted_client: TestClient, scripted_model: ScriptedModel, fake_store: FakeStore
) -> None:
    escalate_after_long_turns(fitted_client, scripted_model)

    [ticket] = fake_store.tickets
    transcript = json.dumps(ticket["transcript"], ensure_ascii=False)
    for number in range(1, 7):
        assert marker(number) in transcript
    assert NOTE["content"] not in transcript


def test_the_services_handoff_summary_request_is_fitted(
    fitted_client: TestClient, scripted_model: ScriptedModel
) -> None:
    from agent.context_fit import fits

    escalate_after_long_turns(fitted_client, scripted_model)

    [request] = summary_requests(scripted_model)
    data = summary_data(request)
    assert fits(request, CONTEXT, purpose="handoff")
    assert data["omitted_steps"] > 0  # steps were left out to fit
    first = data["conversation"][0]
    assert (first["kind"], first["text"]) == ("user", long_message(1, 2500))


def test_without_a_context_size_the_summary_request_is_not_trimmed(
    agent_service: AgentService,
    agent_settings: AgentSettings,
    scripted_model: ScriptedModel,
) -> None:
    from agent.api import create_app

    with TestClient(
        create_app(agent_settings, service=agent_service), base_url=AGENT_BASE_URL
    ) as client:
        escalate_after_long_turns(client, scripted_model)

    [request] = summary_requests(scripted_model)
    assert summary_data(request)["omitted_steps"] == 0
    assert all(NOTE not in r.input for r in scripted_model.requests)


# AC7: a ConversationHandoff built with a context size


def test_a_conversation_handoff_with_a_context_size_fits_its_summary_request(
    agent_sessions: sessionmaker[Session], fake_store: FakeStore
) -> None:
    from agent.context_fit import fits
    from agent.handoff import ConversationHandoff

    with agent_sessions.begin() as session:
        conversation_id: int = create_conversation(session, 1).id
    recorder = DbTurnRecorder(agent_sessions, conversation_id)
    for number in range(1, 7):
        recorder.add_items(
            [user_item(long_message(number, 2500)), assistant_item(f"Answer {number}.")]
        )
    model = ScriptedModel([summary_reply()])
    handoff = ConversationHandoff(
        sessions=agent_sessions,
        conversation_id=conversation_id,
        customer_id=1,
        store=store_client(fake_store.transport),
        model=model,
        sleep=RecordingSleep(),
        clock=StepClock(),
        context_tokens=CONTEXT,
    )
    pending = [
        function_call_item("c_escalate", "escalate_to_human", json.dumps(ESCALATE)),
    ]

    handoff.escalate(
        EscalationRequest(trigger="model_requested", reason=REASON, order_id=1001),
        pending,
    )

    [request] = model.requests
    data = summary_data(request)
    assert fits(request, CONTEXT, purpose="handoff")
    assert data["omitted_steps"] > 0
    assert data["conversation"][0]["text"] == long_message(1, 2500)
    [ticket] = fake_store.tickets
    transcript = json.dumps(ticket["transcript"], ensure_ascii=False)
    assert all(marker(number) in transcript for number in range(1, 7))
