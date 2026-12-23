"""The held-back reply and the follow-up instruction never leave the one request they are
in (feature 14, AC5 and AC6), end to end through the agent API, its database and a
scripted model.

The customer only ever sees the final reply: the API response, the stream, the transcript
route, the stored messages and the next turn's request hold neither the held-back reply nor
the follow-up instruction. The follow-up reaches the model only at the end of the extra
request's instructions, never in any request's input. The extra call is counted in the
conversation's usage. When the extra call answers with empty text, the held-back reply is
the one sent and saved, as the turn's reply; the follow-up is still never saved.
"""

from collections.abc import Iterator
from typing import Any

import httpx2
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from agent.prompts import follow_through_prompt
from tests.agent_fakes import FAKE_MODEL, ScriptedModel, text_reply
from tests.agent_sessions import signed_in_as
from tests.sse_parsing import parse_sse

DRAFT = "Let me check the status of your order 1001 right away for you."
FINAL = "Order 1001 was delivered on December 6."
QUESTION = "Where is my order 1001?"
NOT_STREAMED = {"stream": "false"}


def _start(client: TestClient, customer_id: int = 1) -> int:
    response = signed_in_as(client, customer_id).post("/conversations", json={})
    assert response.status_code == 201, response.text
    conversation_id: int = response.json()["id"]
    return conversation_id


def _send(
    client: TestClient, conversation_id: int, content: str, *, stream: bool = False
) -> httpx2.Response:
    response = client.post(
        f"/conversations/{conversation_id}/messages",
        params=None if stream else NOT_STREAMED,
        json={"content": content},
    )
    assert response.status_code == 200, response.text
    return response


def _strings(value: Any) -> Iterator[str]:
    """Every string inside decoded JSON, keys included, so escaping cannot hide a match."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, inner in value.items():
            yield str(key)
            yield from _strings(inner)
    elif isinstance(value, list | tuple):
        for inner in value:
            yield from _strings(inner)


def _holds_draft_or_follow_up(value: Any) -> bool:
    follow_up = follow_through_prompt()
    return any(DRAFT in s or follow_up in s for s in _strings(value))


def _script_one_follow_up(model: ScriptedModel) -> None:
    model.extend(
        [
            text_reply(DRAFT, input_tokens=1200, output_tokens=30),
            text_reply(FINAL, input_tokens=1300, output_tokens=40),
        ]
    )


def test_extra_request_carries_the_follow_up_in_its_instructions_only(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    _script_one_follow_up(scripted_model)
    conversation_id = _start(agent_client)

    _send(agent_client, conversation_id, QUESTION)

    first, second = scripted_model.requests
    assert second.instructions == first.instructions + "\n\n" + follow_through_prompt()
    assert follow_through_prompt() not in first.instructions
    assert not any(follow_through_prompt() in s for s in _strings(first.input))
    assert not any(follow_through_prompt() in s for s in _strings(second.input))
    assert [i for i in second.input if i.get("role") == "user"] == [
        {"role": "user", "content": QUESTION}
    ]


def test_response_holds_only_the_final_reply(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    _script_one_follow_up(scripted_model)
    conversation_id = _start(agent_client)

    body = _send(agent_client, conversation_id, QUESTION).json()

    assert body == {"reply": FINAL, "outcome": "answered", "tool_calls": [], "memories": []}
    assert len(scripted_model.requests) == 2
    assert not _holds_draft_or_follow_up(body)


def test_stream_holds_only_the_final_reply(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    _script_one_follow_up(scripted_model)
    conversation_id = _start(agent_client)

    response = _send(agent_client, conversation_id, QUESTION, stream=True)

    events = parse_sse(response.text)
    assert events, response.text
    assert not _holds_draft_or_follow_up([data for _, data in events])
    assert DRAFT not in response.text
    assert any(FINAL in s for s in _strings([data for _, data in events]))


def test_transcript_holds_the_question_and_the_final_reply_only(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    _script_one_follow_up(scripted_model)
    conversation_id = _start(agent_client)
    _send(agent_client, conversation_id, QUESTION)

    response = agent_client.get(f"/conversations/{conversation_id}")

    assert response.status_code == 200, response.text
    messages = response.json()["messages"]
    assert [(m["kind"], m["text"]) for m in messages] == [
        ("user", QUESTION),
        ("assistant", FINAL),
    ]
    assert not _holds_draft_or_follow_up(response.json())


def test_stored_messages_hold_neither_the_draft_nor_the_follow_up(
    agent_client: TestClient, scripted_model: ScriptedModel, agent_migrated_engine: Engine
) -> None:
    _script_one_follow_up(scripted_model)
    conversation_id = _start(agent_client)
    _send(agent_client, conversation_id, QUESTION)

    with agent_migrated_engine.connect() as connection:
        rows = connection.execute(
            text("SELECT kind, item FROM messages WHERE conversation_id = :id ORDER BY id"),
            {"id": conversation_id},
        ).all()

    assert [row.kind for row in rows] == ["user", "assistant"]
    assert not _holds_draft_or_follow_up([row.item for row in rows])


def test_next_turn_request_holds_neither_the_draft_nor_the_follow_up(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    final = text_reply(FINAL)
    scripted_model.extend([text_reply(DRAFT), final, text_reply("You're welcome.")])
    conversation_id = _start(agent_client)
    _send(agent_client, conversation_id, QUESTION)

    _send(agent_client, conversation_id, "Thanks!")

    next_request = scripted_model.requests[-1]
    assert next_request.input == [
        {"role": "user", "content": QUESTION},
        *final.output_items,
        {"role": "user", "content": "Thanks!"},
    ]
    assert not _holds_draft_or_follow_up(next_request.input)
    assert follow_through_prompt() not in next_request.instructions


def test_usage_counts_both_turn_calls(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    _script_one_follow_up(scripted_model)
    conversation_id = _start(agent_client)
    _send(agent_client, conversation_id, QUESTION)

    response = agent_client.get(f"/conversations/{conversation_id}/usage")

    assert response.status_code == 200, response.text
    turn = [m for m in response.json()["models"] if m["purpose"] == "turn"]
    assert len(turn) == 1
    assert turn[0]["model"] == FAKE_MODEL
    assert (turn[0]["calls"], turn[0]["failed_calls"]) == (2, 0)
    assert (turn[0]["input_tokens"], turn[0]["output_tokens"]) == (2500, 70)


def test_both_turn_calls_are_stored(
    agent_client: TestClient, scripted_model: ScriptedModel, agent_migrated_engine: Engine
) -> None:
    _script_one_follow_up(scripted_model)
    conversation_id = _start(agent_client)
    _send(agent_client, conversation_id, QUESTION)

    with agent_migrated_engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT model, purpose, status, input_tokens, output_tokens FROM model_calls "
                "WHERE conversation_id = :id ORDER BY id"
            ),
            {"id": conversation_id},
        ).all()

    assert [tuple(row) for row in rows] == [
        (FAKE_MODEL, "turn", "ok", 1200, 30),
        (FAKE_MODEL, "turn", "ok", 1300, 40),
    ]


# An empty extra reply: the held-back reply is sent and saved as the turn's reply


def _script_empty_follow_up(model: ScriptedModel) -> None:
    model.extend([text_reply(DRAFT), text_reply(""), text_reply("never reached")])


def test_empty_extra_reply_returns_the_held_back_reply(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    _script_empty_follow_up(scripted_model)
    conversation_id = _start(agent_client)

    body = _send(agent_client, conversation_id, QUESTION).json()

    assert body == {"reply": DRAFT, "outcome": "answered", "tool_calls": [], "memories": []}
    assert len(scripted_model.requests) == 2
    assert not any(follow_through_prompt() in s for s in _strings(body))


def test_empty_extra_reply_streams_the_held_back_reply(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    _script_empty_follow_up(scripted_model)
    conversation_id = _start(agent_client)

    response = _send(agent_client, conversation_id, QUESTION, stream=True)

    events = parse_sse(response.text)
    assert events, response.text
    assert events[-1] == ("reply", {"text": DRAFT, "outcome": "answered"})
    assert follow_through_prompt() not in response.text


def test_empty_extra_reply_stores_the_held_back_reply_as_the_assistant_message(
    agent_client: TestClient, scripted_model: ScriptedModel, agent_migrated_engine: Engine
) -> None:
    _script_empty_follow_up(scripted_model)
    conversation_id = _start(agent_client)
    _send(agent_client, conversation_id, QUESTION)

    with agent_migrated_engine.connect() as connection:
        rows = connection.execute(
            text("SELECT kind, item FROM messages WHERE conversation_id = :id ORDER BY id"),
            {"id": conversation_id},
        ).all()
        tickets = connection.execute(
            text("SELECT count(*) FROM conversation_tickets WHERE conversation_id = :id"),
            {"id": conversation_id},
        ).scalar_one()

    assert [row.kind for row in rows] == ["user", "assistant"]
    assert any(DRAFT in s for s in _strings(rows[1].item))
    assert not any(follow_through_prompt() in s for s in _strings([row.item for row in rows]))
    assert tickets == 0


def test_empty_extra_reply_shows_the_held_back_reply_in_the_transcript(
    agent_client: TestClient, scripted_model: ScriptedModel
) -> None:
    _script_empty_follow_up(scripted_model)
    conversation_id = _start(agent_client)
    _send(agent_client, conversation_id, QUESTION)

    response = agent_client.get(f"/conversations/{conversation_id}")

    assert response.status_code == 200, response.text
    messages = response.json()["messages"]
    assert [(m["kind"], m["text"]) for m in messages] == [
        ("user", QUESTION),
        ("assistant", DRAFT),
    ]
