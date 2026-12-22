"""The eval client's memory calls to the agent API (feature 06).

The runner starts a conversation in memories or full-history mode, ends every conversation,
wipes a customer's memories before each case, and reads which memories each turn used.
Errors keep the status and code only, as for every other agent call.
"""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from evals.clients import AgentApi, EvalApiError
from tests.eval_fakes import AGENT_URL, MEMORY_TEXT_MARKER

CREATED_AT = "2026-12-11T12:00:00+00:00"


class Recorder:
    def __init__(self, status: int = 200, body: Any = None) -> None:
        self.status = status
        self.body = body
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(self.status, json=self.body)

    @property
    def last(self) -> httpx2.Request:
        return self.requests[-1]

    def last_json(self) -> Any:
        return json.loads(self.last.content)


def _agent(recorder: Recorder) -> AgentApi:
    return AgentApi(httpx2.Client(transport=httpx2.MockTransport(recorder), base_url=AGENT_URL))


def _conversation_body(mode: str = "memories") -> dict[str, Any]:
    return {
        "id": 42,
        "customer_id": 60101,
        "created_at": CREATED_AT,
        "memory_mode": mode,
        "ended_at": None,
    }


def _memory(source: str = "context") -> dict[str, Any]:
    return {
        "id": 7,
        "type": "preference",
        "text": f"The customer {MEMORY_TEXT_MARKER} prefers email.",
        "created_at": CREATED_AT,
        "source": source,
    }


# Starting


def test_full_history_start_sends_the_mode_and_the_earlier_conversations() -> None:
    recorder = Recorder(201, _conversation_body("full_history"))

    conversation_id = _agent(recorder).start_conversation(
        60101, memory_mode="full_history", history_ids=[3, 5]
    )

    assert conversation_id == 42
    assert recorder.last_json() == {
        "memory_mode": "full_history",
        "history_conversation_ids": [3, 5],
    }


def test_a_memories_mode_start_sends_no_earlier_conversations() -> None:
    recorder = Recorder(201, _conversation_body())

    _agent(recorder).start_conversation(60101, memory_mode="memories")

    body = recorder.last_json()
    assert "customer_id" not in body  # feature 12: the session names the customer
    assert body.get("memory_mode", "memories") == "memories"
    assert body.get("history_conversation_ids", []) == []


# Turns


def test_send_reads_the_memories_the_turn_used() -> None:
    recorder = Recorder(
        200,
        {
            "reply": "I'll email you.",
            "outcome": "answered",
            "tool_calls": [],
            "memories": [_memory("context"), {**_memory("search"), "id": 8}],
        },
    )

    turn = _agent(recorder).send(42, "How will you contact me?")

    assert [(m.id, m.source) for m in turn.memories] == [(7, "context"), (8, "search")]


def test_send_with_no_memories_reads_an_empty_list() -> None:
    recorder = Recorder(
        200, {"reply": "Hi.", "outcome": "answered", "tool_calls": [], "memories": []}
    )

    assert _agent(recorder).send(42, "Hi").memories == []


# Ending


def test_end_conversation_posts_to_the_end_route_and_reads_the_extraction() -> None:
    recorder = Recorder(
        200,
        {
            "conversation_id": 42,
            "ended_at": CREATED_AT,
            "reason": "requested",
            "already_ended": False,
            "extraction": "ok",
            "memories": [
                {
                    "id": 7,
                    "type": "preference",
                    "text": f"The customer {MEMORY_TEXT_MARKER} prefers email.",
                    "source_conversation_id": 42,
                    "created_at": CREATED_AT,
                }
            ],
        },
    )

    result = _agent(recorder).end_conversation(42)

    assert (recorder.last.method, recorder.last.url.path) == ("POST", "/conversations/42/end")
    assert result.extraction == "ok"


@pytest.mark.parametrize("extraction", ["failed", "skipped"])
def test_end_conversation_reports_a_failed_or_skipped_extraction(extraction: str) -> None:
    recorder = Recorder(
        200,
        {
            "conversation_id": 42,
            "ended_at": CREATED_AT,
            "reason": "requested",
            "already_ended": extraction == "skipped",
            "extraction": extraction,
            "memories": [],
        },
    )

    assert _agent(recorder).end_conversation(42).extraction == extraction


def test_end_of_an_unknown_conversation_is_an_eval_api_error_with_status_and_code() -> None:
    recorder = Recorder(404, {"code": "conversation_not_found", "message": "Not found."})

    with pytest.raises(EvalApiError) as raised:
        _agent(recorder).end_conversation(42)

    assert (raised.value.status_code, raised.value.code) == (404, "conversation_not_found")


# Wiping memories


def test_delete_memories_deletes_the_customers_memories_and_returns_the_count() -> None:
    recorder = Recorder(200, {"customer_id": 60101, "deleted": 3})

    deleted = _agent(recorder).delete_memories(60101)

    assert deleted == 3
    assert (recorder.last.method, recorder.last.url.path) == ("DELETE", "/customers/60101/memories")


def test_delete_memories_failure_hides_the_response_text() -> None:
    recorder = Recorder(500, {"code": "internal_error", "message": MEMORY_TEXT_MARKER})

    with pytest.raises(EvalApiError) as raised:
        _agent(recorder).delete_memories(60101)

    assert MEMORY_TEXT_MARKER not in " ".join([str(raised.value), repr(raised.value)])
