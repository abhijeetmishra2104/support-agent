"""The eval client starts memory-off conversations (feature 11).

A memory-off start names the mode and no earlier conversations. A 422 to a start in any
eval mode (full history or memory off) means the agent runs without ENABLE_EVAL_MODES:
`EvalModesDisabled`, so the runner stops at once instead of counting every case as an
error. A 422 to an ordinary memories-mode start is an ordinary error.
"""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from evals.clients import AgentApi, EvalApiError, EvalModesDisabled
from tests.eval_fakes import AGENT_URL

CREATED_AT = "2026-12-11T12:00:00+00:00"
REFUSAL = {"code": "invalid_input", "message": "memory_mode: this mode is not available."}


class Recorder:
    def __init__(self, status: int, body: Any) -> None:
        self.status = status
        self.body = body
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(self.status, json=self.body)

    def last_json(self) -> Any:
        return json.loads(self.requests[-1].content)


def _agent(recorder: Recorder) -> AgentApi:
    return AgentApi(httpx2.Client(transport=httpx2.MockTransport(recorder), base_url=AGENT_URL))


def _conversation(mode: str) -> dict[str, Any]:
    return {
        "id": 42,
        "customer_id": 60101,
        "created_at": CREATED_AT,
        "memory_mode": mode,
        "ended_at": None,
    }


def test_a_memory_off_start_sends_the_mode_and_no_earlier_conversations() -> None:
    recorder = Recorder(201, _conversation("off"))

    conversation_id = _agent(recorder).start_conversation(60101, memory_mode="off")

    assert conversation_id == 42
    body = recorder.last_json()
    assert body["memory_mode"] == "off"
    assert "customer_id" not in body  # feature 12: the session names the customer
    assert body.get("history_conversation_ids", []) == []


@pytest.mark.parametrize("mode", ["off", "full_history"])
def test_a_refused_eval_mode_start_is_eval_modes_disabled(mode: str) -> None:
    recorder = Recorder(422, REFUSAL)

    with pytest.raises(EvalModesDisabled) as raised:
        _agent(recorder).start_conversation(60101, memory_mode=mode)  # type: ignore[arg-type]

    assert (raised.value.status_code, raised.value.code) == (422, "invalid_input")


def test_a_422_to_a_memories_mode_start_is_an_ordinary_error() -> None:
    recorder = Recorder(422, REFUSAL)

    with pytest.raises(EvalApiError) as raised:
        _agent(recorder).start_conversation(60101)

    assert not isinstance(raised.value, EvalModesDisabled)
    assert raised.value.status_code == 422


@pytest.mark.parametrize("status", [404, 500])
def test_other_failures_of_a_memory_off_start_are_ordinary_errors(status: int) -> None:
    recorder = Recorder(status, {"code": "customer_not_found", "message": "Not found."})

    with pytest.raises(EvalApiError) as raised:
        _agent(recorder).start_conversation(60101, memory_mode="off")

    assert not isinstance(raised.value, EvalModesDisabled)
    assert raised.value.status_code == status
