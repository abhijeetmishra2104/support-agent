"""The size estimate never undercounts a real request (feature 16, AC5).

The local model accepts 4,096 tokens per request, and the agent leaves out earlier turns
only when its own estimate says a request would not fit. An estimate below the real count
would let a too-large request through, and Ollama would reject it as before. So the
estimate is checked against requests the agent really sent in the full eval run
20261223T084720Z, with the input token counts Ollama reported for them.

The fixture (data/context_requests_20261223T084720Z.json) stores each request's
instructions and tool definitions once, by key, and every request's input items as sent.
Samples with source "run" carry the count logged in that run; samples with source "replay"
carry a notes block (the run's notes were deleted after each memory case) and the count the
same model files reported for them. `source.how` says how they were rebuilt. Every
customer, order and note in it is one of the evals' made-up fixtures.

The estimate may overshoot, but not by much: a wildly high estimate would leave out turns
the model could have read.
"""

import json
import re
from datetime import date
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from agent.llm import ModelRequest
from agent.prompts import build_instructions
from agent.tools import tool_definitions
from agent.tools.memory import SEARCH_MEMORY

FIXTURE = Path(__file__).with_name("data") / "context_requests_20261223T084720Z.json"
RUN_ID = "20261223T084720Z"
CONTEXT_TOKENS = 4096
# The estimate may be at most this much above the real count.
MAX_OVERESTIMATE = 1.25
# Room a conversation must still have once today's fixed parts and the answer are counted.
CONVERSATION_ROOM_TOKENS = 400
TODAY = date(2026, 12, 23)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CARD_LIKE = re.compile(r"(?<!\d)\d{13,19}(?!\d)")


@cache
def _fixture() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data


def _labels() -> list[str]:
    return [request["label"] for request in _fixture()["requests"]]


def _sample(label: str) -> dict[str, Any]:
    return next(r for r in _fixture()["requests"] if r["label"] == label)


def _request(sample: dict[str, Any]) -> ModelRequest:
    fixture = _fixture()
    return ModelRequest(
        instructions=fixture["instructions"][sample["instructions"]],
        input=sample["input"],
        tools=fixture["tools"][sample["tools"]],
    )


def _estimate(sample: dict[str, Any]) -> int:
    from agent.context_fit import estimate_request_tokens

    return estimate_request_tokens(_request(sample))


# The fixture itself


def test_fixture_names_the_run_it_came_from() -> None:
    source = _fixture()["source"]

    assert source["run"] == RUN_ID
    assert source["context_length"] == CONTEXT_TOKENS
    assert source["how"].strip()


def test_fixture_holds_at_least_20_requests_logged_in_the_run() -> None:
    logged = [r for r in _fixture()["requests"] if r["source"] == "run"]

    assert len(logged) >= 20


def test_every_request_names_instructions_and_tools_the_fixture_holds() -> None:
    fixture = _fixture()

    for request in fixture["requests"]:
        assert request["instructions"] in fixture["instructions"], request["label"]
        assert request["tools"] in fixture["tools"], request["label"]
        assert isinstance(request["input_tokens"], int), request["label"]
        assert request["input"], request["label"]


def test_labels_are_unique() -> None:
    assert len(set(_labels())) == len(_labels())


def test_fixture_covers_the_largest_requests() -> None:
    large = [r for r in _fixture()["requests"] if r["input_tokens"] >= 3500]

    assert len(large) >= 5
    assert max(r["input_tokens"] for r in _fixture()["requests"]) <= CONTEXT_TOKENS


def test_fixture_covers_requests_with_a_notes_block_and_with_past_transcripts() -> None:
    contexts = {r["context"] for r in _fixture()["requests"]}

    assert {"notes", "history", "none"} <= contexts


def test_every_email_in_the_fixture_is_a_made_up_one() -> None:
    emails = EMAIL.findall(FIXTURE.read_text(encoding="utf-8"))

    assert all(email.endswith("@example.test") for email in emails), emails


def test_the_fixture_holds_no_card_like_number() -> None:
    assert CARD_LIKE.findall(FIXTURE.read_text(encoding="utf-8")) == []


# The rule: never below the real count, never far above it


@pytest.mark.parametrize("label", _labels())
def test_estimate_is_never_below_the_reported_input_tokens(label: str) -> None:
    sample = _sample(label)

    estimate = _estimate(sample)

    assert estimate >= sample["input_tokens"], (
        f"{label}: estimated {estimate} tokens, Ollama counted {sample['input_tokens']}"
    )


@pytest.mark.parametrize("label", _labels())
def test_estimate_is_at_most_25_percent_above_the_reported_input_tokens(label: str) -> None:
    sample = _sample(label)

    estimate = _estimate(sample)

    assert estimate <= MAX_OVERESTIMATE * sample["input_tokens"], (
        f"{label}: estimated {estimate} tokens, Ollama counted {sample['input_tokens']}"
    )


def test_the_smallest_overcount_is_below_every_samples_overcount() -> None:
    from agent.context_fit import ESTIMATE_MIN_OVERCOUNT

    # The likely fit divides the estimate by ESTIMATE_MIN_OVERCOUNT. Below every sample's
    # estimate/real ratio, the divided estimate is still at least the real count.
    ratios = {
        sample["label"]: _estimate(sample) / sample["input_tokens"]
        for sample in _fixture()["requests"]
    }
    smallest = min(ratios, key=ratios.__getitem__)

    assert ratios[smallest] > ESTIMATE_MIN_OVERCOUNT, (
        f"{smallest}: estimate/real {ratios[smallest]:.4f}, "
        f"ESTIMATE_MIN_OVERCOUNT {ESTIMATE_MIN_OVERCOUNT}"
    )


def test_todays_fixed_parts_leave_room_for_a_conversation() -> None:
    from agent.context_fit import TURN_ANSWER_RESERVE_TOKENS, estimate_request_tokens

    # The most common request: memory tools on, no notes, so search_memory is left out.
    request = ModelRequest(
        instructions=build_instructions(TODAY, memory_tools=True, with_notes=False),
        input=[{"role": "user", "content": "Where is my order 1001? It is late now."}],
        tools=tool_definitions(leave_out={SEARCH_MEMORY.name}),
    )

    used = estimate_request_tokens(request) + TURN_ANSWER_RESERVE_TOKENS

    assert used <= CONTEXT_TOKENS - CONVERSATION_ROOM_TOKENS
