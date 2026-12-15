"""Reading the extraction call's answer (AC2): schema-checked in code, never trusted.

Local models do not promise structured output, so the answer is validated here: at most
five memories, each with a known type, a text of at most 300 characters and the two flags,
and nothing else. One surrounding code fence is tolerated. Anything else raises
ExtractionFailed whose only argument is the reason code "invalid_output", never the text.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from agent.memory import ExtractionFailed
from agent.memory.extract import parse_candidates
from tests.agent_fakes import candidate

SECRET = "SECRET-EXTRACTED-TEXT-5512"


def _answer(*memories: dict[str, Any], **extra: Any) -> str:
    return json.dumps({"memories": list(memories), **extra})


def test_a_valid_answer_gives_each_candidate_in_order() -> None:
    parsed = parse_candidates(
        _answer(
            candidate("The customer prefers email."),
            candidate("The customer lives in Pune.", "issue", about_third_party=True),
        )
    )

    assert [(c.type, c.text) for c in parsed] == [
        ("preference", "The customer prefers email."),
        ("issue", "The customer lives in Pune."),
    ]
    assert [c.about_third_party for c in parsed] == [False, True]
    assert [c.contains_payment_or_password for c in parsed] == [False, False]


@pytest.mark.parametrize("memory_type", ["preference", "issue", "resolution", "promise"])
def test_every_memory_type_is_accepted(memory_type: str) -> None:
    parsed = parse_candidates(_answer(candidate("The customer said something.", memory_type)))

    assert [c.type for c in parsed] == [memory_type]


def test_an_empty_list_is_a_valid_answer() -> None:
    assert parse_candidates(_answer()) == []


def test_five_memories_are_accepted() -> None:
    answer = _answer(*(candidate(f"The customer fact {i}.") for i in range(5)))

    assert len(parse_candidates(answer)) == 5


@pytest.mark.parametrize("fence", ["```json\n{}\n```", "```\n{}\n```", "\n```json\n{}\n```\n"])
def test_one_surrounding_code_fence_is_stripped(fence: str) -> None:
    answer = fence.replace("{}", _answer(candidate("The customer prefers email.")))

    assert [c.text for c in parse_candidates(answer)] == ["The customer prefers email."]


def _too_long() -> dict[str, Any]:
    return candidate("The customer " + "x" * 300)


INVALID_ANSWERS = {
    "not-json": "Sure! The customer prefers email.",
    "empty": "",
    "list-at-top": json.dumps([candidate("The customer prefers email.")]),
    "no-memories-key": json.dumps({"items": []}),
    "unknown-type": _answer(candidate("The customer prefers email.", "permission")),
    "extra-item-key": _answer({**candidate("The customer prefers email."), "approved": True}),
    "extra-top-key": _answer(candidate("The customer prefers email."), note="x"),
    "six-items": _answer(*(candidate(f"The customer fact {i}.") for i in range(6))),
    "missing-text": _answer({k: v for k, v in candidate("x").items() if k != "text"}),
    "missing-flag": _answer(
        {k: v for k, v in candidate("The customer x.").items() if k != "about_third_party"}
    ),
    "text-not-string": _answer({**candidate("x"), "text": 42}),
    "text-too-long": _answer(_too_long()),
    "memories-not-list": json.dumps({"memories": "The customer prefers email."}),
}


@pytest.mark.parametrize("answer", INVALID_ANSWERS.values(), ids=INVALID_ANSWERS.keys())
def test_an_answer_outside_the_schema_raises_extraction_failed(answer: str) -> None:
    with pytest.raises(ExtractionFailed) as raised:
        parse_candidates(answer)

    assert raised.value.args == ("invalid_output",)


def test_the_failure_never_carries_the_answers_text() -> None:
    answer = _answer({**candidate(f"The customer {SECRET}."), "unexpected": SECRET})

    with pytest.raises(ExtractionFailed) as raised:
        parse_candidates(answer)

    assert SECRET not in str(raised.value)
    assert SECRET not in repr(raised.value)
    assert raised.value.__cause__ is None or SECRET not in str(raised.value.__cause__)
