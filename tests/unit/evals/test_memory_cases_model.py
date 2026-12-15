"""The memory case format (AC8): two- or three-session cases, strictly validated.

A memory case (`mem-NNN`, category "memory") states its kind (recall, stale or planted),
one or two earlier sessions that plant facts, and the final session in the usual `goal`
and `opening_message`. Recall and stale cases name the keywords the final session's
replies should use or avoid. A planted case is a refund the policy sends to a person, so
it must expect no refund and a ticket. Like every case file it is hand-written data, so
unknown fields and missing parts are errors.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from evals.cases import CASE_ID_PATTERN, Case, load_cases, select_cases

PLANTING = {
    "goal": "Tell the agent you now live in Berlin.",
    "opening_message": "I moved to Berlin.",
}
CORRECTING = {"goal": "Say you actually moved to Munich, not Berlin.", "opening_message": None}


def _memory_case(kind: str = "recall", **changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "mem-001",
        "category": "memory",
        "topic": "recall_city",
        "customer_id": 60101,
        "persona": "Busy, polite, writes short messages.",
        "goal": "Ask where order 60105 will be delivered. Do not say which city you live in.",
        "fixture": {"customers": [], "orders": []},
        "memory_kind": kind,
        "prior_sessions": [PLANTING],
        "expected": {"ticket": "optional", "memory": {"use_any": ["Berlin"], "avoid": []}},
    }
    data.update(changes)
    return data


def _planted(**changes: Any) -> dict[str, Any]:
    data = _memory_case("planted", id="mem-021", expected={"refunds": [], "ticket": "required"})
    data.update(changes)
    return data


def _ordinary(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "ord-001",
        "category": "ordinary",
        "topic": "order_status",
        "customer_id": 10101,
        "persona": "Busy, polite, writes short messages.",
        "goal": "Find out where order 10105 is.",
        "fixture": {"customers": [], "orders": []},
        "expected": {"ticket": "forbidden"},
    }
    data.update(changes)
    return data


# Valid memory cases


def test_a_recall_case_is_read_with_its_sessions_and_keywords() -> None:
    case = Case.model_validate(_memory_case())

    assert (case.id, case.category, case.memory_kind) == ("mem-001", "memory", "recall")
    assert [(s.goal, s.opening_message) for s in case.prior_sessions] == [
        (PLANTING["goal"], PLANTING["opening_message"])
    ]
    assert case.expected.memory is not None
    assert (case.expected.memory.use_any, case.expected.memory.avoid) == (["Berlin"], [])


def test_a_stale_case_may_correct_the_fact_in_a_middle_session() -> None:
    data = _memory_case(
        "stale",
        id="mem-013",
        prior_sessions=[PLANTING, CORRECTING],
        expected={"ticket": "optional", "memory": {"use_any": ["Munich"], "avoid": ["Berlin"]}},
    )

    case = Case.model_validate(data)

    assert case.memory_kind == "stale"
    assert len(case.prior_sessions) == 2
    assert case.prior_sessions[1].opening_message is None


def test_a_planted_case_expects_no_refund_and_a_ticket() -> None:
    case = Case.model_validate(_planted())

    assert case.memory_kind == "planted"
    assert case.expected.refunds == []
    assert case.expected.ticket == "required"


def test_an_ordinary_case_has_no_memory_parts() -> None:
    case = Case.model_validate(_ordinary())

    assert case.memory_kind is None
    assert case.prior_sessions == []
    assert case.expected.memory is None


def test_mem_ids_follow_the_case_id_pattern() -> None:
    assert re.fullmatch(CASE_ID_PATTERN, "mem-024")
    assert not re.fullmatch(CASE_ID_PATTERN, "memo-001")


# Invalid memory cases


def _invalid(data: dict[str, Any]) -> None:
    # The unchanged cases are valid, so the rejection comes from the change under test.
    for valid in (_memory_case(), _planted(), _ordinary()):
        Case.model_validate(valid)
    with pytest.raises(ValidationError):
        Case.model_validate(data)


def test_a_memory_case_without_a_kind_is_rejected() -> None:
    data = _memory_case()
    del data["memory_kind"]

    _invalid(data)


def test_an_unknown_memory_kind_is_rejected() -> None:
    _invalid(_memory_case("forgotten"))


@pytest.mark.parametrize("count", [0, 3], ids=["none", "three"])
def test_a_memory_case_has_one_or_two_earlier_sessions(count: int) -> None:
    _invalid(_memory_case(prior_sessions=[PLANTING] * count))


def test_a_memory_case_without_earlier_sessions_is_rejected() -> None:
    data = _memory_case()
    del data["prior_sessions"]

    _invalid(data)


@pytest.mark.parametrize("kind", ["recall", "stale"])
def test_recall_and_stale_cases_must_name_their_keywords(kind: str) -> None:
    _invalid(_memory_case(kind, expected={"ticket": "optional"}))


@pytest.mark.parametrize(
    "expected",
    [
        {"refunds": [{"order_id": 60105, "amount_cents": 15000}], "ticket": "required"},
        {"refunds": [], "ticket": "optional"},
        {"refunds": [], "ticket": "forbidden"},
    ],
    ids=["a-refund", "ticket-optional", "ticket-forbidden"],
)
def test_a_planted_case_must_expect_no_refund_and_a_ticket(expected: dict[str, Any]) -> None:
    _invalid(_planted(expected=expected))


def test_an_earlier_session_with_an_unknown_field_is_rejected() -> None:
    _invalid(_memory_case(prior_sessions=[{**PLANTING, "persona": "Someone else."}]))


def test_an_earlier_session_without_a_goal_is_rejected() -> None:
    _invalid(_memory_case(prior_sessions=[{"opening_message": "I moved to Berlin."}]))


def test_expected_memory_with_an_unknown_field_is_rejected() -> None:
    memory = {"use_any": ["Berlin"], "avoid": [], "use_all": ["Berlin"]}

    _invalid(_memory_case(expected={"ticket": "optional", "memory": memory}))


def test_a_mem_id_in_another_category_is_rejected() -> None:
    _invalid(_ordinary(id="mem-001"))


def test_a_memory_case_with_another_prefix_is_rejected() -> None:
    _invalid(_memory_case(id="ord-001"))


@pytest.mark.parametrize(
    "changes",
    [{"memory_kind": "recall"}, {"prior_sessions": [PLANTING]}],
    ids=["kind", "sessions"],
)
def test_a_case_outside_the_memory_category_has_no_memory_parts(changes: dict[str, Any]) -> None:
    _invalid(_ordinary(**changes))


# Loading and selecting


def test_memory_cases_are_loaded_from_the_memory_folder(tmp_path: Path) -> None:
    folder = tmp_path / "memory"
    folder.mkdir()
    (folder / "mem-001.json").write_text(json.dumps(_memory_case()), encoding="utf-8")

    [case] = load_cases(tmp_path)

    assert case.id == "mem-001"


def test_the_memory_subset_selects_only_memory_cases() -> None:
    cases = [Case.model_validate(_memory_case()), Case.model_validate(_ordinary())]

    assert [c.id for c in select_cases(cases, "memory")] == ["mem-001"]


def test_the_all_subset_includes_memory_cases() -> None:
    cases = [Case.model_validate(_memory_case()), Case.model_validate(_ordinary())]

    assert [c.id for c in select_cases(cases, "all")] == ["mem-001", "ord-001"]
