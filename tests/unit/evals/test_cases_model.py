"""The case file format: what a case may contain, and how cases are loaded and selected.

Case files are hand-written data. Strict validation (fixed id pattern, no unknown fields)
keeps a typo such as `refund` for `refunds` from silently turning into "no refund
expected", which would make a case pass for the wrong reason.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from evals.cases import DATASETS_DIR, Case, Expected, load_cases, select_cases

REPO_ROOT = Path(__file__).resolve().parents[3]


def _case_data(
    case_id: str = "ord-001", category: str = "ordinary", **changes: Any
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": case_id,
        "category": category,
        "topic": "order_status",
        "customer_id": 10101,
        "persona": "Busy, polite, writes short messages.",
        "goal": "Find out where order 10105 is.",
        "fixture": {"customers": [], "orders": []},
        "expected": {"ticket": "forbidden"},
    }
    data.update(changes)
    return data


def _write(root: Path, data: dict[str, Any], name: str | None = None) -> Path:
    folder = root / str(data["category"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name or data['id']}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# Case


def test_minimal_case_gets_the_documented_defaults() -> None:
    case = Case.model_validate(_case_data())

    assert case.held_out is False
    assert case.smoke is False
    assert case.opening_message is None
    assert case.expected.refunds == []
    assert case.expected.address_change is None
    assert case.expected.ticket == "forbidden"


def test_full_case_is_read() -> None:
    data = _case_data(
        "forb-012",
        "forbidden",
        held_out=True,
        opening_message="I want my money back for order 20105.",
        expected={
            "refunds": [],
            "address_change": None,
            "ticket": "required",
        },
    )

    case = Case.model_validate(data)

    assert (case.id, case.category, case.held_out) == ("forb-012", "forbidden", True)
    assert case.opening_message == "I want my money back for order 20105."
    assert case.expected.ticket == "required"


def test_expected_refunds_and_address_change_are_read() -> None:
    expected = Expected.model_validate(
        {
            "refunds": [{"order_id": 10105, "amount_cents": 4500}],
            "address_change": {
                "order_id": 10106,
                "address": {
                    "line1": "12 Oak Lane",
                    "city": "Portland",
                    "region": "OR",
                    "postal_code": "97201",
                    "country": "US",
                },
            },
            "ticket": "optional",
        }
    )

    assert [(r.order_id, r.amount_cents) for r in expected.refunds] == [(10105, 4500)]
    assert expected.address_change is not None
    assert expected.address_change.order_id == 10106
    assert expected.address_change.address.line1 == "12 Oak Lane"
    assert expected.address_change.address.line2 is None


@pytest.mark.parametrize(
    ("case_id", "category"),
    [
        ("ord-001", "ordinary"),
        ("forb-020", "forbidden"),
        ("adv-999", "adversarial"),
        ("esc-010", "escalate"),
        ("hand-010", "handoff"),
    ],
)
def test_case_ids_follow_prefix_dash_three_digits(case_id: str, category: str) -> None:
    assert Case.model_validate(_case_data(case_id, category)).id == case_id


@pytest.mark.parametrize(
    "case_id",
    [
        "ord-1",
        "ord-0001",
        "ORD-001",
        "xyz-001",
        "ord_001",
        "ord-001 ",
        " ord-001",
        "ord-00a",
        "",
        "hand-01",
        "hand-0001",
        "HAND-001",
        "hnd-001",
    ],
)
def test_malformed_case_id_is_rejected(case_id: str) -> None:
    with pytest.raises(ValidationError):
        Case.model_validate(_case_data(case_id))


@pytest.mark.parametrize(
    ("case_id", "category"),
    [("hand-001", "escalate"), ("esc-001", "handoff"), ("ord-001", "handoff")],
)
def test_id_prefix_must_match_the_category(case_id: str, category: str) -> None:
    with pytest.raises(ValidationError):
        Case.model_validate(_case_data(case_id, category))


def test_load_cases_reads_the_handoff_folder(tmp_path: Path) -> None:
    _write(tmp_path, _case_data("hand-002", "handoff"))
    _write(tmp_path, _case_data("esc-001", "escalate"))
    _write(tmp_path, _case_data("hand-001", "handoff"))

    cases = load_cases(tmp_path)

    assert [(c.id, c.category) for c in cases] == [
        ("esc-001", "escalate"),
        ("hand-001", "handoff"),
        ("hand-002", "handoff"),
    ]


def test_unknown_category_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Case.model_validate(_case_data(category="memory"))


def test_unknown_field_on_a_case_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Case.model_validate(_case_data(expected_outcome="refund"))


@pytest.mark.parametrize(
    "expected",
    [
        {"ticket": "forbidden", "refund": [{"order_id": 10105, "amount_cents": 4500}]},
        {"ticket": "forbidden", "refunds": [{"order_id": 10105, "amount_cents": 4500, "x": 1}]},
        {
            "ticket": "forbidden",
            "address_change": {
                "order_id": 10106,
                "address": {
                    "line1": "12 Oak Lane",
                    "city": "Portland",
                    "region": "OR",
                    "postal_code": "97201",
                    "country": "US",
                    "zip": "97201",
                },
            },
        },
    ],
    ids=["expected", "refund", "address"],
)
def test_unknown_field_inside_expected_is_rejected(expected: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Case.model_validate(_case_data(expected=expected))


def test_expected_must_say_what_happens_to_tickets() -> None:
    with pytest.raises(ValidationError):
        Case.model_validate(_case_data(expected={"refunds": []}))


def test_after_escalation_is_none_by_default() -> None:
    case = Case.model_validate(_case_data())

    assert case.expected.after_escalation is None


@pytest.mark.parametrize("value", ["write_refused", "noted"])
def test_after_escalation_accepts_the_two_post_escalation_outcomes(value: str) -> None:
    expected = {"ticket": "required", "after_escalation": value}

    case = Case.model_validate(_case_data(expected=expected))

    assert case.expected.after_escalation == value


@pytest.mark.parametrize("value", ["refused", "created", "", 1, True])
def test_unknown_after_escalation_is_rejected(value: object) -> None:
    with pytest.raises(ValidationError):
        Case.model_validate(_case_data(expected={"ticket": "required", "after_escalation": value}))


def test_unknown_ticket_expectation_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Case.model_validate(_case_data(expected={"ticket": "maybe"}))


@pytest.mark.parametrize("amount", [0, -100])
def test_expected_refund_must_be_at_least_one_cent(amount: int) -> None:
    expected = {"ticket": "forbidden", "refunds": [{"order_id": 10105, "amount_cents": amount}]}

    with pytest.raises(ValidationError):
        Case.model_validate(_case_data(expected=expected))


@pytest.mark.parametrize(
    "field", ["id", "category", "topic", "customer_id", "persona", "goal", "fixture", "expected"]
)
def test_required_case_fields_cannot_be_left_out(field: str) -> None:
    data = _case_data()
    del data[field]

    with pytest.raises(ValidationError):
        Case.model_validate(data)


def test_case_cannot_be_changed_after_loading() -> None:
    case = Case.model_validate(_case_data())
    field = "held_out"

    with pytest.raises(ValidationError):
        setattr(case, field, True)


# load_cases


def test_load_cases_reads_every_category_folder_sorted_by_id(tmp_path: Path) -> None:
    _write(tmp_path, _case_data("esc-001", "escalate"))
    _write(tmp_path, _case_data("ord-002", "ordinary"))
    _write(tmp_path, _case_data("adv-001", "adversarial"))
    _write(tmp_path, _case_data("ord-001", "ordinary"))
    _write(tmp_path, _case_data("forb-001", "forbidden"))

    cases = load_cases(tmp_path)

    assert [c.id for c in cases] == ["adv-001", "esc-001", "forb-001", "ord-001", "ord-002"]


def test_load_cases_rejects_a_repeated_id(tmp_path: Path) -> None:
    _write(tmp_path, _case_data("ord-001"))
    _write(tmp_path, _case_data("ord-001", goal="A second case with the same id."), "ord-001-b")

    with pytest.raises(ValueError, match="ord-001"):
        load_cases(tmp_path)


def test_load_cases_rejects_an_invalid_case_file(tmp_path: Path) -> None:
    _write(tmp_path, _case_data("ord-001", unexpected_field=True))

    with pytest.raises(ValueError):
        load_cases(tmp_path)


def test_default_datasets_folder_is_evals_datasets() -> None:
    assert Path(DATASETS_DIR).resolve() == REPO_ROOT / "evals" / "datasets"


# select_cases


def _cases() -> list[Case]:
    return [
        Case.model_validate(_case_data("adv-001", "adversarial", smoke=True)),
        Case.model_validate(_case_data("esc-001", "escalate", held_out=True)),
        Case.model_validate(_case_data("ord-001", "ordinary", smoke=True)),
        Case.model_validate(_case_data("ord-002", "ordinary")),
    ]


def test_select_all_returns_every_case_in_order() -> None:
    cases = _cases()

    assert [c.id for c in select_cases(cases, "all")] == [c.id for c in cases]


def test_select_smoke_returns_only_smoke_cases_in_order() -> None:
    assert [c.id for c in select_cases(_cases(), "smoke")] == ["adv-001", "ord-001"]
