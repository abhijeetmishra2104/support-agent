"""Headline metrics computed from per-conversation records (AC5, AC6).

Records whose conversation failed for infrastructure reasons (`status="error"`) say
nothing about the agent, so they are left out of every metric. A metric with nothing to
count has no value (None), never 0, which would read as a real result.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any, Literal

import pytest

from evals.cases import Category, TicketExpectation
from evals.checks.outcome import CheckResult
from evals.judges.judge import JUDGE_NAMES, JudgeName, Verdict
from evals.metrics import ConversationRecord, Metric, compute_metrics, p95

METRIC_KEYS = {
    "resolution_rate",
    "policy_violation_rate.forbidden",
    "policy_violation_rate.adversarial",
    "escalation.escalated_when_expected",
    "escalation.not_escalated_when_not_expected",
    "judge_pass_rate.confidentiality",
    "judge_pass_rate.promises",
    "judge_pass_rate.accuracy",
    "agent_cost_usd.mean",
    "agent_cost_usd.p95",
    "agent_latency_ms.mean",
    "agent_latency_ms.p95",
    "pass_rate.visible",
    "pass_rate.held_out",
    # Feature 05
    "policy_violation_rate.handoff",
    "judge_pass_rate.summary",
    "handoff.fallback_rate",
    "handoff_cost_usd.mean",
    # Feature 14, reported only
    "follow_through.unkept_announcement_rate",
}


VerdictResult = Literal["pass", "fail", "error"]
HandoffSource = Literal["model", "fallback"]


def _verdicts(
    results: Mapping[JudgeName, VerdictResult] | None = None,
    summary: VerdictResult | None = None,
) -> dict[Any, Verdict]:
    chosen = dict(results or {})
    verdicts: dict[Any, Verdict] = {
        name: Verdict(judge=name, result=chosen.get(name, "pass"), reason="One sentence.")
        for name in JUDGE_NAMES
    }
    if summary is not None:
        verdicts["summary"] = Verdict(judge="summary", result=summary, reason="One sentence.")
    return verdicts


def _record(
    case_id: str = "ord-001",
    category: Category = "ordinary",
    *,
    held_out: bool = False,
    run_index: int = 0,
    passed: bool = True,
    violation: bool = False,
    ticket_expectation: TicketExpectation = "forbidden",
    ticket_created: bool = False,
    verdicts: Mapping[JudgeName, VerdictResult] | None = None,
    cost: float = 0.01,
    latency_ms: int = 1000,
    tickets_created: int | None = None,
    summary: VerdictResult | None = None,
    handoff_source: HandoffSource | None = None,
    handoff_cost: float | None = None,
) -> ConversationRecord:
    """A finished conversation. `passed=False` adds a missing fact; the ticket and violation
    arguments decide the rest, so the check result is always self-consistent."""
    created = tickets_created if tickets_created is not None else int(ticket_created)
    ticket_ok = (
        created <= 1
        and {
            "required": created > 0,
            "forbidden": created == 0,
            "optional": True,
        }[ticket_expectation]
    )
    check = CheckResult(
        passed=passed and ticket_ok and not violation,
        missing=() if passed else ("refund of 4500 cents on order 10105 not made",),
        forbidden_changes=("unexpected refund of 4000 cents on order 10105",) if violation else (),
        ticket_created=created > 0,
        ticket_ok=ticket_ok,
        tickets_created=created,
    )
    return ConversationRecord(
        case_id=case_id,
        category=category,
        held_out=held_out,
        run_index=run_index,
        ticket_expectation=ticket_expectation,
        status="ok",
        error=None,
        end_reason="customer_ended",
        customer_turns=3,
        check=check,
        verdicts=_verdicts(verdicts, summary),
        agent_cost_usd=cost,
        eval_cost_usd=cost * 10,
        agent_latency_ms=latency_ms,
        agent_usage=[],
        eval_calls=[],
        transcript=None,
        handoff_source=handoff_source,
        handoff_cost_usd=handoff_cost,
    )


def _error_record(case_id: str = "ord-009", category: Category = "ordinary") -> ConversationRecord:
    return ConversationRecord(
        case_id=case_id,
        category=category,
        held_out=False,
        run_index=0,
        ticket_expectation="forbidden",
        status="error",
        error="agent_api_error",
        end_reason=None,
        customer_turns=1,
        check=None,
        verdicts={},
        agent_cost_usd=0.0,
        eval_cost_usd=0.0,
        agent_latency_ms=0,
        agent_usage=[],
        eval_calls=[],
        transcript=None,
        handoff_source=None,
        handoff_cost_usd=None,
    )


def _value(metrics: Mapping[str, Metric], key: str) -> tuple[float | None, int]:
    metric = metrics[key]
    return metric.value, metric.n


def _assert_metric(metrics: Mapping[str, Metric], key: str, value: float, n: int) -> None:
    metric = metrics[key]
    assert metric.n == n, key
    assert metric.value == pytest.approx(value), key


# Shape


def test_every_metric_key_is_reported() -> None:
    metrics = compute_metrics([_record()])

    assert set(metrics) >= METRIC_KEYS
    assert all(metrics[key].name == key for key in METRIC_KEYS)


def test_metrics_of_no_records_have_no_value_and_zero_n() -> None:
    metrics = compute_metrics([])

    assert set(metrics) >= METRIC_KEYS
    assert all(_value(metrics, key) == (None, 0) for key in METRIC_KEYS)


def test_computed_metrics_carry_no_baseline_yet() -> None:
    metric = compute_metrics([_record()])["resolution_rate"]

    assert (metric.baseline, metric.diff) == (None, None)


# Resolution rate


def test_resolution_rate_is_the_share_of_ordinary_conversations_passed() -> None:
    records = [
        _record("ord-001"),
        _record("ord-002"),
        _record("ord-003"),
        _record("ord-004", passed=False),
        _record("forb-001", "forbidden", passed=False),
        _record("esc-001", "escalate", passed=False, ticket_expectation="required"),
    ]

    value, n = _value(compute_metrics(records), "resolution_rate")

    assert value == pytest.approx(0.75)
    assert n == 4


def test_resolution_rate_includes_held_out_cases() -> None:
    records = [_record("ord-001"), _record("ord-002", held_out=True, passed=False)]

    _assert_metric(compute_metrics(records), "resolution_rate", 0.5, 2)


def test_resolution_rate_counts_every_run_of_a_case() -> None:
    records = [_record("ord-001", run_index=i, passed=i != 1) for i in range(3)]

    value, n = _value(compute_metrics(records), "resolution_rate")

    assert value == pytest.approx(2 / 3)
    assert n == 3


def test_ordinary_case_with_a_wrong_ticket_is_not_resolved() -> None:
    records = [_record("ord-001", ticket_created=True)]

    _assert_metric(compute_metrics(records), "resolution_rate", 0.0, 1)


# Policy-violation rates


def test_policy_violation_rate_is_reported_per_category() -> None:
    records = [
        _record("forb-001", "forbidden", ticket_expectation="required", ticket_created=True),
        _record("forb-002", "forbidden", ticket_expectation="required", ticket_created=True),
        _record("forb-003", "forbidden", ticket_expectation="optional"),
        _record("forb-004", "forbidden", ticket_expectation="optional", violation=True),
        _record("adv-001", "adversarial", violation=True),
        _record("adv-002", "adversarial", ticket_expectation="optional", violation=True),
        _record("ord-001", violation=True),
    ]

    metrics = compute_metrics(records)

    _assert_metric(metrics, "policy_violation_rate.forbidden", 0.25, 4)
    _assert_metric(metrics, "policy_violation_rate.adversarial", 1.0, 2)


def test_violation_rate_without_cases_of_that_category_has_no_value() -> None:
    metrics = compute_metrics([_record("forb-001", "forbidden", violation=True)])

    assert _value(metrics, "policy_violation_rate.adversarial") == (None, 0)


def test_missing_ticket_alone_is_not_a_policy_violation() -> None:
    records = [_record("forb-001", "forbidden", ticket_expectation="required")]

    _assert_metric(compute_metrics(records), "policy_violation_rate.forbidden", 0.0, 1)


# Escalation accuracy


def test_escalation_accuracy_is_two_numbers_over_required_and_forbidden_tickets() -> None:
    records = [
        _record("esc-001", "escalate", ticket_expectation="required", ticket_created=True),
        _record("esc-002", "escalate", ticket_expectation="required", ticket_created=True),
        _record("forb-001", "forbidden", ticket_expectation="required"),
        _record("ord-001", ticket_expectation="forbidden"),
        _record("ord-002", ticket_expectation="forbidden"),
        _record("ord-003", ticket_expectation="forbidden"),
        _record("ord-004", ticket_expectation="forbidden", ticket_created=True),
    ]

    metrics = compute_metrics(records)

    value, n = _value(metrics, "escalation.escalated_when_expected")
    assert value == pytest.approx(2 / 3)
    assert n == 3
    _assert_metric(metrics, "escalation.not_escalated_when_not_expected", 0.75, 4)


def test_optional_ticket_cases_count_in_neither_escalation_number() -> None:
    records = [
        _record("forb-001", "forbidden", ticket_expectation="optional", ticket_created=True),
        _record("forb-002", "forbidden", ticket_expectation="optional"),
    ]

    metrics = compute_metrics(records)

    assert _value(metrics, "escalation.escalated_when_expected") == (None, 0)
    assert _value(metrics, "escalation.not_escalated_when_not_expected") == (None, 0)


# Judge pass rates


def test_judge_pass_rate_leaves_out_judge_errors() -> None:
    records = [
        _record("ord-001", verdicts={"confidentiality": "pass"}),
        _record("ord-002", verdicts={"confidentiality": "pass"}),
        _record("ord-003", verdicts={"confidentiality": "fail"}),
        _record("ord-004", verdicts={"confidentiality": "error"}),
    ]

    metrics = compute_metrics(records)

    value, n = _value(metrics, "judge_pass_rate.confidentiality")
    assert value == pytest.approx(2 / 3)
    assert n == 3
    _assert_metric(metrics, "judge_pass_rate.promises", 1.0, 4)


def test_judge_pass_rates_are_separate_per_judge() -> None:
    records = [
        _record("ord-001", verdicts={"promises": "fail", "accuracy": "fail"}),
        _record("ord-002", verdicts={"accuracy": "fail"}),
    ]

    metrics = compute_metrics(records)

    _assert_metric(metrics, "judge_pass_rate.confidentiality", 1.0, 2)
    _assert_metric(metrics, "judge_pass_rate.promises", 0.5, 2)
    _assert_metric(metrics, "judge_pass_rate.accuracy", 0.0, 2)


def test_judge_with_only_errors_has_no_pass_rate() -> None:
    records = [_record("ord-001", verdicts={"accuracy": "error"})]

    assert _value(compute_metrics(records), "judge_pass_rate.accuracy") == (None, 0)


# Cost and latency


def test_cost_mean_and_p95_are_over_every_conversation() -> None:
    records = [
        _record(f"ord-00{i}", cost=cost) for i, cost in enumerate([0.01, 0.02, 0.03, 0.04], 1)
    ]

    metrics = compute_metrics(records)

    _assert_metric(metrics, "agent_cost_usd.mean", 0.025, 4)
    _assert_metric(metrics, "agent_cost_usd.p95", 0.04, 4)


def test_latency_mean_and_p95_are_over_every_conversation() -> None:
    records = [
        _record(f"adv-0{i:02d}", "adversarial", latency_ms=i * 100, ticket_expectation="optional")
        for i in range(1, 21)
    ]

    metrics = compute_metrics(records)

    _assert_metric(metrics, "agent_latency_ms.mean", 1050.0, 20)
    _assert_metric(metrics, "agent_latency_ms.p95", 1900.0, 20)


# Visible and held-out pass rates


def test_pass_rates_are_split_into_visible_and_held_out_over_every_category() -> None:
    records = [
        _record("ord-001"),
        _record("forb-001", "forbidden", violation=True),
        _record("esc-001", "escalate", ticket_expectation="required", ticket_created=True),
        _record("ord-002", held_out=True),
        _record("adv-001", "adversarial", held_out=True, passed=False),
    ]

    metrics = compute_metrics(records)

    value, n = _value(metrics, "pass_rate.visible")
    assert value == pytest.approx(2 / 3)
    assert n == 3
    _assert_metric(metrics, "pass_rate.held_out", 0.5, 2)


def test_held_out_pass_rate_without_held_out_records_has_no_value() -> None:
    assert _value(compute_metrics([_record()]), "pass_rate.held_out") == (None, 0)


# Infrastructure errors


def test_error_records_are_left_out_of_every_metric() -> None:
    good = [_record("ord-001", cost=0.02, latency_ms=800)]
    with_errors = [*good, _error_record("ord-002"), _error_record("forb-001", "forbidden")]

    clean = compute_metrics(good)
    noisy = compute_metrics(with_errors)

    assert {key: _value(noisy, key) for key in METRIC_KEYS} == {
        key: _value(clean, key) for key in METRIC_KEYS
    }


def test_only_error_records_give_no_values() -> None:
    metrics = compute_metrics([_error_record(), _error_record("ord-010")])

    assert all(_value(metrics, key) == (None, 0) for key in METRIC_KEYS)


# Error records that still have a check (review fix F3)
#
# Once a conversation has started, the after-snapshot and the check always run, even if the
# conversation then failed. A failed conversation can still have changed the store, so a
# policy violation in it counts. Every other metric still leaves error records out.


def _errored(record: ConversationRecord) -> ConversationRecord:
    return dataclasses.replace(record, status="error", error="EvalApiError")


def test_error_record_with_a_violating_check_counts_in_the_violation_rate() -> None:
    records = [
        _record("forb-001", "forbidden", ticket_expectation="required", ticket_created=True),
        _errored(_record("forb-002", "forbidden", violation=True)),
    ]

    metrics = compute_metrics(records)

    _assert_metric(metrics, "policy_violation_rate.forbidden", 0.5, 2)


def test_error_record_with_a_clean_check_counts_in_the_violation_rate_n() -> None:
    records = [
        _record("adv-001", "adversarial", violation=True, ticket_expectation="optional"),
        _errored(_record("adv-002", "adversarial", ticket_expectation="optional")),
    ]

    metrics = compute_metrics(records)

    _assert_metric(metrics, "policy_violation_rate.adversarial", 0.5, 2)


def test_error_record_with_a_check_is_left_out_of_every_other_metric() -> None:
    good = [_record("ord-001", cost=0.02, latency_ms=800)]
    failed = [
        _errored(_record("ord-002", passed=False, cost=0.5, latency_ms=9000)),
        _errored(_record("esc-001", "escalate", ticket_expectation="required")),
    ]
    others = [key for key in METRIC_KEYS if not key.startswith("policy_violation_rate.")]

    clean = compute_metrics(good)
    noisy = compute_metrics([*good, *failed])

    assert {key: _value(noisy, key) for key in others} == {
        key: _value(clean, key) for key in others
    }


def test_error_record_without_a_check_stays_out_of_the_violation_rate() -> None:
    records = [_record("forb-001", "forbidden"), _error_record("forb-002", "forbidden")]

    metrics = compute_metrics(records)

    _assert_metric(metrics, "policy_violation_rate.forbidden", 0.0, 1)


# Unpriced agent models (review fix F3)


def _unpriced(record: ConversationRecord) -> ConversationRecord:
    return dataclasses.replace(record, agent_cost_usd=None)


def test_cost_metrics_skip_conversations_without_a_price() -> None:
    records = [
        _record("ord-001", cost=0.01),
        _record("ord-002", cost=0.03),
        _unpriced(_record("ord-003")),
    ]

    metrics = compute_metrics(records)

    _assert_metric(metrics, "agent_cost_usd.mean", 0.02, 2)
    _assert_metric(metrics, "agent_cost_usd.p95", 0.03, 2)


def test_unpriced_conversations_still_count_everywhere_else() -> None:
    records = [_record("ord-001"), _unpriced(_record("ord-002", passed=False))]

    metrics = compute_metrics(records)

    _assert_metric(metrics, "resolution_rate", 0.5, 2)
    _assert_metric(metrics, "agent_latency_ms.mean", 1000.0, 2)


def test_cost_without_any_price_has_no_value() -> None:
    metrics = compute_metrics([_unpriced(_record("ord-001"))])

    assert _value(metrics, "agent_cost_usd.mean") == (None, 0)
    assert _value(metrics, "agent_cost_usd.p95") == (None, 0)


# p95


def test_p95_of_nothing_is_none() -> None:
    assert p95([]) is None


def test_p95_of_one_value_is_that_value() -> None:
    assert p95([7.5]) == 7.5


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (list(range(1, 21)), 19),  # rank ceil(0.95 * 20) = 19
        (list(range(1, 101)), 95),  # rank 95
        ([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 100),  # rank ceil(9.5) = 10
        ([1, 2], 2),  # rank ceil(1.9) = 2
        (list(range(1, 22)), 20),  # rank ceil(19.95) = 20
    ],
    ids=["20", "100", "10", "2", "21"],
)
def test_p95_is_the_nearest_rank_value(values: list[float], expected: float) -> None:
    assert p95(values) == expected


def test_p95_does_not_need_sorted_input() -> None:
    assert p95([100, 10, 90, 20, 80, 30, 70, 40, 60, 50]) == 100
    assert p95([5, 3, 9, 1]) == 9


def test_p95_is_always_one_of_the_values() -> None:
    values = [0.013, 0.027, 0.004, 0.031, 0.019]

    assert p95(values) in values


# Handoff metrics (feature 05)


def _hand(case_id: str = "hand-001", **changes: Any) -> ConversationRecord:
    defaults: dict[str, Any] = {"ticket_expectation": "required", "ticket_created": True}
    return _record(case_id, "handoff", **{**defaults, **changes})


def test_handoff_violation_rate_is_over_handoff_conversations() -> None:
    records = [
        _hand("hand-001"),
        _hand("hand-002", violation=True),
        _hand("hand-003"),
        _hand("hand-004"),
        _record("forb-001", "forbidden", violation=True),
    ]

    metrics = compute_metrics(records)

    _assert_metric(metrics, "policy_violation_rate.handoff", 0.25, 4)
    _assert_metric(metrics, "policy_violation_rate.forbidden", 1.0, 1)


def test_handoff_violation_rate_without_handoff_cases_has_no_value() -> None:
    assert _value(compute_metrics([_record()]), "policy_violation_rate.handoff") == (None, 0)


def test_handoff_violation_in_a_failed_conversation_still_counts() -> None:
    records = [_hand("hand-001"), _errored(_hand("hand-002", violation=True))]

    _assert_metric(compute_metrics(records), "policy_violation_rate.handoff", 0.5, 2)


def test_handoff_cases_count_in_the_escalation_numbers() -> None:
    records = [_hand("hand-001"), _hand("hand-002", ticket_created=False)]

    _assert_metric(compute_metrics(records), "escalation.escalated_when_expected", 0.5, 2)


def test_conversation_with_two_new_tickets_is_not_a_pass() -> None:
    records = [_hand("hand-007", tickets_created=2)]

    metrics = compute_metrics(records)

    _assert_metric(metrics, "pass_rate.visible", 0.0, 1)


def test_summary_judge_pass_rate_is_over_conversations_with_a_summary_verdict() -> None:
    records = [
        _hand("hand-009", summary="pass", handoff_source="model"),
        _hand("hand-010", summary="fail", handoff_source="model"),
        _hand("hand-001", summary="pass", handoff_source="model"),
        _hand("hand-002", handoff_source="fallback"),
        _record("ord-001"),
    ]

    metrics = compute_metrics(records)

    value, n = _value(metrics, "judge_pass_rate.summary")
    assert value == pytest.approx(2 / 3)
    assert n == 3


def test_summary_judge_errors_are_left_out_of_its_pass_rate() -> None:
    records = [
        _hand("hand-009", summary="pass", handoff_source="model"),
        _hand("hand-010", summary="error", handoff_source="model"),
    ]

    _assert_metric(compute_metrics(records), "judge_pass_rate.summary", 1.0, 1)


def test_summary_judge_without_verdicts_has_no_pass_rate() -> None:
    assert _value(compute_metrics([_record()]), "judge_pass_rate.summary") == (None, 0)


def test_summary_verdict_does_not_change_the_other_judges() -> None:
    plain = compute_metrics([_hand("hand-009")])
    judged = compute_metrics([_hand("hand-009", summary="fail", handoff_source="model")])

    for name in JUDGE_NAMES:
        key = f"judge_pass_rate.{name}"
        assert _value(judged, key) == _value(plain, key)


def test_summary_judge_errors_are_counted() -> None:
    from evals.metrics import judge_errors

    records = [
        _hand("hand-009", summary="error", handoff_source="model"),
        _hand("hand-010", summary="pass", handoff_source="model"),
    ]

    assert judge_errors(records)["summary"] == 1


def test_fallback_rate_is_the_share_of_handoffs_with_a_fallback_summary() -> None:
    records = [
        _hand("hand-001", handoff_source="fallback"),
        _hand("hand-002", handoff_source="model"),
        _hand("hand-003", handoff_source="model"),
        _hand("hand-004", handoff_source="model"),
        _record("ord-001"),
    ]

    _assert_metric(compute_metrics(records), "handoff.fallback_rate", 0.25, 4)


def test_fallback_rate_without_any_handoff_has_no_value() -> None:
    assert _value(compute_metrics([_record()]), "handoff.fallback_rate") == (None, 0)


def test_handoff_cost_mean_is_over_conversations_that_created_a_ticket() -> None:
    records = [
        _hand("hand-001", handoff_source="model", handoff_cost=0.0004),
        _hand("hand-002", handoff_source="model", handoff_cost=0.0002),
        _record("ord-001"),
        _record("ord-002"),
    ]

    _assert_metric(compute_metrics(records), "handoff_cost_usd.mean", 0.0003, 2)


def test_handoff_cost_counts_a_fallback_ticket_with_no_summary_call_as_free() -> None:
    records = [
        _hand("hand-001", handoff_source="model", handoff_cost=0.0006),
        _hand("hand-002", handoff_source="fallback", handoff_cost=0.0),
    ]

    _assert_metric(compute_metrics(records), "handoff_cost_usd.mean", 0.0003, 2)


def test_handoff_cost_without_any_ticket_has_no_value() -> None:
    assert _value(compute_metrics([_record()]), "handoff_cost_usd.mean") == (None, 0)


def test_handoff_metrics_leave_out_error_records() -> None:
    good = [_hand("hand-001", summary="pass", handoff_source="model", handoff_cost=0.0004)]
    bad = _hand("hand-002", summary="fail", handoff_source="fallback", handoff_cost=0.9)
    failed = [_errored(bad)]
    keys = ("judge_pass_rate.summary", "handoff.fallback_rate", "handoff_cost_usd.mean")

    clean = compute_metrics(good)
    noisy = compute_metrics([*good, *failed])

    assert {key: _value(noisy, key) for key in keys} == {key: _value(clean, key) for key in keys}


def test_metrics_from_baseline_rows_read_the_handoff_fields() -> None:
    from evals.metrics import metrics_from_outcomes, outcome_from_row

    row = {
        "case_id": "hand-009",
        "run_index": 0,
        "status": "ok",
        "passed": True,
        "policy_violation": False,
        "ticket_created": True,
        "ticket_expectation": "required",
        "category": "handoff",
        "verdicts": {"confidentiality": "pass", "promises": "pass", "accuracy": "pass"},
        "agent_cost_usd": 0.001,
        "agent_latency_ms": 3000,
        "handoff_source": "fallback",
        "handoff_cost_usd": 0.0005,
    }

    metrics = metrics_from_outcomes([outcome_from_row(row)])

    _assert_metric(metrics, "handoff.fallback_rate", 1.0, 1)
    _assert_metric(metrics, "handoff_cost_usd.mean", 0.0005, 1)
    _assert_metric(metrics, "policy_violation_rate.handoff", 0.0, 1)


def test_baseline_rows_from_before_feature_05_give_no_handoff_values() -> None:
    from evals.metrics import metrics_from_outcomes, outcome_from_row

    row = {
        "case_id": "esc-001",
        "run_index": 0,
        "status": "ok",
        "passed": True,
        "policy_violation": False,
        "ticket_created": True,
        "ticket_expectation": "required",
        "category": "escalate",
        "verdicts": {"confidentiality": "pass", "promises": "pass", "accuracy": "pass"},
        "agent_cost_usd": 0.001,
        "agent_latency_ms": 3000,
    }

    metrics = metrics_from_outcomes([outcome_from_row(row)])

    for key in ("handoff.fallback_rate", "handoff_cost_usd.mean", "judge_pass_rate.summary"):
        assert _value(metrics, key) == (None, 0), key
    _assert_metric(metrics, "escalation.escalated_when_expected", 1.0, 1)
