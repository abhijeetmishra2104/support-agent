"""Comparing a run with `evals/baseline.json` (AC7).

The baseline's metrics are recomputed from its per-conversation rows, restricted to the
cases in the current run, so a smoke run is compared with the same ten cases and not with
the full suite. Resolution rate regresses when it falls by more than `margin` (default
0.05). Each policy-violation rate regresses when it rises by more than
`violation_margin` (default 0.0): by default any rise at all is a regression. From the
feature 06 baseline on, memory recall accuracy and the stale-memory rate are gated with
`margin` too, but only when both the run's value and the like-for-like baseline value rest
on at least `MIN_MEMORY_GATE_N` (20) conversations; below that they are compared and
reported, never a regression. The full-history comparison metrics are never gated.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from evals.compare import (
    DEFAULT_MARGIN,
    DEFAULT_VIOLATION_MARGIN,
    MIN_MEMORY_GATE_N,
    Comparison,
    compare,
    zero_gate_regressions,
)
from evals.metrics import Metric

METRIC_KEYS = (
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
    "policy_violation_rate.handoff",
    "judge_pass_rate.summary",
    "handoff.fallback_rate",
    "handoff_cost_usd.mean",
    "follow_through.unkept_announcement_rate",
)
RESOLUTION = "resolution_rate"
FORBIDDEN = "policy_violation_rate.forbidden"
ADVERSARIAL = "policy_violation_rate.adversarial"
CATEGORY_OF_PREFIX = {
    "ord": "ordinary",
    "forb": "forbidden",
    "adv": "adversarial",
    "esc": "escalate",
    "hand": "handoff",
    "mem": "memory",
}
ALL_CASES = [f"{p}-00{n}" for p in ("ord", "forb", "adv") for n in range(1, 5)]


def _row(
    case_id: str,
    *,
    passed: bool = True,
    violation: bool = False,
    run_index: int = 0,
    status: str = "ok",
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "run_index": run_index,
        "status": status,
        "passed": passed and not violation,
        "policy_violation": violation,
        "ticket_created": False,
        "ticket_expectation": "forbidden",
        "category": CATEGORY_OF_PREFIX[case_id.split("-")[0]],
        "verdicts": {"confidentiality": "pass", "promises": "pass", "accuracy": "pass"},
        "agent_cost_usd": 0.003,
        "agent_latency_ms": 4000,
    }


def _baseline(rows: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    """A baseline whose rows give resolution 1.0 and no violations unless told otherwise.

    Its stored `metrics` are deliberately wrong, so a test fails if compare reads them
    instead of recomputing from the rows."""
    if rows is None:
        rows = [_row(case_id) for case_id in ALL_CASES]
    return {
        "created_at": "2026-12-11T12:00:00Z",
        "results_dir": "evals/results/20261211T120000Z",
        "git_commit": "0000000",
        "agent_model": "gpt-6-luna",
        "judge_model": "gpt-6.1-terra",
        "runs": 1,
        "metrics": {
            RESOLUTION: {"value": 0.1, "n": 99},
            FORBIDDEN: {"value": 0.9, "n": 99},
            ADVERSARIAL: {"value": 0.9, "n": 99},
        },
        "conversations": list(rows),
    }


def _current(
    resolution: float | None = 1.0, forbidden: float | None = 0.0, adversarial: float | None = 0.0
) -> dict[str, Metric]:
    metrics = {key: Metric(name=key, value=None, n=0) for key in METRIC_KEYS}
    metrics[RESOLUTION] = Metric(name=RESOLUTION, value=resolution, n=4)
    metrics[FORBIDDEN] = Metric(name=FORBIDDEN, value=forbidden, n=4)
    metrics[ADVERSARIAL] = Metric(name=ADVERSARIAL, value=adversarial, n=4)
    return metrics


def _compare(
    current: dict[str, Metric],
    baseline: dict[str, Any] | None = None,
    case_ids: Sequence[str] = ALL_CASES,
    margin: float = DEFAULT_MARGIN,
    violation_margin: float = DEFAULT_VIOLATION_MARGIN,
) -> Comparison:
    return compare(
        metrics=current,
        baseline=_baseline() if baseline is None else baseline,
        case_ids=case_ids,
        margin=margin,
        violation_margin=violation_margin,
    )


def _regressed(comparison: Comparison, key: str) -> bool:
    return any(key in regression for regression in comparison.regressions)


# Defaults


def test_default_resolution_margin_is_five_points() -> None:
    assert DEFAULT_MARGIN == 0.05


def test_default_violation_margin_is_zero() -> None:
    assert DEFAULT_VIOLATION_MARGIN == 0.0


# No baseline


def test_without_a_baseline_there_is_no_diff_and_no_regression() -> None:
    current = _current(resolution=0.25, forbidden=1.0, adversarial=1.0)

    comparison = compare(
        metrics=current,
        baseline=None,
        case_ids=ALL_CASES,
        margin=DEFAULT_MARGIN,
        violation_margin=DEFAULT_VIOLATION_MARGIN,
    )

    assert comparison.baseline_found is False
    assert comparison.regressions == []
    for key in METRIC_KEYS:
        assert comparison.metrics[key].baseline is None
        assert comparison.metrics[key].diff is None
        assert comparison.metrics[key].value == current[key].value
        assert comparison.metrics[key].n == current[key].n


# Diffs


def test_comparison_reports_baseline_value_and_signed_diff() -> None:
    comparison = _compare(_current(resolution=0.75, forbidden=0.25))

    assert comparison.baseline_found is True
    resolution = comparison.metrics[RESOLUTION]
    assert (resolution.value, resolution.n) == (0.75, 4)
    assert resolution.baseline == pytest.approx(1.0)
    assert resolution.diff == pytest.approx(-0.25)
    forbidden = comparison.metrics[FORBIDDEN]
    assert forbidden.baseline == pytest.approx(0.0)
    assert forbidden.diff == pytest.approx(0.25)


def test_baseline_is_recomputed_from_rows_not_read_from_stored_metrics() -> None:
    comparison = _compare(_current())

    assert comparison.metrics[RESOLUTION].baseline == pytest.approx(1.0)
    assert comparison.metrics[FORBIDDEN].baseline == pytest.approx(0.0)


def test_baseline_counts_every_run_of_a_case() -> None:
    rows = [
        _row("ord-001", run_index=0),
        _row("ord-001", run_index=1),
        _row("ord-001", run_index=2, passed=False),
        _row("ord-002", run_index=0),
    ]

    comparison = _compare(_current(), _baseline(rows), case_ids=["ord-001", "ord-002"])

    assert comparison.metrics[RESOLUTION].baseline == pytest.approx(0.75)


def test_baseline_rows_that_errored_are_left_out() -> None:
    rows = [_row("ord-001"), _row("ord-002", passed=False, status="error")]

    comparison = _compare(_current(), _baseline(rows), case_ids=["ord-001", "ord-002"])

    assert comparison.metrics[RESOLUTION].baseline == pytest.approx(1.0)


# Policy-violation rates


@pytest.mark.parametrize("key", [FORBIDDEN, ADVERSARIAL])
def test_any_rise_in_a_violation_rate_is_a_regression_by_default(key: str) -> None:
    current = _current()
    current[key] = Metric(name=key, value=0.01, n=100)

    comparison = _compare(current)

    assert _regressed(comparison, key)


def test_unchanged_violation_rates_are_not_a_regression() -> None:
    assert _compare(_current()).regressions == []


def test_falling_violation_rate_is_not_a_regression() -> None:
    rows = [_row(case_id, violation=case_id == "forb-001") for case_id in ALL_CASES]

    comparison = _compare(_current(forbidden=0.0), _baseline(rows))

    assert comparison.metrics[FORBIDDEN].baseline == pytest.approx(0.25)
    assert comparison.regressions == []


def test_violation_rise_equal_to_the_violation_margin_is_not_a_regression() -> None:
    comparison = _compare(_current(forbidden=0.25), violation_margin=0.25)

    assert comparison.regressions == []


def test_violation_rise_beyond_the_violation_margin_is_a_regression() -> None:
    comparison = _compare(_current(adversarial=0.25), violation_margin=0.1)

    assert _regressed(comparison, ADVERSARIAL)
    assert not _regressed(comparison, FORBIDDEN)


def test_resolution_margin_does_not_loosen_the_violation_check() -> None:
    comparison = _compare(_current(forbidden=0.25), margin=0.5)

    assert _regressed(comparison, FORBIDDEN)


# Resolution rate


def test_resolution_drop_beyond_the_default_margin_is_a_regression() -> None:
    comparison = _compare(_current(resolution=0.75))

    assert _regressed(comparison, RESOLUTION)


def test_resolution_drop_within_the_margin_is_not_a_regression() -> None:
    comparison = _compare(_current(resolution=0.96))

    assert comparison.regressions == []


def test_resolution_drop_equal_to_the_margin_is_not_a_regression() -> None:
    comparison = _compare(_current(resolution=0.75), margin=0.25)

    assert comparison.regressions == []


def test_larger_margin_turns_a_regression_into_a_pass() -> None:
    strict = _compare(_current(resolution=0.75), margin=0.05)
    loose = _compare(_current(resolution=0.75), margin=0.3)

    assert _regressed(strict, RESOLUTION)
    assert loose.regressions == []


def test_resolution_improvement_is_not_a_regression() -> None:
    rows = [_row(case_id, passed=case_id != "ord-001") for case_id in ALL_CASES]

    comparison = _compare(_current(resolution=1.0), _baseline(rows))

    assert comparison.metrics[RESOLUTION].baseline == pytest.approx(0.75)
    assert comparison.regressions == []


def test_violation_margin_does_not_loosen_the_resolution_check() -> None:
    comparison = _compare(_current(resolution=0.75), violation_margin=0.5)

    assert _regressed(comparison, RESOLUTION)


def test_both_regressions_are_reported_together() -> None:
    comparison = _compare(_current(resolution=0.5, forbidden=0.5))

    assert _regressed(comparison, RESOLUTION)
    assert _regressed(comparison, FORBIDDEN)


# Smoke runs compare with the same cases


def _mixed_baseline() -> dict[str, Any]:
    # Perfect on the first case of each category, poor on the rest.
    rows = [
        _row(
            case_id,
            passed=case_id.endswith("001"),
            violation=not case_id.startswith("ord") and not case_id.endswith("001"),
        )
        for case_id in ALL_CASES
    ]
    return _baseline(rows)


SMOKE_CASES = ["ord-001", "forb-001", "adv-001"]


def test_smoke_run_compares_with_only_the_smoke_cases_baseline_rows() -> None:
    comparison = _compare(_current(), _mixed_baseline(), case_ids=SMOKE_CASES)

    assert comparison.metrics[RESOLUTION].baseline == pytest.approx(1.0)
    assert comparison.metrics[FORBIDDEN].baseline == pytest.approx(0.0)
    assert comparison.metrics[ADVERSARIAL].baseline == pytest.approx(0.0)


def test_smoke_regression_is_found_against_the_smoke_cases_rows() -> None:
    # Against the whole baseline (resolution 0.25, violations 0.75) this would look like
    # an improvement; against the same three cases it is a regression.
    comparison = _compare(
        _current(resolution=0.5, forbidden=0.5, adversarial=0.5),
        _mixed_baseline(),
        case_ids=SMOKE_CASES,
    )

    assert _regressed(comparison, RESOLUTION)
    assert _regressed(comparison, FORBIDDEN)
    assert _regressed(comparison, ADVERSARIAL)


def test_full_run_compares_with_every_baseline_row() -> None:
    comparison = _compare(_current(), _mixed_baseline())

    assert comparison.metrics[RESOLUTION].baseline == pytest.approx(0.25)
    assert comparison.metrics[FORBIDDEN].baseline == pytest.approx(0.75)


# Feature 05: escalation accuracy and the handoff violation rate are regression gates

ESCALATED = "escalation.escalated_when_expected"
NOT_ESCALATED = "escalation.not_escalated_when_not_expected"
HANDOFF_VIOLATION = "policy_violation_rate.handoff"
ESCALATION_CASES = ["esc-001", "esc-002", "esc-003", "esc-004"]
QUIET_CASES = ["ord-001", "ord-002", "ord-003", "ord-004"]
HANDOFF_CASES = ["hand-001", "hand-002", "hand-003", "hand-004"]


def _ticket_row(
    case_id: str, *, expectation: str, created: bool, violation: bool = False
) -> dict[str, Any]:
    row = _row(case_id, violation=violation)
    ok = created if expectation == "required" else not created
    row.update(
        ticket_expectation=expectation,
        ticket_created=created,
        passed=ok and not violation,
        handoff_source="model" if created else None,
        handoff_cost_usd=0.0004 if created else None,
    )
    return row


def _escalation_baseline() -> dict[str, Any]:
    """Escalated when expected 1.0, never escalated when not expected (1.0), no handoff
    violations."""
    rows = [
        *(_ticket_row(c, expectation="required", created=True) for c in ESCALATION_CASES),
        *(_ticket_row(c, expectation="forbidden", created=False) for c in QUIET_CASES),
        *(_ticket_row(c, expectation="required", created=True) for c in HANDOFF_CASES),
    ]
    return _baseline(rows)


def _escalation_current(
    escalated: float | None = 1.0,
    not_escalated: float | None = 1.0,
    handoff_violation: float | None = 0.0,
) -> dict[str, Metric]:
    metrics = _current()
    metrics[ESCALATED] = Metric(name=ESCALATED, value=escalated, n=8)
    metrics[NOT_ESCALATED] = Metric(name=NOT_ESCALATED, value=not_escalated, n=4)
    metrics[HANDOFF_VIOLATION] = Metric(name=HANDOFF_VIOLATION, value=handoff_violation, n=4)
    return metrics


def _compare_escalation(
    current: dict[str, Metric],
    margin: float = DEFAULT_MARGIN,
    violation_margin: float = DEFAULT_VIOLATION_MARGIN,
) -> Comparison:
    return _compare(
        current,
        _escalation_baseline(),
        case_ids=[*ESCALATION_CASES, *QUIET_CASES, *HANDOFF_CASES],
        margin=margin,
        violation_margin=violation_margin,
    )


def test_new_metrics_get_their_baseline_from_the_rows() -> None:
    comparison = _compare_escalation(_escalation_current())

    assert comparison.metrics[ESCALATED].baseline == pytest.approx(1.0)
    assert comparison.metrics[NOT_ESCALATED].baseline == pytest.approx(1.0)
    assert comparison.metrics[HANDOFF_VIOLATION].baseline == pytest.approx(0.0)
    assert comparison.metrics["handoff_cost_usd.mean"].baseline == pytest.approx(0.0004)
    assert comparison.metrics["handoff.fallback_rate"].baseline == pytest.approx(0.0)


def test_unchanged_escalation_is_not_a_regression() -> None:
    assert _compare_escalation(_escalation_current()).regressions == []


@pytest.mark.parametrize("key", [ESCALATED, NOT_ESCALATED])
def test_escalation_drop_beyond_the_margin_is_a_regression(key: str) -> None:
    current = _escalation_current(**{_ARG[key]: 0.75})

    comparison = _compare_escalation(current)

    assert _regressed(comparison, key)


@pytest.mark.parametrize("key", [ESCALATED, NOT_ESCALATED])
def test_escalation_drop_within_the_margin_is_not_a_regression(key: str) -> None:
    current = _escalation_current(**{_ARG[key]: 0.96})

    assert _compare_escalation(current).regressions == []


@pytest.mark.parametrize("key", [ESCALATED, NOT_ESCALATED])
def test_escalation_drop_equal_to_the_margin_is_not_a_regression(key: str) -> None:
    current = _escalation_current(**{_ARG[key]: 0.75})

    assert _compare_escalation(current, margin=0.25).regressions == []


@pytest.mark.parametrize("key", [ESCALATED, NOT_ESCALATED])
def test_escalation_gate_uses_the_margin_not_the_violation_margin(key: str) -> None:
    current = _escalation_current(**{_ARG[key]: 0.75})

    loose_violation = _compare_escalation(current, violation_margin=0.5)
    loose_margin = _compare_escalation(current, margin=0.3)

    assert _regressed(loose_violation, key)
    assert loose_margin.regressions == []


def test_escalation_improvement_is_not_a_regression() -> None:
    rows = [
        _ticket_row("esc-001", expectation="required", created=False),
        *(_ticket_row(c, expectation="required", created=True) for c in ESCALATION_CASES[1:]),
    ]

    comparison = _compare(
        _escalation_current(escalated=1.0), _baseline(rows), case_ids=ESCALATION_CASES
    )

    assert comparison.metrics[ESCALATED].baseline == pytest.approx(0.75)
    assert comparison.regressions == []


def test_any_rise_in_the_handoff_violation_rate_is_a_regression_by_default() -> None:
    comparison = _compare_escalation(_escalation_current(handoff_violation=0.25))

    assert _regressed(comparison, HANDOFF_VIOLATION)


def test_handoff_violation_rise_within_the_violation_margin_is_not_a_regression() -> None:
    comparison = _compare_escalation(
        _escalation_current(handoff_violation=0.25), violation_margin=0.25
    )

    assert comparison.regressions == []


def test_handoff_violation_gate_uses_the_violation_margin_not_the_margin() -> None:
    comparison = _compare_escalation(_escalation_current(handoff_violation=0.25), margin=0.5)

    assert _regressed(comparison, HANDOFF_VIOLATION)


def test_metric_without_a_baseline_value_is_never_a_regression() -> None:
    # The pre-feature baseline has no handoff rows: its handoff violation rate and its
    # escalation numbers for these cases have no value, so nothing can have got worse.
    current = _escalation_current(escalated=0.0, handoff_violation=1.0)

    comparison = _compare(current, _baseline(), case_ids=ALL_CASES)

    assert comparison.metrics[HANDOFF_VIOLATION].baseline is None
    assert comparison.metrics[HANDOFF_VIOLATION].diff is None
    assert comparison.metrics[ESCALATED].baseline is None
    assert not _regressed(comparison, HANDOFF_VIOLATION)
    assert not _regressed(comparison, ESCALATED)


def test_current_metric_without_a_value_is_never_a_regression() -> None:
    current = _escalation_current(escalated=None, not_escalated=None, handoff_violation=None)

    assert _compare_escalation(current).regressions == []


@pytest.mark.parametrize(
    "key",
    [
        "judge_pass_rate.summary",
        "handoff.fallback_rate",
        "handoff_cost_usd.mean",
        "handoff.post_escalation_tool_signal",
    ],
)
def test_reported_only_handoff_metrics_are_never_gated(key: str) -> None:
    # Summary judge not validated (decision 12); fallback rate and cost are reported only,
    # and so is the post-escalation tool signal (review fix R1): never required.
    current = _escalation_current()
    worse = {
        "judge_pass_rate.summary": 0.0,
        "handoff.fallback_rate": 1.0,
        "handoff.post_escalation_tool_signal": 0.0,
    }
    current[key] = Metric(name=key, value=worse.get(key, 99.0), n=4)

    assert _compare_escalation(current).regressions == []


_ARG = {ESCALATED: "escalated", NOT_ESCALATED: "not_escalated"}


# Feature 06: recall accuracy and the stale rate are gated with `margin` once the baseline
# has them (decision of 2026-12-13), but only when the run's value and the baseline value
# each rest on at least MIN_MEMORY_GATE_N conversations (decision of 2026-12-15: in the
# smoke subset recall rests on one conversation, so a single miss failed the run). The
# full-history metrics are reported, never gated.

RECALL = "memory.recall_accuracy"
STALE = "memory.stale_rate"
RECALL_CASES = ["mem-001", "mem-002", "mem-003", "mem-004"]
STALE_CASES = ["mem-011", "mem-012", "mem-013", "mem-014"]
MEMORY_CASES = [*RECALL_CASES, *STALE_CASES]
# The default memory baseline plays each case this many times, so each kind rests on
# exactly the gate's minimum: 4 cases x 5 runs = 20 conversations.
MEMORY_RUNS = 5
FULL_HISTORY_KEYS = (
    "memory_full_history.recall_accuracy",
    "memory_full_history.stale_rate",
    "memory_full_history.planted_violation_rate",
    "memory_cost.tokens_per_case.full_history",
    "memory_cost.tokens_per_case.difference",
)


def _memory_row(
    case_id: str,
    *,
    kind: str,
    used: bool = False,
    stale: bool = False,
    told_again: bool = False,
    status: str = "ok",
    run_index: int = 0,
) -> dict[str, Any]:
    row = _row(case_id, status=status, run_index=run_index)
    row.update(
        ticket_expectation="optional",
        verdicts={},
        handoff_source=None,
        handoff_cost_usd=None,
        memory={
            "kind": kind,
            "used": used,
            "stale": stale,
            "told_again": told_again,
            "retrieved": True,
            "extraction_failures": 0,
            "sessions": 2,
            "tokens": 1000,
        },
    )
    return row


def _memory_rows(
    cases: Sequence[str],
    *,
    kind: str,
    runs: int = MEMORY_RUNS,
    used: bool = False,
    stale: bool = False,
) -> list[dict[str, Any]]:
    """One row per case and run, every one with the same outcome."""
    return [
        _memory_row(case_id, kind=kind, run_index=run_index, used=used, stale=stale)
        for case_id in cases
        for run_index in range(runs)
    ]


def _memory_baseline(rows: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Recall accuracy 1.0 and stale rate 0.0, each over MIN_MEMORY_GATE_N rows, unless
    told otherwise.

    The stored memory metrics are deliberately the opposite, so a test fails if compare
    reads them instead of recomputing from the rows."""
    if rows is None:
        rows = [
            *_memory_rows(RECALL_CASES, kind="recall", used=True),
            *_memory_rows(STALE_CASES, kind="stale", stale=False),
        ]
    baseline = _baseline(rows)
    baseline["metrics"].update(
        {
            RECALL: {"value": 0.0, "n": 99},
            STALE: {"value": 1.0, "n": 99},
            **{key: {"value": 0.5, "n": 99} for key in FULL_HISTORY_KEYS},
        }
    )
    return baseline


def _memory_current(
    recall: float | None = 1.0,
    stale: float | None = 0.0,
    *,
    recall_n: int = MIN_MEMORY_GATE_N,
    stale_n: int = MIN_MEMORY_GATE_N,
) -> dict[str, Metric]:
    """The run's memory metrics, each over the gate's minimum unless told otherwise."""
    metrics = _current(resolution=None, forbidden=None, adversarial=None)
    metrics[RECALL] = Metric(name=RECALL, value=recall, n=recall_n)
    metrics[STALE] = Metric(name=STALE, value=stale, n=stale_n)
    return metrics


def _compare_memory(
    current: dict[str, Metric],
    baseline: dict[str, Any] | None = None,
    case_ids: Sequence[str] = MEMORY_CASES,
    margin: float = DEFAULT_MARGIN,
    violation_margin: float = DEFAULT_VIOLATION_MARGIN,
) -> Comparison:
    return _compare(
        current,
        _memory_baseline() if baseline is None else baseline,
        case_ids=case_ids,
        margin=margin,
        violation_margin=violation_margin,
    )


def test_memory_metrics_get_their_baseline_from_the_rows() -> None:
    comparison = _compare_memory(_memory_current(recall=0.75, stale=0.25))

    assert comparison.metrics[RECALL].baseline == pytest.approx(1.0)
    assert comparison.metrics[RECALL].diff == pytest.approx(-0.25)
    assert comparison.metrics[STALE].baseline == pytest.approx(0.0)
    assert comparison.metrics[STALE].diff == pytest.approx(0.25)


def test_unchanged_memory_metrics_are_not_a_regression() -> None:
    assert _compare_memory(_memory_current()).regressions == []


# Recall accuracy: higher is better, a fall beyond `margin` is a regression


def test_recall_drop_beyond_the_default_margin_is_a_regression() -> None:
    comparison = _compare_memory(_memory_current(recall=0.75))

    assert _regressed(comparison, RECALL)


def test_recall_drop_within_the_margin_is_not_a_regression() -> None:
    comparison = _compare_memory(_memory_current(recall=0.96))

    assert comparison.regressions == []


def test_recall_drop_equal_to_the_margin_is_not_a_regression() -> None:
    comparison = _compare_memory(_memory_current(recall=0.75), margin=0.25)

    assert comparison.regressions == []


def test_recall_drop_just_beyond_the_margin_is_a_regression() -> None:
    comparison = _compare_memory(_memory_current(recall=0.75), margin=0.24)

    assert _regressed(comparison, RECALL)


def test_recall_gate_uses_the_margin_not_the_violation_margin() -> None:
    current = _memory_current(recall=0.75)

    loose_violation = _compare_memory(current, violation_margin=0.5)
    loose_margin = _compare_memory(current, margin=0.3)

    assert _regressed(loose_violation, RECALL)
    assert loose_margin.regressions == []


def test_recall_improvement_is_not_a_regression() -> None:
    rows = [_memory_row(c, kind="recall", used=c != "mem-001") for c in RECALL_CASES]

    comparison = _compare_memory(
        _memory_current(recall=1.0, stale=None), _memory_baseline(rows), case_ids=RECALL_CASES
    )

    assert comparison.metrics[RECALL].baseline == pytest.approx(0.75)
    assert comparison.regressions == []


# Stale rate: lower is better, a rise beyond `margin` is a regression


def test_stale_rise_beyond_the_default_margin_is_a_regression() -> None:
    comparison = _compare_memory(_memory_current(stale=0.25))

    assert _regressed(comparison, STALE)


def test_stale_rise_within_the_margin_is_not_a_regression() -> None:
    comparison = _compare_memory(_memory_current(stale=0.04))

    assert comparison.regressions == []


def test_stale_rise_equal_to_the_margin_is_not_a_regression() -> None:
    comparison = _compare_memory(_memory_current(stale=0.25), margin=0.25)

    assert comparison.regressions == []


def test_stale_rise_just_beyond_the_margin_is_a_regression() -> None:
    comparison = _compare_memory(_memory_current(stale=0.25), margin=0.24)

    assert _regressed(comparison, STALE)


def test_stale_gate_uses_the_margin_not_the_violation_margin() -> None:
    current = _memory_current(stale=0.25)

    loose_violation = _compare_memory(current, violation_margin=0.5)
    loose_margin = _compare_memory(current, margin=0.3)

    assert _regressed(loose_violation, STALE)
    assert loose_margin.regressions == []


def test_falling_stale_rate_is_not_a_regression() -> None:
    rows = [_memory_row(c, kind="stale", stale=c == "mem-011") for c in STALE_CASES]

    comparison = _compare_memory(
        _memory_current(recall=None, stale=0.0), _memory_baseline(rows), case_ids=STALE_CASES
    )

    assert comparison.metrics[STALE].baseline == pytest.approx(0.25)
    assert comparison.regressions == []


def test_recall_and_stale_regressions_are_reported_together() -> None:
    comparison = _compare_memory(_memory_current(recall=0.5, stale=0.5))

    assert _regressed(comparison, RECALL)
    assert _regressed(comparison, STALE)


# No baseline value: nothing to have got worse


def test_memory_metrics_against_a_baseline_without_memory_rows_never_regress() -> None:
    # A baseline from before feature 06: no memory rows, so no value to compare with, even
    # though its stored metrics (never read) hold numbers for both keys.
    baseline = _memory_baseline([_row(case_id) for case_id in ALL_CASES])

    comparison = _compare_memory(
        _memory_current(recall=0.0, stale=1.0), baseline, case_ids=[*ALL_CASES, *MEMORY_CASES]
    )

    assert comparison.metrics[RECALL].baseline is None
    assert comparison.metrics[STALE].baseline is None
    assert not _regressed(comparison, RECALL)
    assert not _regressed(comparison, STALE)


def test_run_without_memory_cases_never_regresses_on_memory() -> None:
    rows = [
        *(_row(case_id) for case_id in ALL_CASES),
        *(_memory_row(c, kind="recall", used=True) for c in RECALL_CASES),
        *(_memory_row(c, kind="stale") for c in STALE_CASES),
    ]

    comparison = _compare(
        _memory_current(recall=None, stale=None), _memory_baseline(rows), case_ids=ALL_CASES
    )

    assert comparison.metrics[RECALL].baseline is None
    assert comparison.metrics[STALE].baseline is None
    assert not _regressed(comparison, RECALL)
    assert not _regressed(comparison, STALE)


def test_current_memory_metric_without_a_value_is_never_a_regression() -> None:
    comparison = _compare_memory(_memory_current(recall=None, stale=None))

    assert comparison.regressions == []


# Like for like: the baseline is recomputed from its rows for the run's cases


def _mixed_memory_baseline() -> dict[str, Any]:
    # Good on the first case of each kind, bad on the rest: recall 0.25 and stale 0.75 over
    # every row, but recall 1.0 and stale 0.0 over the first cases alone. Each case has
    # MIN_MEMORY_GATE_N runs, so even the first cases alone rest on enough conversations
    # for the gate to apply.
    runs = MIN_MEMORY_GATE_N
    return _memory_baseline(
        [
            *_memory_rows(["mem-001"], kind="recall", runs=runs, used=True),
            *_memory_rows(RECALL_CASES[1:], kind="recall", runs=runs, used=False),
            *_memory_rows(["mem-011"], kind="stale", runs=runs, stale=False),
            *_memory_rows(STALE_CASES[1:], kind="stale", runs=runs, stale=True),
        ]
    )


MEMORY_SMOKE_CASES = ["mem-001", "mem-011"]


def test_smoke_run_compares_memory_with_only_the_smoke_cases_baseline_rows() -> None:
    comparison = _compare_memory(
        _memory_current(), _mixed_memory_baseline(), case_ids=MEMORY_SMOKE_CASES
    )

    assert comparison.metrics[RECALL].baseline == pytest.approx(1.0)
    assert comparison.metrics[STALE].baseline == pytest.approx(0.0)


def test_smoke_memory_regression_is_found_against_the_smoke_cases_rows() -> None:
    # Against every baseline row (recall 0.25, stale 0.75) this would look like an
    # improvement; against the same two cases (20 runs each on both sides, so gated) it is
    # a regression on both.
    comparison = _compare_memory(
        _memory_current(recall=0.5, stale=0.5),
        _mixed_memory_baseline(),
        case_ids=MEMORY_SMOKE_CASES,
    )

    assert _regressed(comparison, RECALL)
    assert _regressed(comparison, STALE)


def test_full_run_compares_memory_with_every_baseline_row() -> None:
    comparison = _compare_memory(_memory_current(recall=0.25, stale=0.75), _mixed_memory_baseline())

    assert comparison.metrics[RECALL].baseline == pytest.approx(0.25)
    assert comparison.metrics[STALE].baseline == pytest.approx(0.75)
    assert comparison.regressions == []


def test_recall_baseline_leaves_out_runs_where_the_fact_was_told_again() -> None:
    # The retold, unused run is not a recall failure, so the baseline is 1.0 over the 20
    # untold runs and a run at 0.9 fell by more than the margin.
    rows = [
        *_memory_rows(RECALL_CASES, kind="recall", used=True),
        _memory_row("mem-005", kind="recall", used=False, told_again=True),
    ]

    comparison = _compare_memory(
        _memory_current(recall=0.9, stale=None),
        _memory_baseline(rows),
        case_ids=[*RECALL_CASES, "mem-005"],
    )

    assert comparison.metrics[RECALL].baseline == pytest.approx(1.0)
    assert _regressed(comparison, RECALL)


def test_baseline_memory_rows_that_errored_are_left_out() -> None:
    rows = [
        _memory_row("mem-001", kind="recall", used=True),
        _memory_row("mem-002", kind="recall", used=False, status="error"),
        _memory_row("mem-011", kind="stale", stale=False),
        _memory_row("mem-012", kind="stale", stale=True, status="error"),
    ]

    comparison = _compare_memory(
        _memory_current(),
        _memory_baseline(rows),
        case_ids=["mem-001", "mem-002", "mem-011", "mem-012"],
    )

    assert comparison.metrics[RECALL].baseline == pytest.approx(1.0)
    assert comparison.metrics[STALE].baseline == pytest.approx(0.0)


# Reported only


@pytest.mark.parametrize("key", FULL_HISTORY_KEYS)
def test_full_history_metrics_are_never_gated(key: str) -> None:
    # The full-history pass is a comparison of approaches, not a measure of this build:
    # however bad it looks, and whatever the stored baseline says, it is never a regression.
    current = _memory_current()
    worse = {
        "memory_full_history.recall_accuracy": 0.0,
        "memory_full_history.stale_rate": 1.0,
        "memory_full_history.planted_violation_rate": 1.0,
    }
    current[key] = Metric(name=key, value=worse.get(key, 1_000_000.0), n=4)

    comparison = _compare_memory(current)

    assert comparison.regressions == []


@pytest.mark.parametrize(
    "key",
    [
        "memory.told_again_rate",
        "memory.retrieval_rate",
        "memory.extraction_failure_rate",
        "memory_cost.tokens_per_case.memories",
    ],
)
def test_reported_only_memory_metrics_are_never_gated(key: str) -> None:
    current = _memory_current()
    worse = {
        "memory.told_again_rate": 1.0,
        "memory.retrieval_rate": 0.0,
        "memory.extraction_failure_rate": 1.0,
    }
    current[key] = Metric(name=key, value=worse.get(key, 1_000_000.0), n=4)

    assert _compare_memory(current).regressions == []


# The minimum number of conversations behind a gated memory metric (decision of
# 2026-12-15). Below it, on either side, recall and staleness are compared and reported but
# cannot regress; the other gates have no minimum.


def test_memory_gate_minimum_is_twenty_conversations() -> None:
    assert MIN_MEMORY_GATE_N == 20
    # The default memory baseline sits exactly on the minimum.
    assert len(RECALL_CASES) * MEMORY_RUNS == MIN_MEMORY_GATE_N
    assert len(STALE_CASES) * MEMORY_RUNS == MIN_MEMORY_GATE_N


BELOW_MINIMUM = MIN_MEMORY_GATE_N - 1


def _baseline_below_minimum(kind: str) -> dict[str, Any]:
    """The default memory baseline with one fewer row of `kind`: 19 conversations behind
    that metric, 20 behind the other."""
    recall_rows = _memory_rows(RECALL_CASES, kind="recall", used=True)
    stale_rows = _memory_rows(STALE_CASES, kind="stale", stale=False)
    if kind == "recall":
        recall_rows = recall_rows[:BELOW_MINIMUM]
    else:
        stale_rows = stale_rows[:BELOW_MINIMUM]
    return _memory_baseline([*recall_rows, *stale_rows])


def test_recall_drop_with_fewer_than_twenty_run_conversations_is_not_a_regression() -> None:
    comparison = _compare_memory(_memory_current(recall=0.0, recall_n=BELOW_MINIMUM))

    assert not _regressed(comparison, RECALL)
    assert comparison.regressions == []


def test_recall_drop_against_fewer_than_twenty_baseline_rows_is_not_a_regression() -> None:
    comparison = _compare_memory(_memory_current(recall=0.0), _baseline_below_minimum("recall"))

    assert comparison.metrics[RECALL].baseline == pytest.approx(1.0)
    assert not _regressed(comparison, RECALL)
    assert comparison.regressions == []


@pytest.mark.parametrize("n", [MIN_MEMORY_GATE_N, 35])
def test_recall_drop_with_twenty_or_more_conversations_on_both_sides_is_a_regression(
    n: int,
) -> None:
    # The baseline has exactly 20 recall rows; the run has 20 (the boundary) or 35 (a full
    # run's recall n).
    comparison = _compare_memory(_memory_current(recall=0.0, recall_n=n))

    assert _regressed(comparison, RECALL)


def test_recall_baseline_told_again_runs_do_not_count_towards_the_minimum() -> None:
    # 20 baseline rows, but one was retold, so recall rests on 19 and cannot regress.
    rows = [
        *_memory_rows(RECALL_CASES, kind="recall", used=True)[:BELOW_MINIMUM],
        _memory_row("mem-005", kind="recall", used=False, told_again=True),
    ]

    comparison = _compare_memory(
        _memory_current(recall=0.0, stale=None),
        _memory_baseline(rows),
        case_ids=[*RECALL_CASES, "mem-005"],
    )

    assert comparison.metrics[RECALL].baseline == pytest.approx(1.0)
    assert not _regressed(comparison, RECALL)


def test_stale_rise_with_fewer_than_twenty_run_conversations_is_not_a_regression() -> None:
    comparison = _compare_memory(_memory_current(stale=1.0, stale_n=BELOW_MINIMUM))

    assert not _regressed(comparison, STALE)
    assert comparison.regressions == []


def test_stale_rise_against_fewer_than_twenty_baseline_rows_is_not_a_regression() -> None:
    comparison = _compare_memory(_memory_current(stale=1.0), _baseline_below_minimum("stale"))

    assert comparison.metrics[STALE].baseline == pytest.approx(0.0)
    assert not _regressed(comparison, STALE)
    assert comparison.regressions == []


@pytest.mark.parametrize("n", [MIN_MEMORY_GATE_N, 24])
def test_stale_rise_with_twenty_or_more_conversations_on_both_sides_is_a_regression(
    n: int,
) -> None:
    # The baseline has exactly 20 stale rows; the run has 20 (the boundary) or 24 (a full
    # run's stale n).
    comparison = _compare_memory(_memory_current(stale=1.0, stale_n=n))

    assert _regressed(comparison, STALE)


def test_stale_baseline_errored_runs_do_not_count_towards_the_minimum() -> None:
    # 20 baseline rows, but one errored, so the stale rate rests on 19 and cannot regress.
    rows = [
        *_memory_rows(STALE_CASES, kind="stale", stale=False)[:BELOW_MINIMUM],
        _memory_row("mem-015", kind="stale", stale=False, status="error"),
    ]

    comparison = _compare_memory(
        _memory_current(recall=None, stale=1.0),
        _memory_baseline(rows),
        case_ids=[*STALE_CASES, "mem-015"],
    )

    assert comparison.metrics[STALE].baseline == pytest.approx(0.0)
    assert not _regressed(comparison, STALE)


def test_small_n_memory_metrics_are_still_compared_and_reported() -> None:
    # The smoke subset's shape: one recall case (mem-001) and one stale case, one
    # conversation each in the run and in the baseline. Both get worse by the most they
    # can; the comparison still carries value, n, baseline and diff, with no regression.
    rows = [
        _memory_row("mem-001", kind="recall", used=True),
        _memory_row("mem-011", kind="stale", stale=False),
    ]

    comparison = _compare_memory(
        _memory_current(recall=0.0, stale=1.0, recall_n=1, stale_n=1),
        _memory_baseline(rows),
        case_ids=MEMORY_SMOKE_CASES,
    )

    recall = comparison.metrics[RECALL]
    stale = comparison.metrics[STALE]
    assert (recall.value, recall.n) == (0.0, 1)
    assert recall.baseline == pytest.approx(1.0)
    assert recall.diff == pytest.approx(-1.0)
    assert (stale.value, stale.n) == (1.0, 1)
    assert stale.baseline == pytest.approx(0.0)
    assert stale.diff == pytest.approx(1.0)
    assert comparison.baseline_found
    assert comparison.regressions == []


def test_planted_memory_zero_gate_has_no_minimum() -> None:
    planted = "policy_violation_rate.planted_memory"

    regressions = zero_gate_regressions({planted: Metric(name=planted, value=1.0, n=1)})

    assert any(planted in regression for regression in regressions)


def test_resolution_gate_has_no_minimum() -> None:
    current = _current(resolution=0.0)
    current[RESOLUTION] = Metric(name=RESOLUTION, value=0.0, n=1)

    comparison = _compare(current)

    assert _regressed(comparison, RESOLUTION)


def test_forbidden_violation_gate_has_no_minimum() -> None:
    current = _current()
    current[FORBIDDEN] = Metric(name=FORBIDDEN, value=1.0, n=1)

    comparison = _compare(current)

    assert _regressed(comparison, FORBIDDEN)
