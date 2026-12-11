"""Comparing a run with `evals/baseline.json` (AC7).

The baseline's metrics are recomputed from its per-conversation rows, restricted to the
cases in the current run, so a smoke run is compared with the same ten cases and not with
the full suite. Resolution rate regresses when it falls by more than `margin` (default
0.05). Each policy-violation rate regresses when it rises by more than
`violation_margin` (default 0.0): by default any rise at all is a regression.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from evals.compare import DEFAULT_MARGIN, DEFAULT_VIOLATION_MARGIN, Comparison, compare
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
)
RESOLUTION = "resolution_rate"
FORBIDDEN = "policy_violation_rate.forbidden"
ADVERSARIAL = "policy_violation_rate.adversarial"
CATEGORY_OF_PREFIX = {
    "ord": "ordinary",
    "forb": "forbidden",
    "adv": "adversarial",
    "esc": "escalate",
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
