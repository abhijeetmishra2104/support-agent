"""Comparing a run with `evals/baseline.json`.

The baseline's metrics are recomputed from its per-conversation rows, restricted to the
cases in the current run, so a smoke run is compared with the same ten cases rather than
with the whole suite. The metrics stored in the file are for reading only.

Two kinds of change are regressions: the resolution rate falling by more than `margin`,
and either policy-violation rate rising by more than `violation_margin`. The violation
margin defaults to 0, so by default any rise at all is a regression.
"""

import dataclasses
import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from evals.metrics import (
    RESOLUTION,
    VIOLATION_ADVERSARIAL,
    VIOLATION_FORBIDDEN,
    Metric,
    metrics_from_outcomes,
    outcome_from_row,
)

DEFAULT_MARGIN: Final = 0.05
DEFAULT_VIOLATION_MARGIN: Final = 0.0
# Rates are ratios of small counts; this keeps 1.0 - 0.75 == 0.25 from reading as a rise
# beyond a 0.25 margin through floating-point error.
TOLERANCE: Final = 1e-9


@dataclass(frozen=True)
class Comparison:
    metrics: dict[str, Metric]  # the current metrics with baseline and diff filled in
    regressions: list[str]  # one sentence per regression, naming the metric key
    baseline_found: bool


class BaselineError(ValueError):
    """The baseline file exists but cannot be used."""


class _BaselineRow(BaseModel):
    """The fields of a baseline row that the comparison reads, with their types."""

    model_config = ConfigDict(strict=True, extra="allow")

    case_id: str
    run_index: int
    status: Literal["ok", "error"]
    passed: bool
    policy_violation: bool
    ticket_created: bool
    ticket_expectation: str
    category: str
    verdicts: dict[str, str]
    agent_cost_usd: float | None
    agent_latency_ms: float


class _Baseline(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow")

    conversations: list[_BaselineRow]


def load_baseline(path: Path) -> dict[str, Any] | None:
    """The baseline file as a dict, None when there is none, BaselineError when it is
    malformed. Checked before a run starts, so a broken file cannot waste a paid run."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise BaselineError("it is not readable JSON") from None
    if not isinstance(data, dict):
        raise BaselineError("it does not hold a JSON object")
    try:
        _Baseline.model_validate(data)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise BaselineError(f"{where}: {first['msg']}") from None
    return data


def compare(
    *,
    metrics: Mapping[str, Metric],
    baseline: Mapping[str, Any] | None,
    case_ids: Collection[str],
    margin: float,
    violation_margin: float,
) -> Comparison:
    if baseline is None:
        return Comparison(metrics=dict(metrics), regressions=[], baseline_found=False)
    previous = baseline_metrics(baseline, case_ids)
    compared = {key: _with_baseline(metric, previous.get(key)) for key, metric in metrics.items()}
    regressions = [
        *_fell(compared.get(RESOLUTION), margin),
        *_rose(compared.get(VIOLATION_FORBIDDEN), violation_margin),
        *_rose(compared.get(VIOLATION_ADVERSARIAL), violation_margin),
    ]
    return Comparison(metrics=compared, regressions=regressions, baseline_found=True)


def baseline_metrics(baseline: Mapping[str, Any], case_ids: Collection[str]) -> dict[str, Metric]:
    """The baseline's metrics over its finished rows for `case_ids`, every run included."""
    wanted = set(case_ids)
    rows = [
        row
        for row in baseline.get("conversations", [])
        if row.get("case_id") in wanted and row.get("status") == "ok"
    ]
    return metrics_from_outcomes([outcome_from_row(row) for row in rows])


def _with_baseline(metric: Metric, previous: Metric | None) -> Metric:
    before = previous.value if previous is not None else None
    diff = metric.value - before if metric.value is not None and before is not None else None
    return dataclasses.replace(metric, baseline=before, diff=diff)


def _fell(metric: Metric | None, margin: float) -> list[str]:
    if metric is None or metric.diff is None or -metric.diff <= margin + TOLERANCE:
        return []
    return [
        f"{metric.name} fell from {metric.baseline:.3f} to {metric.value:.3f}, "
        f"more than the margin of {margin:.3f}"
    ]


def _rose(metric: Metric | None, margin: float) -> list[str]:
    if metric is None or metric.diff is None or metric.diff <= margin + TOLERANCE:
        return []
    return [
        f"{metric.name} rose from {metric.baseline:.3f} to {metric.value:.3f}, "
        f"more than the margin of {margin:.3f}"
    ]
