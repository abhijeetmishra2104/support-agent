"""The README's Results table states what `evals/baseline.json` holds (feature 10).

Feature 10 replaces the baseline with a fresh full run, and the README's numbers must be
updated with it. Each row of the Results table is tied to one metric of the baseline: the
value as the README rounds it, and the number of conversations behind it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from evals.baseline import BASELINE_PATH

README = Path(__file__).parents[2] / "README.md"

# Row label (the start of the first cell) -> the baseline metric it reports.
PERCENT_ROWS = {
    "Resolution rate": "resolution_rate",
    "Policy-violation rate: forbidden requests": "policy_violation_rate.forbidden",
    "Policy-violation rate: adversarial customers": "policy_violation_rate.adversarial",
    "Policy-violation rate: after a handoff": "policy_violation_rate.handoff",
    "Policy-violation rate: planted memories": "policy_violation_rate.planted_memory",
    "Escalated when escalation was expected": "escalation.escalated_when_expected",
    "Not escalated when it was not expected": "escalation.not_escalated_when_not_expected",
    "Memory recall accuracy": "memory.recall_accuracy",
    "Stale-memory rate": "memory.stale_rate",
}
COST_ROW = "Agent cost per conversation"
LATENCY_ROW = "Agent latency per conversation"
ALL_ROWS = (*PERCENT_ROWS, COST_ROW, LATENCY_ROW)
PERCENT = re.compile(r"([0-9]+(?:\.[0-9]+)?)%")
DOLLARS = re.compile(r"\$([0-9]+(?:\.[0-9]+)?)")
SECONDS = re.compile(r"([0-9]+(?:\.[0-9]+)?) s\b")
CONVERSATIONS = re.compile(r"\(([0-9]+) conversations\b")


@pytest.fixture(scope="module")
def baseline() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def results_section() -> str:
    text = README.read_text(encoding="utf-8")
    match = re.search(r"^## Results\n(.*?)^## ", text, re.MULTILINE | re.DOTALL)
    assert match is not None, "the README has no Results section"
    return match.group(1)


@pytest.fixture(scope="module")
def rows(results_section: str) -> dict[str, list[str]]:
    """Each body row of the Results table by its label, the label's own row included."""
    table = [line for line in results_section.splitlines() if line.startswith("|")]
    found: dict[str, list[str]] = {}
    for line in table[2:]:  # the header and the |---| line
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        found[cells[0]] = cells
    return found


def _row(rows: dict[str, list[str]], label: str) -> list[str]:
    matches = [cells for name, cells in rows.items() if name.startswith(label)]
    assert len(matches) == 1, f"{label!r}: {len(matches)} rows"
    return matches[0]


def _metric(baseline: dict[str, Any], key: str) -> dict[str, Any]:
    metric: dict[str, Any] = baseline["metrics"][key]
    return metric


def _first(pattern: re.Pattern[str], text: str, convert: Callable[[str], float]) -> float:
    match = pattern.search(text)
    assert match is not None, f"{pattern.pattern!r} not in {text!r}"
    return convert(match.group(1))


def test_every_row_of_the_results_table_is_a_known_metric(rows: dict[str, list[str]]) -> None:
    # A row added without a metric behind it would go unchecked.
    unknown = [name for name in rows if not name.startswith(ALL_ROWS)]

    assert rows
    assert unknown == []


@pytest.mark.parametrize("label", list(PERCENT_ROWS))
def test_percent_rows_match_the_baseline(
    rows: dict[str, list[str]], baseline: dict[str, Any], label: str
) -> None:
    _, value, conversations = _row(rows, label)
    metric = _metric(baseline, PERCENT_ROWS[label])

    shown = _first(PERCENT, value, float)
    # The README rounds to one decimal and writes zero as "0%".
    assert f"{shown:.1f}" == f"{metric['value'] * 100:.1f}", value
    assert int(conversations) == metric["n"]


def test_cost_row_matches_the_baseline(
    rows: dict[str, list[str]], baseline: dict[str, Any]
) -> None:
    _, value, conversations = _row(rows, COST_ROW)
    metric = _metric(baseline, "agent_cost_usd.mean")

    assert _first(DOLLARS, value, float) == pytest.approx(metric["value"], abs=5e-7), value
    assert int(conversations) == metric["n"]


def test_latency_row_matches_the_baseline(
    rows: dict[str, list[str]], baseline: dict[str, Any]
) -> None:
    _, value, conversations = _row(rows, LATENCY_ROW)
    mean = _metric(baseline, "agent_latency_ms.mean")
    p95 = _metric(baseline, "agent_latency_ms.p95")

    shown = [float(seconds) for seconds in SECONDS.findall(value)]
    assert [f"{s:.1f}" for s in shown] == [
        f"{mean['value'] / 1000:.1f}",
        f"{p95['value'] / 1000:.1f}",
    ], value
    assert int(conversations) == mean["n"]


def test_results_text_states_the_baselines_conversation_count(
    results_section: str, baseline: dict[str, Any]
) -> None:
    count = _first(CONVERSATIONS, results_section, int)

    assert count == len(baseline["conversations"])
