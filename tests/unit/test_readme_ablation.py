"""The README's "Which change helped" table states what `evals/ablations/memory-prompt.json`
holds (feature 11).

Under "## Before and after", a "### Which change helped" subsection shows the ablation as a
table with a column per condition, in the order Before memory, Shorter prompt only, Final,
and a row per metric. Each cell is the condition's figure as `python -m evals.ablation`
prints it: a percentage with one decimal, and the per-run range "(min to max)" when shown.
When the JSON has a same-hardware "reference", the subsection also shows it as a one-row
table (a column per metric) after the main table, with figures checked the same way.

The subsection names each results folder by its timestamp, so a reader can find the runs.
Only the README and the committed JSON are read, so the check runs without the git-ignored
results folders.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import evals.ablation as ablation

REPO_ROOT = Path(__file__).parents[2]
README = REPO_ROOT / "README.md"
ABLATION = REPO_ROOT / "evals" / "ablations" / "memory-prompt.json"

CONDITION_NAMES = ("Before memory", "Shorter prompt only", "Final")
# The runs the plan names for each condition, and the same-hardware reference.
RESULTS_DIRS = ("20261212T183749Z", "20261222T194249Z", "20261214T111055Z")
REFERENCE_DIR = "20261222T175620Z"
PERCENT = re.compile(r"([0-9]+(?:\.[0-9]+)?)%")
RANGE = re.compile(r"\(([0-9]+(?:\.[0-9]+)?) to ([0-9]+(?:\.[0-9]+)?)\)")


@pytest.fixture(scope="module")
def ablation_data() -> dict[str, Any]:
    assert ABLATION.is_file(), f"{ABLATION.relative_to(REPO_ROOT)} is not committed"
    data: dict[str, Any] = json.loads(ABLATION.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def section() -> str:
    text = README.read_text(encoding="utf-8")
    before_after = re.search(r"^## Before and after\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert before_after is not None, "the README has no Before and after section"
    match = re.search(
        r"^#{3,4} Which change helped[^\n]*\n(.*?)(?=^#|\Z)", before_after.group(1), re.M | re.S
    )
    assert match is not None, "Before and after has no Which change helped subsection"
    return match.group(1)


def _tables(text: str) -> list[list[list[str]]]:
    """Each markdown table in `text`, in order, as rows of cells (header included, the
    |---| line left out)."""
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for raw in [*text.splitlines(), ""]:
        line = raw.strip()
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if not all(set(cell) <= set("-: ") for cell in cells):
                current.append(cells)
        elif current:
            tables.append(current)
            current = []
    return tables


@pytest.fixture(scope="module")
def tables(section: str) -> list[list[list[str]]]:
    found = _tables(section)
    assert found, "the Which change helped subsection has no table"
    return found


def _check_cell(cell: str, figure: Mapping[str, Any], where: str) -> None:
    """The cell shows the figure to one decimal, and its per-run range if it shows one."""
    value = figure["value"]
    assert value is not None, where
    shown = PERCENT.search(cell)
    assert shown is not None, f"{where}: no percentage in {cell!r}"
    assert f"{float(shown.group(1)):.1f}" == f"{100 * value:.1f}", f"{where}: {cell!r}"
    shown_range = RANGE.search(cell)
    if shown_range is None:
        return
    per_run = [v for v in figure["per_run"] if v is not None]
    low, high = (float(shown_range.group(i)) for i in (1, 2))
    assert (f"{low:.1f}", f"{high:.1f}") == (
        f"{100 * min(per_run):.1f}",
        f"{100 * max(per_run):.1f}",
    ), f"{where}: {cell!r}"


def _row(rows: Sequence[list[str]], label: str) -> list[str]:
    matches = [cells for cells in rows if cells[0].startswith(label)]
    assert len(matches) == 1, f"{label!r}: {len(matches)} rows"
    return matches[0]


# The JSON


def test_the_json_holds_the_three_conditions_in_order(ablation_data: dict[str, Any]) -> None:
    conditions = ablation_data["conditions"]

    assert [c["name"] for c in conditions] == list(CONDITION_NAMES)
    assert [c["results_dir"] for c in conditions] == list(RESULTS_DIRS)
    assert len(ablation_data["case_ids"]) == 100


def test_the_json_reference_if_any_is_the_same_hardware_run(
    ablation_data: dict[str, Any],
) -> None:
    reference = ablation_data.get("reference")
    if reference is None:
        pytest.skip("the ablation has no reference")

    assert reference["results_dir"] == REFERENCE_DIR
    assert set(reference["metrics"]) == set(ablation.METRICS)


# The main table


def test_the_table_has_a_column_per_condition_in_order(tables: list[list[list[str]]]) -> None:
    header = tables[0][0]

    assert len(header) == 4, header
    for name, cell in zip(CONDITION_NAMES, header[1:], strict=True):
        assert name.lower() in cell.lower(), (name, header)


def test_every_row_of_the_table_is_a_known_metric(tables: list[list[list[str]]]) -> None:
    labels = tuple(ablation.METRICS.values())
    body = tables[0][1:]

    assert body
    assert [cells[0] for cells in body if not cells[0].startswith(labels)] == []


@pytest.mark.parametrize("metric", list(ablation.METRICS))
def test_each_row_matches_the_ablation_figures(
    tables: list[list[list[str]]], ablation_data: dict[str, Any], metric: str
) -> None:
    row = _row(tables[0][1:], ablation.METRICS[metric])

    assert len(row) == 4, row
    for condition, cell in zip(ablation_data["conditions"], row[1:], strict=True):
        _check_cell(cell, condition["metrics"][metric], f"{metric}, {condition['name']}")


def test_the_subsection_names_each_run_by_its_timestamp(
    section: str, ablation_data: dict[str, Any]
) -> None:
    names = [c["results_dir"] for c in ablation_data["conditions"]]
    if ablation_data.get("reference") is not None:
        names.append(ablation_data["reference"]["results_dir"])

    assert [name for name in names if name not in section] == []


def test_the_subsection_says_what_is_within_run_to_run_noise(section: str) -> None:
    assert "noise" in " ".join(section.split()).lower()


# The reference table


@pytest.fixture(scope="module")
def reference(ablation_data: dict[str, Any]) -> dict[str, Any]:
    found: dict[str, Any] | None = ablation_data.get("reference")
    if found is None:
        pytest.skip("the ablation has no reference")
    return found


def test_the_reference_is_a_one_row_table_after_the_main_table(
    tables: list[list[list[str]]], reference: dict[str, Any]
) -> None:
    assert len(tables) == 2, f"{len(tables)} tables"
    header, *body = tables[1]

    assert len(body) == 1, body
    assert header[1:] == list(ablation.METRICS.values())


def test_the_reference_row_matches_the_ablation_figures(
    tables: list[list[list[str]]], reference: dict[str, Any]
) -> None:
    header, row = tables[1][0], tables[1][1]
    by_label = dict(zip(header[1:], row[1:], strict=True))

    for metric, label in ablation.METRICS.items():
        _check_cell(by_label[label], reference["metrics"][metric], f"{metric}, reference")
