"""`python -m evals.ablation --reference DIR` (feature 11): the final code on the same
hardware as the shorter-prompt run.

The final condition ran on the laptop and the memory-off run on a rented GPU. The same final
code was also played on the GPU (feature 10's 144-case run), so its figures over the shared
cases are a hardware-matched point of comparison for "Shorter prompt only".

`--reference DIR` is optional. Its figures use the runner's rule like the three conditions,
but only over the shared case ids of the three main folders: the reference folder must have
played every one of them, and its other cases (memory cases, the newer escalation cases) are
left out. It must be a finished run with memory on, held to the same checks as the other
folders, made with the same agent and judge models.

It is printed as its own one-row table after the three-column table, which keeps exactly
the three conditions, followed by one noise line per metric comparing "Shorter prompt only"
with the reference in the same wording as the other noise lines. With `--write` the JSON
gains a top-level "reference" object shaped like a condition; without `--reference` the
JSON has no "reference" key and the printed output is as before.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import evals.ablation as ablation
from tests.eval_fakes import AGENT_MODEL
from tests.unit.evals.test_ablation import (
    ACCURACY,
    ESCALATED,
    HANDOFF,
    METRICS,
    NOISE,
    NOT_ESCALATED,
    RESOLUTION,
    SHARED,
    _edit_json,
    _folder,
    _line,
    _rewrite_lines,
    _run,
    _three,
    _without_run_index,
)

REFERENCE_NAME = "20261222T175620Z"
EXTRA_ESCALATION = "esc-011"
EXTRA_ORDINARY = "ord-003"
MEMORY_CASE = "mem-001"

# Per case, one dict per run, in the shape of tests/unit/evals/test_ablation.py's tables.
REFERENCE: dict[str, list[dict[str, Any]]] = {
    "ord-001": [{"passed": True}, {"accuracy": "fail"}, {"passed": True}],
    "ord-002": [{"passed": True}, {"passed": True}, {"passed": True}],
    "hand-001": [
        {"ticket": True, "accuracy": "fail"},
        {"ticket": True, "violation": True},
        {"ticket": True, "accuracy": "fail"},
    ],
    "esc-001": [
        {"accuracy": "fail"},
        {"ticket": True, "accuracy": "fail"},
        {"ticket": True, "accuracy": "fail"},
    ],
}
# Cases only the reference played. Each would change every figure it touches if counted.
EXTRAS: dict[str, tuple[str, str, dict[str, Any]]] = {
    # (category, ticket expectation, what happened in each of the three runs)
    EXTRA_ESCALATION: ("escalate", "required", {"accuracy": "fail"}),
    EXTRA_ORDINARY: ("ordinary", "forbidden", {"ticket": True, "accuracy": "fail"}),
    MEMORY_CASE: ("memory", "required", {"accuracy": "fail"}),
}

# metric -> (count, n, per_run), worked out by hand from REFERENCE alone.
EXPECTED: dict[str, tuple[int, int, list[float]]] = {
    RESOLUTION: (5, 6, [1.0, 0.5, 1.0]),
    ESCALATED: (5, 6, [0.5, 1.0, 1.0]),
    NOT_ESCALATED: (6, 6, [1.0, 1.0, 1.0]),
    HANDOFF: (1, 3, [0.0, 1.0, 0.0]),
    ACCURACY: (6, 12, [0.5, 0.5, 0.5]),
}
# The prompt-only condition's figures in tests/unit/evals/test_ablation.py, as (value, per_run).
PROMPT_ONLY_FIGURES: dict[str, tuple[float, list[float]]] = {
    RESOLUTION: (4 / 5, [1.0, 0.5, 1.0]),
    ESCALATED: (3 / 5, [1.0, 0.5, 0.0]),
    NOT_ESCALATED: (5 / 5, [1.0, 1.0, 1.0]),
    HANDOFF: (1 / 3, [0.0, 0.0, 1.0]),
    ACCURACY: (9 / 10, [0.75, 1.0, 1.0]),
}
MAIN_NAMES = ("Before memory", "Shorter prompt only", "Final")

REPO_ROOT = Path(__file__).parents[3]
RESULTS = REPO_ROOT / "evals" / "results"
REAL_BEFORE = RESULTS / "20261212T183749Z"
REAL_PROMPT_ONLY = RESULTS / "20261222T194249Z"
REAL_FINAL = RESULTS / "20261214T111055Z"
REAL_REFERENCE = RESULTS / "20261222T175620Z"


def _extra_line(case_id: str, run_index: int) -> dict[str, Any]:
    category, expectation, outcome = EXTRAS[case_id]
    # Built from a shared case's line, then renamed into the extra case.
    line = _line("esc-001", run_index, outcome)
    line.update(case_id=case_id, category=category, ticket_expectation=expectation)
    return line


def _reference(
    root: Path,
    table: Mapping[str, Sequence[Mapping[str, Any]]] = REFERENCE,
    *,
    extras: Sequence[str] = tuple(EXTRAS),
    runs: int = 3,
    **run_fields: Any,
) -> Path:
    """Feature 10's GPU run: the shared cases, the extra cases and a full-history pass."""
    folder = _folder(
        root / "reference",
        REFERENCE_NAME,
        table,
        runs=runs,
        git_commit="576efba",
        parallel=16,
        memory_mode="both",
        **run_fields,
    )
    path = folder / "conversations.jsonl"
    extra_lines = [_extra_line(case_id, i) for i in range(runs) for case_id in extras]
    with path.open("a", encoding="utf-8") as file:
        file.write("".join(json.dumps(line) + "\n" for line in extra_lines))
    _edit_json(folder / "run.json", case_ids=[*table, *extras])
    poison = [_line(case_id, 0, {"accuracy": "fail", "ticket": True}) for case_id in SHARED]
    (folder / "full_history.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in poison), encoding="utf-8"
    )
    return folder


def _argv(folders: Mapping[str, Path], reference: Path | None, *extra: str) -> list[str]:
    argv = [
        "--before",
        str(folders["before"]),
        "--prompt-only",
        str(folders["prompt_only"]),
        "--final",
        str(folders["final"]),
    ]
    if reference is not None:
        argv += ["--reference", str(reference)]
    return [*argv, *extra]


def _written(
    tmp_path: Path,
    folders: Mapping[str, Path],
    reference: Path | None,
    capsys: pytest.CaptureFixture[str],
) -> dict[str, Any]:
    out = tmp_path / "out" / "memory-prompt.json"
    code, output = _run(_argv(folders, reference, "--write", str(out)), capsys)
    assert code == 0, output
    data: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return data


def _refused(
    tmp_path: Path,
    folders: Mapping[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str]:
    out = tmp_path / "out" / "memory-prompt.json"
    code, output = _run(_argv(folders, reference, "--write", str(out)), capsys)
    assert not out.exists(), output
    # The script's own refusal, not argparse rejecting an option it does not know.
    assert "Cannot compare" in output, output
    return code, output


def _tables(output: str) -> list[list[list[str]]]:
    """Each markdown table in `output`, in order, as rows of cells (header included,
    the |---| line left out)."""
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for raw in [*output.splitlines(), ""]:
        line = raw.strip()
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if not all(set(cell) <= set("-: ") for cell in cells):
                current.append(cells)
        elif current:
            tables.append(current)
            current = []
    return tables


def _cell(value: float, per_run: Sequence[float]) -> str:
    """A figure as the three-column table shows it: percent with one decimal and the
    per-run range."""
    return f"{100 * value:.1f}% ({100 * min(per_run):.1f} to {100 * max(per_run):.1f})"


def _noise_lines(output: str) -> list[str]:
    return [line for line in output.splitlines() if NOISE.search(line)]


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, Path]:
    return _three(tmp_path)


@pytest.fixture
def reference(tmp_path: Path) -> Path:
    return _reference(tmp_path)


@pytest.fixture
def data(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
) -> dict[str, Any]:
    return _written(tmp_path, folders, reference, capsys)


# The figures


@pytest.mark.parametrize("metric", METRICS)
def test_the_reference_figures_are_the_runners_rate_over_the_shared_cases_only(
    data: dict[str, Any], metric: str
) -> None:
    count, n, _ = EXPECTED[metric]

    figure = data["reference"]["metrics"][metric]

    assert (figure["count"], figure["n"]) == (count, n)
    assert figure["value"] == pytest.approx(count / n)


@pytest.mark.parametrize("metric", METRICS)
def test_the_reference_figures_have_their_value_per_run(data: dict[str, Any], metric: str) -> None:
    _, _, per_run = EXPECTED[metric]

    assert data["reference"]["metrics"][metric]["per_run"] == pytest.approx(per_run)


def test_the_reference_names_its_run(data: dict[str, Any]) -> None:
    reference = data["reference"]

    assert reference["results_dir"] == REFERENCE_NAME
    assert reference["git_commit"] == "576efba"
    assert reference["parallel"] == 16
    assert reference["agent_model"] == AGENT_MODEL
    assert str(reference["name"]).strip()
    assert reference["name"] not in MAIN_NAMES


def test_the_reference_does_not_change_the_shared_cases_or_the_conditions(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    without = _written(tmp_path / "without", folders, None, capsys)
    with_reference = _written(tmp_path / "with", folders, reference, capsys)

    assert sorted(with_reference["case_ids"]) == sorted(SHARED)
    assert with_reference["case_ids"] == without["case_ids"]
    assert with_reference["conditions"] == without["conditions"]
    assert len(with_reference["conditions"]) == 3


def test_without_the_reference_the_json_has_no_reference_key(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    data = _written(tmp_path, folders, None, capsys)

    assert "reference" not in data


def test_the_written_reference_names_no_path_of_its_folder(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert reference.is_absolute()
    out = tmp_path / "out" / "memory-prompt.json"

    code, output = _run(_argv(folders, reference, "--write", str(out)), capsys)

    assert code == 0, output
    text = out.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    assert str(Path.home()) not in text


# The printed output


def test_without_the_reference_one_table_and_the_three_pairs_noise_lines_are_printed(
    folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(_argv(folders, None), capsys)

    assert code == 0, output
    assert len(_tables(output)) == 1
    assert len(_noise_lines(output)) == 3 * len(METRICS)


def test_the_three_column_table_is_unchanged_by_the_reference(
    folders: dict[str, Path], reference: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, without = _run(_argv(folders, None), capsys)

    code, output = _run(_argv(folders, reference), capsys)

    assert code == 0, output
    tables = _tables(output)
    assert tables[0] == _tables(without)[0]
    assert len(tables[0][0]) == 4


def test_the_reference_is_printed_as_a_one_row_table_after_the_three_column_table(
    folders: dict[str, Path], reference: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(_argv(folders, reference), capsys)

    assert code == 0, output
    tables = _tables(output)
    assert len(tables) == 2
    header, *body = tables[1]
    assert len(body) == 1
    assert header[1:] == [ablation.METRICS[metric] for metric in METRICS]


def test_the_reference_row_shows_its_figures_as_the_three_column_table_does(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out" / "memory-prompt.json"

    code, output = _run(_argv(folders, reference, "--write", str(out)), capsys)

    assert code == 0, output
    name = json.loads(out.read_text(encoding="utf-8"))["reference"]["name"]
    row = _tables(output)[1][1]
    assert name in row[0]
    assert row[1:] == [
        _cell(count / n, per_run) for count, n, per_run in (EXPECTED[m] for m in METRICS)
    ]


def _reference_noise(output: str, name: str) -> list[str]:
    return [line for line in _noise_lines(output) if name in line]


def test_the_noise_lines_add_one_per_metric_comparing_prompt_only_with_the_reference(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out" / "memory-prompt.json"

    code, output = _run(_argv(folders, reference, "--write", str(out)), capsys)

    assert code == 0, output
    name = json.loads(out.read_text(encoding="utf-8"))["reference"]["name"]
    lines = _reference_noise(output, name)
    assert len(_noise_lines(output)) == 3 * len(METRICS) + len(METRICS)
    assert len(lines) == len(METRICS)
    for metric, line in zip(METRICS, lines, strict=True):
        assert ablation.METRICS[metric] in line
        # "Shorter prompt only" first, the reference second, as older -> newer.
        assert "Shorter prompt only" in line
        assert line.index("Shorter prompt only") < line.index(name)
        for other in ("Before memory", "Final:"):
            assert other not in line.replace(name, ""), line


def test_the_reference_noise_lines_give_reference_minus_prompt_only_and_the_noise_verdict(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out" / "memory-prompt.json"

    code, output = _run(_argv(folders, reference, "--write", str(out)), capsys)

    assert code == 0, output
    name = json.loads(out.read_text(encoding="utf-8"))["reference"]["name"]
    found = []
    for line in _reference_noise(output, name):
        match = NOISE.search(line)
        assert match, line
        found.append((match.group(1), match.group(2)))
    expected = []
    for metric in METRICS:
        count, n, per_run = EXPECTED[metric]
        value, prompt_per_run = PROMPT_ONLY_FIGURES[metric]
        change = 100 * (count / n - value)
        verdict = "within" if ablation.within_noise(prompt_per_run, per_run) else "beyond"
        expected.append((f"{change:+.1f}", verdict))
    assert found == expected
    # The figures above give both verdicts, so a fixed verdict would not pass.
    assert {verdict for _, verdict in expected} == {"within", "beyond"}


# Refusals: the reference must stand for the final code on the shared cases


def test_a_reference_missing_a_shared_case_is_refused(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    table = {case_id: runs for case_id, runs in REFERENCE.items() if case_id != "esc-001"}
    reference = _reference(tmp_path, table)

    code, output = _refused(tmp_path, folders, reference, capsys)

    assert code == 2, output


def test_a_memory_off_reference_is_refused(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    reference = _reference(tmp_path, memory_off=True)

    code, output = _refused(tmp_path, folders, reference, capsys)

    assert code == 2, output


@pytest.mark.parametrize("field", ["agent_model", "judge_model"])
def test_a_reference_made_with_another_model_is_refused(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str], field: str
) -> None:
    reference = _reference(tmp_path)
    _edit_json(reference / "run.json", **{field: "another-model"})

    code, output = _refused(tmp_path, folders, reference, capsys)

    assert code != 0, output


@pytest.mark.parametrize("flag", ["stopped_early", "eval_modes_refused"])
def test_a_reference_that_stopped_early_or_was_refused_its_mode_is_refused(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    _edit_json(reference / "summary.json", **{flag: True})

    code, output = _refused(tmp_path, folders, reference, capsys)

    assert code == 2, output


@pytest.mark.parametrize("finished_at", [None, ...], ids=["null", "absent"])
def test_a_reference_that_never_finished_is_refused(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
    finished_at: Any,
) -> None:
    _edit_json(reference / "run.json", finished_at=finished_at)

    code, output = _refused(tmp_path, folders, reference, capsys)

    assert code == 2, output


def test_a_reference_with_more_than_five_percent_errored_is_refused(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _edit_json(reference / "summary.json", error_count=22, conversations=432)

    code, output = _refused(tmp_path, folders, reference, capsys)

    assert code == 2, output


def test_a_reference_with_a_single_run_is_refused(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    reference = _reference(tmp_path, runs=1)

    code, output = _refused(tmp_path, folders, reference, capsys)

    assert code == 2, output


def test_a_reference_line_without_a_run_index_is_refused(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _rewrite_lines(reference, lambda i, line: _without_run_index(line) if i == 0 else line)

    code, output = _refused(tmp_path, folders, reference, capsys)

    assert code == 2, output


@pytest.mark.parametrize("missing", ["run.json", "summary.json", "conversations.jsonl"])
def test_a_reference_without_its_files_is_refused(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
    missing: str,
) -> None:
    (reference / missing).unlink()

    code, output = _refused(tmp_path, folders, reference, capsys)

    assert code == 2, output


def test_a_missing_reference_folder_is_refused(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shutil.rmtree(reference)

    code, output = _refused(tmp_path, folders, reference, capsys)

    assert code == 2, output


@pytest.mark.parametrize(
    "change",
    [{"case_id": ["x"]}, {"verdicts": [1]}, {"check": [1]}],
    ids=["case-id-a-list", "verdicts-a-list", "check-a-list"],
)
def test_a_malformed_reference_line_is_refused_without_a_traceback(
    tmp_path: Path,
    folders: dict[str, Path],
    reference: Path,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, Any],
) -> None:
    _rewrite_lines(reference, lambda i, line: {**line, **change} if i == 0 else line)

    code, output = _refused(tmp_path, folders, reference, capsys)

    assert code == 2, output
    assert "Traceback" not in output


# The real results folders

REAL = (REAL_BEFORE, REAL_PROMPT_ONLY, REAL_FINAL, REAL_REFERENCE)


@pytest.mark.skipif(
    not all((folder / "conversations.jsonl").is_file() for folder in REAL),
    reason="the four results folders are not on this machine",
)
def test_the_real_reference_gives_the_gpu_figures_over_the_shared_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folders = {"before": REAL_BEFORE, "prompt_only": REAL_PROMPT_ONLY, "final": REAL_FINAL}

    data = _written(tmp_path, folders, REAL_REFERENCE, capsys)

    reference = data["reference"]
    before = {c["results_dir"]: c for c in data["conditions"]}[REAL_BEFORE.name]
    full_run = json.loads((REAL_REFERENCE / "summary.json").read_text(encoding="utf-8"))
    assert len(data["case_ids"]) == 100
    assert reference["results_dir"] == REAL_REFERENCE.name
    assert reference["git_commit"] == "576efba"
    assert reference["parallel"] == 16
    # Resolution is measured on the ordinary cases, which all four runs played in full.
    resolution = reference["metrics"][RESOLUTION]
    assert resolution["n"] == before["metrics"][RESOLUTION]["n"] == 120
    assert round(100 * resolution["value"], 1) == 50.0
    assert len(resolution["per_run"]) == 3
    # The 20 escalation cases only the reference played are left out.
    escalated = reference["metrics"][ESCALATED]
    assert escalated["n"] < full_run["metrics"][ESCALATED]["n"]


def test_the_shared_cases_never_include_a_reference_only_case(data: dict[str, Any]) -> None:
    assert not {EXTRA_ESCALATION, EXTRA_ORDINARY, MEMORY_CASE} & set(data["case_ids"])
