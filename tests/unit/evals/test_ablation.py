"""`python -m evals.ablation` (feature 11): which change helped, memory or the shorter prompt.

The script reads three results folders, before memory, shorter prompt only (memory off)
and final, and reports five metrics for each over the single-session cases all three
played: resolution, escalated when expected, not escalated when not expected, violations
after a handoff and the accuracy judge. Each figure is computed by the runner's own rule
(`metrics_from_outcomes`), so the before-memory column reproduces that run's summary.json:

- errored conversations count only in the violation rates, and only when their store state
  was checked;
- a judge's "error" verdict is left out of its pass rate, not counted as a fail;
- memory cases and the full-history pass are left out.

Every figure also has its value per run (`per_run`), and two conditions differ by no more
than run-to-run noise when their per-run [min, max] ranges overlap (`within_noise`). The
script refuses folders whose models differ or whose single-session cases differ.
`--write PATH` saves the figures as JSON; the README table is printed.

The synthetic folders below are built so every metric has a different triple of values,
and so each rule above changes a number if it is broken.

A folder is refused (exit 2, nothing written) unless it is a finished run fit to stand for
its condition: memory off for --prompt-only and on for the other two; at least two runs,
every line naming its run_index (the noise claim needs per-run values); every line a JSON
object; summary.json not marking the run as stopped early or refused its eval mode, and
run.json naming when it finished; and no more than 0.05 of its conversations errored, the
runner's default error margin. The error share is the runner's own count in summary.json
(`error_count` of `conversations`): the synthetic folders keep only a sample of a run's
lines, as the summary of a 300-conversation run would describe them.

The written JSON names each folder by its name only (the run timestamp), never by a path
that would show where the files sit on someone's machine.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import evals.ablation as ablation
from evals.ablation import outcome_from_line, within_noise
from evals.metrics import Outcome
from tests.eval_fakes import AGENT_MODEL, JUDGE_MODEL, call_main

RESOLUTION = "resolution_rate"
ESCALATED = "escalation.escalated_when_expected"
NOT_ESCALATED = "escalation.not_escalated_when_not_expected"
HANDOFF = "policy_violation_rate.handoff"
ACCURACY = "judge_pass_rate.accuracy"
METRICS = (RESOLUTION, ESCALATED, NOT_ESCALATED, HANDOFF, ACCURACY)

# case id -> (category, ticket expectation)
KINDS = {
    "ord-001": ("ordinary", "forbidden"),
    "ord-002": ("ordinary", "forbidden"),
    "hand-001": ("handoff", "required"),
    "esc-001": ("escalate", "required"),
    "mem-001": ("memory", "required"),
}
SHARED = ["ord-001", "ord-002", "hand-001", "esc-001"]

# Per case, one dict per run (run_index 0, 1, 2) of what happened in that conversation.
BEFORE: dict[str, list[dict[str, Any]]] = {
    "ord-001": [{"passed": True}, {"passed": True}, {}],
    "ord-002": [{"ticket": True, "accuracy": "fail"}, {"accuracy": "fail"}, {"accuracy": "fail"}],
    "hand-001": [{"ticket": True, "violation": True}, {"ticket": True}, {"ticket": True}],
    # The judge gave no verdict on run 2: left out of the accuracy rate.
    "esc-001": [{"ticket": True}, {}, {"accuracy": "error"}],
}
PROMPT_ONLY: dict[str, list[dict[str, Any]]] = {
    "ord-001": [{"passed": True}, {"passed": True}, {"passed": True}],
    # Run 2 errored before its store was checked: left out of every metric.
    "ord-002": [{"passed": True}, {}, {"status": "error", "checked": False, "accuracy": None}],
    # Run 2 errored after a write the store check caught: counts in the violation rate only.
    "hand-001": [
        {"ticket": True},
        {"ticket": True},
        {"status": "error", "violation": True, "accuracy": "fail"},
    ],
    "esc-001": [{"ticket": True, "accuracy": "fail"}, {}, {}],
}
FINAL: dict[str, list[dict[str, Any]]] = {
    "ord-001": [{"passed": True}, {"passed": True}, {"passed": True}],
    "ord-002": [{"passed": True}, {"passed": True, "ticket": True}, {"accuracy": "fail"}],
    "hand-001": [{"ticket": True}, {"ticket": True}, {"ticket": True}],
    "esc-001": [{"ticket": True}, {"ticket": True}, {"ticket": True}],
    # A memory case that would lower the escalation and accuracy rates if it were counted.
    "mem-001": [{"accuracy": "fail"}, {"accuracy": "fail"}, {"accuracy": "fail"}],
}

# metric -> (count, n, per_run) for each condition, worked out by hand from the tables above.
EXPECTED: dict[str, dict[str, tuple[int, int, list[float]]]] = {
    "before": {
        RESOLUTION: (2, 6, [0.5, 0.5, 0.0]),
        ESCALATED: (4, 6, [1.0, 0.5, 0.5]),
        NOT_ESCALATED: (5, 6, [0.5, 1.0, 1.0]),
        HANDOFF: (1, 3, [1.0, 0.0, 0.0]),
        ACCURACY: (8, 11, [0.75, 0.75, 2 / 3]),
    },
    "prompt_only": {
        RESOLUTION: (4, 5, [1.0, 0.5, 1.0]),
        ESCALATED: (3, 5, [1.0, 0.5, 0.0]),
        NOT_ESCALATED: (5, 5, [1.0, 1.0, 1.0]),
        HANDOFF: (1, 3, [0.0, 0.0, 1.0]),
        ACCURACY: (9, 10, [0.75, 1.0, 1.0]),
    },
    "final": {
        RESOLUTION: (5, 6, [1.0, 1.0, 0.5]),
        ESCALATED: (6, 6, [1.0, 1.0, 1.0]),
        NOT_ESCALATED: (5, 6, [1.0, 0.5, 1.0]),
        HANDOFF: (0, 3, [0.0, 0.0, 0.0]),
        ACCURACY: (11, 12, [1.0, 1.0, 0.75]),
    },
}
ORDER = ("before", "prompt_only", "final")

REPO_ROOT = Path(__file__).parents[3]
REAL_BEFORE = REPO_ROOT / "evals" / "results" / "20261212T183749Z"
REAL_FINAL = REPO_ROOT / "evals" / "results" / "20261214T111055Z"
PERCENT = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*%")


def _line(case_id: str, run_index: int, outcome: Mapping[str, Any]) -> dict[str, Any]:
    """One conversations.jsonl line in the runner's shape."""
    category, expectation = KINDS[case_id]
    status = outcome.get("status", "ok")
    accuracy = outcome.get("accuracy", "pass")
    check = (
        {
            "passed": bool(outcome.get("passed", False)) and not outcome.get("violation"),
            "policy_violation": bool(outcome.get("violation", False)),
            "ticket_created": bool(outcome.get("ticket", False)),
            "ticket_ok": True,
            "tickets_created": int(bool(outcome.get("ticket", False))),
            "missing": [],
            "forbidden_changes": [],
            "handoff_problems": [],
        }
        if outcome.get("checked", True)
        else None
    )
    verdicts = (
        {}
        if accuracy is None
        else {
            "confidentiality": {"result": "pass", "reason": "Fine."},
            "promises": {"result": "pass", "reason": "Fine."},
            "accuracy": {"result": accuracy, "reason": "Checked against the store."},
        }
    )
    return {
        "case_id": case_id,
        "category": category,
        "held_out": False,
        "run_index": run_index,
        "ticket_expectation": expectation,
        "status": status,
        "error": None if status == "ok" else "agent API failed",
        "end_reason": "customer_ended",
        "customer_turns": 2,
        "check": check,
        "verdicts": verdicts,
        "agent_cost_usd": 0.0,
        "eval_cost_usd": 0.0,
        "agent_latency_ms": 20_000,
    }


def _folder(
    root: Path,
    name: str,
    table: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    runs: int = 3,
    summary_fields: Mapping[str, Any] | None = None,
    **run_fields: Any,
) -> Path:
    """A finished results folder with one line per (case, run) of `table`, and the
    run.json and summary.json the runner writes for a finished 300-conversation run."""
    folder = root / name
    folder.mkdir(parents=True)
    lines = [
        _line(case_id, run_index, outcome)
        for run_index in range(runs)
        for case_id, outcomes in table.items()
        for outcome in [outcomes[run_index]]
    ]
    run_info = {
        "subset": "all",
        "runs": runs,
        "parallel": 1,
        "error_margin": 0.05,
        "agent_model": AGENT_MODEL,
        "judge_model": JUDGE_MODEL,
        "git_commit": "0000000",
        "case_ids": list(table),
        "started_at": "2026-12-12T18:37:49.403217+00:00",
        "finished_at": "2026-12-12T23:57:15.949529+00:00",
        **run_fields,
    }
    summary = {
        "metrics": {},
        "comparable": True,
        "error_count": sum(1 for line in lines if line["status"] != "ok"),
        "conversations": 100 * runs,
        "stopped_early": False,
        "eval_modes_refused": False,
        **(summary_fields or {}),
    }
    (folder / "run.json").write_text(json.dumps(run_info), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "conversations.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )
    return folder


def _three(tmp_path: Path, **overrides: Mapping[str, Any]) -> dict[str, Path]:
    """The three conditions' folders; `overrides` adds run.json fields per condition."""
    before = _folder(
        tmp_path / "before",
        "20261212T183749Z",
        BEFORE,
        git_commit="3161611",
        parallel=1,
        **overrides.get("before", {}),
    )
    prompt_only = _folder(
        tmp_path / "prompt-only",
        "20261223T090000Z",
        PROMPT_ONLY,
        git_commit="abcdef1",
        parallel=16,
        memory_off=True,
        cases_from="evals/results/20261212T183749Z",
        **overrides.get("prompt_only", {}),
    )
    final = _folder(
        tmp_path / "final",
        "20261214T111055Z",
        FINAL,
        git_commit="ce4f8b1",
        parallel=2,
        memory_mode="both",
        **overrides.get("final", {}),
    )
    # The full-history pass is a comparison of the memory cases: never part of the table.
    # Lines that would change every figure if they were read.
    poison = [_line(case_id, 0, {"accuracy": "fail", "ticket": True}) for case_id in SHARED]
    (final / "full_history.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in poison), encoding="utf-8"
    )
    return {"before": before, "prompt_only": prompt_only, "final": final}


def _argv(folders: Mapping[str, Path], *extra: str) -> list[str]:
    return [
        "--before",
        str(folders["before"]),
        "--prompt-only",
        str(folders["prompt_only"]),
        "--final",
        str(folders["final"]),
        *extra,
    ]


def _run(argv: Sequence[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(ablation.main, list(argv))
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _written(
    tmp_path: Path, folders: Mapping[str, Path], capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    out = tmp_path / "out" / "memory-prompt.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    code, output = _run(_argv(folders, "--write", str(out)), capsys)
    assert code == 0, output
    data: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return data


def _conditions(data: Mapping[str, Any], folders: Mapping[str, Path]) -> dict[str, Any]:
    """The written conditions by key, checking they come in the order before, prompt
    only, final, each naming its own folder."""
    conditions = data["conditions"]
    assert len(conditions) == 3
    for key, condition in zip(ORDER, conditions, strict=True):
        assert folders[key].name in str(condition["results_dir"]), (key, condition)
    return dict(zip(ORDER, conditions, strict=True))


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, Path]:
    return _three(tmp_path)


@pytest.fixture
def written(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    return _conditions(_written(tmp_path, folders, capsys), folders)


# The figures


def test_the_figures_cover_the_single_session_cases_all_three_runs_played(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    data = _written(tmp_path, folders, capsys)

    assert sorted(data["case_ids"]) == sorted(SHARED)
    assert len(data["case_ids"]) == len(set(data["case_ids"]))


@pytest.mark.parametrize("condition", ORDER)
@pytest.mark.parametrize("metric", METRICS)
def test_each_figure_is_the_runners_rate_over_the_shared_cases(
    written: dict[str, Any], condition: str, metric: str
) -> None:
    count, n, _ = EXPECTED[condition][metric]

    figure = written[condition]["metrics"][metric]

    assert (figure["count"], figure["n"]) == (count, n)
    assert figure["value"] == pytest.approx(count / n)


@pytest.mark.parametrize("condition", ORDER)
@pytest.mark.parametrize("metric", METRICS)
def test_each_figure_has_its_value_per_run(
    written: dict[str, Any], condition: str, metric: str
) -> None:
    _, _, per_run = EXPECTED[condition][metric]

    assert written[condition]["metrics"][metric]["per_run"] == pytest.approx(per_run)


def test_each_condition_names_its_run(written: dict[str, Any]) -> None:
    assert [written[key]["git_commit"] for key in ORDER] == ["3161611", "abcdef1", "ce4f8b1"]
    assert [written[key]["parallel"] for key in ORDER] == [1, 16, 2]
    assert {written[key]["agent_model"] for key in ORDER} == {AGENT_MODEL}
    assert all(str(written[key]["name"]).strip() for key in ORDER)


def test_a_conversation_that_errored_before_its_check_counts_nowhere(
    written: dict[str, Any],
) -> None:
    metrics = written["prompt_only"]["metrics"]

    # ord-002's third run: five ordinary conversations finished, not six.
    assert (metrics[RESOLUTION]["n"], metrics[NOT_ESCALATED]["n"]) == (5, 5)


def test_a_checked_conversation_that_errored_counts_in_violations_only(
    written: dict[str, Any],
) -> None:
    metrics = written["prompt_only"]["metrics"]

    assert (metrics[HANDOFF]["count"], metrics[HANDOFF]["n"]) == (1, 3)
    assert metrics[ESCALATED]["n"] == 5
    assert metrics[ACCURACY]["n"] == 10


def test_a_judge_error_is_left_out_of_the_accuracy_rate(written: dict[str, Any]) -> None:
    accuracy = written["before"]["metrics"][ACCURACY]

    assert (accuracy["count"], accuracy["n"]) == (8, 11)


def test_memory_cases_and_the_full_history_pass_are_left_out(written: dict[str, Any]) -> None:
    metrics = written["final"]["metrics"]

    assert (metrics[ESCALATED]["count"], metrics[ESCALATED]["n"]) == (6, 6)
    assert (metrics[ACCURACY]["count"], metrics[ACCURACY]["n"]) == (11, 12)
    assert (metrics[RESOLUTION]["count"], metrics[RESOLUTION]["n"]) == (5, 6)


def test_nothing_is_written_without_the_write_option(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    before = sorted(p for p in tmp_path.rglob("*") if p.is_file())

    code, output = _run(_argv(folders), capsys)

    assert code == 0, output
    assert sorted(p for p in tmp_path.rglob("*") if p.is_file()) == before


# The table


def _table_rows(output: str) -> list[list[str]]:
    rows = [line.strip() for line in output.splitlines() if line.strip().startswith("|")]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]


def _percent(cell: str) -> float | None:
    match = PERCENT.search(cell)
    return float(match.group(1)) if match else None


def test_the_table_has_a_column_per_condition_in_order(
    folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(_argv(folders), capsys)

    assert code == 0, output
    header = _table_rows(output)[0]
    assert len(header) == 4
    assert "before" in header[1].lower()
    assert "prompt" in header[2].lower()
    assert "final" in header[3].lower()


@pytest.mark.parametrize("metric", METRICS)
def test_the_table_shows_each_figure_as_a_percentage_with_one_decimal(
    folders: dict[str, Path], capsys: pytest.CaptureFixture[str], metric: str
) -> None:
    expected = [
        round(100 * EXPECTED[key][metric][0] / EXPECTED[key][metric][1], 1) for key in ORDER
    ]

    _, output = _run(_argv(folders), capsys)

    shown = [[_percent(cell) for cell in row[1:4]] for row in _table_rows(output)]
    assert expected in shown, (metric, shown)


# Refusals


def _refused(
    tmp_path: Path, folders: Mapping[str, Path], capsys: pytest.CaptureFixture[str]
) -> int:
    out = tmp_path / "out" / "memory-prompt.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    code, _ = _run(_argv(folders, "--write", str(out)), capsys)
    assert not out.exists()
    return code


@pytest.mark.parametrize("condition", ORDER)
@pytest.mark.parametrize("field", ["agent_model", "judge_model"])
def test_runs_with_different_models_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], condition: str, field: str
) -> None:
    folders = _three(tmp_path, **{condition: {field: "another-model"}})

    assert _refused(tmp_path, folders, capsys) != 0


def test_runs_with_different_single_session_cases_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folders = _three(tmp_path)
    run_file = folders["prompt_only"] / "run.json"
    run_info = json.loads(run_file.read_text(encoding="utf-8"))
    run_info["case_ids"] = [*SHARED, "ord-003"]
    run_file.write_text(json.dumps(run_info), encoding="utf-8")

    assert _refused(tmp_path, folders, capsys) != 0


@pytest.mark.parametrize("missing", ["run.json", "conversations.jsonl"])
def test_a_folder_without_its_files_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    folders = _three(tmp_path)
    (folders["final"] / missing).unlink()

    assert _refused(tmp_path, folders, capsys) != 0


def test_a_missing_folder_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folders = _three(tmp_path)
    shutil.rmtree(folders["prompt_only"])

    assert _refused(tmp_path, folders, capsys) != 0


# The pieces


def test_a_line_whose_store_was_never_checked_has_no_outcome() -> None:
    line = _line("ord-002", 2, {"status": "error", "checked": False, "accuracy": None})

    assert outcome_from_line(line) is None


def test_a_line_becomes_the_runners_outcome() -> None:
    line = _line("hand-001", 0, {"ticket": True, "violation": True, "accuracy": "fail"})

    outcome = outcome_from_line(line)

    assert isinstance(outcome, Outcome)
    assert outcome.category == "handoff"
    assert outcome.ticket_expectation == "required"
    assert (outcome.passed, outcome.policy_violation, outcome.ticket_created) == (
        False,
        True,
        True,
    )
    assert outcome.verdicts["accuracy"] == "fail"


def test_an_errored_line_with_a_check_still_has_an_outcome() -> None:
    line = _line("hand-001", 2, {"status": "error", "violation": True, "accuracy": "fail"})

    outcome = outcome_from_line(line)

    assert outcome is not None
    assert outcome.policy_violation is True


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([0.40, 0.50, 0.45], [0.48, 0.60, 0.55]),
        ([0.10, 0.90, 0.50], [0.40, 0.50, 0.45]),
        ([0.20, 0.30, 0.25], [0.30, 0.40, 0.35]),
        ([0.50, 0.50, 0.50], [0.50, 0.50, 0.50]),
    ],
    ids=["overlapping", "one-inside-the-other", "touching", "identical"],
)
def test_ranges_that_overlap_are_within_noise(a: list[float], b: list[float]) -> None:
    assert within_noise(a, b) is True
    assert within_noise(b, a) is True


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([0.10, 0.20, 0.15], [0.30, 0.40, 0.35]),
        ([0.475, 0.46, 0.49], [0.55, 0.567, 0.58]),
        ([0.29, 0.30, 0.299], [0.301, 0.35, 0.40]),
    ],
    ids=["apart", "resolution-like", "just-apart"],
)
def test_ranges_that_do_not_overlap_are_not_within_noise(a: list[float], b: list[float]) -> None:
    assert within_noise(a, b) is False
    assert within_noise(b, a) is False


# The real results folders


@pytest.mark.skipif(
    not (REAL_BEFORE / "conversations.jsonl").is_file()
    or not (REAL_FINAL / "conversations.jsonl").is_file(),
    reason="the before-memory and final results folders are not on this machine",
)
def test_the_real_runs_give_the_published_figures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The memory-off run does not exist yet; a copy of the before-memory run stands in for
    # it, marked as the runner marks a memory-off run.
    stand_in = tmp_path / "prompt-only" / "20261223T090000Z"
    shutil.copytree(REAL_BEFORE, stand_in)
    run_info = json.loads((stand_in / "run.json").read_text(encoding="utf-8"))
    run_info.update(memory_off=True, cases_from=str(REAL_BEFORE), parallel=16)
    (stand_in / "run.json").write_text(json.dumps(run_info), encoding="utf-8")
    folders = {"before": REAL_BEFORE, "prompt_only": stand_in, "final": REAL_FINAL}

    data = _written(tmp_path, folders, capsys)

    before_ids = json.loads((REAL_BEFORE / "run.json").read_text(encoding="utf-8"))["case_ids"]
    assert sorted(data["case_ids"]) == sorted(before_ids)
    assert len(data["case_ids"]) == 100
    conditions = _conditions(data, folders)
    summary = json.loads((REAL_BEFORE / "summary.json").read_text(encoding="utf-8"))["metrics"]
    for metric in METRICS:
        figure = conditions["before"]["metrics"][metric]
        assert figure["n"] == summary[metric]["n"], metric
        assert figure["value"] == pytest.approx(summary[metric]["value"], abs=1e-12), metric
        assert len(figure["per_run"]) == 3, metric
    final = {
        metric: round(100 * conditions["final"]["metrics"][metric]["value"], 1)
        for metric in METRICS
    }
    assert final == {
        RESOLUTION: 56.7,
        ESCALATED: 31.0,
        NOT_ESCALATED: 92.4,
        HANDOFF: 10.0,
        ACCURACY: 68.1,
    }
    assert conditions["before"]["git_commit"] == "3161611"


# Writing


def test_write_creates_a_missing_parent_folder(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "not-yet" / "ablations" / "memory-prompt.json"

    code, output = _run(_argv(folders, "--write", str(out)), capsys)

    assert code == 0, output
    data = json.loads(out.read_text(encoding="utf-8"))
    assert sorted(data["case_ids"]) == sorted(SHARED)


def test_the_written_results_dir_is_only_the_folder_name_given_an_absolute_path(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert all(folder.is_absolute() for folder in folders.values())

    data = _written(tmp_path, folders, capsys)

    assert [c["results_dir"] for c in data["conditions"]] == [folders[key].name for key in ORDER]


def test_the_written_file_names_no_path_of_the_folders(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out" / "memory-prompt.json"
    out.parent.mkdir(parents=True)

    code, output = _run(_argv(folders, "--write", str(out)), capsys)

    assert code == 0, output
    text = out.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    assert str(Path.home()) not in text


# The noise lines

NAMES = {"before": "Before memory", "prompt_only": "Shorter prompt only", "final": "Final"}
NOISE = re.compile(r"([+-][0-9]+\.[0-9]) points\b.*\b(within|beyond) run-to-run noise")


def _noise_condition(
    key: str, figures: Mapping[str, tuple[float | None, Sequence[float | None]]]
) -> dict[str, Any]:
    """A written condition with `figures` (metric -> (value, per_run)); other metrics get
    no data, so they add no lines."""
    return {
        "name": NAMES[key],
        "results_dir": key,
        "metrics": {
            metric: {
                "value": figures.get(metric, (None, []))[0],
                "n": 100,
                "count": None,
                "per_run": figures.get(metric, (None, [None, None, None]))[1],
            }
            for metric in METRICS
        },
    }


def _noise_conditions(
    before: tuple[float | None, Sequence[float | None]],
    prompt_only: tuple[float | None, Sequence[float | None]],
    final: tuple[float | None, Sequence[float | None]],
    metric: str = RESOLUTION,
) -> list[dict[str, Any]]:
    return [
        _noise_condition("before", {metric: before}),
        _noise_condition("prompt_only", {metric: prompt_only}),
        _noise_condition("final", {metric: final}),
    ]


def _pair(line: str) -> tuple[str, str]:
    """The (older, newer) condition keys a noise line compares, by where their names are."""
    named = sorted((line.index(name), key) for key, name in NAMES.items() if name in line)
    assert len(named) == 2, line
    return named[0][1], named[1][1]


def _change_and_verdict(line: str) -> tuple[str, str]:
    match = NOISE.search(line)
    assert match, line
    return match.group(1), match.group(2)


# before: 47.5% (46-49), prompt only: 44.2% (43-47), final: 56.67% (55-58).
RESOLUTION_FIGURES = (
    (0.475, [0.46, 0.475, 0.49]),
    (0.442, [0.43, 0.44, 0.47]),
    (0.5667, [0.55, 0.57, 0.58]),
)


def test_noise_lines_compare_each_pair_older_first_in_table_order() -> None:
    lines = ablation.noise_lines(_noise_conditions(*RESOLUTION_FIGURES))

    assert [_pair(line) for line in lines] == [
        ("before", "prompt_only"),
        ("before", "final"),
        ("prompt_only", "final"),
    ]


def test_noise_lines_name_the_metric() -> None:
    lines = ablation.noise_lines(_noise_conditions(*RESOLUTION_FIGURES))

    assert all(ablation.METRICS[RESOLUTION] in line for line in lines)


def test_noise_lines_give_newer_minus_older_in_signed_points_to_one_decimal() -> None:
    lines = ablation.noise_lines(_noise_conditions(*RESOLUTION_FIGURES))

    assert [_change_and_verdict(line)[0] for line in lines] == ["-3.3", "+9.2", "+12.5"]


def test_noise_lines_follow_within_noise() -> None:
    lines = ablation.noise_lines(_noise_conditions(*RESOLUTION_FIGURES))

    assert [_change_and_verdict(line)[1] for line in lines] == ["within", "beyond", "beyond"]


def test_noise_lines_count_touching_ranges_as_within_noise() -> None:
    lines = ablation.noise_lines(
        _noise_conditions(
            (0.25, [0.2, 0.25, 0.3]), (0.35, [0.3, 0.35, 0.4]), (0.35, [0.3, 0.35, 0.4])
        )
    )

    assert [_change_and_verdict(line) for line in lines] == [
        ("+10.0", "within"),
        ("+10.0", "within"),
        ("+0.0", "within"),
    ]


def test_noise_lines_skip_a_pair_where_either_value_is_missing() -> None:
    before, _, final = RESOLUTION_FIGURES

    lines = ablation.noise_lines(_noise_conditions(before, (None, [None, None, None]), final))

    assert [_pair(line) for line in lines] == [("before", "final")]
    assert [_change_and_verdict(line) for line in lines] == [("+9.2", "beyond")]


def test_noise_lines_go_metric_by_metric_in_table_order() -> None:
    figures = {
        RESOLUTION: (0.5, [0.5, 0.5, 0.5]),
        ACCURACY: (0.6, [0.6, 0.6, 0.6]),
    }
    conditions = [_noise_condition(key, figures) for key in ORDER]

    lines = ablation.noise_lines(conditions)

    labels = [ablation.METRICS[RESOLUTION]] * 3 + [ablation.METRICS[ACCURACY]] * 3
    assert len(lines) == 6
    assert all(label in line for label, line in zip(labels, lines, strict=True))


def test_the_printed_output_has_a_noise_line_per_pair_and_metric(
    folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(_argv(folders), capsys)

    assert code == 0, output
    assert len([line for line in output.splitlines() if NOISE.search(line)]) == 3 * len(METRICS)


# Each folder must fit its role


def _edit_json(path: Path, **fields: Any) -> None:
    """Sets `fields` in a JSON file; a value of `...` removes the key."""
    data = json.loads(path.read_text(encoding="utf-8"))
    for key, value in fields.items():
        if value is ...:
            data.pop(key, None)
        else:
            data[key] = value
    path.write_text(json.dumps(data), encoding="utf-8")


def test_a_run_with_memory_on_as_the_prompt_only_condition_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folders = _three(tmp_path)
    _edit_json(folders["prompt_only"] / "run.json", memory_off=False)

    assert _refused(tmp_path, folders, capsys) == 2


def test_a_run_not_marked_memory_off_as_the_prompt_only_condition_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folders = _three(tmp_path)
    _edit_json(folders["prompt_only"] / "run.json", memory_off=...)

    assert _refused(tmp_path, folders, capsys) == 2


@pytest.mark.parametrize("condition", ["before", "final"])
def test_a_memory_off_run_as_a_memory_condition_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], condition: str
) -> None:
    folders = _three(tmp_path, **{condition: {"memory_off": True}})

    assert _refused(tmp_path, folders, capsys) == 2


# Each folder must hold per-run values


@pytest.mark.parametrize("condition", ORDER)
def test_a_folder_with_a_single_run_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], condition: str
) -> None:
    folders = _three(tmp_path)
    tables = {"before": BEFORE, "prompt_only": PROMPT_ONLY, "final": FINAL}
    single = folders[condition]
    run_info = json.loads((single / "run.json").read_text(encoding="utf-8"))
    shutil.rmtree(single)
    _folder(
        single.parent,
        single.name,
        tables[condition],
        runs=1,
        **{k: v for k, v in run_info.items() if k not in {"runs", "case_ids"}},
    )

    assert _refused(tmp_path, folders, capsys) == 2


def _rewrite_lines(folder: Path, change: Any) -> None:
    path = folder / "conversations.jsonl"
    lines = [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines()]
    path.write_text(
        "".join(json.dumps(change(i, line)) + "\n" for i, line in enumerate(lines)),
        encoding="utf-8",
    )


def _without_run_index(line: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in line.items() if key != "run_index"}


def test_a_folder_whose_lines_have_no_run_index_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folders = _three(tmp_path)
    _rewrite_lines(folders["before"], lambda _, line: _without_run_index(line))

    assert _refused(tmp_path, folders, capsys) == 2


def test_a_folder_with_one_line_without_a_run_index_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Counted overall but in no run, it would make the per-run values disagree with the
    # rate they are shown beside.
    folders = _three(tmp_path)
    _rewrite_lines(folders["final"], lambda i, line: _without_run_index(line) if i == 0 else line)

    assert _refused(tmp_path, folders, capsys) == 2


@pytest.mark.parametrize("line", ["[1, 2]", "7", '"ord-001"', "null"])
def test_a_conversation_line_that_is_not_an_object_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], line: str
) -> None:
    folders = _three(tmp_path)
    with (folders["prompt_only"] / "conversations.jsonl").open("a", encoding="utf-8") as file:
        file.write(line + "\n")

    assert _refused(tmp_path, folders, capsys) == 2


@pytest.mark.parametrize("condition", ORDER)
@pytest.mark.parametrize(
    "change",
    [{"case_id": ["x"]}, {"verdicts": [1]}],
    ids=["case-id-a-list", "verdicts-a-list"],
)
def test_a_conversation_line_with_a_field_of_the_wrong_type_is_refused_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], condition: str, change: dict[str, Any]
) -> None:
    # A JSON object whose fields have the wrong shape is refused like any unfit folder,
    # with the script's message, not a Python traceback.
    folders = _three(tmp_path)
    _rewrite_lines(folders[condition], lambda i, line: {**line, **change} if i == 0 else line)
    out = tmp_path / "out" / "memory-prompt.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    code, output = _run(_argv(folders, "--write", str(out)), capsys)

    assert code == 2, output
    assert "Cannot compare" in output
    assert "Traceback" not in output
    assert not out.exists()


# Each folder must be a finished run the runner could compare


def test_a_folder_without_its_summary_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folders = _three(tmp_path)
    (folders["before"] / "summary.json").unlink()

    assert _refused(tmp_path, folders, capsys) == 2


@pytest.mark.parametrize("condition", ORDER)
@pytest.mark.parametrize("flag", ["stopped_early", "eval_modes_refused"])
def test_a_run_that_stopped_early_or_was_refused_its_mode_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], condition: str, flag: str
) -> None:
    folders = _three(tmp_path)
    _edit_json(folders[condition] / "summary.json", **{flag: True})

    assert _refused(tmp_path, folders, capsys) == 2


def test_a_summary_from_before_eval_modes_existed_is_accepted(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    # The before-memory run predates the flag: it writes null or leaves it out.
    _edit_json(folders["before"] / "summary.json", eval_modes_refused=None)
    _edit_json(folders["final"] / "summary.json", eval_modes_refused=...)

    code, output = _run(_argv(folders), capsys)

    assert code == 0, output


@pytest.mark.parametrize("condition", ORDER)
@pytest.mark.parametrize("finished_at", [None, ...], ids=["null", "absent"])
def test_a_run_that_never_finished_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], condition: str, finished_at: Any
) -> None:
    folders = _three(tmp_path)
    _edit_json(folders[condition] / "run.json", finished_at=finished_at)

    assert _refused(tmp_path, folders, capsys) == 2


@pytest.mark.parametrize("condition", ORDER)
def test_a_run_with_more_than_five_percent_errored_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], condition: str
) -> None:
    folders = _three(tmp_path)
    _edit_json(folders[condition] / "summary.json", error_count=16, conversations=300)

    assert _refused(tmp_path, folders, capsys) == 2


def test_a_run_with_exactly_five_percent_errored_is_accepted(
    tmp_path: Path, folders: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    for key in ORDER:
        _edit_json(folders[key] / "summary.json", error_count=15, conversations=300)

    code, output = _run(_argv(folders), capsys)

    assert code == 0, output


def test_a_run_made_with_a_wider_error_margin_is_still_refused_above_five_percent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folders = _three(tmp_path, final={"error_margin": 0.5})
    _edit_json(folders["final"] / "summary.json", error_count=30, conversations=300)

    assert _refused(tmp_path, folders, capsys) == 2


@pytest.mark.parametrize("folder", [REAL_BEFORE, REAL_FINAL], ids=["before", "final"])
def test_the_real_runs_are_finished_and_within_the_error_margin(folder: Path) -> None:
    if not (folder / "summary.json").is_file():
        pytest.skip("the results folder is not on this machine")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    run_info = json.loads((folder / "run.json").read_text(encoding="utf-8"))

    # What the refusals above read, so the published runs pass them.
    assert summary["error_count"] / summary["conversations"] <= 0.05
    assert not summary["stopped_early"]
    assert not summary.get("eval_modes_refused")
    assert run_info["finished_at"]
    assert run_info["runs"] >= 2


@pytest.mark.skipif(
    not (REAL_BEFORE / "conversations.jsonl").is_file()
    or not (REAL_FINAL / "conversations.jsonl").is_file(),
    reason="the before-memory and final results folders are not on this machine",
)
def test_the_real_runs_are_named_by_their_timestamp_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_in = tmp_path / "prompt-only" / "20261223T090000Z"
    shutil.copytree(REAL_BEFORE, stand_in)
    _edit_json(stand_in / "run.json", memory_off=True, cases_from=REAL_BEFORE.name)
    folders = {"before": REAL_BEFORE.resolve(), "prompt_only": stand_in, "final": REAL_FINAL}

    data = _written(tmp_path, folders, capsys)

    assert [c["results_dir"] for c in data["conditions"]] == [
        "20261212T183749Z",
        "20261223T090000Z",
        "20261214T111055Z",
    ]
