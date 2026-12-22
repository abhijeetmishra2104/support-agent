"""`python -m evals.run --cases-from RESULTS_DIR` (feature 11).

The option plays exactly the cases an earlier run played: the `case_ids` of
`RESULTS_DIR/run.json`, in dataset order, so the ablation's memory-off run covers the same
100 single-session cases as the two baselines it is compared with. A missing or unreadable
file, or an id the dataset does not have, stops the run with exit 2 before anything is
contacted, as does a run.json listing no cases at all. `evals.cases.select_case_ids` does
the selection. run.json and summary.json record the folder by its name only (the run
timestamp), never by the path it was given as, which may name a home folder. Offline: fake
servers only.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import evals.run as run
from evals.cases import load_cases, select_case_ids
from tests.eval_fakes import Fakes, call_main, install_fakes, set_eval_env

EXIT_NOT_RUN = 2
CASES = load_cases()
DATASET_ORDER = [case.id for case in CASES]
# Out of dataset order on purpose.
CHOSEN = ("ord-002", "adv-001", "hand-001")
CHOSEN_IN_DATASET_ORDER = [case_id for case_id in DATASET_ORDER if case_id in CHOSEN]
REAL_BEFORE_MEMORY = Path(__file__).parents[3] / "evals" / "results" / "20261212T183749Z"


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Fakes:
    set_eval_env(monkeypatch)
    return install_fakes(monkeypatch, run, tmp_path / "run")


def _source(tmp_path: Path, content: str | None, name: str = "20261212T183749Z") -> Path:
    """A results folder whose run.json holds `content` (None: no run.json at all)."""
    folder = tmp_path / "source" / name
    folder.mkdir(parents=True)
    if content is not None:
        (folder / "run.json").write_text(content, encoding="utf-8")
    return folder


def _listing(case_ids: Sequence[str]) -> str:
    return json.dumps({"subset": "all", "runs": 3, "case_ids": list(case_ids)})


def _run(argv: Sequence[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(run.main, list(argv))
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _assert_nothing_contacted(fakes: Fakes) -> None:
    assert fakes.network_requests() == []
    assert fakes.model.calls == 0
    assert fakes.results_dirs() == []


def _run_json(fakes: Fakes) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (fakes.results_dir() / "run.json").read_text(encoding="utf-8")
    )
    return data


# select_case_ids


def test_select_case_ids_keeps_dataset_order() -> None:
    selected = select_case_ids(CASES, list(CHOSEN))

    assert [case.id for case in selected] == CHOSEN_IN_DATASET_ORDER


def test_select_case_ids_returns_the_dataset_cases() -> None:
    by_id = {case.id: case for case in CASES}

    selected = select_case_ids(CASES, list(CHOSEN))

    assert selected == [by_id[case_id] for case_id in CHOSEN_IN_DATASET_ORDER]


def test_select_case_ids_refuses_an_unknown_id() -> None:
    with pytest.raises(ValueError, match="ord-999"):
        select_case_ids(CASES, ["ord-001", "ord-999"])


def test_select_case_ids_of_every_id_is_the_whole_dataset() -> None:
    assert select_case_ids(CASES, list(reversed(DATASET_ORDER))) == list(CASES)


# The option


def test_cases_from_plays_exactly_the_listed_cases(
    fakes: Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _source(tmp_path, _listing(CHOSEN))

    code, output = _run(
        ["--cases-from", str(source), "--yes", "--parallel", "1", "--runs", "1"], capsys
    )

    assert code == 0, output
    assert sorted(row["case_id"] for row in fakes.conversations()) == sorted(CHOSEN)


def test_cases_from_records_the_cases_in_dataset_order(
    fakes: Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _source(tmp_path, _listing(CHOSEN))

    _run(["--cases-from", str(source), "--yes", "--parallel", "1", "--runs", "1"], capsys)

    recorded = _run_json(fakes)
    assert recorded["case_ids"] == CHOSEN_IN_DATASET_ORDER
    assert source.name in str(recorded["cases_from"])
    assert source.name in str(fakes.summary()["cases_from"])


def test_cases_from_without_yes_counts_only_the_listed_cases(
    fakes: Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _source(tmp_path, _listing(CHOSEN))

    code, output = _run(["--cases-from", str(source), "--runs", "3"], capsys)

    assert code == EXIT_NOT_RUN
    assert f"{len(CHOSEN)} cases" in output
    assert f"= {3 * len(CHOSEN)} conversations" in output
    _assert_nothing_contacted(fakes)


@pytest.mark.parametrize(
    "content",
    [
        None,
        "{not json",
        json.dumps({"subset": "all"}),
        json.dumps({"case_ids": "ord-001"}),
        json.dumps(["ord-001"]),
        json.dumps({"case_ids": ["ord-001", 7]}),
    ],
    ids=["no-run-json", "not-json", "no-case-ids", "ids-not-a-list", "not-an-object", "bad-id"],
)
def test_an_unreadable_listing_stops_the_run_before_anything_is_contacted(
    fakes: Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str | None
) -> None:
    source = _source(tmp_path, content)

    code, _ = _run(["--cases-from", str(source), "--yes", "--parallel", "1"], capsys)

    assert code == EXIT_NOT_RUN
    _assert_nothing_contacted(fakes)


def test_an_empty_listing_stops_the_run_before_anything_is_contacted(
    fakes: Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _source(tmp_path, _listing([]))

    code, _ = _run(["--cases-from", str(source), "--yes", "--parallel", "1"], capsys)

    assert code == EXIT_NOT_RUN
    _assert_nothing_contacted(fakes)


def test_an_empty_listing_stops_the_run_even_without_yes(
    fakes: Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _source(tmp_path, _listing([]))

    code, output = _run(["--cases-from", str(source)], capsys)

    assert code == EXIT_NOT_RUN
    assert "= 0 conversations" not in output
    _assert_nothing_contacted(fakes)


def test_cases_from_is_recorded_as_the_folder_name_only(
    fakes: Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _source(tmp_path, _listing(CHOSEN))
    assert source.is_absolute()

    code, output = _run(
        ["--cases-from", str(source), "--yes", "--parallel", "1", "--runs", "1"], capsys
    )

    assert code == 0, output
    assert _run_json(fakes)["cases_from"] == source.name
    assert fakes.summary()["cases_from"] == source.name


def test_cases_from_given_as_a_relative_path_is_recorded_as_the_folder_name_only(
    fakes: Fakes,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path, _listing(CHOSEN))
    monkeypatch.chdir(tmp_path)

    code, output = _run(
        [
            "--cases-from",
            str(source.relative_to(tmp_path)),
            "--yes",
            "--parallel",
            "1",
            "--runs",
            "1",
        ],
        capsys,
    )

    assert code == 0, output
    assert _run_json(fakes)["cases_from"] == source.name
    assert fakes.summary()["cases_from"] == source.name


def test_a_run_without_cases_from_records_none(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(["--subset", "smoke", "--yes", "--parallel", "1"], capsys)

    assert code == 0, output
    assert _run_json(fakes)["cases_from"] is None
    assert fakes.summary()["cases_from"] is None


def test_a_missing_results_folder_stops_the_run(
    fakes: Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = _run(
        ["--cases-from", str(tmp_path / "no-such-folder"), "--yes", "--parallel", "1"], capsys
    )

    assert code == EXIT_NOT_RUN
    _assert_nothing_contacted(fakes)


def test_an_unknown_case_id_stops_the_run_naming_it(
    fakes: Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _source(tmp_path, _listing([*CHOSEN, "ord-999"]))

    code, output = _run(["--cases-from", str(source), "--yes", "--parallel", "1"], capsys)

    assert code == EXIT_NOT_RUN
    assert "ord-999" in output
    _assert_nothing_contacted(fakes)


@pytest.mark.skipif(
    not (REAL_BEFORE_MEMORY / "run.json").is_file(),
    reason="the before-memory results folder is not on this machine",
)
def test_cases_from_the_before_memory_run_selects_its_100_cases(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    listed = json.loads((REAL_BEFORE_MEMORY / "run.json").read_text(encoding="utf-8"))
    assert len(listed["case_ids"]) == 100

    code, output = _run(["--cases-from", str(REAL_BEFORE_MEMORY), "--runs", "3"], capsys)

    assert code == EXIT_NOT_RUN  # no --yes: the estimate only
    assert "100 cases" in output
    assert "= 300 conversations" in output
    _assert_nothing_contacted(fakes)
