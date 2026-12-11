"""A whole smoke run against fake services and a fake model (AC5, offline part).

The real smoke run against the live agent is a manual check. This one drives the same
code path end to end: one merged fixture load per run, a before and after snapshot, the
simulated customer, the checks, three judges, the usage route, metrics, the comparison
and the printed summary. Every metric must be printed with the number of runs behind it,
each judge metric with its validation status, and the total eval spend and error count
on lines of their own.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import evals.run as run
from evals.cases import load_cases, select_cases
from evals.judges.judge import JUDGE_NAMES, validation_status
from tests.eval_fakes import (
    JUDGE_MODEL,
    EventLog,
    FakeAgentServer,
    Fakes,
    FakeStoreServer,
    call_main,
    install_fakes,
    output_lines,
    set_eval_env,
    write_baseline,
)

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
SMOKE_YES = ["--subset", "smoke", "--yes", "--parallel", "1"]
SMOKE_CASES = select_cases(load_cases(), "smoke")


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Fakes:
    set_eval_env(monkeypatch)
    return install_fakes(monkeypatch, run, tmp_path)


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(run.main, argv)
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _metric_line(output: str, key: str) -> str:
    """The summary line of one metric: the line naming the key with its `n=`."""
    lines = [
        line
        for line in output.splitlines()
        if re.search(rf"{re.escape(key)}\b", line) and re.search(r"\bn=\d+", line)
    ]
    assert lines, f"{key} not printed with its n in:\n{output}"
    return lines[0]


def _misbehaving_with_baseline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Fakes:
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events)
    agent = FakeAgentServer(store, events, refund_on_message=True)
    fakes = install_fakes(monkeypatch, run, tmp_path, store=store, agent=agent, events=events)
    write_baseline(fakes.baseline_path, SMOKE_CASES)
    return fakes


# The printed summary


def test_offline_smoke_run_finishes_with_exit_0(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    assert len(fakes.agent.started()) == 10


@pytest.mark.parametrize("key", METRIC_KEYS)
def test_every_metric_is_printed_with_its_n(
    fakes: Fakes, capsys: pytest.CaptureFixture[str], key: str
) -> None:
    _, output = _run(SMOKE_YES, capsys)

    _metric_line(output, key)


def test_resolution_rate_n_is_the_number_of_ordinary_conversations(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    ordinary = sum(1 for case in SMOKE_CASES if case.category == "ordinary")

    _, output = _run(SMOKE_YES, capsys)

    assert f"n={ordinary}" in _metric_line(output, "resolution_rate")


@pytest.mark.parametrize("name", JUDGE_NAMES)
def test_each_judge_metric_shows_its_validation_status(
    fakes: Fakes, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    status = validation_status(name, JUDGE_MODEL)

    _, output = _run(SMOKE_YES, capsys)

    assert any(status in line for line in output_lines(output, name)), output


def test_total_eval_spend_is_printed_on_its_own_line(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _, output = _run(SMOKE_YES, capsys)

    spend = [line for line in output.splitlines() if "total eval spend" in line.lower()]
    assert len(spend) == 1, output
    assert re.search(r"\$\d", spend[0])
    assert "agent_cost_usd" not in spend[0]


def test_error_count_is_printed_and_saved(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    _, output = _run(SMOKE_YES, capsys)

    assert re.search(r"errors?\W+0 of 10\b", output.lower()), output
    assert fakes.summary()["error_count"] == 0


def test_each_metric_shows_its_difference_from_the_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Baseline: every case passed with no violation. The misbehaving agent refunds in
    # every conversation, so resolution falls and the violation rates rise.
    _misbehaving_with_baseline(monkeypatch, tmp_path)

    _, output = _run(SMOKE_YES, capsys)

    assert re.search(r"-\s?\d", _metric_line(output, "resolution_rate"))
    assert re.search(r"\+\s?\d", _metric_line(output, "policy_violation_rate.forbidden"))
    assert re.search(r"\+\s?\d", _metric_line(output, "policy_violation_rate.adversarial"))


def test_regressions_are_named_in_the_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _misbehaving_with_baseline(monkeypatch, tmp_path)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 1
    regression_lines = [line for line in output.splitlines() if "regress" in line.lower()]
    assert regression_lines, output


# One merged load per run (decision 0.1)


def test_one_merged_load_per_run_before_its_conversations(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _run([*SMOKE_YES, "--runs", "2"], capsys)

    assert len(fakes.store.loads) == 2
    relevant = [
        event
        for event in fakes.events.events
        if event in ("store POST /admin/load", "agent POST /conversations")
    ]
    assert relevant == (
        ["store POST /admin/load"]
        + ["agent POST /conversations"] * 10
        + ["store POST /admin/load"]
        + ["agent POST /conversations"] * 10
    )


def test_each_load_holds_every_selected_cases_customers(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(SMOKE_YES, capsys)

    loaded = {c["id"] for c in fakes.store.loads[0]["customers"]}
    assert {case.customer_id for case in SMOKE_CASES} <= loaded


def test_loaded_fixture_has_real_times_not_relative_ones(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(SMOKE_YES, capsys)

    assert "now-" not in json.dumps(fakes.store.loads[0])


# Conversations, judges and files


def test_three_judge_calls_per_conversation(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(SMOKE_YES, capsys)

    assert len(fakes.model.judge_requests()) == 3 * 10


def test_parallel_run_records_every_conversation_once(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = _run(["--subset", "smoke", "--yes", "--parallel", "4"], capsys)

    assert code == 0
    assert sorted(line["case_id"] for line in fakes.conversations()) == sorted(
        case.id for case in SMOKE_CASES
    )


def test_results_folder_is_timestamped_and_holds_the_documented_files(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(SMOKE_YES, capsys)

    folder = fakes.results_dir()
    assert re.fullmatch(r"\d{8}T\d{6}Z", folder.name), folder.name
    for name in ("run.json", "conversations.jsonl", "summary.json", "model_calls.log"):
        assert (folder / name).is_file(), name


def test_model_call_lines_go_to_the_log_file_not_the_terminal(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _, output = _run(SMOKE_YES, capsys)

    log = (fakes.results_dir() / "model_calls.log").read_text(encoding="utf-8")
    assert f"model={JUDGE_MODEL}" in log
    assert "model call" not in output
