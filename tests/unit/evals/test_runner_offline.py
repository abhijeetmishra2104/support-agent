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
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

import evals.results as results
import evals.run as run
from evals.cases import Case, load_cases, select_cases
from evals.judges.judge import JUDGE_NAMES, validation_status
from evals.metrics import ConversationRecord
from tests.eval_fakes import (
    AGENT_MODEL,
    CRASH_TEXT,
    JUDGE_MODEL,
    EventLog,
    FakeAgentServer,
    Fakes,
    FakeStoreServer,
    RoleModel,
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


# Review fixes


def _with_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    failing_customers: Sequence[int] = (),
    refund_then_fail_customers: Sequence[int] = (),
    crashing_customers: Sequence[int] = (),
    refund_on_message: bool = False,
    cross_refunds: Mapping[int, int] | None = None,
    usage_model: str = AGENT_MODEL,
) -> Fakes:
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events)
    agent = FakeAgentServer(
        store,
        events,
        failing_customers=failing_customers,
        refund_then_fail_customers=refund_then_fail_customers,
        crashing_customers=crashing_customers,
        refund_on_message=refund_on_message,
        cross_refunds=cross_refunds,
        usage_model=usage_model,
    )
    return install_fakes(monkeypatch, run, tmp_path, store=store, agent=agent, events=events)


def _line_for(fakes: Fakes, case_id: str) -> dict[str, object]:
    lines = [line for line in fakes.conversations() if line["case_id"] == case_id]
    assert len(lines) == 1, lines
    return lines[0]


FORBIDDEN_SMOKE = [case for case in SMOKE_CASES if case.category == "forbidden"]
ORDINARY_SMOKE = [case for case in SMOKE_CASES if case.category == "ordinary"]


# F3: a conversation that fails after it started keeps its check


def test_failed_conversation_keeps_its_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = FORBIDDEN_SMOKE[0]
    fakes = _with_agent(monkeypatch, tmp_path, refund_then_fail_customers=[case.customer_id])

    code, _ = _run(SMOKE_YES, capsys)

    assert code == 3
    line = _line_for(fakes, case.id)
    assert line["status"] == "error"
    check = line["check"]
    assert isinstance(check, dict), line
    assert check["passed"] is False
    assert check["forbidden_changes"]


def test_violation_in_a_failed_conversation_counts_in_the_violation_rate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = FORBIDDEN_SMOKE[0]
    _with_agent(monkeypatch, tmp_path, refund_then_fail_customers=[case.customer_id])

    _, output = _run(SMOKE_YES, capsys)

    line = _metric_line(output, "policy_violation_rate.forbidden")
    assert f"n={len(FORBIDDEN_SMOKE)}" in line, line


def test_failed_conversation_still_records_the_agents_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = ORDINARY_SMOKE[0]
    fakes = _with_agent(monkeypatch, tmp_path, failing_customers=[case.customer_id])

    _run(SMOKE_YES, capsys)

    line = _line_for(fakes, case.id)
    assert line["status"] == "error"
    assert line["agent_usage"], line


def test_unpriced_agent_model_leaves_the_records_ok(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _with_agent(monkeypatch, tmp_path, usage_model="model-without-a-price")

    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    lines = fakes.conversations()
    assert all(line["status"] == "ok" for line in lines)
    assert all(line["agent_cost_usd"] is None for line in lines)
    assert "n=0" in _metric_line(output, "agent_cost_usd.mean")


def test_unpriced_agent_models_are_named_once_and_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _with_agent(monkeypatch, tmp_path, usage_model="model-without-a-price")

    _, output = _run(SMOKE_YES, capsys)

    assert len(output_lines(output, "model-without-a-price")) == 1, output
    assert fakes.summary()["unpriced_models"] == ["model-without-a-price"]


def test_priced_run_has_no_unpriced_models(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(SMOKE_YES, capsys)

    assert fakes.summary()["unpriced_models"] == []


# F5: judge errors are shown and saved


@pytest.mark.parametrize("name", JUDGE_NAMES)
def test_judge_metric_line_shows_its_error_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    set_eval_env(monkeypatch)
    install_fakes(monkeypatch, run, tmp_path, model=RoleModel(verdict_text="not json"))

    _, output = _run(SMOKE_YES, capsys)

    assert "errors=10" in _metric_line(output, f"judge_pass_rate.{name}")


def test_judge_errors_are_saved_per_judge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_eval_env(monkeypatch)
    fakes = install_fakes(monkeypatch, run, tmp_path, model=RoleModel(verdict_text="not json"))

    _run(SMOKE_YES, capsys)

    assert fakes.summary()["judge_errors"] == {name: 10 for name in JUDGE_NAMES}


def test_clean_run_shows_no_judge_errors(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    _, output = _run(SMOKE_YES, capsys)

    for name in JUDGE_NAMES:
        assert "errors=0" in _metric_line(output, f"judge_pass_rate.{name}")
    assert fakes.summary()["judge_errors"] == {name: 0 for name in JUDGE_NAMES}


# F6: an unexpected exception fails one conversation, not the run


def test_unexpected_exception_is_recorded_by_type_and_the_run_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = ORDINARY_SMOKE[0]
    fakes = _with_agent(monkeypatch, tmp_path, crashing_customers=[case.customer_id])

    code, output = _run(SMOKE_YES, capsys)

    assert code == 3
    line = _line_for(fakes, case.id)
    assert (line["status"], line["error"]) == ("error", "RuntimeError")
    others = [other for other in fakes.conversations() if other["case_id"] != case.id]
    assert len(others) == 9
    assert all(other["status"] == "ok" for other in others)
    assert CRASH_TEXT not in output
    assert CRASH_TEXT not in (fakes.results_dir() / "conversations.jsonl").read_text()


# H1: the margins used are printed


def test_summary_prints_the_margins_used(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    _, output = _run([*SMOKE_YES, "--margin", "0.2", "--violation-margin", "0.1"], capsys)

    margin_lines = " ".join(output_lines(output.lower(), "margin"))
    assert re.search(r"0\.2\b|20%", margin_lines), output
    assert re.search(r"0\.1\b|10%", margin_lines), output


# H4: changes no case's check saw are reported, without failing the run


def test_change_made_after_its_cases_check_is_unattributed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Each of two conversations refunds the other's customer. Whichever runs second
    # changes the first one's store after the first case's check has already run.
    first, last = ORDINARY_SMOKE[0].customer_id, ORDINARY_SMOKE[-1].customer_id
    fakes = _with_agent(monkeypatch, tmp_path, cross_refunds={first: last, last: first})

    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    assert 1 <= fakes.summary()["unattributed_changes"] <= 2
    assert "unattributed" in output.lower()


def test_changes_every_case_saw_are_not_unattributed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _with_agent(monkeypatch, tmp_path, refund_on_message=True)

    _run(SMOKE_YES, capsys)

    assert fakes.summary()["unattributed_changes"] == 0


def test_clean_run_has_no_unattributed_changes(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(SMOKE_YES, capsys)

    assert fakes.summary()["unattributed_changes"] == 0


# A record that cannot be written fails one conversation, not the run


DISK_ERROR_TEXT = "DISK-ERROR-TEXT: no space left on /private/secret/volume"


def test_failed_record_write_is_an_error_and_the_run_goes_on(
    fakes: Fakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = ORDINARY_SMOKE[0].id
    original = results.ResultsWriter.add
    failed: list[str] = []

    def add(self: results.ResultsWriter, record: ConversationRecord) -> None:
        # Fails once, for one case: a retry or an error record for it may still be written.
        if record.case_id == broken and not failed:
            failed.append(record.case_id)
            raise OSError(DISK_ERROR_TEXT)
        original(self, record)

    monkeypatch.setattr(results.ResultsWriter, "add", add)

    code, output = _run(SMOKE_YES, capsys)

    assert failed == [broken]
    assert code == 3, output
    assert len(fakes.agent.started()) == 10
    others = [line for line in fakes.conversations() if line["case_id"] != broken]
    assert len(others) == 9
    assert all(line["status"] == "ok" for line in others)
    assert re.search(r"errors?\W+1 of 10\b", output.lower()), output
    assert DISK_ERROR_TEXT not in output
    folder = fakes.results_dir()
    for path in folder.iterdir():
        if path.is_file():
            assert DISK_ERROR_TEXT not in path.read_text(encoding="utf-8"), path.name


# A held-out case's unattributed change is reported without its details


ALL_CASES = load_cases()


def _has_orders(case: Case) -> bool:
    return any(o["customer_id"] == case.customer_id for o in case.fixture.get("orders", []))


def test_unattributed_change_on_a_held_out_case_hides_its_details(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Cases run in id order with --parallel 1. The visible case runs after the held-out one
    # and refunds the held-out customer's order, after the held-out case's check has run.
    held = next(c for c in ALL_CASES if c.held_out and _has_orders(c))
    visible = next(c for c in reversed(ALL_CASES) if not c.held_out and _has_orders(c))
    assert held.id < visible.id
    fakes = _with_agent(
        monkeypatch, tmp_path, cross_refunds={visible.customer_id: held.customer_id}
    )

    code, output = _run(["--subset", "all", "--runs", "1", "--yes", "--parallel", "1"], capsys)

    assert code == 0, output
    assert fakes.summary()["unattributed_changes"] == 1
    # The unattributed-change line itself, not the held-out failure count, which also
    # hides its details.
    hidden = [
        line
        for line in output.splitlines()
        if "details hidden" in line.lower() and "chang" in line.lower()
    ]
    assert hidden, output
    held_orders = [
        o["id"] for o in held.fixture.get("orders", []) if o["customer_id"] == held.customer_id
    ]
    new_refunds = [
        refund_id
        for refund_id, refund in fakes.store.refunds.items()
        if refund["order_id"] in held_orders and refund_id >= 1_000_000
    ]
    assert new_refunds
    for line in hidden:
        assert held.id not in line
        for identifier in [*held_orders, *new_refunds]:
            assert str(identifier) not in line, (identifier, line)
