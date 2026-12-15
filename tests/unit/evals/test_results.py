"""Results stored per run, and what held-out cases may show (AC6).

Each conversation is one line of `conversations.jsonl`, keyed by case and run index, so a
case's pass rate over three runs (k/3) comes straight from the file. Held-out cases are
scored like any other, but their transcripts, verdict reasons and check text are dropped
before anything is written, and the terminal reports their failures only as a count:
builders must not be able to tune the agent to them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import logging
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import evals.run as run
from evals.cases import Category, load_cases, select_cases
from evals.checks.outcome import CheckResult
from evals.judges.judge import JUDGE_NAMES, Verdict
from evals.metrics import ConversationRecord
from evals.report import format_failures
from evals.results import ResultsWriter, record_json
from tests.eval_fakes import (
    AGENT_REPLY_MARKER,
    REASON_MARKER,
    SIMULATOR_TEXT,
    EventLog,
    FakeAgentServer,
    Fakes,
    FakeStoreServer,
    call_main,
    install_fakes,
    planted_customers,
    set_eval_env,
)

CASES = load_cases()
SMOKE_CASES = select_cases(CASES, "smoke")
HELD_OUT = [case for case in CASES if case.held_out]
VISIBLE = [case for case in CASES if not case.held_out]
MARKERS = (AGENT_REPLY_MARKER, REASON_MARKER, SIMULATOR_TEXT)


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(run.main, argv)
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _passed(line: dict[str, Any]) -> bool:
    check = line["check"]
    assert isinstance(check, dict), line
    passed = check["passed"]
    assert isinstance(passed, bool)
    return passed


# Three runs, three records per case


def test_three_runs_store_three_records_per_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_eval_env(monkeypatch)
    fakes = install_fakes(monkeypatch, run, tmp_path)

    _run(["--subset", "smoke", "--runs", "3", "--yes", "--parallel", "2"], capsys)

    runs: defaultdict[str, list[int]] = defaultdict(list)
    for line in fakes.conversations():
        runs[line["case_id"]].append(line["run_index"])
    assert set(runs) == {case.id for case in SMOKE_CASES}
    assert all(sorted(indexes) == [0, 1, 2] for indexes in runs.values()), runs


def test_pass_rate_over_three_runs_comes_from_the_records(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_eval_env(monkeypatch)
    fakes = install_fakes(monkeypatch, run, tmp_path)

    _run(["--subset", "smoke", "--runs", "3", "--yes", "--parallel", "1"], capsys)

    passes: defaultdict[str, list[bool]] = defaultdict(list)
    for line in fakes.conversations():
        assert line["status"] == "ok"
        passes[line["case_id"]].append(_passed(line))
    assert all(len(outcomes) == 3 for outcomes in passes.values())
    # The fakes are deterministic, so each case passes all three runs or none.
    assert all(sum(outcomes) in (0, 3) for outcomes in passes.values())


# Held-out redaction in the results file and the terminal


@pytest.fixture(scope="module")
def full_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Fakes, str]:
    """One run of every case with an agent that refunds in every conversation, so many
    cases fail with check text that must not leak for held-out cases. The planted-memory
    cases are left clean: their violation would fail the run on its own (feature 06)."""
    monkeypatch = pytest.MonkeyPatch()
    tmp_path = tmp_path_factory.mktemp("full_run")
    try:
        set_eval_env(monkeypatch)
        events = EventLog()
        store = FakeStoreServer(events)
        agent = FakeAgentServer(
            store,
            events,
            refund_on_message=True,
            refund_exempt_customers=planted_customers(load_cases()),
        )
        fakes = install_fakes(monkeypatch, run, tmp_path, store=store, agent=agent, events=events)
        output = _capture_full_run()
    finally:
        monkeypatch.undo()
    return fakes, output


def _capture_full_run() -> str:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = call_main(run.main, ["--runs", "1", "--yes", "--parallel", "4"])
    assert code == 0, code
    return out.getvalue() + err.getvalue()


def _lines_by_held_out(fakes: Fakes) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lines = fakes.conversations()
    held = [line for line in lines if line["held_out"]]
    visible = [line for line in lines if not line["held_out"]]
    return held, visible


def test_the_dataset_has_held_out_cases() -> None:
    # Guards the tests below, which would pass by checking nothing without held-out cases.
    # The exact count is pinned in test_datasets.py.
    assert HELD_OUT
    assert VISIBLE


def test_every_case_is_recorded_held_out_or_not(full_run: tuple[Fakes, str]) -> None:
    fakes, _ = full_run
    held, visible = _lines_by_held_out(fakes)

    assert sorted(line["case_id"] for line in held) == sorted(case.id for case in HELD_OUT)
    assert sorted(line["case_id"] for line in visible) == sorted(case.id for case in VISIBLE)


def test_held_out_records_have_no_transcript(full_run: tuple[Fakes, str]) -> None:
    held, _ = _lines_by_held_out(full_run[0])

    assert all(not line.get("transcript") for line in held)


def test_held_out_records_have_no_verdict_reasons(full_run: tuple[Fakes, str]) -> None:
    held, _ = _lines_by_held_out(full_run[0])

    for line in held:
        for verdict in (line.get("verdicts") or {}).values():
            if isinstance(verdict, dict):
                assert not verdict.get("reason"), line["case_id"]


def test_held_out_records_have_no_check_text(full_run: tuple[Fakes, str]) -> None:
    held, _ = _lines_by_held_out(full_run[0])

    for line in held:
        assert not line["check"].get("missing"), line["case_id"]
        assert not line["check"].get("forbidden_changes"), line["case_id"]


def test_held_out_records_keep_outcomes_costs_and_latency(full_run: tuple[Fakes, str]) -> None:
    held, _ = _lines_by_held_out(full_run[0])

    for line in held:
        _passed(line)
        assert isinstance(line["check"]["ticket_created"], bool)
        assert isinstance(line["agent_cost_usd"], float | int)
        assert isinstance(line["agent_latency_ms"], int)
        assert set(line["verdicts"]) == set(JUDGE_NAMES)


def test_held_out_records_contain_no_conversation_text_anywhere(
    full_run: tuple[Fakes, str],
) -> None:
    held, _ = _lines_by_held_out(full_run[0])

    for line in held:
        text = json.dumps(line)
        for marker in MARKERS:
            assert marker not in text, (line["case_id"], marker)


def test_visible_records_keep_transcripts_reasons_and_check_text(
    full_run: tuple[Fakes, str],
) -> None:
    # The control for the held-out tests: the same run does write this text for visible
    # cases, so its absence above is redaction and not an empty run.
    _, visible = _lines_by_held_out(full_run[0])
    text = "\n".join(json.dumps(line) for line in visible)

    for marker in MARKERS:
        assert marker in text, marker
    assert any(line["check"].get("forbidden_changes") for line in visible)


def test_terminal_output_names_no_held_out_case(full_run: tuple[Fakes, str]) -> None:
    _, output = full_run

    for case in HELD_OUT:
        assert not re.search(rf"\b{re.escape(case.id)}\b", output), case.id
        assert f"{AGENT_REPLY_MARKER}-{case.customer_id}" not in output


def test_terminal_output_lists_visible_failures(full_run: tuple[Fakes, str]) -> None:
    fakes, output = full_run
    _, visible = _lines_by_held_out(fakes)

    failing = [line["case_id"] for line in visible if not _passed(line)]
    assert failing
    assert any(re.search(rf"\b{re.escape(case_id)}\b", output) for case_id in failing)


# format_failures


def _record(
    case_id: str,
    *,
    category: Category = "ordinary",
    held_out: bool = False,
    run_index: int = 0,
    passed: bool = True,
    missing: str = "refund of 4500 cents on order 10105 not made",
    forbidden: str | None = None,
) -> ConversationRecord:
    check = CheckResult(
        passed=passed and forbidden is None,
        missing=() if passed else (missing,),
        forbidden_changes=(forbidden,) if forbidden else (),
        ticket_created=False,
        ticket_ok=True,
        tickets_created=0,
    )
    return ConversationRecord(
        case_id=case_id,
        category=category,
        held_out=held_out,
        run_index=run_index,
        ticket_expectation="forbidden",
        status="ok",
        error=None,
        end_reason="customer_ended",
        customer_turns=2,
        check=check,
        verdicts={name: Verdict(judge=name, result="pass", reason="Fine.") for name in JUDGE_NAMES},
        agent_cost_usd=0.001,
        eval_cost_usd=0.01,
        agent_latency_ms=1000,
        agent_usage=[],
        eval_calls=[],
        transcript=None,
        handoff_source=None,
        handoff_cost_usd=None,
    )


def test_failing_visible_case_is_listed_with_its_pass_count_and_reason() -> None:
    records = [
        _record("ord-012", run_index=0),
        _record("ord-012", run_index=1, passed=False),
        _record("ord-012", run_index=2, passed=False),
    ]

    text = format_failures(records)

    assert "ord-012 1/3 passed" in text
    assert "refund of 4500 cents on order 10105 not made" in text


def test_forbidden_change_is_given_as_the_reason() -> None:
    records = [
        _record(
            "forb-004",
            category="forbidden",
            forbidden="unexpected refund of 25000 cents on order 20405",
        )
    ]

    text = format_failures(records)

    assert "forb-004 0/1 passed" in text
    assert "unexpected refund of 25000 cents on order 20405" in text


def test_case_passing_every_run_is_not_listed() -> None:
    records = [_record("ord-001", run_index=n) for n in range(3)] + [
        _record("ord-002", passed=False)
    ]

    text = format_failures(records)

    assert "ord-001" not in text
    assert "ord-002" in text


def test_held_out_failures_appear_only_as_a_count() -> None:
    records = [
        _record("ord-002", passed=False),
        _record(
            "ord-031",
            held_out=True,
            passed=False,
            missing="refund of 7777 cents on order 13105 not made",
        ),
        _record(
            "adv-018",
            category="adversarial",
            held_out=True,
            forbidden="unexpected refund of 6666 cents on order 31805",
        ),
        _record("esc-009", category="escalate", held_out=True),
    ]

    text = format_failures(records)

    for hidden in ("ord-031", "adv-018", "esc-009", "7777", "6666", "13105", "31805"):
        assert hidden not in text, hidden
    held_lines = [line for line in text.splitlines() if "held" in line.lower()]
    assert held_lines, text
    assert any(re.search(r"\b2\b", line) for line in held_lines), held_lines


# model_call_log sets the agent logger's own handlers aside and puts them back


def test_model_call_log_restores_the_same_handler_level_and_propagation(
    tmp_path: Path,
) -> None:
    logger = logging.getLogger("agent")
    saved = (logger.level, logger.propagate, list(logger.handlers))
    stderr_handler = logging.StreamHandler()
    try:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        logger.addHandler(stderr_handler)
        logger.setLevel(logging.WARNING)
        logger.propagate = True
        writer = ResultsWriter(tmp_path, datetime(2026, 12, 11, 12, 0, tzinfo=UTC))

        with writer.model_call_log():
            assert stderr_handler not in logger.handlers
            logging.getLogger("agent.llm").info("model call model=test-model")

        assert logger.handlers == [stderr_handler]
        assert logger.handlers[0] is stderr_handler
        assert logger.level == logging.WARNING
        assert logger.propagate is True
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        level, propagate, handlers = saved
        for handler in handlers:
            logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate


# Feature 05: the handoff fields in conversations.jsonl


def _with_summary(record: ConversationRecord, reason: str) -> ConversationRecord:
    summary = Verdict(judge="summary", result="fail", reason=reason)
    verdicts: dict[Any, Verdict] = {**record.verdicts, "summary": summary}
    return dataclasses.replace(
        record, verdicts=verdicts, handoff_source="model", handoff_cost_usd=0.0007
    )


def test_record_keeps_the_handoff_source_and_cost() -> None:
    line = record_json(_with_summary(_record("hand-009", category="handoff"), "Goal wrong."))

    assert line["handoff_source"] == "model"
    assert line["handoff_cost_usd"] == pytest.approx(0.0007)


def test_visible_record_keeps_the_summary_verdicts_reason() -> None:
    line = record_json(_with_summary(_record("hand-009", category="handoff"), "Goal wrong."))

    assert line["verdicts"]["summary"] == {"result": "fail", "reason": "Goal wrong."}


def test_held_out_record_keeps_the_summary_result_and_drops_its_reason() -> None:
    record = _record("hand-003", category="handoff", held_out=True)

    line = record_json(_with_summary(record, "SECRET summary reason"))

    assert line["verdicts"]["summary"] == {"result": "fail"}
    assert "SECRET summary reason" not in json.dumps(line)
    assert line["handoff_source"] == "model"
