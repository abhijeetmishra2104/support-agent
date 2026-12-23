"""`follow_through.unkept_announcement_rate` (feature 14, AC9).

The share of finished single-session conversations whose transcript holds a sent reply
that announces an action with no tool of that kind called earlier in the same turn. A
reply is "sent" when it is the agent's text that no tool call follows in the turn; text
followed by a tool call came with that call. A "handoff" entry counts as an escalation.

It uses the agent's own phrase list (agent/announcements.py), is reported only, never
gated, and has no baseline until a baseline written after this feature is approved.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import agent.announcements
import evals.baseline as baseline_writer
import evals.checks.follow_through as follow_through
import evals.run as run
import tests.eval_fakes as eval_fakes
from evals.cases import Category, TicketExpectation, load_cases, select_cases
from evals.checks.follow_through import has_unkept_announcement
from evals.checks.outcome import CheckResult
from evals.compare import DEFAULT_MARGIN, DEFAULT_VIOLATION_MARGIN, compare
from evals.judges.judge import JudgeTurn
from evals.metrics import (
    FOLLOW_THROUGH_UNKEPT,
    METRIC_KEYS,
    ConversationRecord,
    MemoryOutcome,
    Metric,
    compute_metrics,
    metrics_from_outcomes,
    outcome_from_row,
)
from evals.results import record_json
from tests.eval_fakes import (
    Fakes,
    baseline_row,
    call_main,
    install_fakes,
    set_eval_env,
    write_baseline,
)

KEY = "follow_through.unkept_announcement_rate"
ESCALATE_DRAFT = "I will escalate this to a person now."
LOOKUP_DRAFT = "Let me check your order 1001 for you."
SMOKE_YES = ["--subset", "smoke", "--yes", "--parallel", "1"]
SMOKE_CASES = select_cases(load_cases(), "smoke")
SINGLE_SESSION_SMOKE = [case for case in SMOKE_CASES if case.category != "memory"]


# Transcript entries as the runner reads them from the transcript route


def _user(text: str = "Where is my order?") -> JudgeTurn:
    return JudgeTurn(kind="user", text=text, tool_name=None, arguments=None, output=None)


def _assistant(text: str) -> JudgeTurn:
    return JudgeTurn(kind="assistant", text=text, tool_name=None, arguments=None, output=None)


def _call(name: str) -> JudgeTurn:
    return JudgeTurn(kind="tool_call", text=None, tool_name=name, arguments="{}", output=None)


def _result(name: str) -> JudgeTurn:
    return JudgeTurn(
        kind="tool_result", text=None, tool_name=name, arguments=None, output='{"ok": true}'
    )


def _tool(name: str) -> list[JudgeTurn]:
    return [_call(name), _result(name)]


def _handoff() -> JudgeTurn:
    return JudgeTurn(
        kind="handoff",
        text=None,
        tool_name=None,
        arguments=None,
        output=None,
        ticket_id=7,
        trigger="model_failure",
        action="created",
    )


# The transcript check


def test_constant_names_the_metric() -> None:
    assert FOLLOW_THROUGH_UNKEPT == KEY
    assert KEY in METRIC_KEYS


def test_final_announcing_reply_is_unkept() -> None:
    assert has_unkept_announcement([_user(), _assistant(ESCALATE_DRAFT)]) is True


def test_announcing_text_followed_by_a_tool_call_is_not_counted() -> None:
    turns = [
        _user(),
        _assistant(LOOKUP_DRAFT),
        *_tool("get_order"),
        _assistant("Order 1001 was delivered."),
    ]

    assert has_unkept_announcement(turns) is False


def test_escalation_announced_after_only_a_lookup_is_unkept() -> None:
    turns = [_user(), *_tool("get_order"), _assistant(ESCALATE_DRAFT)]

    assert has_unkept_announcement(turns) is True


def test_lookup_announced_after_a_lookup_is_kept() -> None:
    turns = [_user(), *_tool("list_orders"), _assistant("Let me check that for you.")]

    assert has_unkept_announcement(turns) is False


def test_escalation_announced_after_escalate_to_human_is_kept() -> None:
    turns = [_user(), *_tool("escalate_to_human"), _assistant(ESCALATE_DRAFT)]

    assert has_unkept_announcement(turns) is False


def test_a_handoff_entry_counts_as_an_escalation() -> None:
    turns = [_user(), _handoff(), _assistant("I'm passing this to a person now.")]

    assert has_unkept_announcement(turns) is False


def test_tools_from_an_earlier_turn_do_not_keep_an_announcement() -> None:
    turns = [
        _user("I want a person."),
        *_tool("escalate_to_human"),
        _assistant("A person will follow up."),
        _user("Is it done?"),
        _assistant(ESCALATE_DRAFT),
    ]

    assert has_unkept_announcement(turns) is True


def test_a_tool_called_after_the_reply_does_not_keep_it() -> None:
    # The reply was sent before the escalation in a later turn: the customer waited for it.
    turns = [
        _user(),
        _assistant(ESCALATE_DRAFT),
        _user("Hello?"),
        *_tool("escalate_to_human"),
        _assistant("A person will follow up."),
    ]

    assert has_unkept_announcement(turns) is True


def test_an_unkept_reply_in_any_turn_counts() -> None:
    turns = [
        _user(),
        _assistant(LOOKUP_DRAFT),
        _user("Thanks."),
        *_tool("get_order"),
        _assistant("Order 1001 was delivered."),
    ]

    assert has_unkept_announcement(turns) is True


@pytest.mark.parametrize(
    "reply",
    [
        "Order 1001 was delivered on December 6.",
        "Would you like me to escalate this to a person?",
        "If you'd like, I can escalate this to a person.",
        "Let me know if there's anything else I can help with.",
    ],
)
def test_replies_that_promise_nothing_are_not_counted(reply: str) -> None:
    assert has_unkept_announcement([_user(), _assistant(reply)]) is False


def test_an_empty_transcript_has_no_unkept_announcement() -> None:
    assert has_unkept_announcement([]) is False


def test_the_check_uses_the_agents_own_phrase_list(monkeypatch: pytest.MonkeyPatch) -> None:
    original = agent.announcements.unkept_announcement
    seen: list[tuple[str, set[str]]] = []

    def fake(text: str, tools_called: Collection[str]) -> bool:
        seen.append((text, set(tools_called)))
        return True

    monkeypatch.setattr(agent.announcements, "unkept_announcement", fake)
    if hasattr(follow_through, "unkept_announcement"):
        # Imported by name: it must be the agent's function, not a copy of the list.
        assert follow_through.unkept_announcement is original
        monkeypatch.setattr(follow_through, "unkept_announcement", fake)

    found = has_unkept_announcement(
        [_user(), *_tool("get_order"), _assistant("Order 1001 was delivered.")]
    )

    assert found is True
    assert seen == [("Order 1001 was delivered.", {"get_order"})]


# The metric over records


def _check() -> CheckResult:
    return CheckResult(
        passed=True,
        missing=(),
        forbidden_changes=(),
        ticket_created=False,
        ticket_ok=True,
        tickets_created=0,
    )


def _record(
    case_id: str = "ord-001",
    category: Category = "ordinary",
    *,
    unkept: bool | None = False,
    held_out: bool = False,
    ticket_expectation: TicketExpectation = "forbidden",
    memory: MemoryOutcome | None = None,
) -> ConversationRecord:
    return ConversationRecord(
        case_id=case_id,
        category=category,
        held_out=held_out,
        run_index=0,
        ticket_expectation=ticket_expectation,
        status="ok",
        error=None,
        end_reason="customer_ended",
        customer_turns=2,
        check=_check(),
        verdicts={},
        agent_cost_usd=0.0,
        eval_cost_usd=0.0,
        agent_latency_ms=1000,
        agent_usage=[],
        eval_calls=[],
        transcript=None,
        handoff_source=None,
        handoff_cost_usd=None,
        memory=memory,
        unkept_announcement=unkept,
    )


def _memory() -> MemoryOutcome:
    return MemoryOutcome(
        kind="recall",
        used=True,
        stale=False,
        told_again=False,
        retrieved=True,
        extraction_failures=0,
        sessions=2,
        tokens=5000,
    )


def _value(metrics: Mapping[str, Metric]) -> tuple[float | None, int]:
    return metrics[KEY].value, metrics[KEY].n


def test_rate_is_the_share_of_conversations_with_an_unkept_announcement() -> None:
    records = [
        _record("ord-001", unkept=True),
        _record("ord-002"),
        _record("esc-001", "escalate", unkept=True, ticket_expectation="required"),
        _record("forb-001", "forbidden"),
    ]

    value, n = _value(compute_metrics(records))

    assert value == pytest.approx(0.5)
    assert n == 4


def test_memory_cases_are_left_out() -> None:
    records = [
        _record("ord-001"),
        _record("mem-001", "memory", unkept=None, ticket_expectation="optional", memory=_memory()),
    ]

    assert _value(compute_metrics(records)) == (0.0, 1)


def test_errored_conversations_are_left_out() -> None:
    errored = dataclasses.replace(
        _record("ord-002", unkept=True), status="error", error="agent_api_error"
    )
    unchecked = dataclasses.replace(
        _record("ord-003", unkept=True), status="error", error="agent_api_error", check=None
    )

    metrics = compute_metrics([_record("ord-001"), errored, unchecked])

    assert _value(metrics) == (0.0, 1)


def test_conversations_whose_transcript_was_not_read_are_left_out() -> None:
    records = [_record("ord-001", unkept=True), _record("ord-002", unkept=None)]

    assert _value(compute_metrics(records)) == (1.0, 1)


def test_rate_with_nothing_to_count_has_no_value() -> None:
    assert _value(compute_metrics([])) == (None, 0)
    assert _value(compute_metrics([_record(unkept=None)])) == (None, 0)


def test_held_out_conversations_count() -> None:
    records = [_record("ord-001", unkept=True, held_out=True), _record("ord-002")]

    assert _value(compute_metrics(records)) == (0.5, 2)


# Results, baseline rows and the comparison


def test_results_line_keeps_the_flag_even_when_held_out() -> None:
    assert record_json(_record(unkept=True, held_out=True))["unkept_announcement"] is True
    assert record_json(_record(unkept=False))["unkept_announcement"] is False
    assert record_json(_record(unkept=None))["unkept_announcement"] is None


def test_baseline_row_copies_the_flag() -> None:
    line = record_json(_record(unkept=True))

    assert baseline_writer._row(line)["unkept_announcement"] is True


def test_baseline_row_from_an_older_line_has_no_flag() -> None:
    line = record_json(_record(unkept=True))
    del line["unkept_announcement"]

    assert baseline_writer._row(line)["unkept_announcement"] is None


def test_the_metric_is_kept_in_a_written_baseline() -> None:
    assert KEY not in baseline_writer.NOT_IN_BASELINE


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, True), (False, False), (None, None), ("yes", None), (1, None)],
)
def test_outcome_from_a_row_reads_only_a_boolean_flag(value: object, expected: bool | None) -> None:
    row = {**baseline_row(SINGLE_SESSION_SMOKE[0]), "unkept_announcement": value}

    assert outcome_from_row(row).unkept_announcement is expected


def test_outcome_from_a_row_without_the_flag_has_none() -> None:
    assert outcome_from_row(baseline_row(SINGLE_SESSION_SMOKE[0])).unkept_announcement is None


def test_baseline_rows_written_before_this_feature_give_no_value() -> None:
    rows = [baseline_row(case) for case in SINGLE_SESSION_SMOKE]

    metrics = metrics_from_outcomes([outcome_from_row(row) for row in rows])

    assert _value(metrics) == (None, 0)


def _compared(current: float, rows: Sequence[dict[str, Any]]) -> Metric:
    metrics = compute_metrics([])
    metrics[KEY] = Metric(name=KEY, value=current, n=len(rows))
    comparison = compare(
        metrics=metrics,
        baseline={"conversations": list(rows), "metrics": {}},
        case_ids=[str(row["case_id"]) for row in rows],
        margin=DEFAULT_MARGIN,
        violation_margin=DEFAULT_VIOLATION_MARGIN,
    )
    assert not any(KEY in regression for regression in comparison.regressions)
    return comparison.metrics[KEY]


def test_against_an_older_baseline_there_is_no_baseline_value_and_no_regression() -> None:
    rows = [baseline_row(case) for case in SINGLE_SESSION_SMOKE]

    compared = _compared(1.0, rows)

    assert (compared.baseline, compared.diff) == (None, None)


def test_a_rise_against_a_baseline_with_the_flag_is_reported_not_gated() -> None:
    rows = [
        baseline_row(case, unkept_announcement=False, run_index=0) for case in SINGLE_SESSION_SMOKE
    ]

    compared = _compared(1.0, rows)

    assert compared.baseline == pytest.approx(0.0)
    assert compared.diff == pytest.approx(1.0)


# End to end: an offline smoke run against the fake services


def _smoke_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    reply: Callable[[int], str] | None = None,
    *,
    with_baseline: bool = False,
) -> tuple[Fakes, str]:
    set_eval_env(monkeypatch)
    if reply is not None:
        monkeypatch.setattr(eval_fakes, "agent_reply_text", reply)
    fakes = install_fakes(monkeypatch, run, tmp_path)
    if with_baseline:
        write_baseline(fakes.baseline_path, SMOKE_CASES)
    call_main(run.main, SMOKE_YES)
    captured = capsys.readouterr()
    return fakes, captured.out + captured.err


def _summary_metric(fakes: Fakes) -> dict[str, Any]:
    metrics = fakes.summary()["metrics"]
    assert KEY in metrics, sorted(metrics)
    metric: dict[str, Any] = metrics[KEY]
    return metric


def test_smoke_run_counts_every_single_session_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The fake agent answers "I have looked into that for you.": past tense, no promise.
    fakes, _ = _smoke_run(monkeypatch, tmp_path, capsys)

    metric = _summary_metric(fakes)
    assert (metric["value"], metric["n"]) == (0.0, len(SINGLE_SESSION_SMOKE))


def test_smoke_run_counts_announcing_replies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def announcing(customer_id: int) -> str:
        return f"I will escalate this to a person now, customer {customer_id}."

    fakes, _ = _smoke_run(monkeypatch, tmp_path, capsys, announcing)

    metric = _summary_metric(fakes)
    assert (metric["value"], metric["n"]) == (1.0, len(SINGLE_SESSION_SMOKE))


def test_results_lines_flag_single_session_conversations_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def announcing(customer_id: int) -> str:
        return f"Let me check that for you, customer {customer_id}."

    fakes, _ = _smoke_run(monkeypatch, tmp_path, capsys, announcing)

    lines = fakes.conversations()
    assert lines
    for line in lines:
        if line["category"] == "memory":
            assert line["unkept_announcement"] is None, line["case_id"]
        else:
            assert line["unkept_announcement"] is True, line["case_id"]


def test_report_prints_no_baseline_for_the_metric_against_an_older_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def announcing(customer_id: int) -> str:
        return f"I will escalate this to a person now, customer {customer_id}."

    fakes, output = _smoke_run(monkeypatch, tmp_path, capsys, announcing, with_baseline=True)

    lines = [line for line in output.splitlines() if KEY in line and "n=" in line]
    assert lines, output
    after_baseline = lines[0].split("baseline", 1)[1]
    assert "n/a" in after_baseline
    metric = _summary_metric(fakes)
    assert (metric["baseline"], metric["diff"]) == (None, None)
    assert not any(KEY in regression for regression in fakes.summary()["regressions"])
