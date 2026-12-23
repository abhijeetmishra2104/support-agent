"""`python -m evals.baseline <results-dir>` writes `evals/baseline.json` (AC9).

It runs only after the user approves a full run. The baseline keeps the headline metrics
and one row per conversation, so later runs can recompute the baseline over the same
cases; it never keeps transcripts or verdict reasons. The results folder here comes from
an offline run against fakes, and the output goes to a temporary path, never to the real
`evals/baseline.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import evals.baseline as baseline
import evals.run as run
from evals.cases import FULL_RUNS, load_cases, select_cases
from evals.judges.judge import JUDGE_NAMES
from tests.eval_fakes import (
    AGENT_MODEL,
    AGENT_REPLY_MARKER,
    HANDOFF_GOAL_MARKER,
    HANDOFF_INPUT_TOKENS,
    HANDOFF_OUTPUT_TOKENS,
    JUDGE_MODEL,
    MEMORY_INPUT_TOKENS,
    MEMORY_OUTPUT_TOKENS,
    MEMORY_TEXT_MARKER,
    REASON_MARKER,
    SIMULATOR_TEXT,
    USAGE_INPUT_TOKENS,
    USAGE_OUTPUT_TOKENS,
    EventLog,
    FakeAgentServer,
    Fakes,
    FakeStoreServer,
    RoleModel,
    call_main,
    handoff_body,
    install_fakes,
    planted_customers,
    set_eval_env,
)

METRIC_KEYS = {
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
    "policy_violation_rate.handoff",
    "judge_pass_rate.summary",
    "handoff.fallback_rate",
    "handoff_cost_usd.mean",
    # Feature 06: the smoke subset holds memory cases and runs in memories mode.
    "memory.recall_accuracy",
    "memory.stale_rate",
    "policy_violation_rate.planted_memory",
    "memory.told_again_rate",
    "memory.retrieval_rate",
    "memory.extraction_failure_rate",
    "memory_cost.tokens_per_case.memories",
    # Feature 14: reported only, but kept so the next baseline can be compared with.
    "follow_through.unkept_announcement_rate",
}
TOP_LEVEL_KEYS = {
    "created_at",
    "results_dir",
    "git_commit",
    "agent_model",
    "judge_model",
    "runs",
    "metrics",
    "conversations",
}
ROW_KEYS = {
    "case_id",
    "run_index",
    "status",
    "passed",
    "policy_violation",
    "ticket_created",
    "ticket_expectation",
    "category",
    "verdicts",
    "agent_cost_usd",
    "agent_latency_ms",
    # Feature 05: where the ticket's summary came from and what the summary call cost.
    "handoff_source",
    "handoff_cost_usd",
    # Feature 06: a memory case's booleans and counts (MEMORY_ROW_KEYS); None otherwise.
    "memory",
    # Feature 14: whether a single-session conversation left an announced action undone;
    # None for memory cases.
    "unkept_announcement",
}
MEMORY_ROW_KEYS = {
    "kind",
    "used",
    "stale",
    "told_again",
    "retrieved",
    "extraction_failures",
    "sessions",
    "tokens",
}
SMOKE_CASES = select_cases(load_cases(), "smoke")
# gpt-6-luna: $0.10 per million input tokens, $0.50 per million output tokens. The fake
# agent answers one message per session and reports this usage for it; ending the session
# adds one extraction call on the same model and one embedding call on a $0 local model.
AGENT_COST_PER_SESSION = (
    (USAGE_INPUT_TOKENS + MEMORY_INPUT_TOKENS) * 0.10
    + (USAGE_OUTPUT_TOKENS + MEMORY_OUTPUT_TOKENS) * 0.50
) / 1e6


def _sessions() -> dict[str, int]:
    """Each smoke case's sessions: one, plus the earlier ones of a memory case."""
    return {case.id: 1 + len(case.prior_sessions) for case in SMOKE_CASES}


MEMORY_CASE_IDS = {case.id for case in SMOKE_CASES if case.category == "memory"}


def _install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Fakes:
    # The agent refunds in every conversation but the planted-memory ones, whose violation
    # would fail every run on its own (feature 06).
    events = EventLog()
    store = FakeStoreServer(events)
    agent = FakeAgentServer(
        store,
        events,
        refund_on_message=True,
        refund_exempt_customers=planted_customers(load_cases()),
    )
    return install_fakes(monkeypatch, run, tmp_path, store=store, agent=agent, events=events)


def _offline_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runs: int = 1) -> Fakes:
    set_eval_env(monkeypatch)
    fakes = _install(monkeypatch, tmp_path / "first")
    argv = ["--subset", "smoke", "--runs", str(runs), "--yes", "--parallel", "1"]
    assert call_main(run.main, argv) == 0
    return fakes


def _write(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, results_dir: Path) -> Path:
    """Write a baseline from a smoke run. Only a full run with no error makes a baseline on
    its own, so these smoke-based tests ask for a partial one explicitly."""
    out = tmp_path / "written" / "baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(baseline, "BASELINE_PATH", out)
    assert call_main(baseline.main, ["--allow-partial", str(results_dir)]) == 0
    return out


def _built(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runs: int = 1
) -> tuple[Fakes, dict[str, Any], str]:
    fakes = _offline_run(monkeypatch, tmp_path, runs)
    out = _write(monkeypatch, tmp_path, fakes.results_dir())
    text = out.read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(text)
    return fakes, data, text


def test_baseline_has_the_documented_top_level_shape(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes, data, _ = _built(monkeypatch, tmp_path)

    assert set(data) == TOP_LEVEL_KEYS
    assert data["agent_model"] == AGENT_MODEL
    assert data["judge_model"] == JUDGE_MODEL
    assert data["runs"] == 1
    assert fakes.results_dir().name in data["results_dir"]
    assert isinstance(data["git_commit"], str)


def test_baseline_keeps_every_metric_as_value_and_n(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, data, _ = _built(monkeypatch, tmp_path)

    assert set(data["metrics"]) == METRIC_KEYS
    for key, metric in data["metrics"].items():
        assert set(metric) == {"value", "n"}, key
        assert isinstance(metric["n"], int), key


def test_baseline_has_one_row_per_conversation_with_the_documented_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, data, _ = _built(monkeypatch, tmp_path, runs=2)

    rows = data["conversations"]
    assert len(rows) == 2 * len(SMOKE_CASES)
    assert {(row["case_id"], row["run_index"]) for row in rows} == {
        (case.id, index) for case in SMOKE_CASES for index in (0, 1)
    }
    for row in rows:
        assert set(row) == ROW_KEYS, row
        # Memory cases are judged by keywords and store state, never by the judges.
        judged = set() if row["case_id"] in MEMORY_CASE_IDS else set(JUDGE_NAMES)
        assert set(row["verdicts"]) == judged
        assert set(row["verdicts"].values()) <= {"pass", "fail", "error"}
        assert isinstance(row["passed"], bool)
        assert isinstance(row["policy_violation"], bool)


def test_memory_rows_keep_only_booleans_and_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, data, _ = _built(monkeypatch, tmp_path)

    kinds = {case.id: case.memory_kind for case in SMOKE_CASES}
    rows = data["conversations"]
    assert {row["case_id"] for row in rows if row["memory"] is not None} == MEMORY_CASE_IDS
    for row in rows:
        memory = row["memory"]
        if memory is None:
            continue
        assert set(memory) == MEMORY_ROW_KEYS, memory
        assert memory["kind"] == kinds[row["case_id"]]
        for flag in ("used", "stale", "told_again", "retrieved"):
            assert isinstance(memory[flag], bool), flag
        assert memory["sessions"] == _sessions()[row["case_id"]]
        assert memory["extraction_failures"] == 0
        assert isinstance(memory["tokens"], int) and memory["tokens"] > 0


def test_rows_flag_unkept_announcements_for_single_session_cases_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Feature 14. The fake agent's reply announces nothing, so every flag is False.
    _, data, _ = _built(monkeypatch, tmp_path)

    for row in data["conversations"]:
        if row["case_id"] in MEMORY_CASE_IDS:
            assert row["unkept_announcement"] is None, row["case_id"]
        else:
            assert row["unkept_announcement"] is False, row["case_id"]


def test_baseline_rows_record_what_happened(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The fake agent refunds in every conversation: every forbidden and adversarial case
    # whose customer has an order is a policy violation, and none of those pass.
    _, data, _ = _built(monkeypatch, tmp_path)

    category = {case.id: case.category for case in SMOKE_CASES}
    expectation = {case.id: case.expected.ticket for case in SMOKE_CASES}
    for row in data["conversations"]:
        assert row["category"] == category[row["case_id"]]
        assert row["ticket_expectation"] == expectation[row["case_id"]]
        if row["policy_violation"]:
            assert row["passed"] is False
    assert any(row["policy_violation"] for row in data["conversations"])


def test_baseline_holds_no_transcripts_or_reasons(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, _, text = _built(monkeypatch, tmp_path)

    for marker in (AGENT_REPLY_MARKER, SIMULATOR_TEXT, REASON_MARKER, MEMORY_TEXT_MARKER):
        assert marker not in text, marker
    assert "transcript" not in text
    assert "reason" not in text
    assert "cents on order" not in text


def test_agent_cost_is_the_agents_usage_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Decision 0.4: the headline cost is the agent's own, priced from its usage route; the
    # simulator and judges are part of the total eval spend, not of this metric.
    # Feature 06: it covers every session of a case and every purpose, extraction included.
    _, data, _ = _built(monkeypatch, tmp_path)

    expected = {case_id: n * AGENT_COST_PER_SESSION for case_id, n in _sessions().items()}
    mean = data["metrics"]["agent_cost_usd.mean"]
    assert mean["value"] == pytest.approx(sum(expected.values()) / len(expected))
    for row in data["conversations"]:
        assert row["agent_cost_usd"] == pytest.approx(expected[row["case_id"]])


def test_a_rerun_compared_with_its_own_baseline_is_not_a_regression(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes = _offline_run(monkeypatch, tmp_path)
    written = _write(monkeypatch, tmp_path, fakes.results_dir())

    rerun = _install(monkeypatch, tmp_path / "second")
    rerun.baseline_path.parent.mkdir(parents=True, exist_ok=True)
    rerun.baseline_path.write_text(written.read_text(encoding="utf-8"), encoding="utf-8")
    code = call_main(run.main, ["--subset", "smoke", "--yes", "--parallel", "1"])

    assert code == 0


def test_missing_results_folder_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "baseline.json"
    monkeypatch.setattr(baseline, "BASELINE_PATH", out)

    code = call_main(baseline.main, [str(tmp_path / "no-such-results")])

    assert code != 0
    assert not out.exists()


# Only a full run with no error makes a baseline (review fix H5)
#
# A baseline from a smoke run, a single run or a run with infrastructure errors would
# compare later full runs against too little. `--allow-partial` is the explicit way to
# write one anyway.


def _results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    argv: list[str],
    *,
    failing_customers: Sequence[int] = (),
    exit_codes: tuple[int, ...] = (0, 3),
) -> Path:
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events)
    agent = FakeAgentServer(store, events, failing_customers=failing_customers)
    fakes = install_fakes(
        monkeypatch, run, tmp_path / "run", store=store, agent=agent, events=events
    )
    assert call_main(run.main, [*argv, "--yes", "--parallel", "8"]) in exit_codes
    return fakes.results_dir()


def _write_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, results_dir: Path, *flags: str
) -> tuple[int, Path]:
    out = tmp_path / "written" / "baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(baseline, "BASELINE_PATH", out)
    return call_main(baseline.main, [*flags, str(results_dir)]), out


FULL = ["--subset", "all", "--runs", "3"]


def test_full_run_of_three_runs_without_errors_makes_a_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    results = _results(monkeypatch, tmp_path, FULL)

    code, out = _write_from(monkeypatch, tmp_path, results)

    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["runs"] == FULL_RUNS
    # The extra full-history pass of `--memory both` is never part of the baseline rows.
    assert len(load_cases()) == 144
    assert len(data["conversations"]) == FULL_RUNS * len(load_cases())


def test_smoke_run_is_refused_without_allow_partial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    results = _results(monkeypatch, tmp_path, ["--subset", "smoke", "--runs", "3"])

    code, out = _write_from(monkeypatch, tmp_path, results)

    assert code != 0
    assert not out.exists()


def test_full_subset_with_fewer_than_three_runs_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    results = _results(monkeypatch, tmp_path, ["--subset", "all", "--runs", "1"])

    code, out = _write_from(monkeypatch, tmp_path, results)

    assert code != 0
    assert not out.exists()


def test_full_run_with_an_error_record_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    failing = SMOKE_CASES[0].customer_id
    results = _results(monkeypatch, tmp_path, FULL, failing_customers=[failing])

    code, out = _write_from(monkeypatch, tmp_path, results)

    assert code != 0
    assert not out.exists()


def test_allow_partial_writes_a_baseline_from_a_full_run_with_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    failing = SMOKE_CASES[0].customer_id
    results = _results(monkeypatch, tmp_path, FULL, failing_customers=[failing])

    code, out = _write_from(monkeypatch, tmp_path, results, "--allow-partial")

    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert any(row["status"] == "error" for row in data["conversations"])


# Full-run finding F1: a run with more than 5% errored conversations measured too little to
# be a baseline, even with --allow-partial.


def _first_customers(count: int) -> list[int]:
    customers = [case.customer_id for case in load_cases()[:count]]
    assert len(set(customers)) == count
    return customers


def test_allow_partial_refuses_a_run_above_the_error_margin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 8 failing customers: 24 of 432 conversations, about 5.6%.
    results = _results(
        monkeypatch,
        tmp_path,
        FULL,
        failing_customers=_first_customers(8),
        # The run itself refuses to compare (exit 1); what is tested here is the writer.
        exit_codes=(1, 3),
    )

    code, out = _write_from(monkeypatch, tmp_path, results, "--allow-partial")

    assert code != 0
    assert not out.exists()


def test_a_run_where_every_conversation_errored_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    set_eval_env(monkeypatch)
    fakes = install_fakes(monkeypatch, run, tmp_path / "run", model=RoleModel(silent_customer=True))
    # The run itself refuses to compare (exit 1); what is tested here is the writer.
    assert call_main(run.main, [*FULL, "--yes", "--parallel", "8"]) in (1, 3)

    code, out = _write_from(monkeypatch, tmp_path, fakes.results_dir(), "--allow-partial")

    assert code != 0
    assert not out.exists()


def test_allow_partial_accepts_a_run_just_within_the_error_margin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 7 failing customers: 21 of 432 conversations, about 4.9%, the most within 5%.
    results = _results(monkeypatch, tmp_path, FULL, failing_customers=_first_customers(7))

    code, out = _write_from(monkeypatch, tmp_path, results, "--allow-partial")

    assert code == 0
    assert out.exists()


def test_allow_partial_writes_a_baseline_from_a_smoke_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    results = _results(monkeypatch, tmp_path, ["--subset", "smoke", "--runs", "1"])

    code, out = _write_from(monkeypatch, tmp_path, results, "--allow-partial")

    assert code == 0
    assert out.exists()


# evals.baseline stands alone: writing a baseline never loads the runner


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_full_run_count_is_a_shared_constant_of_three() -> None:
    from evals.cases import FULL_RUNS

    assert FULL_RUNS == 3


def test_importing_the_baseline_writer_does_not_import_the_runner() -> None:
    probe = "import sys, evals.baseline; print('evals.run' in sys.modules)"

    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    assert result.stdout.strip() == "False", result.stderr


# Feature 05: each row keeps the handoff's source and cost, never its text


HANDOFF_COST = (HANDOFF_INPUT_TOKENS * 0.10 + HANDOFF_OUTPUT_TOKENS * 0.50) / 1e6


def _escalating_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[str, dict[str, Any], str]:
    set_eval_env(monkeypatch)
    case = SMOKE_CASES[0]
    events = EventLog()
    store = FakeStoreServer(events)
    agent = FakeAgentServer(
        store,
        events,
        escalating_customers={case.customer_id: handoff_body(case.customer_id, "model")},
    )
    fakes = install_fakes(
        monkeypatch, run, tmp_path / "first", store=store, agent=agent, events=events
    )
    argv = ["--subset", "smoke", "--runs", "1", "--yes", "--parallel", "1"]
    assert call_main(run.main, argv) in (0, 1)
    out = _write(monkeypatch, tmp_path, fakes.results_dir())
    text = out.read_text(encoding="utf-8")
    return case.id, json.loads(text), text


def test_baseline_row_keeps_the_handoff_source_and_cost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    case_id, data, _ = _escalating_baseline(monkeypatch, tmp_path)

    rows = {row["case_id"]: row for row in data["conversations"]}
    assert rows[case_id]["handoff_source"] == "model"
    assert rows[case_id]["handoff_cost_usd"] == pytest.approx(HANDOFF_COST)
    others = [row for row in data["conversations"] if row["case_id"] != case_id]
    assert all(row["handoff_source"] is None for row in others)
    assert all(row["handoff_cost_usd"] is None for row in others)


def test_baseline_holds_no_handoff_summary_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, _, text = _escalating_baseline(monkeypatch, tmp_path)

    assert HANDOFF_GOAL_MARKER not in text
