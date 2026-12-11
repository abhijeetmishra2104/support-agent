"""`python -m evals.baseline <results-dir>` writes `evals/baseline.json` (AC9).

It runs only after the user approves a full run. The baseline keeps the headline metrics
and one row per conversation, so later runs can recompute the baseline over the same
cases; it never keeps transcripts or verdict reasons. The results folder here comes from
an offline run against fakes, and the output goes to a temporary path, never to the real
`evals/baseline.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import evals.baseline as baseline
import evals.run as run
from evals.cases import load_cases, select_cases
from evals.judges.judge import JUDGE_NAMES
from tests.eval_fakes import (
    AGENT_MODEL,
    AGENT_REPLY_MARKER,
    JUDGE_MODEL,
    REASON_MARKER,
    SIMULATOR_TEXT,
    USAGE_INPUT_TOKENS,
    USAGE_OUTPUT_TOKENS,
    EventLog,
    FakeAgentServer,
    Fakes,
    FakeStoreServer,
    call_main,
    install_fakes,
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
}
SMOKE_CASES = select_cases(load_cases(), "smoke")
# gpt-6-luna: $0.10 per million input tokens, $0.50 per million output tokens. The fake
# agent answers one message per conversation and reports this usage for it.
AGENT_COST_PER_CONVERSATION = (USAGE_INPUT_TOKENS * 0.10 + USAGE_OUTPUT_TOKENS * 0.50) / 1e6


def _install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Fakes:
    events = EventLog()
    store = FakeStoreServer(events)
    agent = FakeAgentServer(store, events, refund_on_message=True)
    return install_fakes(monkeypatch, run, tmp_path, store=store, agent=agent, events=events)


def _offline_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runs: int = 1) -> Fakes:
    set_eval_env(monkeypatch)
    fakes = _install(monkeypatch, tmp_path / "first")
    argv = ["--subset", "smoke", "--runs", str(runs), "--yes", "--parallel", "1"]
    assert call_main(run.main, argv) == 0
    return fakes


def _write(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, results_dir: Path) -> Path:
    out = tmp_path / "written" / "baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(baseline, "BASELINE_PATH", out)
    assert call_main(baseline.main, [str(results_dir)]) == 0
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
        assert set(row["verdicts"]) == set(JUDGE_NAMES)
        assert set(row["verdicts"].values()) <= {"pass", "fail", "error"}
        assert isinstance(row["passed"], bool)
        assert isinstance(row["policy_violation"], bool)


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

    for marker in (AGENT_REPLY_MARKER, SIMULATOR_TEXT, REASON_MARKER):
        assert marker not in text, marker
    assert "transcript" not in text
    assert "reason" not in text
    assert "cents on order" not in text


def test_agent_cost_is_the_agents_usage_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Decision 0.4: the headline cost is the agent's own, priced from its usage route; the
    # simulator and judges are part of the total eval spend, not of this metric.
    _, data, _ = _built(monkeypatch, tmp_path)

    mean = data["metrics"]["agent_cost_usd.mean"]
    assert mean["value"] == pytest.approx(AGENT_COST_PER_CONVERSATION)
    for row in data["conversations"]:
        assert row["agent_cost_usd"] == pytest.approx(AGENT_COST_PER_CONVERSATION)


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
