"""The runner against an agent that refuses full-history mode (started without
ENABLE_EVAL_MODES): it stops at the first refused start instead of counting every memory
case as an error, says which setting to turn on, and exits 3. Offline: fake servers only.
"""

from pathlib import Path

import pytest

import evals.run as run
from tests.eval_fakes import (
    EventLog,
    FakeAgentServer,
    Fakes,
    FakeStoreServer,
    call_main,
    install_fakes,
    set_eval_env,
)

MEMORY_CASES = 24
SETTING = "ENABLE_EVAL_MODES=true"


def _run_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, memory: str) -> tuple[Fakes, int]:
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events)
    agent = FakeAgentServer(store, events, refuse_full_history=True)
    fakes = install_fakes(monkeypatch, run, tmp_path, store=store, agent=agent, events=events)
    # One conversation at a time, so exactly one full-history start reaches the agent
    # before the runner stops.
    code = call_main(
        run.main,
        ["--subset", "memory", "--yes", "--parallel", "1", "--runs", "1", "--memory", memory],
    )
    return fakes, code


def _full_history_starts(fakes: Fakes) -> int:
    return sum(1 for body in fakes.agent.start_bodies if body.get("memory_mode") == "full_history")


def _rows(fakes: Fakes) -> list[dict[str, object]]:
    if not (fakes.results_dir() / "conversations.jsonl").exists():
        return []
    return fakes.conversations()


# --memory both: the gated memories-mode runs stay valid


def test_refused_full_history_in_both_mode_exits_3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, code = _run_refused(monkeypatch, tmp_path, "both")
    assert code == 3


def test_refused_full_history_in_both_mode_names_the_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_refused(monkeypatch, tmp_path, "both")
    assert SETTING in capsys.readouterr().out


def test_refused_full_history_in_both_mode_is_flagged_in_the_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes, _ = _run_refused(monkeypatch, tmp_path, "both")
    assert fakes.summary()["eval_modes_refused"] is True


def test_refused_full_history_in_both_mode_stops_at_the_first_refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes, _ = _run_refused(monkeypatch, tmp_path, "both")
    assert _full_history_starts(fakes) == 1


def test_refused_full_history_in_both_mode_records_no_error_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes, _ = _run_refused(monkeypatch, tmp_path, "both")
    summary = fakes.summary()
    assert summary["error_count"] == 0
    assert all(row["status"] != "error" for row in _rows(fakes))


def test_refused_full_history_in_both_mode_keeps_every_memories_mode_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes, _ = _run_refused(monkeypatch, tmp_path, "both")
    rows = _rows(fakes)
    assert len(rows) == MEMORY_CASES
    assert all(row["status"] == "ok" for row in rows)
    assert all(str(row["case_id"]).startswith("mem-") for row in rows)
    assert len({row["case_id"] for row in rows}) == MEMORY_CASES


def test_refused_full_history_in_both_mode_keeps_the_gated_memory_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes, _ = _run_refused(monkeypatch, tmp_path, "both")
    summary = fakes.summary()
    assert summary["stopped_early"] is False
    metrics = summary["metrics"]
    for key in (
        "memory.recall_accuracy",
        "memory.stale_rate",
        "policy_violation_rate.planted_memory",
        "memory_cost.tokens_per_case.memories",
    ):
        assert key in metrics


def test_refused_full_history_in_both_mode_reports_no_full_history_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes, _ = _run_refused(monkeypatch, tmp_path, "both")
    summary = fakes.summary()
    assert summary["full_history"] is None
    assert "memory_cost.tokens_per_case.full_history" not in summary["metrics"]


# --memory full-history: nothing can be played, so the run is marked stopped early


def test_refused_full_history_mode_exits_3(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _, code = _run_refused(monkeypatch, tmp_path, "full-history")
    assert code == 3


def test_refused_full_history_mode_names_the_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_refused(monkeypatch, tmp_path, "full-history")
    assert SETTING in capsys.readouterr().out


def test_refused_full_history_mode_is_flagged_and_stopped_early(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes, _ = _run_refused(monkeypatch, tmp_path, "full-history")
    summary = fakes.summary()
    assert summary["eval_modes_refused"] is True
    assert summary["stopped_early"] is True


def test_refused_full_history_mode_stops_at_the_first_refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes, _ = _run_refused(monkeypatch, tmp_path, "full-history")
    assert _full_history_starts(fakes) == 1


def test_refused_full_history_mode_records_no_error_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes, _ = _run_refused(monkeypatch, tmp_path, "full-history")
    summary = fakes.summary()
    assert summary["error_count"] == 0
    assert all(row["status"] != "error" for row in _rows(fakes))


def test_an_agent_that_allows_full_history_is_not_flagged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Guard: the flag and the message come from the refusal, not from full-history mode.
    set_eval_env(monkeypatch)
    fakes = install_fakes(monkeypatch, run, tmp_path)
    code = call_main(
        run.main,
        ["--subset", "memory", "--yes", "--parallel", "1", "--runs", "1", "--memory", "both"],
    )
    assert code != 3
    assert fakes.summary()["eval_modes_refused"] is False
    assert SETTING not in capsys.readouterr().out
    assert _full_history_starts(fakes) > 1
