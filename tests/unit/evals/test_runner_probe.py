"""Review fix R11: the runner checks once, before playing any case, that the agent accepts
full-history conversations, whenever the run needs them (`--memory both` or
`--memory full-history`).

The probe starts one full-history conversation naming no earlier conversations and ends
it at once, without a message. When the agent refuses it (422: started without
ENABLE_EVAL_MODES):
- `--memory both` plays every memories-mode case as usual, skips the full-history pass,
  stays comparable with the baseline, names the setting and exits 3;
- `--memory full-history` plays nothing, names the setting and exits 3.
Offline: fake servers only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import evals.run as run
from evals.cases import load_cases
from tests.eval_fakes import (
    EventLog,
    FakeAgentServer,
    Fakes,
    FakeStoreServer,
    call_main,
    install_fakes,
    set_eval_env,
)

MEMORY_CASES = [case for case in load_cases() if case.category == "memory"]
SETTING = "ENABLE_EVAL_MODES=true"
EXIT_SOME_NOT_RUN = 3


def _install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **agent: Any) -> Fakes:
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events)
    fake_agent = FakeAgentServer(store, events, **agent)
    return install_fakes(monkeypatch, run, tmp_path, store=store, agent=fake_agent, events=events)


def _run(memory: str, capsys: pytest.CaptureFixture[str], runs: int = 1) -> tuple[int, str]:
    argv = ["--subset", "memory", "--yes", "--parallel", "1", "--runs", str(runs)]
    code = call_main(run.main, [*argv, "--memory", memory])
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _modes(fakes: Fakes) -> list[str]:
    """The mode of every start the agent received, refused ones included, in order."""
    return [str(body.get("memory_mode", "memories")) for body in fakes.agent.start_bodies]


def _message_posts(fakes: Fakes) -> int:
    return sum(1 for r in fakes.agent.requests if r.url.path.endswith("/messages"))


def _rows(fakes: Fakes) -> list[dict[str, Any]]:
    if not (fakes.results_dir() / "conversations.jsonl").exists():
        return []
    return fakes.conversations()


# The probe on an agent that accepts full history


@pytest.mark.parametrize("memory", ["both", "full-history"])
def test_the_probe_is_the_first_conversation_started(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    memory: str,
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(memory, capsys)

    first = fakes.agent.start_bodies[0]
    assert first.get("memory_mode") == "full_history"
    assert not first.get("history_conversation_ids")


@pytest.mark.parametrize("memory", ["both", "full-history"])
def test_the_probe_is_ended_at_once_without_a_message(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    memory: str,
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(memory, capsys)

    [(probe_id, probe)] = fakes.agent.probes()
    assert probe.messages == []
    assert probe_id in fakes.agent.ends
    assert fakes.agent.started_conversations()[0][0] == probe_id


def test_the_probe_runs_once_however_many_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run("both", capsys, runs=2)

    assert len(fakes.agent.probes()) == 1


def test_the_probe_adds_no_result_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run("both", capsys)

    assert code == 0, output
    assert len(_rows(fakes)) == len(MEMORY_CASES)
    assert {row["case_id"] for row in _rows(fakes)} == {case.id for case in MEMORY_CASES}


def test_a_memories_only_run_sends_no_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run("memories", capsys)

    assert "full_history" not in _modes(fakes)


# --memory both against an agent that refuses full history


def test_both_with_refusal_is_refused_before_any_case_is_played(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, refuse_full_history=True)

    _run("both", capsys)

    modes = _modes(fakes)
    assert modes[0] == "full_history"
    assert modes.count("full_history") == 1


def test_both_with_refusal_plays_every_memories_mode_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, refuse_full_history=True)

    _run("both", capsys)

    rows = _rows(fakes)
    assert sorted(row["case_id"] for row in rows) == sorted(case.id for case in MEMORY_CASES)
    assert all(row["status"] == "ok" for row in rows)


def test_both_with_refusal_stays_comparable_and_exits_3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, refuse_full_history=True)

    code, output = _run("both", capsys)

    assert code == EXIT_SOME_NOT_RUN
    assert SETTING in output
    summary = fakes.summary()
    assert summary["comparable"] is True
    assert summary["eval_modes_refused"] is True
    assert summary["stopped_early"] is False
    assert summary["error_count"] == 0


# --memory full-history against an agent that refuses full history


def test_full_history_with_refusal_plays_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, refuse_full_history=True)

    _run("full-history", capsys)

    assert _modes(fakes) == ["full_history"]
    assert _message_posts(fakes) == 0
    assert _rows(fakes) == []


def test_full_history_with_refusal_names_the_setting_and_exits_3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(monkeypatch, tmp_path, refuse_full_history=True)

    code, output = _run("full-history", capsys)

    assert code == EXIT_SOME_NOT_RUN
    assert SETTING in output
