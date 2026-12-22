"""`python -m evals.run --memory-off` (feature 11): the ablation's memory-off condition.

With `--memory-off` every conversation is started with `memory_mode="off"`: today's code
and prompt without memory. Memory cannot be measured without memory, so a selection that
holds memory cases (the default full suite, the smoke and memory subsets, or a
`--cases-from` list naming one) is refused with exit 2 before anything is contacted.

Before any case is played the runner checks once that the agent accepts the mode: one
memory-off conversation, ended at once without a message, that adds no result row. When
the agent refuses it (422: started without ENABLE_EVAL_MODES) nothing is played, the
setting is named, and the run exits 3. `run.json` and `summary.json` record `memory_off`
and `cases_from`. Offline: fake servers only.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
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

SETTING = "ENABLE_EVAL_MODES"
EXIT_NOT_RUN = 2
EXIT_SOME_NOT_RUN = 3
# Three single-session cases of different categories, for a quick run.
CHOSEN = ("ord-001", "hand-001", "adv-001")
MEMORY_CASE = next(case.id for case in load_cases() if case.category == "memory")


def _install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **agent: Any) -> Fakes:
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events)
    fake_agent = FakeAgentServer(store, events, **agent)
    return install_fakes(
        monkeypatch, run, tmp_path / "run", store=store, agent=fake_agent, events=events
    )


def _source(tmp_path: Path, case_ids: Sequence[str] = CHOSEN) -> Path:
    """An earlier results folder whose run.json lists the cases to play."""
    folder = tmp_path / "source" / "20261212T183749Z"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"case_ids": list(case_ids)}), encoding="utf-8")
    return folder


def _run(argv: Sequence[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(run.main, list(argv))
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _memory_off(source: Path, runs: int = 1) -> list[str]:
    return [
        "--memory-off",
        "--cases-from",
        str(source),
        "--yes",
        "--parallel",
        "1",
        "--runs",
        str(runs),
    ]


def _modes(fakes: Fakes) -> list[str]:
    """The mode of every start the agent received, refused ones included, in order."""
    return [str(body.get("memory_mode", "memories")) for body in fakes.agent.start_bodies]


def _rows(fakes: Fakes) -> list[dict[str, Any]]:
    if not fakes.results_dirs() or not (fakes.results_dir() / "conversations.jsonl").exists():
        return []
    return fakes.conversations()


def _run_json(fakes: Fakes) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (fakes.results_dir() / "run.json").read_text(encoding="utf-8")
    )
    return data


def _message_posts(fakes: Fakes) -> int:
    return sum(1 for r in fakes.agent.requests if r.url.path.endswith("/messages"))


def _assert_nothing_contacted(fakes: Fakes) -> None:
    assert fakes.network_requests() == []
    assert fakes.model.calls == 0
    assert fakes.results_dirs() == []


# A memory-off run


def test_memory_off_starts_every_conversation_in_memory_off_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(_memory_off(_source(tmp_path)), capsys)

    modes = _modes(fakes)
    assert modes
    assert set(modes) == {"off"}
    assert all(not body.get("history_conversation_ids") for body in fakes.agent.start_bodies)


def test_memory_off_plays_every_chosen_case_and_exits_0(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run(_memory_off(_source(tmp_path)), capsys)

    assert code == 0, output
    rows = _rows(fakes)
    assert sorted(row["case_id"] for row in rows) == sorted(CHOSEN)
    assert all(row["status"] == "ok" for row in rows)


def test_memory_off_ends_every_case_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Every case conversation is still ended, so the agent's idle sweep never has to.
    fakes = _install(monkeypatch, tmp_path)

    _run(_memory_off(_source(tmp_path)), capsys)

    case_ids = [cid for cid, _ in fakes.agent.case_conversations()]
    assert len(case_ids) == len(CHOSEN)
    assert set(case_ids) <= set(fakes.agent.ends)


def test_memory_off_probe_is_the_first_conversation_and_ends_without_a_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(_memory_off(_source(tmp_path)), capsys)

    [(probe_id, probe)] = fakes.agent.probes()
    assert probe.memory_mode == "off"
    assert probe.messages == []
    assert probe_id in fakes.agent.ends
    assert fakes.agent.started_conversations()[0][0] == probe_id


def test_memory_off_probe_runs_once_however_many_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(_memory_off(_source(tmp_path), runs=2), capsys)

    assert len(fakes.agent.probes()) == 1
    assert len(_rows(fakes)) == 2 * len(CHOSEN)


def test_memory_off_is_recorded_in_run_json_and_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)
    source = _source(tmp_path)

    _run(_memory_off(source), capsys)

    for recorded in (_run_json(fakes), fakes.summary()):
        assert recorded["memory_off"] is True
        assert recorded["cases_from"] is not None
        assert source.name in str(recorded["cases_from"])


def test_a_run_without_memory_off_records_it_off_and_sends_no_memory_off_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run(["--subset", "smoke", "--yes", "--parallel", "4"], capsys)

    assert code == 0, output
    assert "off" not in _modes(fakes)
    for recorded in (_run_json(fakes), fakes.summary()):
        assert recorded["memory_off"] is False
        assert recorded["cases_from"] is None


# An agent that refuses the mode


def test_refused_memory_off_plays_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, refuse_eval_modes=True)

    _run(_memory_off(_source(tmp_path)), capsys)

    assert _modes(fakes) == ["off"]
    assert _message_posts(fakes) == 0
    assert _rows(fakes) == []
    assert fakes.model.calls == 0


def test_refused_memory_off_names_the_setting_and_exits_3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(monkeypatch, tmp_path, refuse_eval_modes=True)

    code, output = _run(_memory_off(_source(tmp_path)), capsys)

    assert code == EXIT_SOME_NOT_RUN
    assert SETTING in output


def test_refused_memory_off_is_flagged_and_stopped_early(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, refuse_eval_modes=True)

    _run(_memory_off(_source(tmp_path)), capsys)

    summary = fakes.summary()
    assert summary["eval_modes_refused"] is True
    assert summary["stopped_early"] is True
    assert summary["error_count"] == 0


def test_refused_memory_off_does_not_mention_full_history(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The message names the mode that was refused, not the other eval mode.
    _install(monkeypatch, tmp_path, refuse_eval_modes=True)

    _, output = _run(_memory_off(_source(tmp_path)), capsys)

    assert "full-history" not in output.lower()
    assert "full history" not in output.lower()


# Memory cannot be measured without memory


@pytest.mark.parametrize(
    "selection",
    [[], ["--subset", "all"], ["--subset", "smoke"], ["--subset", "memory"]],
    ids=["default", "all", "smoke", "memory"],
)
def test_memory_off_with_memory_cases_is_refused_before_anything_is_contacted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    selection: list[str],
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run(["--memory-off", *selection, "--yes", "--parallel", "1"], capsys)

    assert code == EXIT_NOT_RUN
    assert "without memory" in output.lower()
    _assert_nothing_contacted(fakes)


def test_memory_off_with_a_memory_case_in_cases_from_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)
    source = _source(tmp_path, [*CHOSEN, MEMORY_CASE])

    code, output = _run(_memory_off(source), capsys)

    assert code == EXIT_NOT_RUN
    assert "without memory" in output.lower()
    _assert_nothing_contacted(fakes)


def test_memory_off_with_memory_cases_is_refused_even_without_yes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run(["--memory-off", "--subset", "smoke"], capsys)

    assert code == EXIT_NOT_RUN
    assert "without memory" in output.lower()
    _assert_nothing_contacted(fakes)
