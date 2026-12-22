"""When the runner prints the note on what memory token counts include (feature 11 review).

The note explains `memory_cost.tokens_per_case.*`: in memories mode they include the
extraction and embedding requests made as each session ends, and full-history mode makes
neither. It belongs only beside token counts that were measured, so it is printed when a
token metric has at least one memory case behind it (n > 0), in the gated metrics or the
full-history block, and never for a run with no memory cases (single-session cases only,
or a memory-off run). Offline: `format_summary` is called directly, and the runner runs
against fake servers only.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

import evals.run as run
from evals.compare import Comparison
from evals.metrics import Metric
from evals.report import TOKEN_NOTE, format_summary
from tests.eval_fakes import (
    EventLog,
    FakeAgentServer,
    Fakes,
    FakeStoreServer,
    call_main,
    install_fakes,
    set_eval_env,
)

TOKENS = "memory_cost.tokens_per_case.memories"
TOKENS_FULL_HISTORY = "memory_cost.tokens_per_case.full_history"
SINGLE_SESSION = ("ord-001", "hand-001", "adv-001")
MEMORY_CASE = "mem-001"


def _summary(
    metrics: Mapping[str, Metric], full_history: Mapping[str, Metric] | None = None
) -> str:
    return format_summary(
        metrics=metrics,
        comparison=Comparison(metrics=dict(metrics), regressions=[], baseline_found=False),
        uncompared=[],
        judge_status={},
        judge_errors={},
        error_count=0,
        conversations=30,
        agent_spend_usd=0.0,
        eval_spend_usd=0.0,
        margin=0.05,
        violation_margin=0.0,
        error_margin=0.05,
        comparable=True,
        full_history=full_history,
        full_history_errors=(0, 0 if full_history is None else 24),
    )


def _metric(name: str, value: float | None, n: int) -> Metric:
    return Metric(name=name, value=value, n=n)


RESOLUTION = _metric("resolution_rate", 0.5, 30)


# format_summary


def test_the_note_is_not_printed_without_token_metrics() -> None:
    output = _summary({RESOLUTION.name: RESOLUTION})

    assert TOKEN_NOTE not in output


def test_the_note_is_not_printed_when_no_memory_case_was_measured() -> None:
    tokens = _metric(TOKENS, None, 0)

    output = _summary({RESOLUTION.name: RESOLUTION, TOKENS: tokens})

    assert TOKEN_NOTE not in output


def test_the_note_is_printed_when_memory_tokens_were_measured() -> None:
    tokens = _metric(TOKENS, 4_200.0, 24)

    output = _summary({RESOLUTION.name: RESOLUTION, TOKENS: tokens})

    assert TOKEN_NOTE in output


def test_the_note_is_printed_once_with_both_passes_measured() -> None:
    tokens = _metric(TOKENS, 4_200.0, 24)
    replayed = _metric(TOKENS_FULL_HISTORY, 9_800.0, 24)

    output = _summary({RESOLUTION.name: RESOLUTION, TOKENS: tokens}, {replayed.name: replayed})

    assert output.count(TOKEN_NOTE) == 1


def test_the_note_is_printed_when_only_the_full_history_pass_measured_tokens() -> None:
    replayed = _metric(TOKENS_FULL_HISTORY, 9_800.0, 24)

    output = _summary(
        {RESOLUTION.name: RESOLUTION, TOKENS: _metric(TOKENS, None, 0)},
        {replayed.name: replayed},
    )

    assert TOKEN_NOTE in output


# The runner


def _install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Fakes:
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events)
    agent = FakeAgentServer(store, events)
    return install_fakes(
        monkeypatch, run, tmp_path / "run", store=store, agent=agent, events=events
    )


def _source(tmp_path: Path, case_ids: Sequence[str]) -> Path:
    folder = tmp_path / "source" / "20261212T183749Z"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"case_ids": list(case_ids)}), encoding="utf-8")
    return folder


def _run(argv: Sequence[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(run.main, list(argv))
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _once(source: Path, *extra: str) -> list[str]:
    return ["--cases-from", str(source), "--yes", "--parallel", "1", "--runs", "1", *extra]


def test_a_memory_off_run_prints_no_token_note(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(monkeypatch, tmp_path)

    code, output = _run([*_once(_source(tmp_path, SINGLE_SESSION)), "--memory-off"], capsys)

    assert code == 0, output
    assert TOKEN_NOTE not in output


def test_a_single_session_run_prints_no_token_note(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(monkeypatch, tmp_path)

    code, output = _run(_once(_source(tmp_path, SINGLE_SESSION)), capsys)

    assert code == 0, output
    assert TOKEN_NOTE not in output


def test_a_run_with_a_memory_case_prints_the_token_note(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run(
        _once(_source(tmp_path, [*SINGLE_SESSION, MEMORY_CASE]), "--memory", "memories"),
        capsys,
    )

    assert code in (0, 3), output
    assert fakes.summary()["metrics"][TOKENS]["n"] > 0
    assert TOKEN_NOTE in output
