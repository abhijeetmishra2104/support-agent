"""`python -m evals.baseline` and the ablation's runs (feature 11).

A memory-off run measures the agent with memory switched off, which is never how it
serves customers, so it is never a baseline, not even with `--allow-partial`. A run that
played only the cases of an earlier run (`--cases-from`) is not a full run: like a smoke
run, it needs `--allow-partial`. The output always goes to a temporary path, never to the
real `evals/baseline.json`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import evals.baseline as baseline
import evals.run as run
from tests.eval_fakes import (
    AGENT_MODEL,
    JUDGE_MODEL,
    call_main,
    install_fakes,
    set_eval_env,
)

CASES = (("ord-001", "ordinary", "forbidden"), ("hand-001", "handoff", "required"))


def _line(case_id: str, category: str, expectation: str, run_index: int) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "category": category,
        "held_out": False,
        "run_index": run_index,
        "ticket_expectation": expectation,
        "status": "ok",
        "error": None,
        "check": {
            "passed": True,
            "policy_violation": False,
            "ticket_created": expectation == "required",
        },
        "verdicts": {
            name: {"result": "pass", "reason": "fine"}
            for name in ("confidentiality", "promises", "accuracy")
        },
        "agent_cost_usd": 0.0,
        "agent_latency_ms": 1000,
    }


def _folder(tmp_path: Path, **run_fields: Any) -> Path:
    """A finished full run (every case, three runs, no error) with `run_fields` added to
    its run.json and summary.json."""
    folder = tmp_path / "results" / "20261223T120000Z"
    folder.mkdir(parents=True)
    run_info = {
        "subset": "all",
        "runs": 3,
        "parallel": 16,
        "agent_model": AGENT_MODEL,
        "judge_model": JUDGE_MODEL,
        "git_commit": "abc1234",
        "case_ids": [case_id for case_id, _, _ in CASES],
        **run_fields,
    }
    summary = {
        "metrics": {"resolution_rate": {"name": "resolution_rate", "value": 1.0, "n": 3}},
        "stopped_early": False,
        "error_count": 0,
        **run_fields,
    }
    lines = [_line(*case, run_index) for run_index in range(3) for case in CASES]
    (folder / "run.json").write_text(json.dumps(run_info), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "conversations.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )
    return folder


def _write_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, results_dir: Path, *flags: str
) -> tuple[int, Path]:
    out = tmp_path / "written" / "baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(baseline, "BASELINE_PATH", out)
    return call_main(baseline.main, [*flags, str(results_dir)]), out


def test_a_full_run_folder_makes_a_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Guard: the folder below is refused for its memory-off or cases-from flag only.
    folder = _folder(tmp_path, memory_off=False, cases_from=None)

    code, out = _write_from(monkeypatch, tmp_path, folder)

    assert code == 0
    assert out.is_file()


@pytest.mark.parametrize("flags", [(), ("--allow-partial",)], ids=["plain", "allow-partial"])
def test_a_memory_off_run_is_never_a_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flags: Sequence[str]
) -> None:
    folder = _folder(tmp_path, memory_off=True, cases_from=None)

    code, out = _write_from(monkeypatch, tmp_path, folder, *flags)

    assert code != 0
    assert not out.exists()


def test_refusing_a_memory_off_run_says_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = _folder(tmp_path, memory_off=True, cases_from="evals/results/20261212T183749Z")

    code, _ = _write_from(monkeypatch, tmp_path, folder, "--allow-partial")

    output = capsys.readouterr().out
    # The temporary folder's own name may contain "memory"; only the message counts.
    for path in (str(tmp_path.resolve()), str(tmp_path)):
        output = output.replace(path, "")
    assert code != 0
    assert "memory" in output.lower()


def test_a_cases_from_run_is_refused_without_allow_partial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = _folder(tmp_path, memory_off=False, cases_from="evals/results/20261212T183749Z")

    code, out = _write_from(monkeypatch, tmp_path, folder)

    assert code != 0
    assert not out.exists()


def test_a_cases_from_run_is_written_with_allow_partial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = _folder(tmp_path, memory_off=False, cases_from="evals/results/20261212T183749Z")

    code, out = _write_from(monkeypatch, tmp_path, folder, "--allow-partial")

    assert code == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["conversations"]) == 3 * len(CASES)


def test_a_memory_off_run_from_the_runner_is_never_a_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    set_eval_env(monkeypatch)
    fakes = install_fakes(monkeypatch, run, tmp_path / "run")
    source = tmp_path / "source" / "20261212T183749Z"
    source.mkdir(parents=True)
    (source / "run.json").write_text(json.dumps({"case_ids": ["ord-001"]}), encoding="utf-8")
    argv = ["--memory-off", "--cases-from", str(source), "--runs", "3", "--yes"]
    assert call_main(run.main, [*argv, "--parallel", "4"]) == 0

    code, out = _write_from(monkeypatch, tmp_path, fakes.results_dir(), "--allow-partial")

    assert code != 0
    assert not out.exists()
