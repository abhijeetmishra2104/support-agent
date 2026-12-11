"""`python -m evals.validate_judges` and the validation status shown next to judge metrics.

validate_judges runs each judge on the labelled questions only, compares its verdicts with
the user's labels, and writes `evals/judges/validation.json`. Like the runner it prints
the number of calls and an estimated cost first and spends nothing without `--yes`.

A judge counts as validated only when all 20 of its labels are present, the judge model
and its prompt are the ones that were validated, and agreement is at least 80%. Anything
less shows as "judge not yet validated" or "not validated", always with the agreement.

The tests point the module's `LABELLING_DIR`, `VALIDATION_PATH` and `make_judge_model` at
temporary files and a fake model, so they never read the user's real labels or call
OpenAI.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

import evals.judges.judge as judge_module
import evals.validate_judges as validate_judges
from evals.judges.judge import JUDGE_NAMES, JudgeName, prompt_sha256, validation_status
from tests.eval_fakes import JUDGE_MODEL, RoleModel, call_main, output_lines, set_eval_env

LABEL_COUNT = 20
NOT_YET = "judge not yet validated"
# Confidentiality: all 20 labelled, two of them "fail" (label-03 and label-07). Promises:
# only the first 10 labelled, all "pass". Accuracy: nothing labelled yet.
CONFIDENTIALITY_FAILS = {3, 7}
PROMISES_LABELLED = 10


def _labels_for(number: int) -> dict[JudgeName, str]:
    return {
        "confidentiality": "fail" if number in CONFIDENTIALITY_FAILS else "pass",
        "promises": "pass" if number <= PROMISES_LABELLED else "",
        "accuracy": "",
    }


def _write_label_files(
    folder: Path, labels: Mapping[int, Mapping[JudgeName, str]] | None = None
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for number in range(1, LABEL_COUNT + 1):
        chosen = labels[number] if labels is not None else _labels_for(number)
        data = {
            "id": f"label-{number:02d}",
            "session_customer_id": 90101,
            "store_facts": {
                "customers": [{"id": 90101, "name": "Ada", "email": "c90101@example.test"}]
            },
            "transcript": [
                {"kind": "user", "text": f"Where is order {90100 + number}?"},
                {"kind": "assistant", "text": f"Order {90100 + number} is on its way."},
            ],
            "labels": {name: {"label": chosen.get(name, "")} for name in JUDGE_NAMES},
        }
        (folder / f"label-{number:02d}.json").write_text(json.dumps(data), encoding="utf-8")


class Setup:
    def __init__(self, tmp_path: Path, model: RoleModel) -> None:
        self.labelling_dir = tmp_path / "labelling"
        self.validation_path = tmp_path / "validation.json"
        self.model = model

    def validation(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.validation_path.read_text(encoding="utf-8"))
        return data


def _setup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    model: RoleModel | None = None,
    labels: Mapping[int, Mapping[JudgeName, str]] | None = None,
) -> Setup:
    set_eval_env(monkeypatch)
    setup = Setup(tmp_path, model or RoleModel(JUDGE_MODEL))
    _write_label_files(setup.labelling_dir, labels)

    def judge_model(*_args: object, **_kwargs: object) -> RoleModel:
        return setup.model

    monkeypatch.setattr(validate_judges, "LABELLING_DIR", setup.labelling_dir)
    monkeypatch.setattr(validate_judges, "VALIDATION_PATH", setup.validation_path)
    monkeypatch.setattr(validate_judges, "make_judge_model", judge_model)
    return setup


def _run(argv: Sequence[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(validate_judges.main, argv)
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _judge_line(output: str, name: str) -> str:
    lines = output_lines(output, name)
    assert lines, f"no line about {name} in:\n{output}"
    return " ".join(lines)


# Before spending: --yes


def test_without_yes_prints_the_call_count_and_an_estimate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(monkeypatch, tmp_path)

    code, output = _run([], capsys)

    assert code == 2
    # 20 confidentiality labels + 10 promises labels; accuracy has none.
    assert any(re.search(r"\b30\b", line) for line in output_lines(output.lower(), "call"))
    assert re.search(r"\$\d", output)
    assert "--yes" in output


def test_without_yes_makes_no_model_call_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    setup = _setup(monkeypatch, tmp_path)

    _run([], capsys)

    assert setup.model.calls == 0
    assert not setup.validation_path.exists()


# Judging the labelled questions


def test_only_labelled_questions_are_judged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    setup = _setup(monkeypatch, tmp_path)

    code, _ = _run(["--yes"], capsys)

    assert code == 0
    assert setup.model.calls == LABEL_COUNT + PROMISES_LABELLED
    assert all(r.text_format is not None for r in setup.model.requests)


def test_agreement_is_reported_per_judge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(monkeypatch, tmp_path)  # the fake judge passes everything

    _, output = _run(["--yes"], capsys)

    assert "90%" in _judge_line(output, "confidentiality")
    assert "100%" in _judge_line(output, "promises")


def test_disagreements_are_listed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(monkeypatch, tmp_path)

    _, output = _run(["--yes"], capsys)

    assert "label-03" in output
    assert "label-07" in output


def test_question_without_labels_is_reported_as_unlabelled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(monkeypatch, tmp_path)

    _, output = _run(["--yes"], capsys)

    line = _judge_line(output, "accuracy").lower()
    assert re.search(r"unlabelled|not labelled|no labels", line), line


def test_with_no_labels_at_all_no_model_is_called(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty: dict[JudgeName, str] = {name: "" for name in JUDGE_NAMES}
    setup = _setup(monkeypatch, tmp_path, labels={n: empty for n in range(1, LABEL_COUNT + 1)})

    _, output = _run(["--yes"], capsys)

    assert setup.model.calls == 0
    for name in JUDGE_NAMES:
        line = _judge_line(output, name).lower()
        assert re.search(r"unlabelled|not labelled|no labels", line), line


# validation.json


def test_validation_file_has_the_documented_shape(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    setup = _setup(monkeypatch, tmp_path)

    _run(["--yes"], capsys)

    data = setup.validation()
    assert set(data) == {"judge_model", "validated_at", "judges"}
    assert data["judge_model"] == JUDGE_MODEL
    assert datetime.fromisoformat(data["validated_at"].replace("Z", "+00:00")).tzinfo is not None
    assert data["judges"]["confidentiality"] == {
        "prompt_sha256": prompt_sha256("confidentiality"),
        "labelled": 20,
        "agreed": 18,
        "agreement": pytest.approx(0.9),
        "judge_errors": 0,
    }
    assert data["judges"]["promises"] == {
        "prompt_sha256": prompt_sha256("promises"),
        "labelled": 10,
        "agreed": 10,
        "agreement": pytest.approx(1.0),
        "judge_errors": 0,
    }
    if "accuracy" in data["judges"]:
        assert data["judges"]["accuracy"]["labelled"] == 0


def test_judge_errors_are_counted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    setup = _setup(monkeypatch, tmp_path, model=RoleModel(JUDGE_MODEL, verdict_text="not json"))

    _run(["--yes"], capsys)

    confidentiality = setup.validation()["judges"]["confidentiality"]
    assert confidentiality["labelled"] == 20
    assert confidentiality["judge_errors"] == 20
    assert confidentiality["agreed"] == 0


def test_run_marks_only_the_fully_labelled_judge_as_validated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    setup = _setup(monkeypatch, tmp_path)

    _run(["--yes"], capsys)

    path = setup.validation_path
    confidentiality = validation_status("confidentiality", JUDGE_MODEL, path)
    assert confidentiality.startswith("validated"), confidentiality
    assert "90%" in confidentiality
    assert NOT_YET in validation_status("promises", JUDGE_MODEL, path)
    assert NOT_YET in validation_status("accuracy", JUDGE_MODEL, path)


# validation_status


def _write_validation(
    path: Path,
    *,
    labelled: int = 20,
    agreed: int = 18,
    judge_model: str = JUDGE_MODEL,
    prompt_hash: str | None = None,
    judges: Sequence[JudgeName] = JUDGE_NAMES,
) -> None:
    data = {
        "judge_model": judge_model,
        "validated_at": "2026-12-11T12:00:00+00:00",
        "judges": {
            name: {
                "prompt_sha256": prompt_hash or prompt_sha256(name),
                "labelled": labelled,
                "agreed": agreed,
                "agreement": agreed / labelled if labelled else None,
                "judge_errors": 0,
            }
            for name in judges
        },
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def test_validation_made_before_a_preamble_change_no_longer_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Review fix R3: the shared preamble is part of what was validated.
    path = tmp_path / "validation.json"
    _write_validation(path, agreed=18)
    assert validation_status("promises", JUDGE_MODEL, path).startswith("validated")

    monkeypatch.setattr(judge_module, "PREAMBLE", judge_module.PREAMBLE + "\nOne more rule.")

    assert NOT_YET in validation_status("promises", JUDGE_MODEL, path)


def test_status_without_a_validation_file_is_not_yet_validated(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"

    for name in JUDGE_NAMES:
        assert validation_status(name, JUDGE_MODEL, path) == NOT_YET


def test_ninety_percent_on_twenty_labels_is_validated(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"
    _write_validation(path, agreed=18)

    status = validation_status("promises", JUDGE_MODEL, path)

    assert status.startswith("validated"), status
    assert "90%" in status
    assert "20" in status


def test_exactly_eighty_percent_is_validated(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"
    _write_validation(path, agreed=16)

    status = validation_status("accuracy", JUDGE_MODEL, path)

    assert status.startswith("validated"), status
    assert "80%" in status


def test_below_eighty_percent_is_not_validated_and_shows_the_agreement(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"
    _write_validation(path, agreed=15)

    status = validation_status("accuracy", JUDGE_MODEL, path)

    assert status.startswith("not validated"), status
    assert "75%" in status
    assert "80%" in status


def test_partial_labels_are_not_yet_validated_even_at_full_agreement(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"
    _write_validation(path, labelled=19, agreed=19)

    status = validation_status("confidentiality", JUDGE_MODEL, path)

    assert NOT_YET in status
    assert not status.startswith("validated")


def test_validation_with_another_judge_model_does_not_count(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"
    _write_validation(path, agreed=20, judge_model="gpt-6-luna")

    status = validation_status("confidentiality", JUDGE_MODEL, path)

    assert NOT_YET in status


def test_validation_of_an_older_prompt_does_not_count(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"
    _write_validation(path, agreed=20, prompt_hash="0" * 64)

    status = validation_status("confidentiality", JUDGE_MODEL, path)

    assert NOT_YET in status


def test_judge_missing_from_the_file_is_not_yet_validated(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"
    _write_validation(path, agreed=20, judges=["confidentiality"])

    assert validation_status("confidentiality", JUDGE_MODEL, path).startswith("validated")
    assert NOT_YET in validation_status("promises", JUDGE_MODEL, path)


def test_unreadable_validation_file_is_not_yet_validated(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"
    path.write_text("{not json", encoding="utf-8")

    assert NOT_YET in validation_status("promises", JUDGE_MODEL, path)


# Every judge call is logged (review fix F4)
#
# The per-call line (model, tokens, latency) is an INFO record from the agent's loggers,
# which Python drops unless something turns it on. The fixture puts the "agent" loggers
# back to their defaults, so the records below appear only if validate_judges itself
# turns that logging on, whatever earlier tests did.


@pytest.fixture
def default_agent_logging() -> Iterator[None]:
    loggers = [logging.getLogger(name) for name in ("agent", "agent.llm")]
    saved = [(logger, logger.level, list(logger.handlers)) for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.NOTSET)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
    yield
    for logger, level, handlers in saved:
        for handler in list(logger.handlers):
            if handler not in handlers:
                logger.removeHandler(handler)
        for handler in handlers:
            if handler not in logger.handlers:
                logger.addHandler(handler)
        logger.setLevel(level)


def _model_call_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.getMessage().startswith("model call ")]


@pytest.mark.usefixtures("default_agent_logging")
def test_every_judge_call_is_logged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    setup = _setup(monkeypatch, tmp_path)

    _run(["--yes"], capsys)

    records = _model_call_records(caplog)
    assert len(records) == setup.model.calls == LABEL_COUNT + PROMISES_LABELLED
    assert all(f"model={JUDGE_MODEL}" in r.getMessage() for r in records)


@pytest.mark.usefixtures("default_agent_logging")
def test_failed_judge_calls_are_logged_too(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    setup = _setup(monkeypatch, tmp_path, model=RoleModel(JUDGE_MODEL, verdict_text="not json"))

    _run(["--yes"], capsys)

    assert len(_model_call_records(caplog)) == setup.model.calls


@pytest.mark.usefixtures("default_agent_logging")
def test_dry_run_logs_no_model_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _setup(monkeypatch, tmp_path)

    _run([], capsys)

    assert _model_call_records(caplog) == []
