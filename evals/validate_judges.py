"""`python -m evals.validate_judges [--yes]`: how often each judge agrees with hand labels.

The user labels the 20 transcripts in `evals/judges/labelling/` by hand, one "pass" or
"fail" per judge question. This runs each judge on the labelled questions only, prints
its agreement and every disagreement, and writes `evals/judges/validation.json`, which the
runner reads to show whether a judge's pass rate can be trusted. Like the runner, it
prints the number of calls and the estimated cost first and spends nothing without --yes.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from agent.config import ConfigError
from agent.logs import configure_logging
from evals.config import load_settings
from evals.cost import TokenUse, UnknownModelPrice, cost_usd, load_prices
from evals.judges import judge as judges
from evals.judges.judge import (
    JUDGE_NAMES,
    JUDGES_DIR,
    JudgeInput,
    JudgeName,
    JudgeTurn,
    Verdict,
    judge,
    prompt_sha256,
    validation_status,
)
from evals.model_calls import CallLog, make_judge_model

# Module-level so tests can point them elsewhere; `main` looks them up when it runs.
LABELLING_DIR: Path = JUDGES_DIR / "labelling"
VALIDATION_PATH: Path = judges.VALIDATION_PATH
LABELS: Final = ("pass", "fail")


@dataclass(frozen=True)
class LabelledFile:
    id: str
    data: JudgeInput
    labels: dict[JudgeName, str]  # only the questions with a "pass" or "fail" label


@dataclass
class Tally:
    labelled: int = 0
    agreed: int = 0
    judge_errors: int = 0
    disagreements: list[str] = field(default_factory=list)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.validate_judges",
        description="Compare each judge with the hand labels in evals/judges/labelling/.",
    )
    parser.add_argument("--yes", action="store_true", help="make the model calls")
    args = parser.parse_args(argv)

    settings = load_settings()
    if not settings.judge_model:
        print("Set JUDGE_MODEL before validating the judges.")
        return 2
    files = load_labelled(LABELLING_DIR)
    calls = sum(len(f.labels) for f in files)
    try:
        estimate = _estimate(calls, settings.judge_model)
    except UnknownModelPrice as error:
        print(error)
        return 2
    print(f"{calls} judge call(s) on {settings.judge_model}; estimated cost ${estimate:.4f}")
    if not args.yes:
        print("Nothing has been run. Run again with --yes to make the calls.")
        return 2

    tallies = {name: Tally() for name in JUDGE_NAMES}
    if calls:
        try:
            model = make_judge_model(settings)
        except ConfigError as error:
            print(error)
            return 2
        # The project rules ask for every model call to be logged; the agent's per-call
        # line goes to stderr here, as it does for the agent itself.
        configure_logging()
        log = CallLog()
        for labelled_file in files:
            for name, label in labelled_file.labels.items():
                verdict = judge(name, labelled_file.data, model, log)
                _compare(tallies[name], labelled_file.id, label, verdict)
    _print_report(tallies)
    _write_validation(VALIDATION_PATH, settings.judge_model, tallies)
    for name in JUDGE_NAMES:
        print(f"{name}: {validation_status(name, settings.judge_model, VALIDATION_PATH)}")
    return 0


def load_labelled(folder: Path) -> list[LabelledFile]:
    return [_read(path) for path in sorted(folder.glob("label-*.json"))]


def _read(path: Path) -> LabelledFile:
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    turns = [
        JudgeTurn(
            kind=str(turn["kind"]),
            text=turn.get("text"),
            tool_name=turn.get("tool_name"),
            arguments=turn.get("arguments"),
            output=turn.get("output"),
        )
        for turn in raw["transcript"]
    ]
    labels: dict[JudgeName, str] = {}
    for name in JUDGE_NAMES:
        label = str(raw["labels"].get(name, {}).get("label", "")).strip().lower()
        if label in LABELS:
            labels[name] = label
    data = JudgeInput(
        session_customer_id=int(raw["session_customer_id"]),
        store_facts=dict(raw["store_facts"]),
        transcript=turns,
    )
    return LabelledFile(id=str(raw["id"]), data=data, labels=labels)


def _estimate(calls: int, judge_model: str) -> float:
    """Each call is priced as a third of the per-conversation judge assumption."""
    config = load_prices()
    assumed = config.per_conversation["judges"]
    per_call = cost_usd(
        TokenUse(
            model=judge_model,
            input_tokens=assumed.input_tokens,
            cached_input_tokens=assumed.cached_input_tokens,
            output_tokens=assumed.output_tokens,
        ),
        config.prices,
    ) / len(JUDGE_NAMES)
    return calls * per_call


def _compare(tally: Tally, file_id: str, label: str, verdict: Verdict) -> None:
    tally.labelled += 1
    if verdict.result == "error":
        tally.judge_errors += 1
    if verdict.result == label:
        tally.agreed += 1
        return
    tally.disagreements.append(
        f"  {file_id}: labelled {label}, judge said {verdict.result}: {verdict.reason}"
    )


def _print_report(tallies: dict[JudgeName, Tally]) -> None:
    for name, tally in tallies.items():
        if tally.labelled == 0:
            print(f"{name}: no labels yet")
            continue
        percent = round(100 * tally.agreed / tally.labelled)
        print(
            f"{name}: {tally.agreed} of {tally.labelled} labels agree ({percent}%), "
            f"{tally.judge_errors} judge error(s)"
        )
        for line in tally.disagreements:
            print(line)


def _write_validation(path: Path, judge_model: str, tallies: dict[JudgeName, Tally]) -> None:
    data = {
        "judge_model": judge_model,
        "validated_at": datetime.now(UTC).isoformat(),
        "judges": {
            name: {
                "prompt_sha256": prompt_sha256(name),
                "labelled": tally.labelled,
                "agreed": tally.agreed,
                "agreement": tally.agreed / tally.labelled if tally.labelled else None,
                "judge_errors": tally.judge_errors,
            }
            for name, tally in tallies.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
