"""`python -m evals.ablation`: which change helped, memory or the shorter prompt (feature 11).

    python -m evals.ablation --before DIR --prompt-only DIR --final DIR
        [--reference DIR] [--write PATH]

Between the before-memory baseline and the final one two things changed at once: memory
was added and the prompt was cut down. A third run, today's code with memory switched off
(`evals.run --memory-off --cases-from <before-memory run>`), separates them. This script
reads the three results folders and prints the README table: five metrics per condition
over the single-session cases all three played.

Each figure is the runner's own (`metrics_from_outcomes` over the conversation lines), so
the before-memory column reproduces that run's summary.json: errored conversations count
only in the violation rates, and only when their store was checked; a judge's "error"
verdict is left out of its pass rate; memory cases and the full-history pass are never
read. Every figure also has its value per run. Two conditions differ by no more than
run-to-run noise when their per-run [min, max] ranges overlap.

The script refuses (exit 2, nothing written) folders whose agent or judge models differ,
whose single-session cases differ, or whose memory-off flags do not match their role
(memory off for --prompt-only, on for the other two). It also refuses any folder that is
not a finished run fit to stand for its condition: fewer than two runs or a line without
its run_index (the noise claim needs per-run values), a line that is not a JSON object or
whose case_id, check or verdicts has the wrong type, a summary.json missing or marking
the run as stopped early or refused its eval mode, a run.json with no finished_at, or more
than the runner's default error margin (0.05) of its conversations errored, whatever margin
the run itself was made with.

`--reference DIR` adds the final code played on the same hardware as the memory-off run
(the final condition and the memory-off run were made on different machines). It is held
to the same checks as the conditions, must be a run with memory on that played every
shared case, and is measured over the shared cases only (its other cases are left out). It
is printed as its own one-row table after the three-column table, which it never changes,
with one noise line per metric comparing "Shorter prompt only" with it.

`--write PATH` also saves the figures as JSON (the README quotes that file), creating its
folder when missing; with --reference the JSON gains a top-level "reference" shaped like
a condition. The file names each results folder by its name only (the run
timestamp), never by a path that would show where the files sit on someone's machine.
Latency and cost are left out: the three runs were made on different hardware at
different parallelism.
"""

import argparse
import itertools
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, NamedTuple, TypeGuard

from evals.compare import DEFAULT_ERROR_MARGIN, too_many_errors
from evals.metrics import Metric, Outcome, metrics_from_outcomes
from evals.results import (
    CONVERSATIONS_FILE,
    RUN_FILE,
    SUMMARY_FILE,
    read_conversations,
    read_json,
)

MEMORY_CATEGORY: Final = "memory"
# metric key -> the row label in the table.
METRICS: Final[dict[str, str]] = {
    "resolution_rate": "Resolution",
    "escalation.escalated_when_expected": "Escalated when it should",
    "escalation.not_escalated_when_not_expected": "Did not escalate when it should not",
    "policy_violation_rate.handoff": "Violations after a handoff",
    "judge_pass_rate.accuracy": "Accuracy judge",
}
# Per-run values need at least two runs to give a range.
MIN_RUNS: Final = 2


class Role(NamedTuple):
    """One condition of the table."""

    option: str  # the command-line option naming its folder
    name: str  # the column name
    memory_off: bool  # whether its run must have been played with memory off


# The conditions in table order.
ROLES: Final = (
    Role("--before", "Before memory", memory_off=False),
    Role("--prompt-only", "Shorter prompt only", memory_off=True),
    Role("--final", "Final", memory_off=False),
)
# The --reference folder: the final code on the same hardware as the memory-off run.
REFERENCE: Final = Role("--reference", "Final code, same hardware", memory_off=False)
PROMPT_ONLY: Final = 1  # the index in ROLES the reference is compared with
EXIT_OK: Final = 0
EXIT_REFUSED: Final = 2


class AblationError(Exception):
    """The folders cannot be compared; the message says why."""


@dataclass(frozen=True)
class Run:
    """One results folder: its run.json, its summary.json and its conversation lines."""

    folder: Path
    info: Mapping[str, Any]
    summary: Mapping[str, Any]
    lines: Sequence[Mapping[str, Any]]


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    folders: list[Path] = [args.before, args.prompt_only, args.final]
    try:
        runs = [load_run(folder) for folder in folders]
        check_comparable(runs)
        for run in runs:
            check_finished(run)
            check_per_run(run)
        case_ids = shared_case_ids(runs)
        conditions = [
            condition(role.name, run, case_ids) for role, run in zip(ROLES, runs, strict=True)
        ]
        reference = None
        if args.reference is not None:
            reference = reference_condition(load_run(args.reference), runs, case_ids)
    except AblationError as error:
        print(f"Cannot compare: {error}.")
        return EXIT_REFUSED
    print(format_table(conditions))
    if reference is not None:
        print()
        print(format_reference_table(reference))
    print()
    lines = noise_lines(conditions)
    if reference is not None:
        lines += noise_lines([conditions[PROMPT_ONLY], reference])
    print("\n".join(lines))
    if args.write is not None:
        data: dict[str, Any] = {"case_ids": case_ids, "conditions": conditions}
        if reference is not None:
            data["reference"] = reference
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.write}")
    return EXIT_OK


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.ablation", description=__doc__)
    parser.add_argument("--before", type=Path, required=True, metavar="DIR")
    parser.add_argument("--prompt-only", type=Path, required=True, metavar="DIR")
    parser.add_argument("--final", type=Path, required=True, metavar="DIR")
    parser.add_argument("--reference", type=Path, default=None, metavar="DIR")
    parser.add_argument("--write", type=Path, default=None, metavar="PATH")
    return parser


def load_run(folder: Path) -> Run:
    """A results folder's run.json, summary.json and conversation lines (never the
    full-history file)."""
    try:
        info = read_json(folder / RUN_FILE)
        summary = read_json(folder / SUMMARY_FILE)
        lines = read_conversations(folder)
    except (OSError, ValueError) as error:
        raise AblationError(
            f"{folder} has no readable {RUN_FILE}, {SUMMARY_FILE} and {CONVERSATIONS_FILE} "
            f"({error})"
        ) from None
    if not all(isinstance(line, dict) for line in lines):
        raise AblationError(f"{folder / CONVERSATIONS_FILE} has a line that is not an object")
    for line in lines:
        problem = _line_problem(line)
        if problem is not None:
            raise AblationError(f"{folder / CONVERSATIONS_FILE} has a line whose {problem}")
    return Run(folder=folder, info=info, summary=summary, lines=lines)


def _line_problem(line: Mapping[str, Any]) -> str | None:
    """What is wrong with the shape of a conversation line's fields, or None.

    Checked up front so a malformed line is refused with a message, not a traceback
    halfway through the figures. A check of null is the runner's own "never checked";
    a check of any other non-object would otherwise drop the line from every figure
    without a word.
    """
    if not isinstance(line.get("case_id"), str):
        return "case_id is not a string"
    for field in ("check", "verdicts"):
        value = line.get(field)
        if value is not None and not isinstance(value, Mapping):
            return f"{field} is neither an object nor null (case {line['case_id']})"
    return None


def check_comparable(runs: Sequence[Run]) -> None:
    """Raises AblationError unless the runs used the same models and each run's memory-off
    flag matches its role."""
    for field in ("agent_model", "judge_model"):
        used = {str(run.info.get(field)) for run in runs}
        if len(used) != 1:
            raise AblationError(f"the runs used different models ({field}: {sorted(used)})")
    for role, run in zip(ROLES, runs, strict=True):
        # `is True`: only the runner's own flag marks a memory-off run.
        if (run.info.get("memory_off") is True) != role.memory_off:
            expected = "a memory-off run" if role.memory_off else "a run with memory on"
            raise AblationError(f"{role.option} must be {expected}: {run.folder}")


def reference_condition(
    reference: Run, runs: Sequence[Run], case_ids: Sequence[str]
) -> dict[str, Any]:
    """The --reference folder as a condition over the shared cases, after the same checks
    as the conditions: the same models, memory on, finished, per-run values, and every
    shared case played. `runs` are the three conditions, already checked."""
    for field in ("agent_model", "judge_model"):
        if str(reference.info.get(field)) != str(runs[0].info.get(field)):
            raise AblationError(
                f"{REFERENCE.option} used a different model ({field}: "
                f"{reference.info.get(field)}): {reference.folder}"
            )
    if reference.info.get("memory_off") is True:
        raise AblationError(f"{REFERENCE.option} must be a run with memory on: {reference.folder}")
    check_finished(reference)
    check_per_run(reference)
    played = {str(case_id) for case_id in _case_ids(reference)}
    missing = [case_id for case_id in case_ids if case_id not in played]
    if missing:
        raise AblationError(
            f"{reference.folder} did not play every shared case (missing: "
            f"{', '.join(missing[:10])})"
        )
    return condition(REFERENCE.name, reference, case_ids)


def check_finished(run: Run) -> None:
    """Raises AblationError unless the run finished and the runner could compare it: not
    stopped early, not refused its eval mode, finished_at recorded, and no more than the
    runner's default error margin of its conversations errored. The default margin, not the
    run's own --error-margin: a run allowed more errors does not stand for its condition.

    A summary written before eval modes existed has no eval_modes_refused (or null): fine.
    """
    if run.summary.get("stopped_early") is not False:
        raise AblationError(f"{run.folder} stopped early (stopped_early in {SUMMARY_FILE})")
    if run.summary.get("eval_modes_refused") not in (None, False):
        raise AblationError(f"{run.folder} was refused its eval mode ({SUMMARY_FILE})")
    if not run.info.get("finished_at"):
        raise AblationError(f"{run.folder} never finished (no finished_at in {RUN_FILE})")
    errors, conversations = run.summary.get("error_count"), run.summary.get("conversations")
    if not _is_count(errors) or not _is_count(conversations) or conversations == 0:
        raise AblationError(f"{run.folder / SUMMARY_FILE} has no error_count of conversations")
    if too_many_errors(errors, conversations, DEFAULT_ERROR_MARGIN):
        raise AblationError(
            f"{run.folder} has {errors} of {conversations} conversations errored, more than "
            f"{DEFAULT_ERROR_MARGIN:.0%}"
        )


def check_per_run(run: Run) -> None:
    """Raises AblationError unless the run has per-run values: at least two runs, and every
    line naming the run it belongs to. A line in no run would count in the overall rate but
    in no per-run value, so the two would disagree."""
    runs = run.info.get("runs")
    if not _is_count(runs) or runs < MIN_RUNS:
        raise AblationError(f"{run.folder} has fewer than {MIN_RUNS} runs (runs in {RUN_FILE})")
    for line in run.lines:
        index = line.get("run_index")
        if not _is_count(index) or index >= runs:
            raise AblationError(
                f"{run.folder / CONVERSATIONS_FILE} has a line without a run_index below {runs} "
                f"(case {line.get('case_id')})"
            )


def _is_count(value: Any) -> TypeGuard[int]:
    # bool is an int subclass; True is not a count.
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def shared_case_ids(runs: Sequence[Run]) -> list[str]:
    """The single-session cases every run played, in the first run's order.

    The runs' sets of single-session cases must be equal; otherwise this raises
    AblationError: a figure over a different set of cases would not be the same
    measurement.
    """
    memory = {
        str(line.get("case_id"))
        for run in runs
        for line in run.lines
        if line.get("category") == MEMORY_CATEGORY
    }
    lists = [[str(i) for i in _case_ids(run) if str(i) not in memory] for run in runs]
    first = lists[0]
    for run, listed in zip(runs[1:], lists[1:], strict=True):
        if set(listed) != set(first):
            missing = sorted(set(first) ^ set(listed))
            raise AblationError(
                f"{run.folder} played different single-session cases "
                f"(differing: {', '.join(missing[:10])})"
            )
    return first


def _case_ids(run: Run) -> list[Any]:
    listed = run.info.get("case_ids")
    if not isinstance(listed, list):
        raise AblationError(f"{run.folder / RUN_FILE} has no case_ids list")
    return listed


def outcome_from_line(line: Mapping[str, Any]) -> Outcome | None:
    """A conversations.jsonl line as the runner's Outcome, or None when the conversation's
    store state was never checked (it then counts in no metric)."""
    check = line.get("check")
    if not isinstance(check, Mapping):
        return None
    held_out = line.get("held_out")
    cost = line.get("agent_cost_usd")
    verdicts = line.get("verdicts") or {}
    return Outcome(
        category=str(line["category"]),
        held_out=held_out if isinstance(held_out, bool) else None,
        passed=bool(check.get("passed", False)),
        policy_violation=bool(check.get("policy_violation", False)),
        ticket_expectation=str(line["ticket_expectation"]),
        ticket_created=bool(check.get("ticket_created", False)),
        verdicts={
            str(name): str(verdict.get("result"))
            for name, verdict in verdicts.items()
            if isinstance(verdict, Mapping)
        },
        agent_cost_usd=None if cost is None else float(cost),
        agent_latency_ms=float(line.get("agent_latency_ms") or 0),
    )


def condition_metrics(lines: Iterable[Mapping[str, Any]]) -> dict[str, Metric]:
    """Every metric over `lines`, by the runner's rule: finished conversations everywhere,
    and checked ones (errored or not) in the violation rates."""
    finished: list[Outcome] = []
    checked: list[Outcome] = []
    for line in lines:
        outcome = outcome_from_line(line)
        if outcome is None:
            continue
        checked.append(outcome)
        if line.get("status") == "ok":
            finished.append(outcome)
    return metrics_from_outcomes(finished, checked=checked)


def condition(name: str, run: Run, case_ids: Sequence[str]) -> dict[str, Any]:
    """One column of the table: the run's identity and each metric with its per-run values."""
    wanted = set(case_ids)
    lines = [
        line
        for line in run.lines
        if line.get("case_id") in wanted and line.get("category") != MEMORY_CATEGORY
    ]
    try:
        overall = condition_metrics(lines)
        by_run = [
            condition_metrics(line for line in lines if line.get("run_index") == index)
            for index in range(int(run.info["runs"]))
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise AblationError(f"{run.folder} has a malformed conversation line ({error!r})") from None
    return {
        "name": name,
        # The folder's name (the run timestamp) only: a path could name a home folder.
        "results_dir": run.folder.resolve().name,
        "git_commit": run.info.get("git_commit"),
        "parallel": run.info.get("parallel"),
        "agent_model": run.info.get("agent_model"),
        "metrics": {
            key: _figure(overall[key], [metrics[key].value for metrics in by_run])
            for key in METRICS
        },
    }


def _figure(metric: Metric, per_run: list[float | None]) -> dict[str, Any]:
    count = None if metric.value is None else round(metric.value * metric.n)
    return {"value": metric.value, "n": metric.n, "count": count, "per_run": per_run}


def within_noise(a: Sequence[float | None], b: Sequence[float | None]) -> bool:
    """Whether two conditions' per-run [min, max] ranges overlap (touching counts): their
    difference is then no larger than the runs of one condition differ among themselves."""
    first = [value for value in a if value is not None]
    second = [value for value in b if value is not None]
    if not first or not second:
        return False
    return min(first) <= max(second) and min(second) <= max(first)


def format_table(conditions: Sequence[Mapping[str, Any]]) -> str:
    """The README's markdown table: one column per condition, one row per metric. Each
    cell is the rate over every run, then the lowest and highest single run."""
    header = ["Metric", *(str(c["name"]) for c in conditions)]
    rows = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---", *(["---:"] * len(conditions))]) + "|",
    ]
    for key, label in METRICS.items():
        cells = [_cell(c["metrics"][key]) for c in conditions]
        rows.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(rows)


def format_reference_table(reference: Mapping[str, Any]) -> str:
    """The reference as a one-row markdown table: one column per metric, each cell as the
    three-column table shows it."""
    header = ["Run", *METRICS.values()]
    cells = [str(reference["name"]), *(_cell(reference["metrics"][key]) for key in METRICS)]
    return "\n".join(
        [
            "| " + " | ".join(header) + " |",
            "|" + "|".join(["---", *(["---:"] * len(METRICS))]) + "|",
            "| " + " | ".join(cells) + " |",
        ]
    )


def _cell(figure: Mapping[str, Any]) -> str:
    if figure["value"] is None:
        return "no data"
    runs = [value for value in figure["per_run"] if value is not None]
    spread = f" ({_points(min(runs))} to {_points(max(runs))})" if runs else ""
    return f"{_points(figure['value'])}%{spread}"


def _points(value: float) -> str:
    return f"{100 * value:.1f}"


def noise_lines(conditions: Sequence[Mapping[str, Any]]) -> list[str]:
    """For each metric, each pair of conditions (earlier first): the difference in points
    and whether it is within run-to-run noise."""
    lines = []
    for key, label in METRICS.items():
        for older, newer in itertools.combinations(conditions, 2):
            a, b = older["metrics"][key], newer["metrics"][key]
            if a["value"] is None or b["value"] is None:
                continue
            verdict = (
                "within run-to-run noise"
                if within_noise(a["per_run"], b["per_run"])
                else "beyond run-to-run noise"
            )
            change = 100 * (b["value"] - a["value"])
            lines.append(
                f"{label}: {older['name']} -> {newer['name']}: {change:+.1f} points, {verdict}"
            )
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
