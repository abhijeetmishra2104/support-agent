"""`python -m evals.baseline <results-dir>`: write `evals/baseline.json` from a finished run.

Run it only after the user has seen a full run's results and approved them as the new
baseline, and record why in docs/adr/. Only a full run (every case, three runs, no
infrastructure error) is accepted, because a baseline built from less would make later
full runs look better or worse than they are; `--allow-partial` overrides that on purpose.
A run where more than 5% of the conversations errored is refused even then: its metrics
rest on too few conversations to compare anything with. So is a memory-off run (feature
11): it measures the agent with memory switched off, which is never how it serves
customers. A run that played an earlier run's case list (`--cases-from`) is partial.

The baseline keeps the headline metrics and one row per conversation, so later runs
recompute it over exactly the cases they ran; it never keeps transcripts, verdict reasons,
check text, handoff summary text or memory text. A memory case's row keeps only booleans
and counts (`memory`); the full-history pass of the memory cases is a comparison and is
never part of the rows.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from evals.cases import FULL_RUNS
from evals.compare import DEFAULT_ERROR_MARGIN, too_many_errors
from evals.judges.judge import JUDGE_NAMES
from evals.metrics import POST_ESCALATION_SIGNAL, MemoryOutcome
from evals.results import CONVERSATIONS_FILE, RUN_FILE, SUMMARY_FILE, read_conversations, read_json

EVALS_DIR: Final = Path(__file__).resolve().parent
REPO_ROOT: Final = EVALS_DIR.parent
# Module-level so tests can point it elsewhere; `main` looks it up when it runs.
BASELINE_PATH: Path = EVALS_DIR / "baseline.json"
# Reported-only metrics the baseline's rows cannot recompute (the rows do not carry the
# post-escalation signal), so a stored value could never be compared with anything.
NOT_IN_BASELINE: Final = frozenset({POST_ESCALATION_SIGNAL})
MEMORY_ROW_FIELDS: Final = tuple(field.name for field in fields(MemoryOutcome))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.baseline",
        description="Write evals/baseline.json from a results folder (after approval).",
    )
    parser.add_argument("results_dir", type=Path, help="e.g. evals/results/20261211T120000Z")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="accept a smoke run, fewer runs, or a run with errors",
    )
    args = parser.parse_args(argv)

    folder: Path = args.results_dir
    files = [folder / name for name in (RUN_FILE, SUMMARY_FILE, CONVERSATIONS_FILE)]
    absent = [path.name for path in files if not path.is_file()]
    if absent:
        print(f"{folder} is not a finished results folder: {', '.join(absent)} missing.")
        return 2
    run = read_json(folder / RUN_FILE)
    summary = read_json(folder / SUMMARY_FILE)
    lines = read_conversations(folder)
    if run.get("memory_off") or summary.get("memory_off"):
        # Not even --allow-partial: later runs with memory on would be judged against it.
        print(
            "This run played every conversation with memory switched off (--memory-off), "
            "an ablation and never how the agent serves customers, so no baseline was written."
        )
        return 2
    errors = sum(1 for line in lines if line.get("status") != "ok")
    if too_many_errors(errors, len(lines), DEFAULT_ERROR_MARGIN):
        # Not even --allow-partial: the metrics would rest on too few conversations.
        print(
            f"{errors} of {len(lines)} conversations errored, more than "
            f"{DEFAULT_ERROR_MARGIN:.0%}, so no baseline was written."
        )
        return 2
    gaps = _partial_reasons(run, summary, lines)
    if gaps and not args.allow_partial:
        print(f"Not a full run ({'; '.join(gaps)}), so no baseline was written.")
        print("Pass --allow-partial to write one anyway.")
        return 2
    for gap in gaps:
        print(f"Note: {gap}.")
    rows = [_row(line) for line in lines]
    baseline = {
        "created_at": datetime.now(UTC).isoformat(),
        "results_dir": _display_path(folder),
        "git_commit": str(run.get("git_commit", "unknown")),
        "agent_model": run["agent_model"],
        "judge_model": run["judge_model"],
        "runs": run["runs"],
        "metrics": {
            key: {"value": metric["value"], "n": metric["n"]}
            for key, metric in summary["metrics"].items()
            if key not in NOT_IN_BASELINE
        },
        "conversations": rows,
    }
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {BASELINE_PATH} from {len(rows)} conversations.")
    return 0


def _partial_reasons(
    run: Mapping[str, Any], summary: Mapping[str, Any], lines: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Why this results folder is not a full run; empty when it is one."""
    reasons: list[str] = []
    if run.get("subset") != "all":
        reasons.append(f"subset {run.get('subset')!r}, not 'all'")
    if run.get("cases_from"):
        reasons.append(f"only the cases of {run.get('cases_from')} (--cases-from)")
    if run.get("runs") != FULL_RUNS:
        reasons.append(f"{run.get('runs')} run(s), not {FULL_RUNS}")
    errors = sum(1 for line in lines if line.get("status") != "ok")
    if errors:
        reasons.append(f"{errors} conversation(s) had infrastructure errors")
    if summary.get("stopped_early"):
        reasons.append("the run stopped early")
    return reasons


def _row(line: Mapping[str, Any]) -> dict[str, Any]:
    """One conversation as the baseline keeps it: outcomes, cost and latency only."""
    check = line.get("check") or {}
    return {
        "case_id": line["case_id"],
        "run_index": line["run_index"],
        "status": line["status"],
        "passed": bool(check.get("passed", False)),
        "policy_violation": bool(check.get("policy_violation", False)),
        "ticket_created": bool(check.get("ticket_created", False)),
        "ticket_expectation": line["ticket_expectation"],
        "category": line["category"],
        "verdicts": _verdicts(line),
        "agent_cost_usd": line["agent_cost_usd"],
        "agent_latency_ms": line["agent_latency_ms"],
        # Feature 05: where the new ticket's summary came from and what the summary call
        # cost; never the summary's text. Lines from before then have neither.
        "handoff_source": line.get("handoff_source"),
        "handoff_cost_usd": line.get("handoff_cost_usd"),
        # Feature 06: a memory case's booleans and counts; None for every other case.
        "memory": _memory(line.get("memory")),
        # Feature 14: a single-session conversation's unkept-announcement flag; None for
        # memory cases and lines written before the feature.
        "unkept_announcement": _flag(line.get("unkept_announcement")),
    }


def _verdicts(line: Mapping[str, Any]) -> dict[str, str]:
    """Each judge's result. A conversation that errored was never judged, so its row still
    names every judge, as "error". Memory cases are never judged: no verdicts at all."""
    if line.get("category") == "memory":
        return {}
    return {
        name: (line.get("verdicts") or {}).get(name, {}).get("result", "error")
        for name in JUDGE_NAMES
    }


def _flag(value: Any) -> bool | None:
    """A boolean as it is, anything else as None, so no other value can reach the file."""
    return value if isinstance(value, bool) else None


def _memory(value: Any) -> dict[str, Any] | None:
    """Only the documented booleans and counts, so nothing else can slip into the file."""
    if not isinstance(value, Mapping):
        return None
    return {key: value.get(key) for key in MEMORY_ROW_FIELDS}


def _display_path(folder: Path) -> str:
    """Relative to the repository when inside it, so the file does not name a home folder."""
    resolved = folder.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(folder)


if __name__ == "__main__":
    raise SystemExit(main())
