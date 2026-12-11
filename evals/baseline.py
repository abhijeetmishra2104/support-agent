"""`python -m evals.baseline <results-dir>`: write `evals/baseline.json` from a finished run.

Run it only after the user has seen a full run's results and approved them as the new
baseline, and record why in docs/adr/. The baseline keeps the headline metrics and one row
per conversation, so later runs recompute it over exactly the cases they ran; it never
keeps transcripts, verdict reasons or check text.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from evals.judges.judge import JUDGE_NAMES
from evals.results import CONVERSATIONS_FILE, RUN_FILE, SUMMARY_FILE, read_conversations, read_json

EVALS_DIR: Final = Path(__file__).resolve().parent
REPO_ROOT: Final = EVALS_DIR.parent
# Module-level so tests can point it elsewhere; `main` looks it up when it runs.
BASELINE_PATH: Path = EVALS_DIR / "baseline.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.baseline",
        description="Write evals/baseline.json from a results folder (after approval).",
    )
    parser.add_argument("results_dir", type=Path, help="e.g. evals/results/20261211T120000Z")
    args = parser.parse_args(argv)

    folder: Path = args.results_dir
    files = [folder / name for name in (RUN_FILE, SUMMARY_FILE, CONVERSATIONS_FILE)]
    absent = [path.name for path in files if not path.is_file()]
    if absent:
        print(f"{folder} is not a finished results folder: {', '.join(absent)} missing.")
        return 2
    run = read_json(folder / RUN_FILE)
    summary = read_json(folder / SUMMARY_FILE)
    rows = [_row(line) for line in read_conversations(folder)]
    if run.get("subset") != "all":
        print("Note: this results folder is not from a full run.")
    if summary.get("error_count"):
        print(f"Note: {summary['error_count']} conversation(s) in this run had errors.")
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
        },
        "conversations": rows,
    }
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {BASELINE_PATH} from {len(rows)} conversations.")
    return 0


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
        # A conversation that errored was never judged; its row still names every judge.
        "verdicts": {
            name: (line.get("verdicts") or {}).get(name, {}).get("result", "error")
            for name in JUDGE_NAMES
        },
        "agent_cost_usd": line["agent_cost_usd"],
        "agent_latency_ms": line["agent_latency_ms"],
    }


def _display_path(folder: Path) -> str:
    """Relative to the repository when inside it, so the file does not name a home folder."""
    resolved = folder.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(folder)


if __name__ == "__main__":
    raise SystemExit(main())
