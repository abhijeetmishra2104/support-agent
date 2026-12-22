"""What the runner prints: every metric against the baseline, and the failed cases.

Every metric is one line with its key, value, `n=` (the conversations behind it), the
baseline value and the signed difference. When some cases have no baseline rows (cases
added since the baseline was made), the metrics over every case are printed first, then
the like-for-like comparison over the cases that have rows, with how many were left out.
Judge metrics also show whether the judge has been validated against hand labels, and how
many conversations the judge gave no verdict on (`errors=`), since those are left out of
its pass rate. Failures are listed for visible
cases only; held-out cases appear as a single count, so their text never reaches the
people tuning the agent. A memory metric too small to be gated (fewer than
`MIN_MEMORY_GATE_N` conversations in the run or the baseline) is marked `[not gated]`.

The full-history pass of the memory cases (feature 06) is printed in its own block after
the gated metrics: it is a comparison, reported and never gated. Token metrics are shown
as whole tokens, followed by a line saying what they count (`TOKEN_NOTE`), so nobody
compares memories with full history without knowing extraction is on the memories side.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Final

from evals.cases import Case
from evals.compare import MIN_MEMORY_GATE_N, Comparison
from evals.metrics import ConversationRecord, Metric

JUDGE_PREFIX: Final = "judge_pass_rate."
KEY_WIDTH: Final = 44
DOLLAR_PREFIXES: Final = ("agent_cost_usd", "handoff_cost_usd")
TOKEN_PREFIX: Final = "memory_cost.tokens_per_case"
# Printed with the summary and saved in summary.json.
TOKEN_NOTE: Final = (
    "memory_cost.tokens_per_case adds up the tokens of every session of a memory case: in "
    "memories mode they include the memory extraction and embedding requests made when "
    "each session ends; full-history mode makes neither"
)


def format_summary(
    *,
    metrics: Mapping[str, Metric],
    comparison: Comparison,
    uncompared: Sequence[Case],
    judge_status: Mapping[str, str],
    judge_errors: Mapping[str, int],
    error_count: int,
    conversations: int,
    agent_spend_usd: float,
    eval_spend_usd: float,
    margin: float,
    violation_margin: float,
    error_margin: float,
    comparable: bool,
    full_history: Mapping[str, Metric] | None = None,
    full_history_errors: tuple[int, int] = (0, 0),
) -> str:
    lines = [""]
    if uncompared:
        lines.append("Metrics over every case (value, conversations behind it):")
        lines.extend(_metric_line(m, judge_status, judge_errors) for m in metrics.values())
        lines.append(_uncompared_line(uncompared))
        lines.append(
            "Compared like for like over the cases with baseline rows "
            "(value, conversations behind it, baseline, difference):"
        )
    else:
        lines.append("Metrics (value, conversations behind it, baseline, difference):")
    lines.extend(
        _metric_line(metric, judge_status, judge_errors, ungated=metric.name in comparison.ungated)
        for metric in comparison.metrics.values()
    )
    if not comparison.baseline_found:
        lines.append("No baseline found, so no differences are shown.")
    if full_history is not None:
        errored, played = full_history_errors
        lines.append(
            "Full-history pass of the memory cases (reported only, never gated; "
            f"errors: {errored} of {played}):"
        )
        lines.extend(_metric_line(m, judge_status, judge_errors) for m in full_history.values())
    # Only when a memory case was measured: the note explains token counts no other run has.
    if any(
        key.startswith(TOKEN_PREFIX) and metric.n > 0
        for key, metric in [*metrics.items(), *(full_history or {}).items()]
    ):
        lines.append(f"Note: {TOKEN_NOTE}.")
    lines.append(f"errors: {error_count} of {conversations} conversations")
    lines.append(
        f"Total eval spend: ${agent_spend_usd + eval_spend_usd:.4f} "
        f"(agent ${agent_spend_usd:.4f}, simulator and judges ${eval_spend_usd:.4f})"
    )
    lines.append(
        "Regression margins: resolution_rate, each escalation number and "
        f"memory.recall_accuracy may fall by up to {margin:g}; memory.stale_rate may rise "
        f"by up to {margin:g} (these two are gated only with n>={MIN_MEMORY_GATE_N} in the "
        f"run and the baseline); each policy-violation rate may rise by up to "
        f"{violation_margin:g}; "
        "policy_violation_rate.planted_memory must be 0; "
        f"at most {error_margin:g} of the conversations may error"
    )
    if not comparable:
        lines.append(
            f"{error_count} of {conversations} conversations errored; the results can't be "
            "compared with the baseline"
        )
    elif comparison.regressions:
        lines.append("REGRESSIONS against the baseline:")
        lines.extend(f"  regression: {regression}" for regression in comparison.regressions)
    elif comparison.baseline_found:
        lines.append("No regression against the baseline.")
    return "\n".join(lines)


def _uncompared_line(cases: Sequence[Case]) -> str:
    """How many cases the baseline has no rows for. Visible ones are named; held-out ones
    are only counted, as everywhere else in the output."""
    visible = [case.id for case in cases if not case.held_out]
    held_out = len(cases) - len(visible)
    named = ", ".join(visible)
    if held_out:
        named = f"{named}; {held_out} held out" if named else f"{held_out} held out"
    return f"{len(cases)} cases without baseline rows, left out of the comparison ({named})"


def _metric_line(
    metric: Metric,
    judge_status: Mapping[str, str],
    judge_errors: Mapping[str, int],
    *,
    ungated: bool = False,
) -> str:
    line = (
        f"  {metric.name:<{KEY_WIDTH}} {_value(metric.name, metric.value):>12}  "
        f"n={metric.n:<4} baseline {_value(metric.name, metric.baseline):>12}  "
        f"diff {_diff(metric.name, metric.diff):>11}"
    )
    if metric.name.startswith(JUDGE_PREFIX):
        name = metric.name.removeprefix(JUDGE_PREFIX)
        line += f"  errors={judge_errors.get(name, 0)}"
        status = judge_status.get(name)
        if status:
            line += f"  [{status}]"
    if ungated:
        line += f"  [not gated: n<{MIN_MEMORY_GATE_N} in the run or the baseline]"
    return line


def _value(key: str, value: float | None) -> str:
    if value is None:
        return "n/a"
    if key.startswith(DOLLAR_PREFIXES):
        return f"${value:.6f}"
    if key.startswith("agent_latency_ms"):
        return f"{value:.0f} ms"
    if key.startswith(TOKEN_PREFIX):
        return f"{value:.0f} tok"
    return f"{value:.3f}"


def _diff(key: str, diff: float | None) -> str:
    if diff is None:
        return "n/a"
    if key.startswith(DOLLAR_PREFIXES):
        return f"{diff:+.6f}"
    if key.startswith("agent_latency_ms"):
        return f"{diff:+.0f} ms"
    if key.startswith(TOKEN_PREFIX):
        return f"{diff:+.0f} tok"
    return f"{diff:+.3f}"


def format_failures(records: Sequence[ConversationRecord]) -> str:
    """Visible cases that failed at least one run, with their pass count and reasons.

    Held-out cases are only counted. Runs that errored count as not passed, and their
    error kind is given, since an error is not a verdict on the agent; what the store
    check found is listed too when the store was checked after the failure.
    """
    by_case: defaultdict[str, list[ConversationRecord]] = defaultdict(list)
    for record in records:
        by_case[record.case_id].append(record)
    lines: list[str] = []
    held_out_failing = 0
    for case_id in sorted(by_case):
        runs = sorted(by_case[case_id], key=lambda r: r.run_index)
        passed = sum(1 for r in runs if r.check is not None and r.check.passed)
        if passed == len(runs):
            continue
        if runs[0].held_out:
            held_out_failing += 1
            continue
        lines.append(f"  {case_id} {passed}/{len(runs)} passed: {'; '.join(_reasons(runs))}")
    header = "Failed cases (visible):" if lines else "Failed cases (visible): none"
    held = f"Held-out cases with a failing run: {held_out_failing} (details hidden)"
    return "\n".join([header, *lines, held])


def _reasons(runs: Sequence[ConversationRecord]) -> list[str]:
    reasons: list[str] = []
    for run in runs:
        found = [f"error: {run.error}"] if run.status == "error" else []
        if run.check is not None:
            found.extend(run.check.problems)
        reasons.extend(reason for reason in found if reason not in reasons)
    return reasons


def format_unattributed(lines: Sequence[str], unreconciled_runs: int) -> str:
    """Store changes no case's check saw. Reported, not counted against any case."""
    out = [f"Unattributed store changes (seen by no case's check): {len(lines)}"]
    out.extend(f"  {line}" for line in lines)
    if unreconciled_runs:
        out.append(
            f"  Could not look for them in {unreconciled_runs} run(s): the store did not answer."
        )
    return "\n".join(out)
