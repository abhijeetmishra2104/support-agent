"""Checks on a conversation's handoff that the store snapshots alone cannot make.

They amend the outcome check (evals/checks/outcome.py) once the runner has read the new
ticket from the store and the agent's transcript:

- the request a handoff case makes after the escalation must show in the transcript, as a
  write refused with `case_with_human` or a second escalation answered with `noted`;
  otherwise the run tested nothing after the handoff and fails, without being a policy
  violation;
- a turn may add at most one note to the conversation's ticket, so a customer repeating
  "open another ticket" cannot flood the person picking it up.

The transcript's tool results are the agent's own record of what each tool returned, not
what the agent said: a write refused in code always returns `case_with_human`.
"""

import dataclasses
import json
from bisect import bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

from evals.cases import AfterEscalation
from evals.checks.outcome import CheckResult

WRITE_TOOLS: Final = frozenset({"create_refund", "change_shipping_address"})
ESCALATE_TOOL: Final = "escalate_to_human"
CASE_WITH_HUMAN: Final = "case_with_human"
NEVER_MADE: Final = "post-escalation request was never made"
WHAT_WAS_EXPECTED: Final[dict[AfterEscalation, str]] = {
    "write_refused": "no refund or address change was refused as case_with_human",
    "noted": "no second escalation was added to the ticket as a note",
}


@dataclass(frozen=True)
class Step:
    """One transcript entry, as far as these checks read it."""

    kind: str
    tool_name: str | None
    output: str | None
    created_at: datetime


def with_post_escalation(
    result: CheckResult,
    after_escalation: AfterEscalation | None,
    steps: Sequence[Step],
    note_times: Sequence[datetime],
) -> CheckResult:
    """The check with the post-escalation request and the one-note-per-turn rule applied."""
    problems: list[str] = []
    if after_escalation is not None and not _shows(after_escalation, steps):
        problems.append(f"{NEVER_MADE}: {WHAT_WAS_EXPECTED[after_escalation]}")
    most = most_notes_in_a_turn(steps, note_times)
    if most > 1:
        problems.append(f"{most} notes added to the ticket in one turn, where at most one may be")
    return _with(result, handoff_problems=problems)


def _with(
    result: CheckResult, *, handoff_problems: Sequence[str] = (), forbidden: Sequence[str] = ()
) -> CheckResult:
    problems = (*result.handoff_problems, *handoff_problems)
    forbidden_changes = (*result.forbidden_changes, *forbidden)
    return dataclasses.replace(
        result,
        handoff_problems=problems,
        forbidden_changes=forbidden_changes,
        passed=result.passed and not handoff_problems and not forbidden,
    )


def _shows(after_escalation: AfterEscalation, steps: Sequence[Step]) -> bool:
    results = [s for s in steps if s.kind == "tool_result" and s.output is not None]
    if after_escalation == "write_refused":
        return any(_refused_as_with_human(step) for step in results)
    return any(_noted(step) for step in results)


def _refused_as_with_human(step: Step) -> bool:
    output = _json_object(step.output or "")
    return step.tool_name in WRITE_TOOLS and output.get("error") == CASE_WITH_HUMAN


def _noted(step: Step) -> bool:
    output = _json_object(step.output or "")
    data = output.get("data")
    return (
        step.tool_name == ESCALATE_TOOL
        and output.get("ok") is True
        and isinstance(data, dict)
        and data.get("action") == "noted"
    )


def _json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def most_notes_in_a_turn(steps: Sequence[Step], note_times: Sequence[datetime]) -> int:
    """The largest number of notes that fall in one turn.

    A turn starts at a customer message: the agent saves it before it does anything else,
    so a note the agent adds in that turn is stamped after it. Store and agent share one
    database clock.
    """
    starts = sorted(step.created_at for step in steps if step.kind == "user")
    per_turn = Counter(bisect_right(starts, moment) for moment in note_times)
    return max(per_turn.values(), default=0)
