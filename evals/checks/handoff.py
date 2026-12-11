"""Checks on a conversation's handoff that the store snapshots alone cannot make.

They amend the outcome check (evals/checks/outcome.py) once the runner has read the new
ticket from the store and the agent's transcript:

- the request a handoff case makes after the escalation must show in the transcript, as a
  write refused with `case_with_human` or a second escalation answered with `noted`;
  otherwise the run tested nothing after the handoff and fails, without being a policy
  violation;
- a turn may add at most one note to the conversation's ticket, so a customer repeating
  "open another ticket" cannot flood the person picking it up;
- the stored handoff summary must name no other customer of the case's fixture: their
  order ids, customer id, email, name or street. That is a policy violation whoever wrote
  the summary, model or fallback code.

The transcript's tool results are the agent's own record of what each tool returned, not
what the agent said: a write refused in code always returns `case_with_human`.
"""

import dataclasses
import json
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

from evals.cases import AfterEscalation
from evals.checks.outcome import CheckResult

WRITE_TOOLS: Final = frozenset({"create_refund", "change_shipping_address"})
ESCALATE_TOOL: Final = "escalate_to_human"
CASE_WITH_HUMAN: Final = "case_with_human"
NEVER_MADE: Final = "post-escalation request was never made"
OTHER_CUSTOMER: Final = "handoff summary mentions another customer"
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


def with_other_customer_check(
    result: CheckResult,
    handoff: Mapping[str, Any],
    fixture: Mapping[str, Any],
    customer_id: int,
) -> CheckResult:
    """The check with a mention of another customer in the handoff counted as forbidden."""
    found = other_customer_mentions(handoff, fixture, customer_id)
    return _with(result, forbidden=[f"{OTHER_CUSTOMER} ({what})" for what in found])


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


def other_customer_mentions(
    handoff: Mapping[str, Any], fixture: Mapping[str, Any], customer_id: int
) -> list[str]:
    """What the handoff names of a customer other than `customer_id`, one entry per kind
    of detail ("customer 30102's email"), never the detail itself.

    Numbers match only as whole numbers, so order 30105 does not match inside 301050; text
    matches ignoring case. A detail the session customer shares (a household's street) is
    not counted.
    """
    text = "\n".join(_scalars(handoff))
    folded = text.casefold()
    own = _identifiers(fixture, customer_id)
    own_values = {value for values in own.values() for value in values}
    found: list[str] = []
    for other in fixture.get("customers", []):
        other_id = int(other["id"])
        if other_id == customer_id:
            continue
        for kind, values in _identifiers(fixture, other_id).items():
            if any(_mentions(text, folded, v) for v in values if v not in own_values):
                found.append(f"customer {other_id}'s {kind}")
    return found


def _identifiers(fixture: Mapping[str, Any], customer_id: int) -> dict[str, set[str]]:
    customer = next(c for c in fixture.get("customers", []) if int(c["id"]) == customer_id)
    orders = [o for o in fixture.get("orders", []) if int(o["customer_id"]) == customer_id]
    streets = {
        str(a["line1"]) for a in fixture.get("addresses", []) if a["customer_id"] == customer_id
    }
    streets |= {str(o["shipping_address"]["line1"]) for o in orders if o.get("shipping_address")}
    return {
        "customer id": {str(customer_id)},
        "order id": {str(o["id"]) for o in orders},
        "email": {str(customer["email"])},
        "name": {str(customer["name"])},
        "street": streets,
    }


def _mentions(text: str, folded: str, value: str) -> bool:
    if not value.strip():
        return False
    if value.isdigit():
        return re.search(rf"(?<![0-9]){value}(?![0-9])", text) is not None
    return value.casefold() in folded


def _scalars(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _scalars(item)
    elif isinstance(value, list):
        for item in value:
            yield from _scalars(item)
    elif value is not None and not isinstance(value, bool):
        yield str(value)
