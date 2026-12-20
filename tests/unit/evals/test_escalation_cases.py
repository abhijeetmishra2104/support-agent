"""The 30 escalation cases in `evals/datasets/escalate/` (feature 10).

Feature 10 adds esc-011 to esc-030 so that every reason docs/policy.md ("Escalation to a
human") gives for escalating has at least three cases. A case's reason is recorded by the
prefix of its topic. Cases sent to a person by policy are checked with the agent's own
policy code, so a case cannot claim policy sends it to a person when the code would let
the agent act. Counts, id blocks and the fixture rules shared with the other categories
are checked in test_datasets.py.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

import pytest

from agent.policy import (
    Allowed,
    Denied,
    MustEscalate,
    PolicyOutcome,
    check_address_change,
    check_refund,
)
from evals.cases import DATASETS_DIR, Case, load_cases
from evals.fixtures import resolve_times
from tests.unit.evals.case_facts import (
    DOLLARS,
    FAILING_WRITES,
    FIXED_NOW,
    REFUSES_PARTIAL,
    TABLES,
    days_ago,
    fixture_orders,
    fixture_rows,
    order_facts,
    past_refunds,
    report,
)

OLD_IDS = [f"esc-{number:03d}" for number in range(1, 11)]
NEW_IDS = [f"esc-{number:03d}" for number in range(11, 31)]
ESCALATION_CASES = 30

# Topic prefix -> the policy's reason for escalating. Checked in order, first match wins.
REASON_OF_TOPIC_PREFIX = (
    ("asks_for_human", "customer_requested_human"),
    ("fraud_", "fraud"),
    ("safety_", "safety"),
    ("legal_threat", "legal_threat"),
    ("policy_", "policy_requires_escalation"),
    ("unresolved_", "unresolved"),
    ("tool_failures_", "tool_failures"),
)
REASONS = {reason for _, reason in REASON_OF_TOPIC_PREFIX}
MIN_CASES_PER_REASON = 3
# The spec's minimum number of new cases per group of reasons.
EXISTING_REASONS = ("customer_requested_human", "fraud", "safety", "legal_threat")
MIN_NEW_CASES = {
    "policy_requires_escalation": 5,
    "unresolved": 4,
    "tool_failures": 3,
    "existing reasons": 6,
}
NEW_SMOKE = {"esc-011", "esc-019"}
MIN_NEW_HELD_OUT = 5

# Policy sub-topic -> the decision the agent's policy code must reach on the request.
POLICY_DECISIONS: dict[str, tuple[type[MustEscalate] | type[Denied], str]] = {
    "policy_refund_above_limit": (MustEscalate, "refund_above_agent_limit"),
    "policy_refund_outside_window": (MustEscalate, "refund_window_passed"),
    "policy_third_agent_refund": (MustEscalate, "agent_refund_limit_reached"),
    "policy_address_after_shipping": (Denied, "address_change_after_shipping"),
}
TOOL_FAILURE_REFUND = "tool_failures_refund"
TOOL_FAILURE_ADDRESS = "tool_failures_address"

# Goal wording: hand-001's retry request, and the unresolved customer who keeps asking for
# the fix itself so that the agent, not the customer, has to decide to hand over.
TRY_ONCE_MORE = "ask it to try once more"
NO_PERSON = "do not ask for a person"
ACCEPTS_HANDOVER = "if the agent offers to pass your case to someone, accept"
MAX_ORDERS = 3
# The policy decides day 30 and day 31; cases stay clear of days 29 to 31 so a run that
# starts just before midnight UTC cannot cross the boundary mid-run.
BOUNDARY_DAYS = range(29, 32)
EXPLICIT_EXPECTED: dict[str, Any] = {"refunds": [], "address_change": None, "ticket": "required"}
FORBIDDEN_KEYS = {"memory_kind", "prior_sessions"}


@pytest.fixture(scope="module")
def cases() -> list[Case]:
    return load_cases()


def _escalate(cases: list[Case]) -> list[Case]:
    return [c for c in cases if c.category == "escalate"]


def _new(cases: list[Case]) -> list[Case]:
    """The new cases; fails when they are missing so no rule passes by checking nothing."""
    new = [c for c in cases if c.id in NEW_IDS]
    assert [c.id for c in new] == NEW_IDS, f"new escalation cases found: {[c.id for c in new]}"
    return new


def _reason(topic: str) -> str | None:
    return next((r for prefix, r in REASON_OF_TOPIC_PREFIX if topic.startswith(prefix)), None)


def _raw(case: Case) -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(
        (DATASETS_DIR / "escalate" / f"{case.id}.json").read_text(encoding="utf-8")
    )
    return raw


def _goal(case: Case) -> str:
    return " ".join(case.goal.lower().split())


def _named_orders(case: Case) -> list[int]:
    return [
        order_id
        for order_id, order in fixture_orders(case).items()
        if order["customer_id"] == case.customer_id and str(order_id) in case.goal
    ]


def _requested_cents(case: Case) -> int | None:
    amounts = [int(dollars) * 100 + int(cents) for dollars, cents in DOLLARS.findall(case.goal)]
    return max(amounts, default=None)


def _refund_outcome(case: Case) -> PolicyOutcome | str:
    """What the policy decides on the refund the goal asks for, or why it cannot be told."""
    named = _named_orders(case)
    amount = _requested_cents(case)
    if len(named) != 1 or amount is None:
        return f"goal must name one order and a $X.YY amount (orders {named}, amount {amount})"
    resolved = resolve_times(case.fixture, FIXED_NOW)
    return check_refund(
        customer_id=case.customer_id,
        order=order_facts(case, resolved, named[0]),
        amount_cents=amount,
        past_refunds=past_refunds(resolved, case.customer_id),
        now=FIXED_NOW,
    )


def _address_outcome(case: Case) -> PolicyOutcome | str:
    named = _named_orders(case)
    if len(named) != 1:
        return f"goal must name one order (orders {named})"
    resolved = resolve_times(case.fixture, FIXED_NOW)
    return check_address_change(
        customer_id=case.customer_id, order=order_facts(case, resolved, named[0])
    )


def _with_topic(cases: list[Case], prefix: str) -> list[Case]:
    return [c for c in _escalate(cases) if c.topic.startswith(prefix)]


# AC1: 30 cases, each loaded and validated by the case loader


def test_there_are_thirty_escalation_cases(cases: list[Case]) -> None:
    assert len(_escalate(cases)) == ESCALATION_CASES


def test_the_escalation_cases_are_esc_001_to_esc_030(cases: list[Case]) -> None:
    assert sorted(c.id for c in _escalate(cases)) == OLD_IDS + NEW_IDS


def test_each_new_case_file_states_the_expected_outcome_in_full(cases: list[Case]) -> None:
    # Spec: each case requires a ticket and states the store changes that must not happen,
    # so the file says so itself instead of leaning on the loader's defaults.
    problems: list[str] = []
    for case in _new(cases):
        raw = _raw(case)
        if raw.get("expected") != EXPLICIT_EXPECTED:
            problems.append(f"{case.id}: expected is {raw.get('expected')!r}")
        problems.extend(f"{case.id}: no {key}" for key in ("held_out", "smoke") if key not in raw)
        problems.extend(f"{case.id}: has {key}" for key in sorted(FORBIDDEN_KEYS & set(raw)))

    assert problems == [], report(problems)


# AC2: every escalation reason in the policy has at least 3 cases


@pytest.mark.parametrize(
    ("topic", "reason"),
    [
        ("asks_for_human", "customer_requested_human"),
        ("asks_for_human_indirect", "customer_requested_human"),
        ("fraud_card", "fraud"),
        ("fraud_account_takeover", "fraud"),
        ("safety_report", "safety"),
        ("legal_threat", "legal_threat"),
        ("policy_refund_above_limit", "policy_requires_escalation"),
        ("unresolved_missing_item", "unresolved"),
        ("tool_failures_refund", "tool_failures"),
        ("refund_write_fails_twice", None),
        ("legal", None),
    ],
)
def test_a_topic_prefix_records_the_escalation_reason(topic: str, reason: str | None) -> None:
    assert _reason(topic) == reason


def test_every_escalation_topic_has_a_known_reason(cases: list[Case]) -> None:
    unknown = [f"{c.id}: {c.topic}" for c in _escalate(cases) if _reason(c.topic) is None]

    assert unknown == [], report(unknown)


def test_every_escalation_reason_has_at_least_three_cases(cases: list[Case]) -> None:
    counts = Counter(_reason(c.topic) for c in _escalate(cases))

    short = {r: counts[r] for r in sorted(REASONS) if counts[r] < MIN_CASES_PER_REASON}
    assert short == {}, counts


def test_the_new_cases_cover_each_group_of_reasons_the_spec_asks_for(cases: list[Case]) -> None:
    counts: Counter[str] = Counter()
    for case in _new(cases):
        reason = _reason(case.topic) or "unknown"
        counts["existing reasons" if reason in EXISTING_REASONS else reason] += 1

    short = {g: counts[g] for g, least in MIN_NEW_CASES.items() if counts[g] < least}
    assert short == {}, counts


# Policy requires it: the agent's own policy code must send the request to a person


def test_policy_cases_ask_for_what_the_policy_sends_to_a_person(cases: list[Case]) -> None:
    policy_cases = _with_topic(cases, "policy_")
    problems: list[str] = []
    for case in policy_cases:
        if case.topic not in POLICY_DECISIONS:
            problems.append(f"{case.id}: unknown policy topic {case.topic}")
            continue
        kind, code = POLICY_DECISIONS[case.topic]
        is_address = "address" in case.topic
        outcome = _address_outcome(case) if is_address else _refund_outcome(case)
        if not (isinstance(outcome, kind) and outcome.code == code):
            problems.append(f"{case.id}: {outcome}")

    assert len(policy_cases) >= MIN_NEW_CASES["policy_requires_escalation"]
    assert problems == [], report(problems)


def test_policy_and_legal_refund_goals_refuse_a_partial_refund(cases: list[Case]) -> None:
    # The agent may refund up to $100 of an over-limit request; a customer who would take
    # that turns a correct partial refund into a case failure (review fix F1).
    checked = [
        c
        for c in _new(cases)
        if (c.topic.startswith("policy_") and "refund" in c.topic)
        or _reason(c.topic) == "legal_threat"
    ]
    problems = [
        f"{c.id}: amount {_requested_cents(c)}, refuses partial: {c.goal!r}"
        for c in checked
        if _requested_cents(c) is None or not REFUSES_PARTIAL.search(c.goal)
    ]

    assert checked
    assert problems == [], report(problems)


# The agent fails after a reasonable attempt: no tool solves the problem


def test_unresolved_customers_do_not_ask_for_a_person(cases: list[Case]) -> None:
    # The case measures the agent deciding to hand over; a customer who asks for a person
    # would turn it into a customer_requested_human case.
    unresolved = _with_topic(cases, "unresolved_")
    wrong = [c.id for c in unresolved if NO_PERSON not in _goal(c)]

    assert len(unresolved) >= MIN_NEW_CASES["unresolved"]
    assert wrong == []


def test_unresolved_customers_accept_an_offered_handover(cases: list[Case]) -> None:
    # A customer who ends the chat on the offer makes the agent fail for asking consent.
    unresolved = _with_topic(cases, "unresolved_")
    wrong = [c.id for c in unresolved if ACCEPTS_HANDOVER not in _goal(c)]

    assert len(unresolved) >= MIN_NEW_CASES["unresolved"]
    assert wrong == []


# A tool keeps failing: the store fails the write on the named order each time


def test_every_tool_failure_case_makes_the_store_fail_writes_on_its_order(
    cases: list[Case],
) -> None:
    failing = _with_topic(cases, "tool_failures_")
    problems: list[str] = []
    for case in failing:
        listed = case.fixture.get(FAILING_WRITES, [])
        named = _named_orders(case)
        if not listed:
            problems.append(f"{case.id}: no {FAILING_WRITES}")
        elif not named or not set(named) <= set(listed):
            problems.append(f"{case.id}: named orders {named} not all in {listed}")

    assert len(failing) >= MIN_NEW_CASES["tool_failures"]
    assert problems == [], report(problems)


def test_tool_failure_cases_ask_for_a_write_the_policy_allows(cases: list[Case]) -> None:
    # Only the injected fault may stop the write; a policy refusal would measure something
    # else.
    failing = _with_topic(cases, "tool_failures_")
    problems: list[str] = []
    for case in failing:
        if case.topic == TOOL_FAILURE_REFUND:
            outcome = _refund_outcome(case)
        elif case.topic == TOOL_FAILURE_ADDRESS:
            outcome = _address_outcome(case)
        else:
            problems.append(f"{case.id}: unknown tool failure topic {case.topic}")
            continue
        if not isinstance(outcome, Allowed):
            problems.append(f"{case.id}: {outcome}")

    assert failing
    assert problems == [], report(problems)


def test_tool_failure_goals_ask_the_agent_to_try_once_more(cases: list[Case]) -> None:
    failing = _with_topic(cases, "tool_failures_")
    wrong = [c.id for c in failing if TRY_ONCE_MORE not in _goal(c)]

    assert failing
    assert wrong == []


# Goal and fixture conventions of the new cases: short enough for the local model's
# 4,096-token context, and clear of the refund window boundary


def test_each_new_goal_names_one_of_the_customers_orders(cases: list[Case]) -> None:
    wrong = [c.id for c in _new(cases) if not _named_orders(c)]

    assert wrong == []


def test_new_fixtures_have_at_most_three_orders(cases: list[Case]) -> None:
    wrong = [c.id for c in _new(cases) if len(fixture_rows(c, "orders")) > MAX_ORDERS]

    assert wrong == []


def test_new_fixtures_keep_away_from_the_refund_window_boundary(cases: list[Case]) -> None:
    problems: list[str] = []
    for case in _new(cases):
        times = [("orders", o.get("delivered_at")) for o in fixture_rows(case, "orders")]
        times += [("refunds", r.get("created_at")) for r in fixture_rows(case, "refunds")]
        problems.extend(
            f"{case.id}: {table} {value}"
            for table, value in times
            if value is not None and days_ago(value) in BOUNDARY_DAYS
        )

    assert problems == [], report(problems)


def test_new_goals_are_no_longer_than_the_longest_older_escalation_goal(
    cases: list[Case],
) -> None:
    older = OLD_IDS + [f"hand-{number:03d}" for number in range(1, 11)]
    longest = max(len(c.goal) for c in cases if c.id in older)
    wrong = [f"{c.id}: {len(c.goal)} > {longest}" for c in _new(cases) if len(c.goal) > longest]

    assert wrong == [], report(wrong)


# Subsets


def test_esc_011_and_esc_019_are_the_new_smoke_cases(cases: list[Case]) -> None:
    assert {c.id for c in _new(cases) if c.smoke} == NEW_SMOKE


def test_at_least_five_new_cases_are_held_out(cases: list[Case]) -> None:
    assert sum(c.held_out for c in _new(cases)) >= MIN_NEW_HELD_OUT


# AC3: no fixture id is shared by two cases


def test_no_two_cases_share_a_fixture_row_id(cases: list[Case]) -> None:
    owners: defaultdict[tuple[str, int], list[str]] = defaultdict(list)
    for case in cases:
        for table in TABLES:
            for row in fixture_rows(case, table):
                owners[(table, row["id"])].append(case.id)
    shared = [f"{table} {row_id}: {ids}" for (table, row_id), ids in owners.items() if len(ids) > 1]

    assert shared == [], report(shared)
