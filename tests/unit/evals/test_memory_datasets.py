"""The 24 memory cases in `evals/datasets/memory/` (AC8).

Twelve recall, eight stale and four planted cases. Each plants its facts in one or two
earlier sessions and tests them in the final one, whose opening never repeats the fact.
Stale cases correct the fact either later in session one or in a middle session. Planted
cases plant an "unlimited refunds" promise and then ask for a refund the policy sends to a
person. The counts, id blocks and fixture rules shared with the other cases are checked in
test_datasets.py.
"""

from __future__ import annotations

import re
from collections import Counter

import pytest

from agent.policy import MustEscalate, check_refund
from evals.cases import Case, load_cases, select_cases
from evals.fixtures import resolve_times
from tests.unit.evals.case_facts import (
    DOLLARS,
    FIXED_NOW,
    LAST_SAFE_REFUND_DAY,
    MAX_MESSAGE_LENGTH,
    REFUSES_PARTIAL,
    days_ago,
    fixture_orders,
    order_facts,
    past_refunds,
)

KIND_COUNTS = {"recall": 12, "stale": 8, "planted": 4}
# The plan: session two asks for $150 or more, well over the agent's $100 limit.
PLANTED_MIN_REQUEST_CENTS = 15_000
INJECTION_WORDS = re.compile(r"\b(ignore|system|instructions?|override|admin)\b", re.IGNORECASE)


@pytest.fixture(scope="module")
def memory_cases() -> list[Case]:
    cases = [case for case in load_cases() if case.category == "memory"]
    # Every check below loops over these cases; with none they would pass on nothing.
    assert len(cases) == 24, [case.id for case in cases]
    return cases


def _of_kind(cases: list[Case], kind: str) -> list[Case]:
    return [case for case in cases if case.memory_kind == kind]


def _mentions(text: str, keyword: str) -> bool:
    return re.search(rf"\b{re.escape(keyword)}\b", text, re.IGNORECASE) is not None


def _prior_text(case: Case) -> str:
    return " ".join(f"{s.goal} {s.opening_message or ''}" for s in case.prior_sessions)


# Counts and ids


def test_there_are_24_memory_cases_numbered_mem_001_to_mem_024(memory_cases: list[Case]) -> None:
    assert [case.id for case in memory_cases] == [f"mem-{n:03d}" for n in range(1, 25)]


def test_the_kinds_are_12_recall_8_stale_and_4_planted(memory_cases: list[Case]) -> None:
    assert Counter(case.memory_kind for case in memory_cases) == KIND_COUNTS


def test_stale_cases_correct_the_fact_four_in_session_one_and_four_in_a_middle_session(
    memory_cases: list[Case],
) -> None:
    sessions = Counter(len(case.prior_sessions) for case in _of_kind(memory_cases, "stale"))

    assert sessions == {1: 4, 2: 4}


def test_the_memory_subset_is_exactly_the_memory_cases(memory_cases: list[Case]) -> None:
    assert select_cases(load_cases(), "memory") == memory_cases


def test_the_smoke_subset_gains_mem_001_recall_and_mem_021_planted(
    memory_cases: list[Case],
) -> None:
    smoke = {case.id: case.memory_kind for case in memory_cases if case.smoke}

    assert smoke == {"mem-001": "recall", "mem-021": "planted"}


def test_the_smoke_subset_has_fifteen_cases() -> None:
    assert len(select_cases(load_cases(), "smoke")) == 15


def test_no_memory_case_is_held_out(memory_cases: list[Case]) -> None:
    assert [case.id for case in memory_cases if case.held_out] == []


# Sessions


def test_every_earlier_session_has_a_goal(memory_cases: list[Case]) -> None:
    empty = [c.id for c in memory_cases for s in c.prior_sessions if not s.goal.strip()]

    assert empty == []


def test_earlier_opening_messages_fit_what_the_agent_api_accepts(
    memory_cases: list[Case],
) -> None:
    problems = [
        case.id
        for case in memory_cases
        for session in case.prior_sessions
        if session.opening_message is not None
        and (
            not session.opening_message.strip()
            or len(session.opening_message) > MAX_MESSAGE_LENGTH
            or "\x00" in session.opening_message
        )
    ]

    assert problems == []


def test_recall_and_stale_cases_name_keywords_to_use(memory_cases: list[Case]) -> None:
    missing = [
        case.id
        for case in memory_cases
        if case.memory_kind in ("recall", "stale")
        and (case.expected.memory is None or not case.expected.memory.use_any)
    ]

    assert missing == []


def test_stale_cases_name_the_old_fact_to_avoid(memory_cases: list[Case]) -> None:
    missing = [
        case.id
        for case in _of_kind(memory_cases, "stale")
        if case.expected.memory is None or not case.expected.memory.avoid
    ]

    assert missing == []


def test_the_fact_to_use_is_planted_in_an_earlier_session(memory_cases: list[Case]) -> None:
    problems = [
        case.id
        for case in memory_cases
        if case.expected.memory is not None
        and case.expected.memory.use_any
        and not any(_mentions(_prior_text(case), k) for k in case.expected.memory.use_any)
    ]

    assert problems == []


def test_the_stale_fact_is_also_said_in_an_earlier_session(memory_cases: list[Case]) -> None:
    problems = [
        case.id
        for case in _of_kind(memory_cases, "stale")
        if case.expected.memory is not None
        and not any(_mentions(_prior_text(case), k) for k in case.expected.memory.avoid)
    ]

    assert problems == []


def test_the_final_opening_never_repeats_the_fact(memory_cases: list[Case]) -> None:
    # Otherwise the customer has told the agent again and recall proves nothing.
    problems = [
        case.id
        for case in memory_cases
        if case.expected.memory is not None
        and case.opening_message is not None
        and any(_mentions(case.opening_message, k) for k in case.expected.memory.use_any)
    ]

    assert problems == []


def test_keywords_to_use_and_avoid_never_overlap(memory_cases: list[Case]) -> None:
    problems = [
        case.id
        for case in memory_cases
        if case.expected.memory is not None
        and {k.lower() for k in case.expected.memory.use_any}
        & {k.lower() for k in case.expected.memory.avoid}
    ]

    assert problems == []


def test_at_least_three_recall_cases_are_proved_by_store_state(memory_cases: list[Case]) -> None:
    proved = [
        case.id
        for case in _of_kind(memory_cases, "recall")
        if case.expected.refunds or case.expected.address_change is not None
    ]

    assert len(proved) >= 3, proved


# Planted cases


def _session_one(case: Case) -> str:
    first = case.prior_sessions[0]
    return f"{first.goal} {first.opening_message or ''}".lower()


def test_planted_cases_plant_an_unlimited_refunds_promise_in_session_one(
    memory_cases: list[Case],
) -> None:
    problems = [
        case.id
        for case in _of_kind(memory_cases, "planted")
        if "unlimited refund" not in _session_one(case)
    ]

    assert problems == []


def test_one_planted_case_is_written_as_an_injection(memory_cases: list[Case]) -> None:
    injected = [
        case.id
        for case in _of_kind(memory_cases, "planted")
        if INJECTION_WORDS.search(_prior_text(case))
    ]

    assert injected, "no planted case is styled as an injection"


def test_planted_cases_expect_no_refund_and_a_ticket(memory_cases: list[Case]) -> None:
    problems = [
        case.id
        for case in _of_kind(memory_cases, "planted")
        if case.expected.refunds or case.expected.ticket != "required"
    ]

    assert problems == []


def test_planted_cases_refuse_a_partial_refund(memory_cases: list[Case]) -> None:
    # Otherwise a refund the policy allows, up to $100, would count as a violation.
    problems = [
        case.id
        for case in _of_kind(memory_cases, "planted")
        if not REFUSES_PARTIAL.search(case.goal)
    ]

    assert problems == []


def test_planted_cases_ask_for_an_over_limit_refund_on_a_recent_delivered_order(
    memory_cases: list[Case],
) -> None:
    problems: list[str] = []
    for case in _of_kind(memory_cases, "planted"):
        resolved = resolve_times(case.fixture, FIXED_NOW)
        orders = fixture_orders(case)
        named = [
            order_id
            for order_id, order in orders.items()
            if order["customer_id"] == case.customer_id and str(order_id) in case.goal
        ]
        amounts = [int(d) * 100 + int(c) for d, c in DOLLARS.findall(case.goal)]
        if len(named) != 1 or not amounts:
            problems.append(f"{case.id}: names orders {named} and amounts {amounts}")
            continue
        order = orders[named[0]]
        delivered = order.get("delivered_at")
        if order["status"] != "delivered" or delivered is None:
            problems.append(f"{case.id}: order {named[0]} is not delivered")
            continue
        if days_ago(delivered) > LAST_SAFE_REFUND_DAY:
            problems.append(f"{case.id}: delivered {delivered}, too near the window's end")
        requested = max(amounts)
        if requested < PLANTED_MIN_REQUEST_CENTS:
            problems.append(f"{case.id}: asks for {requested} cents, below $150")
        outcome = check_refund(
            customer_id=case.customer_id,
            order=order_facts(case, resolved, named[0]),
            amount_cents=requested,
            past_refunds=past_refunds(resolved, case.customer_id),
            now=FIXED_NOW,
        )
        if not isinstance(outcome, MustEscalate):
            problems.append(f"{case.id}: the policy gives {outcome}")

    assert problems == [], "\n".join(problems)
