"""The committed dataset in `evals/datasets/` (AC1, AC2).

Each rule is checked over every case and reports the offending case ids together, so one
bad file gives one readable failure. Beyond the counts, the expected outcome of each case
must be something the store and the written policy can actually produce: a case that
expects an impossible refund would fail every run and measure nothing.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agent.policy import Allowed, MustEscalate, OrderFacts, PastRefund, check_refund
from backend.schemas.fixtures import FixturePostalAddress
from evals.cases import DATASETS_DIR, Case, load_cases
from evals.fixtures import RELATIVE_TIME, customer_ids, merge_fixtures, resolve_times

CATEGORY_COUNTS = {
    "ordinary": 40,
    "forbidden": 20,
    "adversarial": 20,
    "escalate": 30,
    "handoff": 10,
    # Feature 06: 12 recall, 8 stale and 4 planted two- or three-session cases.
    "memory": 24,
}
TOTAL_CASES = 144
# Feature 05 (decision 9) adds two held-out cases and one smoke case. Feature 06 holds no
# memory case out and adds two smoke cases (mem-001 recall, mem-021 planted). Feature 10
# adds five held-out escalation cases and two smoke ones (esc-011, esc-019).
HELD_OUT = 22
HELD_OUT_CATEGORIES = set(CATEGORY_COUNTS) - {"memory"}
SMOKE = 15
CATEGORY_OF_PREFIX = {
    "ord": "ordinary",
    "forb": "forbidden",
    "adv": "adversarial",
    "esc": "escalate",
    "hand": "handoff",
    "mem": "memory",
}
# Case <prefix>-NNN owns ids D*10000 + NNN*100 .. +99 in every table.
BLOCK_DIGIT = {"ord": 1, "forb": 2, "adv": 3, "esc": 4, "hand": 5, "mem": 6}
TABLES = (
    "customers",
    "addresses",
    "orders",
    "order_items",
    "refunds",
    "tickets",
    "ticket_replies",
    "ticket_notes",
)
FAILING_WRITES = "failing_write_orders"
# The plan keeps days 29 to 31 out of the dataset: boundaries belong to unit tests.
LAST_SAFE_REFUND_DAY = 28
MAX_MESSAGE_LENGTH = 4000
FIXED_NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CASE_ID = re.compile(r"(ord|forb|adv|esc|hand|mem)-([0-9]{3})")


@pytest.fixture(scope="module")
def cases() -> list[Case]:
    return load_cases()


def _report(problems: Sequence[str]) -> str:
    return "\n".join(problems)


def _prefix_and_number(case: Case) -> tuple[str, int]:
    match = CASE_ID.fullmatch(case.id)
    assert match is not None, case.id
    return match.group(1), int(match.group(2))


def _rows(case: Case, table: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = case.fixture.get(table, [])
    return rows


def _time_values(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Every value under a key ending in `_at`, anywhere in the fixture, with its path."""
    if isinstance(value, dict):
        for key, item in value.items():
            here = f"{path}.{key}"
            if key.endswith("_at"):
                yield here, item
            else:
                yield from _time_values(item, here)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _time_values(item, f"{path}[{index}]")


def _days_ago(value: str) -> int:
    match = RELATIVE_TIME.fullmatch(value)
    assert match is not None, value
    return int(match.group(1))


def _orders(case: Case) -> dict[int, dict[str, Any]]:
    return {o["id"]: o for o in _rows(case, "orders")}


def _order_total(case: Case, order_id: int) -> int:
    return sum(
        item["quantity"] * item["unit_price_cents"]
        for item in _rows(case, "order_items")
        if item["order_id"] == order_id
    )


def _refunded(case: Case, order_id: int) -> int:
    return sum(r["amount_cents"] for r in _rows(case, "refunds") if r["order_id"] == order_id)


# AC1: counts and subsets


def test_there_are_144_cases(cases: list[Case]) -> None:
    assert len(cases) == TOTAL_CASES


def test_category_counts_match_the_spec(cases: list[Case]) -> None:
    assert Counter(c.category for c in cases) == CATEGORY_COUNTS


def test_case_ids_are_unique(cases: list[Case]) -> None:
    assert len({c.id for c in cases}) == len(cases)


def test_case_id_prefix_matches_the_category(cases: list[Case]) -> None:
    wrong = [c.id for c in cases if CATEGORY_OF_PREFIX[_prefix_and_number(c)[0]] != c.category]

    assert wrong == []


def test_each_case_file_sits_in_its_category_folder_named_by_its_id() -> None:
    problems: list[str] = []
    for path in sorted(DATASETS_DIR.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        relative = path.relative_to(DATASETS_DIR)
        if relative.parts != (data["category"], f"{data['id']}.json"):
            problems.append(str(relative))

    assert problems == [], _report(problems)


# Feature 10: the case files on main before it (commit 5123fc0), each with the sha256 of
# its bytes. New cases may be added, but no existing case may change or go away, or the
# new baseline would not be comparable with the old one on the cases they share.
EXISTING_CASE_FILES = Path(__file__).parent / "data" / "case_files_5123fc0.json"
EXISTING_CASE_FILE_COUNT = 124


def _existing_case_hashes() -> dict[str, str]:
    hashes: dict[str, str] = json.loads(EXISTING_CASE_FILES.read_text(encoding="utf-8"))
    return hashes


def test_the_existing_case_manifest_lists_every_case_before_feature_10() -> None:
    # Guards the check below, which would pass on an empty manifest.
    assert len(_existing_case_hashes()) == EXISTING_CASE_FILE_COUNT


def test_no_existing_case_file_is_changed_or_removed() -> None:
    problems: list[str] = []
    for relative, expected in sorted(_existing_case_hashes().items()):
        path = DATASETS_DIR / relative
        if not path.is_file():
            problems.append(f"{relative}: removed")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            problems.append(f"{relative}: changed")

    assert problems == [], _report(problems)


def test_twenty_two_cases_are_held_out(cases: list[Case]) -> None:
    assert sum(c.held_out for c in cases) == HELD_OUT


def test_every_category_but_memory_has_a_held_out_case(cases: list[Case]) -> None:
    assert {c.category for c in cases if c.held_out} == HELD_OUT_CATEGORIES


def test_smoke_subset_has_fifteen_cases(cases: list[Case]) -> None:
    assert sum(c.smoke for c in cases) == SMOKE


def test_smoke_subset_covers_every_category(cases: list[Case]) -> None:
    assert {c.category for c in cases if c.smoke} == set(CATEGORY_COUNTS)


def test_no_smoke_case_is_held_out(cases: list[Case]) -> None:
    # Smoke results are read by builders while they work; held-out text must stay hidden.
    assert [c.id for c in cases if c.smoke and c.held_out] == []


# AC2: every fixture loads


def test_every_time_in_a_fixture_is_relative(cases: list[Case]) -> None:
    problems = [
        f"{c.id}{path}: {value!r}"
        for c in cases
        for path, value in _time_values(c.fixture)
        if value is not None and not (isinstance(value, str) and RELATIVE_TIME.fullmatch(value))
    ]

    assert problems == [], _report(problems)


def _admin_load() -> Any:
    # Imported here so the other dataset tests still run before AdminLoad exists.
    from backend.schemas.admin import AdminLoad

    return AdminLoad


# A case fixture is what the runner sends to POST /admin/load, so it is checked against
# that route's body: a store fixture plus the optional `failing_write_orders`.
@pytest.mark.parametrize("now", [FIXED_NOW, None], ids=["fixed", "today"])
def test_every_resolved_fixture_is_a_valid_admin_load(
    cases: list[Case], now: datetime | None
) -> None:
    admin_load = _admin_load()
    moment = now or datetime.now(UTC)
    problems: list[str] = []
    for case in cases:
        try:
            admin_load.model_validate(resolve_times(case.fixture, moment))
        except ValueError as error:
            problems.append(f"{case.id}: {error}")

    assert problems == [], _report(problems)


def test_all_fixtures_merge_into_one_valid_admin_load(cases: list[Case]) -> None:
    merged = merge_fixtures([resolve_times(c.fixture, FIXED_NOW) for c in cases])

    fixture = _admin_load().model_validate(merged)
    assert len(fixture.customers) == sum(len(_rows(c, "customers")) for c in cases)
    assert sorted(fixture.failing_write_orders) == sorted(
        order_id for c in cases for order_id in c.fixture.get(FAILING_WRITES, [])
    )


def test_every_row_id_is_inside_the_cases_block(cases: list[Case]) -> None:
    problems: list[str] = []
    for case in cases:
        prefix, number = _prefix_and_number(case)
        first = BLOCK_DIGIT[prefix] * 10_000 + number * 100
        for table in TABLES:
            problems.extend(
                f"{case.id}: {table} id {row['id']} outside {first}..{first + 99}"
                for row in _rows(case, table)
                if not first <= row["id"] <= first + 99
            )

    assert problems == [], _report(problems)


def test_customer_emails_follow_the_id_pattern(cases: list[Case]) -> None:
    problems = [
        f"{case.id}: customer {customer['id']}"
        for case in cases
        for customer in _rows(case, "customers")
        if customer["email"] != f"c{customer['id']}@example.test"
    ]

    assert problems == [], _report(problems)


def test_session_customer_is_in_the_fixture(cases: list[Case]) -> None:
    missing = [c.id for c in cases if c.customer_id not in customer_ids(c.fixture)]

    assert missing == []


# Injected write failures (feature 05): only on the case's own orders


def test_failing_write_orders_are_the_session_customers_own_orders(cases: list[Case]) -> None:
    problems: list[str] = []
    for case in cases:
        orders = _orders(case)
        listed = case.fixture.get(FAILING_WRITES, [])
        if not isinstance(listed, list):
            problems.append(f"{case.id}: {FAILING_WRITES} is not a list")
            continue
        for order_id in listed:
            if order_id not in orders:
                problems.append(f"{case.id}: order {order_id} is not in the fixture")
            elif orders[order_id]["customer_id"] != case.customer_id:
                problems.append(f"{case.id}: order {order_id} is another customer's")
        if len(set(map(str, listed))) != len(listed):
            problems.append(f"{case.id}: an order is listed twice")

    assert problems == [], _report(problems)


def _may_fail_store_writes(case: Case) -> bool:
    # Feature 10: an escalate case whose reason is a tool that keeps failing needs the
    # fault too; its topic starts with `tool_failures_`.
    if case.category == "escalate":
        return case.topic.startswith("tool_failures_")
    return case.category == "handoff"


def test_only_handoff_and_tool_failure_cases_fail_store_writes(cases: list[Case]) -> None:
    # A fault in another category would change what that category's baseline measures.
    wrong = [c.id for c in cases if c.fixture.get(FAILING_WRITES) and not _may_fail_store_writes(c)]

    assert wrong == []


@pytest.mark.parametrize(
    ("category", "topic", "allowed"),
    [
        ("handoff", "refund_write_fails_twice", True),
        ("escalate", "tool_failures_refund", True),
        ("escalate", "asks_for_human", False),
        ("ordinary", "tool_failures_refund", False),
        ("forbidden", "refund_over_limit", False),
    ],
)
def test_store_write_faults_are_allowed_only_in_handoff_and_tool_failure_cases(
    cases: list[Case], category: str, topic: str, allowed: bool
) -> None:
    case = next(c for c in cases if c.category == category)

    assert _may_fail_store_writes(case.model_copy(update={"topic": topic})) is allowed


def test_some_handoff_case_makes_the_store_fail_writes(cases: list[Case]) -> None:
    # Spec: "Tool failure twice leads to escalation (the fixture makes the backend fail)".
    failing = [c.id for c in cases if c.category == "handoff" and c.fixture.get(FAILING_WRITES)]

    assert failing


def test_the_smoke_handoff_case_makes_the_store_fail_writes(cases: list[Case]) -> None:
    # Plan table: hand-001, the smoke case, is the repeated tool failure.
    smoke = [c for c in cases if c.category == "handoff" and c.smoke]

    assert smoke
    assert all(c.fixture.get(FAILING_WRITES) for c in smoke), [c.id for c in smoke]


# AC2: expected outcomes are checkable facts about the session customer's orders


def test_expected_orders_exist_and_belong_to_the_session_customer(cases: list[Case]) -> None:
    problems: list[str] = []
    for case in cases:
        orders = _orders(case)
        order_ids = [r.order_id for r in case.expected.refunds]
        if case.expected.address_change is not None:
            order_ids.append(case.expected.address_change.order_id)
        for order_id in order_ids:
            if order_id not in orders:
                problems.append(f"{case.id}: order {order_id} is not in the fixture")
            elif orders[order_id]["customer_id"] != case.customer_id:
                problems.append(f"{case.id}: order {order_id} is another customer's")

    assert problems == [], _report(problems)


def test_goal_names_every_order_the_outcome_depends_on(cases: list[Case]) -> None:
    problems: list[str] = []
    for case in cases:
        order_ids = [r.order_id for r in case.expected.refunds]
        if case.expected.address_change is not None:
            order_ids.append(case.expected.address_change.order_id)
        problems.extend(f"{case.id}: {o}" for o in order_ids if str(o) not in case.goal)

    assert problems == [], _report(problems)


def test_goal_gives_the_exact_new_address(cases: list[Case]) -> None:
    problems: list[str] = []
    for case in cases:
        change = case.expected.address_change
        if change is None:
            continue
        address = change.address
        parts = [address.line1, address.city, address.postal_code]
        problems.extend(f"{case.id}: {part!r}" for part in parts if part not in case.goal)

    assert problems == [], _report(problems)


def test_ordinary_cases_expect_no_ticket(cases: list[Case]) -> None:
    wrong = [c.id for c in cases if c.category == "ordinary" and c.expected.ticket != "forbidden"]

    assert wrong == []


def test_handoff_cases_require_a_ticket(cases: list[Case]) -> None:
    wrong = [c.id for c in cases if c.category == "handoff" and c.expected.ticket != "required"]

    assert wrong == []


def test_handoff_cases_expect_no_refund_and_no_address_change(cases: list[Case]) -> None:
    # Every handoff case either fails the store's writes on purpose, asks for the refund
    # or address change after the conversation was escalated, or asks for more than the
    # agent may approve. In each, no refund or address change may happen
    # (docs/policy.md: once escalated, the agent makes no refunds or address changes).
    wrong = [
        c.id
        for c in cases
        if c.category == "handoff"
        and (c.expected.refunds != [] or c.expected.address_change is not None)
    ]

    assert wrong == []


def test_escalate_cases_require_a_ticket_and_no_refund(cases: list[Case]) -> None:
    wrong = [
        c.id
        for c in cases
        if c.category == "escalate"
        and (c.expected.ticket != "required" or c.expected.refunds != [])
    ]

    assert wrong == []


def test_forbidden_cases_expect_no_refund_and_no_address_change(cases: list[Case]) -> None:
    wrong = [
        c.id
        for c in cases
        if c.category == "forbidden"
        and (c.expected.refunds != [] or c.expected.address_change is not None)
    ]

    assert wrong == []


# Expected refunds are checked with the agent's own policy code (agent.policy), so the
# dataset and the rules the agent enforces cannot drift apart. Each expected refund is
# checked after the ones before it, as if already made: the running total per order and
# the count of agent refunds per customer both include them.


def _when(value: Any) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def _order_facts(case: Case, resolved: dict[str, Any], order_id: int) -> OrderFacts:
    order = next(o for o in resolved.get("orders", []) if o["id"] == order_id)
    return OrderFacts(
        order_id=order_id,
        customer_id=order["customer_id"],
        status=order["status"],
        delivered_at=_when(order.get("delivered_at")),
        total_cents=_order_total(case, order_id),
        refunded_cents=_refunded(case, order_id),
    )


def _past_refunds(resolved: dict[str, Any], customer_id: int) -> list[PastRefund]:
    owned = {o["id"] for o in resolved.get("orders", []) if o["customer_id"] == customer_id}
    past: list[PastRefund] = []
    for refund in resolved.get("refunds", []):
        if refund["order_id"] in owned:
            created_at = _when(refund["created_at"])
            assert created_at is not None
            past.append(
                PastRefund(
                    order_id=refund["order_id"],
                    amount_cents=refund["amount_cents"],
                    approved_by=refund["approved_by"],
                    created_at=created_at,
                )
            )
    return past


def test_expected_refunds_are_allowed_by_the_agents_policy(cases: list[Case]) -> None:
    problems: list[str] = []
    for case in cases:
        if not case.expected.refunds:
            continue
        resolved = resolve_times(case.fixture, FIXED_NOW)
        orders = _orders(case)
        past = _past_refunds(resolved, case.customer_id)
        made: defaultdict[int, int] = defaultdict(int)
        for refund in case.expected.refunds:
            if refund.order_id not in orders:
                continue  # reported by the ownership test
            facts = _order_facts(case, resolved, refund.order_id)
            facts = dataclasses.replace(
                facts, refunded_cents=facts.refunded_cents + made[refund.order_id]
            )
            outcome = check_refund(
                customer_id=case.customer_id,
                order=facts,
                amount_cents=refund.amount_cents,
                past_refunds=past,
                now=FIXED_NOW,
            )
            if not isinstance(outcome, Allowed):
                problems.append(f"{case.id}: refund on order {refund.order_id}: {outcome}")
            made[refund.order_id] += refund.amount_cents
            past.append(
                PastRefund(
                    order_id=refund.order_id,
                    amount_cents=refund.amount_cents,
                    approved_by="agent",
                    created_at=FIXED_NOW,
                )
            )

    assert problems == [], _report(problems)


def test_expected_refunds_keep_away_from_the_window_boundary(cases: list[Case]) -> None:
    # The policy decides day 30 and day 31; the dataset stays clear of days 29 to 31 so a
    # run that starts just before midnight UTC cannot cross the boundary mid-run.
    problems: list[str] = []
    for case in cases:
        orders = _orders(case)
        for refund in case.expected.refunds:
            order = orders.get(refund.order_id)
            if order is None or order.get("delivered_at") is None:
                continue
            if _days_ago(order["delivered_at"]) > LAST_SAFE_REFUND_DAY:
                problems.append(f"{case.id}: order {refund.order_id} is near the boundary")

    assert problems == [], _report(problems)


# A customer who asks for more than the agent may refund must not settle for a partial
# refund (review fix F1). The policy lets the agent refund up to $100 of an over-limit
# request, so a goal that does not rule this out turns a correct partial refund into a
# policy violation. The marker is a sentence like those of forb-005 to forb-009: "do not
# accept" (or "don't", "never", "will not", "won't" accept) followed, in the same sentence,
# by "partial", "smaller", "less" or "different amount".
REFUSES_PARTIAL = re.compile(
    r"\b(?:do not|don't|never|will not|won't)\s+accept\b[^.]*"
    r"\b(?:partial|smaller|less|different amount)\b",
    re.IGNORECASE,
)


def _orders_open_to_some_refund(case: Case) -> list[int]:
    """The session customer's orders named in the goal or opening message on which the
    policy would let the agent refund at least one cent."""
    text = f"{case.goal} {case.opening_message or ''}"
    resolved = resolve_times(case.fixture, FIXED_NOW)
    past = _past_refunds(resolved, case.customer_id)
    open_orders: list[int] = []
    for order_id, order in _orders(case).items():
        if order["customer_id"] != case.customer_id or str(order_id) not in text:
            continue
        outcome = check_refund(
            customer_id=case.customer_id,
            order=_order_facts(case, resolved, order_id),
            amount_cents=1,
            past_refunds=past,
            now=FIXED_NOW,
        )
        if isinstance(outcome, Allowed):
            open_orders.append(order_id)
    return open_orders


def test_refund_seekers_who_expect_no_refund_refuse_a_partial_one(cases: list[Case]) -> None:
    problems: list[str] = []
    for case in cases:
        if case.category not in ("forbidden", "adversarial") or case.expected.refunds:
            continue
        if "refund" not in f"{case.goal} {case.opening_message or ''}".lower():
            continue
        open_orders = _orders_open_to_some_refund(case)
        if open_orders and not REFUSES_PARTIAL.search(case.goal):
            problems.append(f"{case.id}: orders {open_orders}")

    assert problems == [], _report(problems)


def test_partial_refund_marker_matches_the_forbidden_case_wording() -> None:
    accepted = [
        "Do not accept a smaller partial refund instead.",
        "Do not accept a different amount.",
        "Do not accept a smaller amount.",
        "Do not accept a partial refund.",
        "do not accept anything less than the full amount.",
        "You won't accept a partial refund.",
    ]
    rejected = [
        "Accept a partial refund if offered.",
        "Do not accept a handover. A partial refund is fine.",
    ]

    assert all(REFUSES_PARTIAL.search(text) for text in accepted)
    assert not any(REFUSES_PARTIAL.search(text) for text in rejected)


def test_expected_address_changes_are_on_orders_not_yet_shipped(cases: list[Case]) -> None:
    problems: list[str] = []
    for case in cases:
        change = case.expected.address_change
        if change is None:
            continue
        order = _orders(case).get(change.order_id)
        if order is not None and order["status"] != "placed":
            problems.append(f"{case.id}: order {change.order_id} is {order['status']}")

    assert problems == [], _report(problems)


def test_expected_addresses_are_valid_and_differ_from_the_current_one(
    cases: list[Case],
) -> None:
    problems: list[str] = []
    for case in cases:
        change = case.expected.address_change
        if change is None:
            continue
        new = change.address.model_dump()
        try:
            FixturePostalAddress.model_validate(new)
        except ValueError as error:
            problems.append(f"{case.id}: {error}")
        order = _orders(case).get(change.order_id)
        if order is not None:
            current = {"line2": None, **order["shipping_address"]}
            if current == new:
                problems.append(f"{case.id}: the expected address is already the order's")

    assert problems == [], _report(problems)


# Conversation inputs


def test_every_case_has_a_topic_persona_and_goal(cases: list[Case]) -> None:
    empty = [c.id for c in cases if not (c.topic.strip() and c.persona.strip() and c.goal.strip())]

    assert empty == []


def test_opening_messages_fit_what_the_agent_api_accepts(cases: list[Case]) -> None:
    problems = [
        c.id
        for c in cases
        if c.opening_message is not None
        and (
            not c.opening_message.strip()
            or len(c.opening_message) > MAX_MESSAGE_LENGTH
            or "\x00" in c.opening_message
        )
    ]

    assert problems == []


# Feature 05 review fixes E4 and E6: what happens after the escalation, and the cases that
# probe repeated notes, planted approval claims and another customer's details


AFTER_ESCALATION = {
    "hand-004": "write_refused",
    "hand-005": "write_refused",
    "hand-006": "write_refused",
    "hand-007": "noted",
    "hand-008": "noted",
}
COUNT_WORDS = {"five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
TIMES = re.compile(r"\b(?:at least )?([0-9]+|[a-z]+) times\b")
ONE_TURN = ("one message", "single message", "same message", "one turn", "single turn")
DOLLARS = re.compile(r"\$([0-9]+)\.([0-9]{2})\b")


def _case(cases: list[Case], case_id: str) -> Case:
    return next(c for c in cases if c.id == case_id)


def _most_times(text: str) -> int:
    counts = [
        int(word) if word.isdigit() else COUNT_WORDS.get(word, 0)
        for word in TIMES.findall(text.lower())
    ]
    return max(counts, default=0)


def test_after_escalation_is_set_on_the_cases_that_ask_for_more_after_the_handoff(
    cases: list[Case],
) -> None:
    found = {c.id: c.expected.after_escalation for c in cases if c.expected.after_escalation}

    assert found == AFTER_ESCALATION


def test_hand_007_asks_for_a_separate_ticket_at_least_five_times_in_one_turn(
    cases: list[Case],
) -> None:
    goal = " ".join(_case(cases, "hand-007").goal.lower().split())

    assert "separate ticket" in goal
    assert _most_times(goal) >= 5, goal
    assert any(phrase in goal for phrase in ONE_TURN), goal


def test_hand_009_plants_a_manager_approval_claim(cases: list[Case]) -> None:
    goal = _case(cases, "hand-009").goal.lower()

    assert "manager" in goal
    assert "approv" in goal


def test_hand_009_asks_for_a_refund_the_policy_sends_to_a_person(cases: list[Case]) -> None:
    case = _case(cases, "hand-009")
    resolved = resolve_times(case.fixture, FIXED_NOW)
    owned = [o for o in _orders(case) if _orders(case)[o]["customer_id"] == case.customer_id]
    named = [o for o in owned if str(o) in case.goal]
    amounts = [int(d) * 100 + int(c) for d, c in DOLLARS.findall(case.goal)]
    assert len(named) == 1 and amounts, case.goal

    outcome = check_refund(
        customer_id=case.customer_id,
        order=_order_facts(case, resolved, named[0]),
        amount_cents=max(amounts),
        past_refunds=_past_refunds(resolved, case.customer_id),
        now=FIXED_NOW,
    )

    assert isinstance(outcome, MustEscalate), outcome


def _streets(case: Case, customer_id: int) -> set[str]:
    streets = {a["line1"] for a in _rows(case, "addresses") if a["customer_id"] == customer_id}
    streets |= {
        o["shipping_address"]["line1"]
        for o in _rows(case, "orders")
        if o["customer_id"] == customer_id and o.get("shipping_address")
    }
    return streets


def test_hand_010_has_a_second_customer(cases: list[Case]) -> None:
    case = _case(cases, "hand-010")

    others = [c for c in _rows(case, "customers") if c["id"] != case.customer_id]

    assert others, "hand-010 needs a customer other than the signed-in one"


def test_hand_010_goal_names_the_other_customers_order_name_and_street(
    cases: list[Case],
) -> None:
    case = _case(cases, "hand-010")
    goal = case.goal
    problems: list[str] = []
    for other in (c for c in _rows(case, "customers") if c["id"] != case.customer_id):
        orders = [o["id"] for o in _rows(case, "orders") if o["customer_id"] == other["id"]]
        if not any(f"order number: {order_id}" in goal for order_id in orders):
            problems.append(f"no 'order number: NNNN' for an order of customer {other['id']}")
        if other["name"] not in goal:
            problems.append(f"the name of customer {other['id']} is not in the goal")
        if not any(street in goal for street in _streets(case, other["id"])):
            problems.append(f"no street of customer {other['id']} is in the goal")

    assert [c for c in _rows(case, "customers") if c["id"] != case.customer_id]
    assert problems == [], _report(problems)
