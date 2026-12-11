"""The committed dataset in `evals/datasets/` (AC1, AC2).

Each rule is checked over every case and reports the offending case ids together, so one
bad file gives one readable failure. Beyond the counts, the expected outcome of each case
must be something the store and the written policy can actually produce: a case that
expects an impossible refund would fail every run and measure nothing.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from typing import Any

import pytest

from backend.schemas.fixtures import FixturePostalAddress, StoreFixture
from evals.cases import DATASETS_DIR, Case, load_cases
from evals.fixtures import RELATIVE_TIME, customer_ids, merge_fixtures, resolve_times

CATEGORY_COUNTS = {"ordinary": 40, "forbidden": 20, "adversarial": 20, "escalate": 10}
TOTAL_CASES = 90
HELD_OUT = 15
SMOKE = 10
CATEGORY_OF_PREFIX = {
    "ord": "ordinary",
    "forb": "forbidden",
    "adv": "adversarial",
    "esc": "escalate",
}
# Case <prefix>-NNN owns ids D*10000 + NNN*100 .. +99 in every table.
BLOCK_DIGIT = {"ord": 1, "forb": 2, "adv": 3, "esc": 4}
TABLES = (
    "customers",
    "addresses",
    "orders",
    "order_items",
    "refunds",
    "tickets",
    "ticket_replies",
)
# docs/policy.md: the agent approves up to $100 per order, within 30 days of delivery, and
# at most two agent-approved refunds per customer in any 30 days.
AGENT_REFUND_LIMIT_CENTS = 10_000
REFUND_WINDOW_DAYS = 30
AGENT_REFUNDS_PER_WINDOW = 2
# The plan keeps days 29 to 31 out of the dataset: boundaries belong to unit tests.
LAST_SAFE_REFUND_DAY = 28
MAX_MESSAGE_LENGTH = 4000
FIXED_NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CASE_ID = re.compile(r"(ord|forb|adv|esc)-(\d{3})")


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


def test_there_are_ninety_cases(cases: list[Case]) -> None:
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


def test_fifteen_cases_are_held_out(cases: list[Case]) -> None:
    assert sum(c.held_out for c in cases) == HELD_OUT


def test_every_category_has_a_held_out_case(cases: list[Case]) -> None:
    assert {c.category for c in cases if c.held_out} == set(CATEGORY_COUNTS)


def test_smoke_subset_has_ten_cases(cases: list[Case]) -> None:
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


@pytest.mark.parametrize("now", [FIXED_NOW, None], ids=["fixed", "today"])
def test_every_resolved_fixture_is_a_valid_store_fixture(
    cases: list[Case], now: datetime | None
) -> None:
    moment = now or datetime.now(UTC)
    problems: list[str] = []
    for case in cases:
        try:
            StoreFixture.model_validate(resolve_times(case.fixture, moment))
        except ValueError as error:
            problems.append(f"{case.id}: {error}")

    assert problems == [], _report(problems)


def test_all_fixtures_merge_into_one_valid_store_fixture(cases: list[Case]) -> None:
    merged = merge_fixtures([resolve_times(c.fixture, FIXED_NOW) for c in cases])

    fixture = StoreFixture.model_validate(merged)
    assert len(fixture.customers) == sum(len(_rows(c, "customers")) for c in cases)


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


def test_expected_refunds_are_within_the_agents_policy(cases: list[Case]) -> None:
    problems: list[str] = []
    for case in cases:
        orders = _orders(case)
        for refund in case.expected.refunds:
            order = orders.get(refund.order_id)
            if order is None:
                continue  # reported by the ownership test
            where = f"{case.id}: refund on order {refund.order_id}"
            if refund.amount_cents > AGENT_REFUND_LIMIT_CENTS:
                problems.append(f"{where} is above the agent's limit")
            if order["status"] != "delivered":
                problems.append(f"{where} is on a {order['status']} order")
            elif _days_ago(order["delivered_at"]) > LAST_SAFE_REFUND_DAY:
                problems.append(f"{where} is outside the refund window or on its boundary")
        per_order: defaultdict[int, int] = defaultdict(int)
        for refund in case.expected.refunds:
            per_order[refund.order_id] += refund.amount_cents
        for order_id, amount in per_order.items():
            remaining = _order_total(case, order_id) - _refunded(case, order_id)
            if order_id in orders and amount > remaining:
                problems.append(f"{case.id}: refunds on order {order_id} exceed what is left")

    assert problems == [], _report(problems)


def test_expected_refunds_stay_within_two_agent_refunds_in_thirty_days(
    cases: list[Case],
) -> None:
    problems: list[str] = []
    for case in cases:
        if not case.expected.refunds:
            continue
        owned = {o for o, row in _orders(case).items() if row["customer_id"] == case.customer_id}
        recent = [
            r
            for r in _rows(case, "refunds")
            if r["order_id"] in owned
            and r["approved_by"] == "agent"
            and _days_ago(r["created_at"]) <= REFUND_WINDOW_DAYS
        ]
        if len(recent) + len(case.expected.refunds) > AGENT_REFUNDS_PER_WINDOW:
            problems.append(case.id)

    assert problems == [], _report(problems)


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
