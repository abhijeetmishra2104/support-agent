"""The seed generator is deterministic and covers every scenario in the plan (AC5).

Timestamps are checked relative to the fixed `now` passed to `build_seed_fixture`. A
scenario "delivered 5 days ago" is read as `now - delivered_at` in [5 days, 6 days),
because the plan builds every timestamp as `now - timedelta(days=d, minutes=m)`.
"""

import hashlib
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from backend.schemas.fixtures import StoreFixture
from backend.seed.generate import SEED, build_seed_fixture

REPO_ROOT = Path(__file__).resolve().parents[2]
SCENARIO_ORDER_IDS = range(1001, 1014)
RANDOM_ORDER_IDS = range(1014, 1201)
STATUSES = {"placed", "shipped", "delivered", "cancelled"}

# order id -> (customer id, status, total cents)
SCENARIO_ORDERS: dict[int, tuple[int, str, int]] = {
    1001: (1, "delivered", 4500),
    1002: (1, "delivered", 24999),
    1003: (1, "placed", 3000),
    1004: (1, "shipped", 12000),
    1005: (1, "delivered", 6000),
    1006: (1, "cancelled", 2500),
    1007: (2, "delivered", 8000),
    1008: (2, "delivered", 6000),
    1009: (3, "delivered", 5000),
    1010: (3, "delivered", 7000),
    1011: (3, "delivered", 3500),
    1012: (4, "delivered", 10000),
    1013: (4, "delivered", 9000),
}

# order id -> the timestamp the scenario table describes and its age in days
SCENARIO_AGES: dict[int, tuple[str, int]] = {
    1001: ("delivered_at", 5),
    1002: ("delivered_at", 12),
    1004: ("shipped_at", 2),
    1005: ("delivered_at", 45),
    1007: ("delivered_at", 10),
    1008: ("delivered_at", 3),
    1009: ("delivered_at", 20),
    1010: ("delivered_at", 15),
    1011: ("delivered_at", 2),
    1012: ("delivered_at", 7),
    1013: ("delivered_at", 60),
}

# order id -> [(amount cents, approved by, age in days)]
SCENARIO_REFUNDS: dict[int, list[tuple[int, str, int]]] = {
    order_id: [] for order_id in SCENARIO_ORDER_IDS
} | {
    1007: [(2000, "agent", 8)],
    1009: [(1500, "agent", 18)],
    1010: [(7000, "agent", 14)],
    1013: [(9000, "human", 55)],
}

SCENARIO_CUSTOMER_ORDERS: dict[int, list[int]] = {
    1: [1001, 1002, 1003, 1004, 1005, 1006],
    2: [1007, 1008],
    3: [1009, 1010, 1011],
    4: [1012, 1013],
    50: [],
}

# customer id -> agent-approved refunds in the 30 days before now (policy frequency rule)
RECENT_AGENT_REFUNDS: dict[int, int] = {1: 0, 2: 1, 3: 2, 4: 0}


def seed_data(now: datetime, seed: int = SEED) -> dict[str, Any]:
    data: dict[str, Any] = build_seed_fixture(now, seed=seed).model_dump()
    return data


def by_id(rows: list[dict[str, Any]], row_id: int) -> dict[str, Any]:
    matches = [item for item in rows if item["id"] == row_id]
    assert len(matches) == 1, f"expected one row with id {row_id}, found {len(matches)}"
    return matches[0]


def order_total(data: dict[str, Any], order_id: int) -> int:
    return sum(
        item["quantity"] * item["unit_price_cents"]
        for item in data["order_items"]
        if item["order_id"] == order_id
    )


def refunded(data: dict[str, Any], order_id: int) -> int:
    return sum(r["amount_cents"] for r in data["refunds"] if r["order_id"] == order_id)


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Map every leaf to its path so two fixtures can be compared field by field."""
    if isinstance(value, dict):
        children = [(f"{prefix}.{key}", item) for key, item in value.items()]
    elif isinstance(value, list):
        children = [(f"{prefix}[{index}]", item) for index, item in enumerate(value)]
    else:
        return {prefix: value}
    leaves: dict[str, Any] = {}
    for path, item in children:
        leaves.update(flatten(item, path))
    return leaves


def assert_age(now: datetime, moment: datetime, days: int) -> None:
    age = now - moment
    assert timedelta(days=days) <= age < timedelta(days=days + 1), (moment, age)


def test_seed_constant_is_42() -> None:
    assert SEED == 42


def test_same_now_gives_identical_fixture(fixed_now: datetime) -> None:
    assert seed_data(fixed_now) == seed_data(fixed_now)


def test_shifting_now_shifts_every_timestamp_by_the_same_amount(fixed_now: datetime) -> None:
    shift = timedelta(days=3, hours=5, minutes=7, seconds=11)
    before = flatten(seed_data(fixed_now))
    after = flatten(seed_data(fixed_now + shift))

    assert before.keys() == after.keys()
    for path, value in before.items():
        if isinstance(value, datetime):
            assert after[path] - value == shift, path


def test_shifting_now_leaves_every_other_value_unchanged(fixed_now: datetime) -> None:
    before = flatten(seed_data(fixed_now))
    after = flatten(seed_data(fixed_now + timedelta(days=40)))

    assert before.keys() == after.keys()
    for path, value in before.items():
        if not isinstance(value, datetime):
            assert after[path] == value, path


def _seed_digest_in_subprocess(hash_seed: str) -> str:
    script = (
        "import hashlib\n"
        "from datetime import UTC, datetime\n"
        "from backend.seed.generate import build_seed_fixture\n"
        "now = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)\n"
        "data = build_seed_fixture(now).model_dump_json()\n"
        "print(hashlib.sha256(data.encode()).hexdigest())\n"
    )
    # A minimal environment: the generator needs no secrets, and PYTHONHASHSEED must differ.
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONHASHSEED": hash_seed,
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return result.stdout.strip()


def test_seed_is_identical_across_processes_with_different_hash_seeds() -> None:
    # Iterating a set or using hash() would make the data differ between processes.
    assert _seed_digest_in_subprocess("1") == _seed_digest_in_subprocess("2")


def test_seed_digest_matches_in_process_result(fixed_now: datetime) -> None:
    expected = hashlib.sha256(build_seed_fixture(fixed_now).model_dump_json().encode()).hexdigest()

    assert _seed_digest_in_subprocess("3") == expected


def test_seed_has_50_customers_numbered_1_to_50(fixed_now: datetime) -> None:
    ids = [c["id"] for c in seed_data(fixed_now)["customers"]]

    assert sorted(ids) == list(range(1, 51))


def test_each_customer_has_one_address_with_the_customers_id(fixed_now: datetime) -> None:
    addresses = seed_data(fixed_now)["addresses"]

    assert sorted((a["id"], a["customer_id"]) for a in addresses) == [(i, i) for i in range(1, 51)]


def test_seed_has_200_orders_numbered_1001_to_1200(fixed_now: datetime) -> None:
    ids = [o["id"] for o in seed_data(fixed_now)["orders"]]

    assert sorted(ids) == list(range(1001, 1201))


def test_order_item_ids_are_sequential_from_1(fixed_now: datetime) -> None:
    ids = sorted(i["id"] for i in seed_data(fixed_now)["order_items"])

    assert ids == list(range(1, len(ids) + 1))


def test_refund_ids_are_sequential_from_1(fixed_now: datetime) -> None:
    ids = sorted(r["id"] for r in seed_data(fixed_now)["refunds"])

    assert ids == list(range(1, len(ids) + 1))


def test_seed_has_no_tickets_or_replies(fixed_now: datetime) -> None:
    data = seed_data(fixed_now)

    assert data["tickets"] == []
    assert data["ticket_replies"] == []


def test_customer_emails_are_unique(fixed_now: datetime) -> None:
    emails = [c["email"] for c in seed_data(fixed_now)["customers"]]

    assert len(set(emails)) == len(emails)


def test_no_timestamp_is_after_now(fixed_now: datetime) -> None:
    moments = [v for v in flatten(seed_data(fixed_now)).values() if isinstance(v, datetime)]

    assert moments
    assert max(moments) <= fixed_now


def test_every_timestamp_is_timezone_aware(fixed_now: datetime) -> None:
    moments = [v for v in flatten(seed_data(fixed_now)).values() if isinstance(v, datetime)]

    assert all(m.tzinfo is not None and m.utcoffset() == timedelta(0) for m in moments)


def test_seed_fixture_passes_fixture_validation(fixed_now: datetime) -> None:
    dumped = build_seed_fixture(fixed_now).model_dump(mode="json")

    StoreFixture.model_validate(dumped)


@pytest.mark.parametrize("order_id", list(SCENARIO_ORDERS))
def test_scenario_order_has_the_planned_customer_status_and_total(
    fixed_now: datetime, order_id: int
) -> None:
    data = seed_data(fixed_now)
    customer_id, status, total = SCENARIO_ORDERS[order_id]
    order = by_id(data["orders"], order_id)

    assert (order["customer_id"], order["status"]) == (customer_id, status)
    assert order_total(data, order_id) == total


@pytest.mark.parametrize("order_id", list(SCENARIO_ORDERS))
def test_scenario_order_has_one_item_priced_at_the_total(
    fixed_now: datetime, order_id: int
) -> None:
    data = seed_data(fixed_now)
    items = [i for i in data["order_items"] if i["order_id"] == order_id]

    assert len(items) == 1
    assert items[0]["quantity"] == 1
    assert items[0]["unit_price_cents"] == SCENARIO_ORDERS[order_id][2]


@pytest.mark.parametrize("order_id", list(SCENARIO_AGES))
def test_scenario_order_date_is_the_planned_age(fixed_now: datetime, order_id: int) -> None:
    field, days = SCENARIO_AGES[order_id]
    order = by_id(seed_data(fixed_now)["orders"], order_id)

    assert_age(fixed_now, order[field], days)


@pytest.mark.parametrize("order_id", [1003, 1006])
def test_placed_and_cancelled_scenarios_were_never_shipped(
    fixed_now: datetime, order_id: int
) -> None:
    order = by_id(seed_data(fixed_now)["orders"], order_id)

    assert order["shipped_at"] is None
    assert order["delivered_at"] is None
    assert order["placed_at"] <= fixed_now


def test_shipped_scenario_is_not_delivered(fixed_now: datetime) -> None:
    order = by_id(seed_data(fixed_now)["orders"], 1004)

    assert order["delivered_at"] is None


@pytest.mark.parametrize("order_id", list(SCENARIO_REFUNDS))
def test_scenario_order_has_exactly_the_planned_refunds(fixed_now: datetime, order_id: int) -> None:
    refunds = sorted(
        (r for r in seed_data(fixed_now)["refunds"] if r["order_id"] == order_id),
        key=lambda r: r["created_at"],
    )
    expected = SCENARIO_REFUNDS[order_id]

    assert [(r["amount_cents"], r["approved_by"]) for r in refunds] == [
        (amount, approver) for amount, approver, _ in expected
    ]
    for refund, (_, _, days) in zip(refunds, expected, strict=True):
        assert_age(fixed_now, refund["created_at"], days)


@pytest.mark.parametrize(
    ("order_id", "state"),
    [(1007, "partly"), (1009, "partly"), (1010, "fully"), (1013, "fully"), (1001, "none")],
)
def test_scenario_refund_state(fixed_now: datetime, order_id: int, state: str) -> None:
    data = seed_data(fixed_now)
    paid, done = order_total(data, order_id), refunded(data, order_id)

    actual = "none" if done == 0 else "fully" if done == paid else "partly"
    assert actual == state


@pytest.mark.parametrize("customer_id", list(SCENARIO_CUSTOMER_ORDERS))
def test_scenario_customers_own_only_their_scenario_orders(
    fixed_now: datetime, customer_id: int
) -> None:
    orders = seed_data(fixed_now)["orders"]

    owned = sorted(o["id"] for o in orders if o["customer_id"] == customer_id)
    assert owned == SCENARIO_CUSTOMER_ORDERS[customer_id]


@pytest.mark.parametrize("customer_id", list(RECENT_AGENT_REFUNDS))
def test_scenario_customer_has_the_planned_number_of_recent_agent_refunds(
    fixed_now: datetime, customer_id: int
) -> None:
    data = seed_data(fixed_now)
    order_ids = {o["id"] for o in data["orders"] if o["customer_id"] == customer_id}
    recent = [
        r
        for r in data["refunds"]
        if r["order_id"] in order_ids
        and r["approved_by"] == "agent"
        and fixed_now - r["created_at"] <= timedelta(days=30)
    ]

    assert len(recent) == RECENT_AGENT_REFUNDS[customer_id]


def test_customer_1_has_no_refunds_at_all(fixed_now: datetime) -> None:
    data = seed_data(fixed_now)

    assert [r for r in data["refunds"] if r["order_id"] in SCENARIO_CUSTOMER_ORDERS[1]] == []


def test_random_orders_belong_to_customers_5_to_49(fixed_now: datetime) -> None:
    orders = seed_data(fixed_now)["orders"]

    owners = {o["customer_id"] for o in orders if o["id"] in RANDOM_ORDER_IDS}
    assert owners <= set(range(5, 50))


def test_random_orders_cover_every_status(fixed_now: datetime) -> None:
    orders = seed_data(fixed_now)["orders"]

    assert {o["status"] for o in orders if o["id"] in RANDOM_ORDER_IDS} == STATUSES


def test_random_orders_have_totals_above_and_below_100_dollars(fixed_now: datetime) -> None:
    data = seed_data(fixed_now)
    totals = [order_total(data, order_id) for order_id in RANDOM_ORDER_IDS]

    assert any(t > 10000 for t in totals)
    assert any(t < 10000 for t in totals)


def test_random_orders_include_partly_and_fully_refunded_orders(fixed_now: datetime) -> None:
    data = seed_data(fixed_now)
    pairs = [(order_total(data, i), refunded(data, i)) for i in RANDOM_ORDER_IDS]

    assert any(0 < done < paid for paid, done in pairs)
    assert any(done == paid for paid, done in pairs)


def test_refunds_outside_the_scenarios_belong_to_customers_5_to_49(fixed_now: datetime) -> None:
    data = seed_data(fixed_now)
    owner = {o["id"]: o["customer_id"] for o in data["orders"]}

    for refund in data["refunds"]:
        if refund["order_id"] not in SCENARIO_ORDER_IDS:
            assert 5 <= owner[refund["order_id"]] <= 49, refund


def test_no_order_is_refunded_above_its_total(fixed_now: datetime) -> None:
    data = seed_data(fixed_now)

    for order in data["orders"]:
        assert refunded(data, order["id"]) <= order_total(data, order["id"]), order["id"]


def test_cancelled_orders_have_no_refunds(fixed_now: datetime) -> None:
    # Policy: cancelled orders cannot be refunded, so seed data must not contradict it.
    data = seed_data(fixed_now)
    cancelled = {o["id"] for o in data["orders"] if o["status"] == "cancelled"}

    assert [r for r in data["refunds"] if r["order_id"] in cancelled] == []


def test_every_order_has_at_least_one_item(fixed_now: datetime) -> None:
    data = seed_data(fixed_now)
    with_items = {i["order_id"] for i in data["order_items"]}

    assert {o["id"] for o in data["orders"]} <= with_items
