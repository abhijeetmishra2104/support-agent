"""`POST /admin/reset` restores the seed data identically on every call (AC5).

Reset seeds relative to the moment it runs, so two resets differ only by a uniform
shift in every timestamp. Everything else (IDs, amounts, statuses) must be identical.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from backend.seed.generate import build_seed_fixture
from tests.integration.factories import (
    LOAD_RESULT_FIELDS,
    STORE_TABLES,
    FixtureBuilder,
    assert_error,
    count_rows,
    load,
    parse_time,
)

# order id -> (customer id, status, total cents, refunded cents), from the plan's seed table
SCENARIOS: dict[int, tuple[int, str, int, int]] = {
    1001: (1, "delivered", 4500, 0),
    1002: (1, "delivered", 24999, 0),
    1003: (1, "placed", 3000, 0),
    1004: (1, "shipped", 12000, 0),
    1005: (1, "delivered", 6000, 0),
    1006: (1, "cancelled", 2500, 0),
    1007: (2, "delivered", 8000, 2000),
    1008: (2, "delivered", 6000, 0),
    1009: (3, "delivered", 5000, 1500),
    1010: (3, "delivered", 7000, 7000),
    1011: (3, "delivered", 3500, 0),
    1012: (4, "delivered", 10000, 0),
    1013: (4, "delivered", 9000, 9000),
}

Snapshot = dict[str, list[dict[str, Any]]]


def reset(client: TestClient) -> dict[str, Any]:
    response = client.post("/admin/reset")
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def snapshot(engine: Engine) -> Snapshot:
    with engine.connect() as connection:
        return {
            table: [
                dict(r)
                for r in connection.execute(text(f"SELECT * FROM {table} ORDER BY id")).mappings()
            ]
            for table in STORE_TABLES
        }


# Argon2id hashes carry a fresh random salt each time (feature 12), so the same seed
# password hashes differently on every reset. test_password_storage checks what they hold.
SALTED_COLUMNS = frozenset({"password_hash"})


def split_times(snap: Snapshot) -> tuple[Snapshot, list[datetime | None]]:
    """Separate the `*_at` columns from everything else, keeping a stable order.

    Salted password hashes are left out of both."""
    rest: Snapshot = {}
    times: list[datetime | None] = []
    for table, rows in snap.items():
        rest[table] = []
        for r in rows:
            rest[table].append(
                {k: v for k, v in r.items() if not k.endswith("_at") and k not in SALTED_COLUMNS}
            )
            times.extend(v for k, v in sorted(r.items()) if k.endswith("_at"))
    return rest, times


def test_reset_returns_the_seed_counts(client: TestClient, fixed_now: datetime) -> None:
    counts = reset(client)
    expected = build_seed_fixture(fixed_now)

    assert set(counts) == LOAD_RESULT_FIELDS
    assert counts["customers"] == 50
    assert counts["addresses"] == 50
    assert counts["orders"] == 200
    assert counts["order_items"] == len(expected.order_items)
    assert counts["refunds"] == len(expected.refunds)
    assert (counts["tickets"], counts["ticket_replies"]) == (0, 0)
    assert counts["staff"] == 1


def test_reset_counts_match_the_rows_in_the_database(
    client: TestClient, migrated_engine: Engine
) -> None:
    counts = reset(client)

    assert {table: count_rows(migrated_engine, table) for table in STORE_TABLES} == counts


def test_reset_twice_produces_identical_data_apart_from_timestamps(
    client: TestClient, migrated_engine: Engine
) -> None:
    reset(client)
    first, _ = split_times(snapshot(migrated_engine))
    reset(client)
    second, _ = split_times(snapshot(migrated_engine))

    assert first == second


def test_reset_twice_shifts_every_timestamp_by_the_same_amount(
    client: TestClient, migrated_engine: Engine
) -> None:
    reset(client)
    _, first = split_times(snapshot(migrated_engine))
    reset(client)
    _, second = split_times(snapshot(migrated_engine))

    assert [t is None for t in first] == [t is None for t in second]
    shifts = {b - a for a, b in zip(first, second, strict=True) if a is not None and b is not None}
    assert len(shifts) == 1, shifts


def test_reset_discards_rows_created_since_the_last_reset(
    client: TestClient, migrated_engine: Engine
) -> None:
    seeded = reset(client)
    refund = {"amount_cents": 100, "reason": "Test", "approved_by": "agent"}
    assert client.post("/orders/1001/refunds", json=refund).status_code == 201
    ticket = {"customer_id": 1, "reason": "Test", "summary": "Test"}
    assert client.post("/tickets", json=ticket).status_code == 201

    reset(client)

    assert count_rows(migrated_engine, "refunds") == seeded["refunds"]
    assert count_rows(migrated_engine, "tickets") == 0
    assert client.get("/orders/1001").json()["refunded_cents"] == 0


def test_reset_replaces_data_loaded_with_admin_load(client: TestClient) -> None:
    load(client, FixtureBuilder().customer(51).order(5001, 51).build())

    reset(client)

    assert_error(client.get("/customers/51"), 404, "customer_not_found")
    assert_error(client.get("/orders/5001"), 404, "order_not_found")
    assert client.get("/customers/1").status_code == 200


def test_first_new_ids_after_reset_are_the_same_every_time(client: TestClient) -> None:
    # Except ticket ids (smoke finding S4): a store ticket id is a reference the agent keeps,
    # so a reset never hands one out again. The first ticket in a fresh store is still 1,
    # and the one after the next reset comes after it.
    def new_ids() -> tuple[int, int]:
        seeded = reset(client)
        refund = {"amount_cents": 100, "reason": "Test", "approved_by": "agent"}
        refund_id = client.post("/orders/1001/refunds", json=refund).json()["id"]
        ticket = {"customer_id": 1, "reason": "Test", "summary": "Test"}
        ticket_id = client.post("/tickets", json=ticket).json()["id"]
        # Seed refund ids run 1..n, so the next one must be n + 1.
        assert refund_id == seeded["refunds"] + 1
        return refund_id, ticket_id

    first = new_ids()
    second = new_ids()

    assert second[0] == first[0]
    assert first[1] == 1
    assert second[1] > first[1]


@pytest.mark.parametrize("order_id", list(SCENARIOS))
def test_reset_restores_scenario_order(client: TestClient, order_id: int) -> None:
    reset(client)

    order = client.get(f"/orders/{order_id}").json()

    customer_id, status, total, refunded = SCENARIOS[order_id]
    assert (order["customer_id"], order["status"]) == (customer_id, status)
    assert (order["total_cents"], order["refunded_cents"]) == (total, refunded)


def test_reset_customer_50_has_no_orders(client: TestClient) -> None:
    reset(client)

    assert client.get("/customers/50/orders").json() == []
    assert_error(client.get("/customers/51"), 404, "customer_not_found")


@pytest.mark.parametrize(("order_id", "days"), [(1001, 5), (1002, 12), (1005, 45), (1013, 60)])
def test_reset_dates_are_relative_to_the_moment_of_reset(
    client: TestClient, order_id: int, days: int
) -> None:
    before = datetime.now(UTC)
    reset(client)
    after = datetime.now(UTC)

    delivered_at = parse_time(client.get(f"/orders/{order_id}").json()["delivered_at"])

    # Seeding happened between `before` and `after`; the plan allows up to a day of minutes.
    assert before - timedelta(days=days + 1) < delivered_at <= after - timedelta(days=days)
