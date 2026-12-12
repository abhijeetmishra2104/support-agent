"""Case fixtures: relative times, merging every case into one load, and customer ids.

Case files hold times as `now-<N>d` so a case means the same thing on any day; the runner
turns them into real timestamps just before loading. Only exact `now-<N>d` values under
keys ending in `_at` are times; the same text anywhere else is customer data and is left
alone.
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from evals.fixtures import RELATIVE_TIME, customer_ids, merge_fixtures, resolve_times

# An odd time of day, so a result that dropped or rounded the time would show.
NOW = datetime(2026, 12, 11, 14, 37, 12, tzinfo=UTC)


def _as_datetime(value: Any) -> datetime:
    """A resolved time may come back as a datetime or as ISO text; compare the instant."""
    moment = datetime.fromisoformat(value) if isinstance(value, str) else value
    assert isinstance(moment, datetime), value
    assert moment.tzinfo is not None, value
    return moment


def _customer(customer_id: int, email: str | None = None) -> dict[str, Any]:
    return {
        "id": customer_id,
        "name": f"Customer {customer_id}",
        "email": email or f"c{customer_id}@example.test",
        "created_at": "now-400d",
    }


def _fixture() -> dict[str, Any]:
    return {
        "customers": [_customer(10101)],
        "addresses": [
            {
                "id": 10101,
                "customer_id": 10101,
                "line1": "now-5d",
                "line2": None,
                "city": "Springfield",
                "region": "IL",
                "postal_code": "62701",
                "country": "US",
            }
        ],
        "orders": [
            {
                "id": 10105,
                "customer_id": 10101,
                "status": "delivered",
                "placed_at": "now-12d",
                "shipped_at": "now-10d",
                "delivered_at": "now-7d",
                "shipping_address": {
                    "line1": "1 Elm Street",
                    "line2": None,
                    "city": "Springfield",
                    "region": "IL",
                    "postal_code": "62701",
                    "country": "US",
                },
            },
            {
                "id": 10106,
                "customer_id": 10101,
                "status": "placed",
                "placed_at": "now-0d",
                "shipped_at": None,
                "delivered_at": None,
                "shipping_address": {
                    "line1": "1 Elm Street",
                    "city": "Springfield",
                    "region": "IL",
                    "postal_code": "62701",
                    "country": "US",
                },
            },
        ],
        "order_items": [
            {
                "id": 10105,
                "order_id": 10105,
                "sku": "SKU-1",
                "name": "now-5d",
                "quantity": 1,
                "unit_price_cents": 4500,
            }
        ],
        "refunds": [
            {
                "id": 10105,
                "order_id": 10105,
                "amount_cents": 500,
                "reason": "now-5d",
                "approved_by": "human",
                "created_at": "now-3d",
            }
        ],
        "tickets": [
            {
                "id": 10101,
                "customer_id": 10101,
                "order_id": None,
                "status": "closed",
                "reason": "customer_request",
                "summary": "now-5d",
                "transcript": [{"role": "customer", "text": "now-5d"}],
                "created_at": "now-20d",
                "updated_at": "now-19d",
                "closed_at": "now-19d",
            }
        ],
    }


# RELATIVE_TIME


@pytest.mark.parametrize("text", ["now-0d", "now-5d", "now-45d", "now-9999d"])
def test_relative_time_pattern_accepts_now_minus_whole_days(text: str) -> None:
    assert RELATIVE_TIME.fullmatch(text)


@pytest.mark.parametrize(
    "text", ["now-5", "now+5d", "now-5h", "now-d", "now-10000d", "2026-01-01T00:00:00Z", "now"]
)
def test_relative_time_pattern_rejects_anything_else(text: str) -> None:
    assert RELATIVE_TIME.fullmatch(text) is None


# resolve_times


def test_resolve_times_turns_now_minus_n_days_into_that_moment() -> None:
    resolved = resolve_times(_fixture(), NOW)

    order = resolved["orders"][0]
    assert _as_datetime(order["placed_at"]) == NOW - timedelta(days=12)
    assert _as_datetime(order["shipped_at"]) == NOW - timedelta(days=10)
    assert _as_datetime(order["delivered_at"]) == NOW - timedelta(days=7)


def test_resolve_times_keeps_the_time_of_day_of_now() -> None:
    resolved = resolve_times(_fixture(), NOW)

    delivered = _as_datetime(resolved["orders"][0]["delivered_at"]).astimezone(UTC)
    assert (delivered.hour, delivered.minute, delivered.second) == (14, 37, 12)


def test_resolve_times_maps_now_minus_zero_days_to_now() -> None:
    resolved = resolve_times(_fixture(), NOW)

    assert _as_datetime(resolved["orders"][1]["placed_at"]) == NOW


def test_resolve_times_covers_every_table_with_times() -> None:
    resolved = resolve_times(_fixture(), NOW)

    assert _as_datetime(resolved["customers"][0]["created_at"]) == NOW - timedelta(days=400)
    assert _as_datetime(resolved["refunds"][0]["created_at"]) == NOW - timedelta(days=3)
    ticket = resolved["tickets"][0]
    assert _as_datetime(ticket["created_at"]) == NOW - timedelta(days=20)
    assert _as_datetime(ticket["updated_at"]) == NOW - timedelta(days=19)
    assert _as_datetime(ticket["closed_at"]) == NOW - timedelta(days=19)


def test_resolve_times_leaves_null_times_null() -> None:
    resolved = resolve_times(_fixture(), NOW)

    assert resolved["orders"][1]["shipped_at"] is None
    assert resolved["orders"][1]["delivered_at"] is None


def test_resolve_times_leaves_relative_text_outside_time_keys_untouched() -> None:
    resolved = resolve_times(_fixture(), NOW)

    assert resolved["addresses"][0]["line1"] == "now-5d"
    assert resolved["order_items"][0]["name"] == "now-5d"
    assert resolved["refunds"][0]["reason"] == "now-5d"
    assert resolved["tickets"][0]["summary"] == "now-5d"
    assert resolved["tickets"][0]["transcript"] == [{"role": "customer", "text": "now-5d"}]


def test_resolve_times_leaves_every_other_value_as_it_was() -> None:
    fixture = _fixture()

    resolved = resolve_times(fixture, NOW)

    assert resolved["orders"][0]["shipping_address"] == fixture["orders"][0]["shipping_address"]
    assert resolved["order_items"] == fixture["order_items"]
    assert resolved["addresses"] == fixture["addresses"]
    assert set(resolved) == set(fixture)


def test_resolve_times_does_not_change_the_fixture_it_is_given() -> None:
    # The runner resolves the same case fixture again on every run, with a new `now`.
    fixture = _fixture()
    original = copy.deepcopy(fixture)

    resolve_times(fixture, NOW)

    assert fixture == original


def test_resolve_times_with_a_later_now_moves_every_time_by_the_same_amount() -> None:
    first = resolve_times(_fixture(), NOW)
    later = resolve_times(_fixture(), NOW + timedelta(days=3, hours=2))

    shift = _as_datetime(later["orders"][0]["placed_at"]) - _as_datetime(
        first["orders"][0]["placed_at"]
    )
    assert shift == timedelta(days=3, hours=2)


# merge_fixtures


def _small(customer_id: int, email: str | None = None) -> dict[str, Any]:
    return {
        "customers": [_customer(customer_id, email)],
        "orders": [{"id": customer_id + 4, "customer_id": customer_id}],
    }


def test_merge_concatenates_each_table_in_order() -> None:
    merged = merge_fixtures([_small(10101), _small(20101), _small(30101)])

    assert [c["id"] for c in merged["customers"]] == [10101, 20101, 30101]
    assert [o["id"] for o in merged["orders"]] == [10105, 20105, 30105]


def test_merge_keeps_tables_only_some_fixtures_have() -> None:
    with_refund = {**_small(20101), "refunds": [{"id": 20105, "order_id": 20105}]}

    merged = merge_fixtures([_small(10101), with_refund])

    assert [r["id"] for r in merged["refunds"]] == [20105]
    assert len(merged["customers"]) == 2


def test_merge_allows_the_same_id_in_different_tables() -> None:
    # Every table draws ids from the case's block, so customer 10101 and address 10101
    # can both exist.
    fixture = {
        "customers": [_customer(10101)],
        "addresses": [{"id": 10101, "customer_id": 10101}],
    }

    merged = merge_fixtures([fixture, _small(20101)])

    assert [a["id"] for a in merged["addresses"]] == [10101]


def test_merge_rejects_an_id_repeated_across_fixtures() -> None:
    clash = {"customers": [_customer(20101)], "orders": [{"id": 10105, "customer_id": 20101}]}

    with pytest.raises(ValueError):
        merge_fixtures([_small(10101), clash])


def test_merge_rejects_a_repeated_email() -> None:
    with pytest.raises(ValueError):
        merge_fixtures([_small(10101, "same@example.test"), _small(20101, "same@example.test")])


def test_merge_does_not_change_the_fixtures_it_is_given() -> None:
    first, second = _small(10101), _small(20101)
    originals = copy.deepcopy([first, second])

    merge_fixtures([first, second])

    assert [first, second] == originals


def test_merge_of_one_fixture_has_the_same_rows() -> None:
    merged = merge_fixtures([_fixture()])

    for table, rows in _fixture().items():
        assert merged[table] == rows


# failing_write_orders (feature 05): a list of order ids, not a table of rows


def _failing(customer_id: int, *order_ids: int) -> dict[str, Any]:
    return {**_small(customer_id), "failing_write_orders": list(order_ids)}


def test_merge_joins_failing_write_orders_in_order() -> None:
    merged = merge_fixtures([_failing(10101, 10105), _small(20101), _failing(30101, 30105, 30106)])

    assert merged["failing_write_orders"] == [10105, 30105, 30106]


def test_merge_keeps_the_rows_beside_failing_write_orders() -> None:
    merged = merge_fixtures([_failing(10101, 10105), _small(20101)])

    assert [c["id"] for c in merged["customers"]] == [10101, 20101]
    assert [o["id"] for o in merged["orders"]] == [10105, 20105]


def test_merge_of_one_fixture_keeps_its_failing_write_orders() -> None:
    assert merge_fixtures([_failing(10101, 10105)])["failing_write_orders"] == [10105]


def test_merge_rejects_an_order_listed_by_two_fixtures() -> None:
    first = _failing(10101, 10105)
    second = {**_small(20101), "failing_write_orders": [10105]}

    with pytest.raises(ValueError):
        merge_fixtures([first, second])


def test_merge_rejects_an_order_listed_twice_in_one_fixture() -> None:
    with pytest.raises(ValueError):
        merge_fixtures([_failing(10101, 10105, 10105)])


def test_merge_does_not_change_failing_write_orders_it_is_given() -> None:
    first, second = _failing(10101, 10105), _failing(20101, 20105)
    originals = copy.deepcopy([first, second])

    merge_fixtures([first, second])

    assert [first, second] == originals


# customer_ids


def test_customer_ids_lists_every_customer_in_the_fixture() -> None:
    fixture = {"customers": [_customer(10101), _customer(10102)]}

    assert customer_ids(fixture) == [10101, 10102]


def test_customer_ids_of_a_fixture_without_customers_is_empty() -> None:
    assert customer_ids({"orders": []}) == []
