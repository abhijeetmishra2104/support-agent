"""`StoreFixture` rejects data Postgres cannot store, so a bad fixture is a 422 and not a 500.

Covers NUL characters in text, transcript limits (the same as for `POST /tickets`, including
the number range and lone surrogates), the largest allowed row ID and orders that cost
nothing. Each negative test changes one thing in a fixture that the matching positive test
proves valid.
"""

import math
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from backend.schemas.fixtures import StoreFixture
from tests.integration.factories import (
    FIXTURE_KEYS,
    MAX_TRANSCRIPT_BYTES,
    MAX_TRANSCRIPT_DEPTH,
    MAX_TRANSCRIPT_ENTRIES,
    FixtureBuilder,
    nested_transcript,
    transcript_entries,
    transcript_of_size,
)

NUL_TEXT = "before\u0000after"
MAX_FIXTURE_ID = 2_147_483_646
DEFAULT_IDS: dict[str, int] = {
    "customers": 1,
    "addresses": 1,
    "orders": 1001,
    "order_items": 1,
    "refunds": 1,
    "tickets": 1,
    "ticket_replies": 1,
    "ticket_notes": 1,
    "staff": 1,
}
# A password that passes the fixture rules; the rules themselves are in test_fixture_passwords.
CUSTOMER_PASSWORD = "customer-pass-123"
STAFF_PASSWORD = "staff-pass-123"


def valid_fixture(ids: dict[str, int] | None = None) -> dict[str, Any]:
    """One row in every table, with every optional text field filled in."""
    ids = {**DEFAULT_IDS, **(ids or {})}
    data = (
        FixtureBuilder()
        .customer(ids["customers"], with_address=False, password=CUSTOMER_PASSWORD)
        .address(ids["addresses"], ids["customers"], line2="Flat 1")
        .order(ids["orders"], ids["customers"], total_cents=5000)
        .refund(ids["refunds"], ids["orders"], 1000)
        .ticket(ids["tickets"], ids["customers"], order_id=ids["orders"])
        .reply(ids["ticket_replies"], ids["tickets"], "A reply")
        .note(ids["ticket_notes"], ids["tickets"], "A note")
        .staff(ids["staff"], password=STAFF_PASSWORD)
        .build()
    )
    data["orders"][0]["shipping_address"]["line2"] = "Unit 2"
    data["order_items"][0]["id"] = ids["order_items"]
    return data


def with_transcript(transcript: Any) -> dict[str, Any]:
    data = valid_fixture()
    data["tickets"][0]["transcript"] = transcript
    return data


def accepted(data: dict[str, Any]) -> StoreFixture:
    return StoreFixture.model_validate(data)


def assert_rejected(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        StoreFixture.model_validate(data)


def test_base_fixture_is_valid() -> None:
    accepted(valid_fixture())


# --- NUL in text fields -------------------------------------------------------------------


def _setter(table: str, *path: str) -> Callable[[dict[str, Any]], None]:
    def put(data: dict[str, Any]) -> None:
        target = data[table][0]
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = NUL_TEXT

    put.__name__ = ".".join((table, *path))
    return put


TEXT_FIELDS = [
    _setter("customers", "name"),
    _setter("customers", "email"),
    _setter("customers", "password"),
    _setter("addresses", "line1"),
    _setter("addresses", "line2"),
    _setter("addresses", "city"),
    _setter("addresses", "region"),
    _setter("addresses", "postal_code"),
    _setter("orders", "shipping_address", "line1"),
    _setter("orders", "shipping_address", "line2"),
    _setter("orders", "shipping_address", "city"),
    _setter("orders", "shipping_address", "region"),
    _setter("orders", "shipping_address", "postal_code"),
    _setter("order_items", "sku"),
    _setter("order_items", "name"),
    _setter("refunds", "reason"),
    _setter("tickets", "reason"),
    _setter("tickets", "summary"),
    _setter("ticket_replies", "body"),
    _setter("ticket_notes", "body"),
    _setter("staff", "name"),
    _setter("staff", "email"),
    _setter("staff", "password"),
]


@pytest.mark.parametrize("put_nul", TEXT_FIELDS, ids=lambda f: f.__name__)
def test_text_field_with_nul_is_rejected(put_nul: Callable[[dict[str, Any]], None]) -> None:
    data = valid_fixture()
    put_nul(data)

    assert_rejected(data)


# --- Transcript ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "transcript",
    [
        [{"role": "customer", "content": NUL_TEXT}],
        [{"role": "agent", "meta": {"tool": {"args": ["fine", "x\u0000"]}}}],
        [{"role": "customer", "me\u0000ta": 1}],
    ],
    ids=["value", "nested_value", "key"],
)
def test_transcript_with_nul_is_rejected(transcript: list[dict[str, Any]]) -> None:
    assert_rejected(with_transcript(transcript))


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_transcript_with_a_non_finite_number_is_rejected(number: float) -> None:
    assert_rejected(with_transcript([{"role": "agent", "meta": {"scores": [1.0, number]}}]))


# Numbers stay within +/-1e15 and a non-zero float is at least 1e-6 in size, so each one
# survives the round trip through jsonb unchanged.
OUT_OF_RANGE_NUMBERS: list[Any] = [
    1e308,
    -1e308,
    1e16,
    10**16,
    10**15 + 1,
    -(10**15) - 1,
    math.nextafter(1e15, math.inf),
    1e-300,
    -1e-300,
    math.nextafter(1e-6, 0.0),
]
IN_RANGE_VALUES: list[Any] = [0, 0.0, 1e15, -1e15, 10**15, -(10**15), 123.456, 1e-6, -1e-6]
NON_NUMBERS: list[Any] = [True, False, None]


def _number_at(value: Any, place: str) -> list[dict[str, Any]]:
    if place == "nested":
        return [{"role": "agent", "meta": {"scores": [1, [value]]}}]
    return [{"role": "agent", "score": value}]


@pytest.mark.parametrize("place", ["top_level", "nested"])
@pytest.mark.parametrize("number", OUT_OF_RANGE_NUMBERS, ids=repr)
def test_transcript_with_a_number_out_of_range_is_rejected(number: Any, place: str) -> None:
    assert_rejected(with_transcript(_number_at(number, place)))


@pytest.mark.parametrize("place", ["top_level", "nested"])
@pytest.mark.parametrize("value", IN_RANGE_VALUES + NON_NUMBERS, ids=repr)
def test_transcript_with_a_number_in_range_is_accepted(value: Any, place: str) -> None:
    fixture = accepted(with_transcript(_number_at(value, place)))

    assert fixture.model_dump()["tickets"][0]["transcript"] == _number_at(value, place)


# A lone UTF-16 surrogate cannot be encoded as UTF-8, so Postgres could never store it.
LONE_SURROGATE_TRANSCRIPTS: dict[str, list[dict[str, Any]]] = {
    "high_half_in_value": [{"role": "customer", "content": "bad\ud800"}],
    "low_half_in_value": [{"role": "customer", "content": "\udc00bad"}],
    "low_half_in_key": [{"role": "customer", "me\udc00ta": 1}],
    "high_half_in_key": [{"role": "customer", "\ud800": 1}],
    "nested_value": [{"role": "agent", "meta": {"tool": {"args": ["fine", "x\ud800"]}}}],
}


@pytest.mark.parametrize(
    "transcript", LONE_SURROGATE_TRANSCRIPTS.values(), ids=LONE_SURROGATE_TRANSCRIPTS.keys()
)
def test_transcript_with_a_lone_surrogate_is_rejected(transcript: list[dict[str, Any]]) -> None:
    assert_rejected(with_transcript(transcript))


@pytest.mark.parametrize("through", ["objects", "arrays"])
def test_transcript_nested_to_the_limit_is_accepted(through: str) -> None:
    accepted(with_transcript(nested_transcript(MAX_TRANSCRIPT_DEPTH, through=through)))


@pytest.mark.parametrize("through", ["objects", "arrays"])
def test_transcript_nested_one_level_beyond_the_limit_is_rejected(through: str) -> None:
    # The transcript list itself is level 1, so 21 levels is one too many.
    assert_rejected(with_transcript(nested_transcript(MAX_TRANSCRIPT_DEPTH + 1, through=through)))


@pytest.mark.parametrize("through", ["objects", "arrays"])
def test_transcript_nested_beyond_the_limit_is_rejected(through: str) -> None:
    assert_rejected(with_transcript(nested_transcript(MAX_TRANSCRIPT_DEPTH + 2, through=through)))


def test_transcript_with_500_entries_is_accepted() -> None:
    accepted(with_transcript(transcript_entries(MAX_TRANSCRIPT_ENTRIES)))


def test_transcript_with_501_entries_is_rejected() -> None:
    assert_rejected(with_transcript(transcript_entries(MAX_TRANSCRIPT_ENTRIES + 1)))


def test_transcript_at_256_kib_is_accepted() -> None:
    accepted(with_transcript(transcript_of_size(MAX_TRANSCRIPT_BYTES - 1)))


def test_transcript_one_byte_over_256_kib_is_rejected() -> None:
    assert_rejected(with_transcript(transcript_of_size(MAX_TRANSCRIPT_BYTES + 1)))


# --- Largest row ID -----------------------------------------------------------------------


@pytest.mark.parametrize("table", FIXTURE_KEYS)
def test_id_of_2147483646_is_accepted(table: str) -> None:
    accepted(valid_fixture({table: MAX_FIXTURE_ID}))


@pytest.mark.parametrize("table", FIXTURE_KEYS)
def test_id_of_2147483647_is_rejected(table: str) -> None:
    assert_rejected(valid_fixture({table: MAX_FIXTURE_ID + 1}))


# --- Order total --------------------------------------------------------------------------


def _order_with_items(items: list[tuple[int, int]]) -> dict[str, Any]:
    return FixtureBuilder().customer(1).order(1001, 1, items=items).build()


def test_order_whose_items_total_zero_is_rejected() -> None:
    assert_rejected(_order_with_items([(1, 0), (3, 0)]))


def test_order_with_one_free_item_totalling_zero_is_rejected() -> None:
    assert_rejected(_order_with_items([(1, 0)]))


def test_order_totalling_one_cent_with_a_free_item_is_accepted() -> None:
    accepted(_order_with_items([(1, 0), (1, 1)]))
