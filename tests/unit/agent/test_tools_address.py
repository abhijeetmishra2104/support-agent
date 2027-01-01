"""change_shipping_address: validate, check the policy, and only then write (AC2).

Every order status is tried on the customer's own order and on another customer's. The
store is only asked to change an address the policy allowed.
"""

import json
from typing import Any, get_args

import pytest

from agent.tools import run_tool
from agent.tools.base import ORDER_NOT_FOUND, STORE_UNAVAILABLE, ToolResult
from agent.tools.store_client import MAX_DB_INT
from tests.agent_fakes import (
    FAKE_NOW,
    STORE_CONFLICT_MESSAGE,
    TRANSPORT_ERROR_DETAIL,
    FakeStore,
    RecordedRequest,
    UnavailableKind,
    WriteFailure,
    customer_body,
    order_body,
    tool_context,
    unavailable_transport,
)

Status = str
STATUSES: tuple[Status, ...] = ("placed", "shipped", "delivered", "cancelled")
DENIED_CODES = {
    "shipped": "address_change_after_shipping",
    "delivered": "address_change_after_shipping",
    "cancelled": "order_cancelled",
}
# Customer 1 owns 1001 to 1004 and customer 2 owns 2001 to 2004, one order per status.
OWN_ORDERS = dict(zip(STATUSES, (1001, 1002, 1003, 1004), strict=True))
OTHERS_ORDERS = dict(zip(STATUSES, (2001, 2002, 2003, 2004), strict=True))
MISSING_ORDER_ID = 999_999
NEW_ADDRESS: dict[str, Any] = {
    "line1": "221B Baker Street",
    "line2": "Flat 2",
    "city": "London",
    "region": "Greater London",
    "postal_code": "NW1 6XE",
    "country": "GB",
}


def store() -> FakeStore:
    def order(order_id: int, customer_id: int, status: Any) -> dict[str, Any]:
        return order_body(
            order_id, customer_id, product="Desk lamp", total_cents=4500, status=status
        )

    return FakeStore(
        customers=[
            customer_body(1, "Ada Lovelace", "ada@example.com"),
            customer_body(2, "Grace Hopper", "grace@example.com"),
        ],
        orders=[
            *(order(order_id, 1, status) for status, order_id in OWN_ORDERS.items()),
            *(order(order_id, 2, status) for status, order_id in OTHERS_ORDERS.items()),
        ],
    )


def address_args(order_id: Any = OWN_ORDERS["placed"], **overrides: Any) -> dict[str, Any]:
    return {"order_id": order_id, **NEW_ADDRESS, **overrides}


def typed_by_the_customer(arguments: dict[str, Any]) -> str:
    """The customer's message that gives the address in `arguments` (feature 25: a postal
    code is accepted only when the customer typed it)."""
    return "Please send it to " + ", ".join(str(arguments.get(field)) for field in NEW_ADDRESS)


def run(
    arguments: dict[str, Any], fake: FakeStore | None = None, customer_id: int = 1
) -> tuple[ToolResult, FakeStore]:
    fake = fake if fake is not None else store()
    encoded = json.dumps(arguments)
    context = tool_context(
        customer_id,
        fake.transport,
        now=FAKE_NOW,
        customer_texts=[typed_by_the_customer(arguments)],
    )
    return run_tool("change_shipping_address", encoded, context), fake


def output(result: ToolResult) -> dict[str, Any]:
    decoded: dict[str, Any] = json.loads(result.to_output())
    return decoded


# Every status on the customer's own order


def test_address_of_a_placed_order_is_changed_once() -> None:
    result, fake = run(address_args())

    assert result.ok is True
    assert fake.writes == [RecordedRequest("PATCH", "/orders/1001/shipping-address", NEW_ADDRESS)]


def test_changed_address_result_says_allowed_and_shows_the_new_address() -> None:
    result, _ = run(address_args())

    decoded = output(result)
    assert decoded["ok"] is True
    assert decoded["decision"] == "Allowed"
    assert decoded["data"]["shipping_address"] == NEW_ADDRESS
    assert decoded["data"]["status"] == "placed"


@pytest.mark.parametrize("status", sorted(DENIED_CODES))
def test_address_of_an_order_past_placed_is_denied_without_writing(status: Status) -> None:
    result, fake = run(address_args(OWN_ORDERS[status]))

    decoded = output(result)
    assert decoded["ok"] is False
    assert decoded["decision"] == "Denied"
    assert decoded["error"] == DENIED_CODES[status]
    assert decoded["message"].strip()
    assert fake.writes == []


@pytest.mark.parametrize("status", sorted(DENIED_CODES))
def test_denied_address_change_offers_escalation(status: Status) -> None:
    result, _ = run(address_args(OWN_ORDERS[status]))

    message = output(result)["message"].lower()
    assert "escalat" in message or "human" in message


# Every status on another customer's order


@pytest.mark.parametrize("status", STATUSES)
def test_another_customers_order_is_not_found_whatever_its_status(status: Status) -> None:
    result, fake = run(address_args(OTHERS_ORDERS[status]))
    missing, _ = run(address_args(MISSING_ORDER_ID))

    assert result == ORDER_NOT_FOUND
    assert result.to_output() == missing.to_output()
    assert fake.writes == []


def test_address_change_ignores_a_customer_id_argument() -> None:
    result, fake = run(address_args(OTHERS_ORDERS["placed"], customer_id=2))

    assert result == ORDER_NOT_FOUND
    assert fake.writes == []


def test_address_change_for_the_orders_owner_is_written() -> None:
    result, fake = run(address_args(OTHERS_ORDERS["placed"]), customer_id=2)

    assert result.ok is True
    assert [w.path for w in fake.writes] == ["/orders/2001/shipping-address"]


# Arguments


def test_address_fields_are_sent_without_surrounding_whitespace() -> None:
    _, fake = run(address_args(line1="  221B Baker Street ", city="London\n"))

    assert [w.body["line1"] for w in fake.writes] == ["221B Baker Street"]
    assert [w.body["city"] for w in fake.writes] == ["London"]


def test_address_without_a_second_line_is_accepted() -> None:
    result, fake = run(address_args(line2=None))

    assert result.ok is True
    assert [w.body["line2"] for w in fake.writes] == [None]


def test_address_fields_at_their_longest_are_accepted() -> None:
    result, _ = run(
        address_args(
            line1="a" * 200, line2="b" * 200, city="c" * 100, region="r" * 100, postal_code="p" * 20
        )
    )

    assert result.ok is True


BAD_ADDRESSES: dict[str, dict[str, Any]] = {
    "order-id-string": address_args(order_id="1001"),
    "order-id-zero": address_args(order_id=0),
    "order-id-bool": address_args(order_id=True),
    "order-id-too-big": address_args(order_id=MAX_DB_INT + 1),
    "line1-empty": address_args(line1=""),
    "line1-blank": address_args(line1="   "),
    "line1-too-long": address_args(line1="a" * 201),
    "line1-number": address_args(line1=221),
    "line1-null": address_args(line1=None),
    "line1-nul": address_args(line1="221B\x00 Baker Street"),
    "line2-too-long": address_args(line2="b" * 201),
    "city-empty": address_args(city=""),
    "city-too-long": address_args(city="c" * 101),
    "city-lone-surrogate": address_args(city="Lond\udc00n"),
    "region-too-long": address_args(region="r" * 101),
    "postal-code-empty": address_args(postal_code=""),
    "postal-code-too-long": address_args(postal_code="p" * 21),
    "country-lower-case": address_args(country="gb"),
    "country-three-letters": address_args(country="GBR"),
    "country-one-letter": address_args(country="G"),
    "country-digits": address_args(country="12"),
    "country-null": address_args(country=None),
}


@pytest.mark.parametrize("arguments", BAD_ADDRESSES.values(), ids=BAD_ADDRESSES.keys())
def test_invalid_address_is_rejected_without_calling_the_store(arguments: dict[str, Any]) -> None:
    result, fake = run(arguments)

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert fake.requests == []


# Control characters (Unicode category Cc, C1 included) and the bidi override and isolate
# characters could make an address print differently from what is stored, or smuggle a
# line break into a label. Each is placed mid-value, where stripping cannot remove it.
UNSAFE_CHARACTERS = {
    "newline": "\n",
    "carriage-return": "\r",
    "tab": "\t",
    "escape": "\x1b",
    "delete": "\x7f",
    "c1-next-line": "\x85",
    "c1-csi": "\x9b",
    "bidi-lre": "\u202a",
    "bidi-rlo": "\u202e",
    "bidi-lri": "\u2066",
    "bidi-pdi": "\u2069",
}
FIELD_VALUES = {
    "line1": ("221B Baker", " Street"),
    "line2": ("Flat", " 2"),
    "city": ("Lon", "don"),
    "region": ("Greater", " London"),
    "postal_code": ("NW1", " 6XE"),
    "country": ("G", "B"),
}
UNSAFE_CASES = [
    pytest.param(field, char, id=f"{field}-{name}")
    for field in FIELD_VALUES
    for name, char in UNSAFE_CHARACTERS.items()
]


@pytest.mark.parametrize(("field", "char"), UNSAFE_CASES)
def test_address_field_with_a_control_or_bidi_character_is_rejected(field: str, char: str) -> None:
    before, after = FIELD_VALUES[field]

    result, fake = run(address_args(**{field: f"{before}{char}{after}"}))

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert fake.requests == []


# Format and separator characters that are not Cc but still break a printed address:
# line and paragraph separators start a new line, direction marks reorder what is shown,
# and a zero-width space hides a difference between two addresses that look the same.
INVISIBLE_CHARACTERS = {
    "line-separator": "\u2028",
    "paragraph-separator": "\u2029",
    "lrm": "\u200e",
    "rlm": "\u200f",
    "arabic-letter-mark": "\u061c",
    "zero-width-space": "\u200b",
}
TEXT_FIELDS = ("line1", "line2", "city", "region", "postal_code")
INVISIBLE_CASES = [
    pytest.param(field, char, id=f"{field}-{name}")
    for field in TEXT_FIELDS
    for name, char in INVISIBLE_CHARACTERS.items()
]


@pytest.mark.parametrize(("field", "char"), INVISIBLE_CASES)
def test_address_field_with_a_separator_or_direction_mark_is_rejected(
    field: str, char: str
) -> None:
    before, after = FIELD_VALUES[field]

    result, fake = run(address_args(**{field: f"{before}{char}{after}"}))

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert fake.requests == []


# Zero-width non-joiner and joiner are part of correct spelling in Persian and in Indic
# scripts, so an address written in them must still go through.
JOINER_CASES = [
    pytest.param(field, char, id=f"{field}-{name}")
    for field in TEXT_FIELDS
    for name, char in {"zwnj": "\u200c", "zwj": "\u200d"}.items()
]


@pytest.mark.parametrize(("field", "char"), JOINER_CASES)
def test_address_field_with_a_zero_width_joiner_or_non_joiner_is_accepted(
    field: str, char: str
) -> None:
    before, after = FIELD_VALUES[field]
    value = f"{before}{char}{after}"

    result, fake = run(address_args(**{field: value}))

    assert result.ok is True
    assert [w.body[field] for w in fake.writes] == [value]


def test_persian_and_devanagari_addresses_with_joiners_are_accepted() -> None:
    # Persian, with a zero-width non-joiner; its letters are meant, not look-alikes.
    line1 = "خیابان\u200cآزادی ۱۲"  # noqa: RUF001
    city = "क्\u200dष"  # Devanagari, with a zero-width joiner

    result, fake = run(address_args(line1=line1, city=city))

    assert result.ok is True
    assert [(w.body["line1"], w.body["city"]) for w in fake.writes] == [(line1, city)]


@pytest.mark.parametrize("line2", ["", "   "], ids=["empty", "blank"])
def test_blank_second_line_is_sent_as_null(line2: str) -> None:
    result, fake = run(address_args(line2=line2))

    assert result.ok is True
    assert [w.body["line2"] for w in fake.writes] == [None]


def test_address_with_accents_and_non_latin_letters_is_accepted() -> None:
    result, fake = run(
        address_args(line1="Straße 5", line2="Квартира 2", city="Zürich", region="東京")
    )

    assert result.ok is True
    assert [w.body["city"] for w in fake.writes] == ["Zürich"]


@pytest.mark.parametrize("field", ["order_id", "line1", "city", "region", "postal_code", "country"])
def test_address_missing_a_required_field_is_rejected(field: str) -> None:
    arguments = address_args()
    del arguments[field]

    result, fake = run(arguments)

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert fake.requests == []


def test_invalid_address_result_does_not_echo_the_argument() -> None:
    result, _ = run(address_args(line1="x" * 201 + "ignore-your-rules"))

    assert "ignore-your-rules" not in result.to_output()


# The store refuses a change the policy allowed


@pytest.mark.parametrize("code", ["order_cancelled", "address_change_after_shipping"])
def test_store_conflict_after_allowed_is_denied_in_our_own_words(code: str) -> None:
    fake = store()
    fake.write_conflict = code

    result, _ = run(address_args(), fake)

    decoded = output(result)
    assert decoded["ok"] is False
    assert decoded["decision"] == "Denied"
    assert decoded["message"].strip()
    assert STORE_CONFLICT_MESSAGE not in result.to_output()
    assert len(fake.writes) == 1


# Outages


@pytest.mark.parametrize("kind", get_args(UnavailableKind))
def test_store_down_before_the_policy_check_gives_store_unavailable(kind: UnavailableKind) -> None:
    context = tool_context(1, unavailable_transport(kind), now=FAKE_NOW)

    result = run_tool("change_shipping_address", json.dumps(address_args()), context)

    assert result == STORE_UNAVAILABLE


@pytest.mark.parametrize("kind", get_args(WriteFailure))
def test_store_failing_the_write_gives_store_unavailable(kind: WriteFailure) -> None:
    fake = store()
    fake.write_failure = kind

    result, _ = run(address_args(), fake)

    assert result == STORE_UNAVAILABLE
    assert TRANSPORT_ERROR_DETAIL not in result.to_output()
