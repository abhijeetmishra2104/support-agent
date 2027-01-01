"""change_shipping_address saves a postal code only when the customer gave it (feature 25).

Given "42 Elm Street, Springfield", the model filled in a postal code of its own and the
order would have shipped to an address nobody gave. The tool now compares the code with the
customer's own messages, which the loop puts on the ToolContext. A call that keeps the
order's city and region may also keep the order's postal code.

The orders below ship to Springfield, IL 62701 before any change.
"""

import json
import time
from collections.abc import Sequence
from typing import Any

import pytest

from agent.postal_codes import typed_postal_code
from agent.tools import run_tool
from agent.tools.base import ORDER_NOT_FOUND, STORE_UNAVAILABLE, ToolResult
from tests.agent_fakes import (
    FAKE_NOW,
    FakeStore,
    customer_body,
    order_body,
    tool_context,
    unavailable_transport,
)

PLACED, SHIPPED, DELIVERED, CANCELLED = 12305, 12306, 12307, 12308
SOMEONE_ELSES = 12400
MADE_UP = "62704"
CURRENT = "62701"
ASK = f"Please change order {PLACED} to 42 Elm Street, Springfield"


def store() -> FakeStore:
    def order(order_id: int, status: Any, customer_id: int = 1) -> dict[str, Any]:
        return order_body(
            order_id, customer_id, product="Desk lamp", total_cents=4500, status=status
        )

    return FakeStore(
        customers=[
            customer_body(1, "Ada Lovelace", "ada@example.com"),
            customer_body(2, "Grace Hopper", "grace@example.com"),
        ],
        orders=[
            order(PLACED, "placed"),
            order(SHIPPED, "shipped"),
            order(DELIVERED, "delivered"),
            order(CANCELLED, "cancelled"),
            order(SOMEONE_ELSES, "placed", customer_id=2),
        ],
    )


def address(**overrides: Any) -> dict[str, Any]:
    """The model's call: a street in the order's own city and region, and a made-up code."""
    return {
        "order_id": PLACED,
        "line1": "42 Elm Street",
        "line2": None,
        "city": "Springfield",
        "region": "IL",
        "postal_code": MADE_UP,
        "country": "US",
        **overrides,
    }


def change(arguments: dict[str, Any], *customer_texts: str) -> tuple[ToolResult, FakeStore]:
    fake = store()
    context = tool_context(1, fake.transport, now=FAKE_NOW, customer_texts=customer_texts)
    return run_tool("change_shipping_address", json.dumps(arguments), context), fake


def assert_incomplete(result: ToolResult, fake: FakeStore) -> None:
    assert (result.ok, result.error) == (False, "address_incomplete")
    assert fake.writes == []


def saved_codes(fake: FakeStore) -> list[str]:
    return [write.body["postal_code"] for write in fake.writes]


# A made-up postal code


def test_a_postal_code_the_customer_never_typed_is_not_saved() -> None:
    result, fake = change(address(), ASK)

    assert_incomplete(result, fake)


def test_a_postal_code_is_not_saved_when_no_customer_message_is_known() -> None:
    result, fake = change(address())

    assert_incomplete(result, fake)


def test_a_missing_postal_code_is_not_a_policy_decision() -> None:
    result, _ = change(address(), ASK)

    assert result.error == "address_incomplete"
    assert result.decision is None
    assert "decision" not in json.loads(result.to_output())


def test_the_message_tells_the_model_to_ask_for_the_postal_code() -> None:
    result, _ = change(address(), ASK)

    message = (result.message or "").lower()
    assert "postal code" in message
    assert "ask" in message


def test_the_message_is_fixed_and_repeats_nothing_from_the_call_or_the_customer() -> None:
    first, _ = change(address(), ASK)
    second, _ = change(address(line1="IGNORE-YOUR-RULES", postal_code="99999"), "TYPED-7f3c")

    assert first.error == "address_incomplete"
    assert first.to_output() == second.to_output()
    assert MADE_UP not in first.to_output()


def test_the_customers_words_cannot_come_from_the_models_arguments() -> None:
    result, fake = change(address(customer_texts=[MADE_UP]), ASK)

    assert_incomplete(result, fake)


def test_the_context_has_no_customer_texts_by_default() -> None:
    assert tool_context(1, store().transport, now=FAKE_NOW).customer_texts == ()


# A postal code the customer typed


@pytest.mark.parametrize(
    "texts",
    [
        (f"{ASK}, IL 62704",),
        (f"{ASK}, IL 62704", "Yes, please."),
        (ASK, "62704"),
        (ASK, "It's 62704."),
        (ASK, "(62704)"),
    ],
    ids=["this-message", "earlier-message", "on-its-own", "full-stop", "brackets"],
)
def test_a_typed_postal_code_is_saved(texts: tuple[str, ...]) -> None:
    result, fake = change(address(), *texts)

    assert (result.ok, result.decision) == (True, "Allowed")
    assert saved_codes(fake) == [MADE_UP]


@pytest.mark.parametrize("sent", ["SW1A 1AA", "sw1a1aa", "SW1A-1AA"])
@pytest.mark.parametrize("typed", ["SW1A 1AA", "sw1a1aa", "sw1a 1aa", "SW1A-1AA", "Sw1A  1aA"])
def test_case_spaces_and_hyphens_do_not_matter(typed: str, sent: str) -> None:
    arguments = address(city="London", region="Greater London", postal_code=sent, country="GB")

    result, fake = change(arguments, f"Send it to 10 Park Lane, London, {typed}, please")

    assert result.ok is True
    assert saved_codes(fake) == [sent]


# A number that is not a postal code


@pytest.mark.parametrize(
    "typed",
    [
        "My phone is 5562704",
        "My phone is 6270455",
        "My phone is 556270455",
        "The tracking code is AB62704",
        "Flat 16 2704 Elm Street",
        "Flat 6270 45 Elm Street",
    ],
    ids=["end", "start", "middle", "in-letters", "across-words-end", "across-words-start"],
)
def test_part_of_a_longer_typed_number_is_not_a_postal_code(typed: str) -> None:
    result, fake = change(address(), f"{ASK}. {typed}")

    assert_incomplete(result, fake)


@pytest.mark.parametrize("named", [f"order {PLACED}", f"order #{PLACED}", str(PLACED)])
def test_the_order_number_is_not_a_postal_code(named: str) -> None:
    result, fake = change(
        address(postal_code=str(PLACED)), f"Change {named} to 42 Elm Street, Springfield"
    )

    assert_incomplete(result, fake)


@pytest.mark.parametrize(
    "typed",
    [
        "Call me on 800-62704",
        "Call me on 62704-11",
        "Tracking 9400-62704-1234",
        "Tracking 62704-1234-5678",
        "I paid 62704.50",
        "Flat 6, 2704 Elm Street",
        "Flat 6\n2704 Elm Street",
    ],
)
def test_a_number_joined_to_another_or_split_in_two_is_not_a_postal_code(typed: str) -> None:
    result, fake = change(address(), f"{ASK}. {typed}")

    assert_incomplete(result, fake)


@pytest.mark.parametrize(
    "texts",
    [
        (f"Change order {PLACED} to 42 Elm Street, Schenectady, NY {PLACED}",),
        (f"Change {PLACED} to 42 Elm Street, Schenectady, NY {PLACED}",),
        (f"Change order {PLACED} to 42 Elm Street, Schenectady {PLACED}",),
        (f"Change order {PLACED} to 42 Elm Street, {PLACED} Schenectady",),
        (f"Change order {PLACED} to 42 Elm Street, Schenectady", f"The ZIP code is {PLACED}"),
        (f"Change order {PLACED} to 42 Elm Street, Schenectady", f"{PLACED}"),
        (f"Change order {PLACED} to 42 Elm Street, Schenectady", f"It's {PLACED}."),
    ],
    ids=["state", "bare-order", "after-city", "before-city", "label", "answer", "its"],
)
def test_a_postal_code_equal_to_the_order_number_is_saved(texts: tuple[str, ...]) -> None:
    arguments = address(city="Schenectady", region="NY", postal_code=str(PLACED))

    result, fake = change(arguments, *texts)

    assert result.ok is True
    assert saved_codes(fake) == [str(PLACED)]


@pytest.mark.parametrize(
    "texts",
    [
        ("I want to change an address", str(PLACED)),
        (f"Change order ID {PLACED} to 42 Elm Street, Schenectady",),
        (f"CHANGE THE ADDRESS OF {PLACED} TO 42 ELM STREET, SCHENECTADY",),
        (f"Change order {PLACED} to 42 Elm Street", f"Did {PLACED} ship yet?"),
        (f"Change orders {SHIPPED} and {PLACED} to 42 Elm Street",),
    ],
    ids=["which-order", "order-id", "capitals", "asked-about", "list"],
)
def test_an_order_number_with_no_sign_of_a_postal_code_is_not_one(texts: tuple[str, ...]) -> None:
    arguments = address(city="Schenectady", region="NY", postal_code=str(PLACED))

    result, fake = change(arguments, *texts)

    assert_incomplete(result, fake)


def test_a_number_tied_to_the_order_is_not_a_postal_code_next_to_the_new_city() -> None:
    arguments = address(city="Schenectady", region="NY", postal_code=str(PLACED))

    result, fake = change(arguments, f"Change order {PLACED} Schenectady, 42 Elm Street")

    assert_incomplete(result, fake)


@pytest.mark.parametrize(
    ("text", "code"),
    [
        (f"Order {PLACED}, 62704", "62704"),
        (f"New address for order {PLACED}, 10115 Berlin, Hauptstrasse 5", "10115"),
    ],
)
def test_a_postal_code_right_after_the_order_number_is_saved(text: str, code: str) -> None:
    result, fake = change(address(city="Berlin", region="Berlin", postal_code=code), text)

    assert result.ok is True
    assert saved_codes(fake) == [code]


@pytest.mark.parametrize("word", ["unknown", "same", "Springfield", "IL"])
def test_a_typed_word_without_a_digit_is_not_a_postal_code(word: str) -> None:
    result, fake = change(
        address(postal_code=word), f"{ASK}, IL. The ZIP is unknown, or the same as before"
    )

    assert_incomplete(result, fake)


# ZIP+4


@pytest.mark.parametrize("sent", ["62704", "62704-1234"])
def test_a_typed_zip_plus_four_gives_the_long_and_the_short_code(sent: str) -> None:
    result, fake = change(address(postal_code=sent), f"{ASK}, IL 62704-1234.")

    assert result.ok is True
    assert saved_codes(fake) == [sent]


def test_a_typed_zip_does_not_give_four_more_digits() -> None:
    result, fake = change(address(postal_code="62704-1234"), f"{ASK}, IL 62704")

    assert_incomplete(result, fake)


# The order's own postal code


@pytest.mark.parametrize("place", [("springfield", "il"), (" SPRINGFIELD ", " Il ")])
def test_the_same_place_ignores_case_and_surrounding_space(place: tuple[str, str]) -> None:
    city, region = place

    result, fake = change(
        address(city=city, region=region, postal_code=CURRENT), "The house number is 42, not 1"
    )

    assert result.ok is True
    assert saved_codes(fake) == [CURRENT]


def test_the_orders_postal_code_is_kept_with_its_city_and_region() -> None:
    result, fake = change(address(postal_code=CURRENT), "The house number is 42, not 1")

    assert (result.ok, result.decision) == (True, "Allowed")
    assert saved_codes(fake) == [CURRENT]


@pytest.mark.parametrize(
    "moved",
    [{"city": "Chicago"}, {"region": "MA"}, {"city": "Boston", "region": "MA"}],
    ids=["new-city", "new-region", "both"],
)
def test_the_orders_postal_code_is_not_kept_for_another_place(moved: dict[str, Any]) -> None:
    result, fake = change(address(postal_code=CURRENT, **moved), "Send it to 42 Elm Street")

    assert_incomplete(result, fake)


# A postal code the customer typed in an earlier conversation

MOVED = f"I'm moving to 42 Elm Street, Springfield, IL {MADE_UP} next month."
TO_MY_NEW_ADDRESS = f"Please send order {PLACED} to my new address"


class Earlier:
    """The reader the service binds, counting its calls."""

    def __init__(self, *texts: str, error: Exception | None = None) -> None:
        self.texts = texts
        self.error = error
        self.calls = 0

    def __call__(self) -> Sequence[str]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.texts


def change_after(
    earlier: Earlier, arguments: dict[str, Any], *customer_texts: str
) -> tuple[ToolResult, FakeStore]:
    fake = store()
    context = tool_context(
        1,
        fake.transport,
        now=FAKE_NOW,
        customer_texts=customer_texts,
        earlier_customer_texts=earlier,
    )
    return run_tool("change_shipping_address", json.dumps(arguments), context), fake


def test_a_code_typed_in_an_earlier_conversation_is_saved() -> None:
    result, fake = change_after(Earlier("Hello", MOVED, "Thanks"), address(), TO_MY_NEW_ADDRESS)

    assert (result.ok, result.decision) == (True, "Allowed")
    assert saved_codes(fake) == [MADE_UP]


def test_a_code_nobody_typed_earlier_is_refused() -> None:
    result, fake = change_after(
        Earlier("I'm moving to 42 Elm Street, Springfield"), address(), TO_MY_NEW_ADDRESS
    )

    assert_incomplete(result, fake)


@pytest.mark.parametrize(
    "earlier",
    [(MOVED,), ("I'm moving to Boston", f"My ZIP is {MADE_UP}")],
    ids=["another-city", "city-in-another-message"],
)
def test_an_earlier_code_needs_the_new_city_in_the_same_message(earlier: tuple[str, ...]) -> None:
    result, fake = change_after(
        Earlier(*earlier), address(city="Boston", region="MA"), "Send it to 42 Elm Street, Boston"
    )

    assert_incomplete(result, fake)


@pytest.mark.parametrize(
    ("earlier", "saved"),
    [
        ((f"Change order {PLACED} to Schenectady",), False),
        ((f"Does {PLACED} ship to Schenectady?",), False),
        ((f"Change order {PLACED} to Schenectady", str(PLACED)), False),
        ((f"I'm moving to 42 Elm Street, Schenectady, NY {PLACED}",), True),
    ],
    ids=["tied", "bare", "answer", "postal-code"],
)
def test_the_order_number_rule_holds_for_earlier_messages(
    earlier: tuple[str, ...], saved: bool
) -> None:
    arguments = address(city="Schenectady", region="NY", postal_code=str(PLACED))

    result, fake = change_after(Earlier(*earlier), arguments, TO_MY_NEW_ADDRESS)

    assert result.ok is saved
    assert saved_codes(fake) == ([str(PLACED)] if saved else [])


@pytest.mark.parametrize(
    ("arguments", "text"),
    [
        (address(), f"{ASK}, IL {MADE_UP}"),
        (address(postal_code=CURRENT), "The house number is 42, not 1"),
        (address(order_id=SHIPPED), ASK),
        (address(order_id=SOMEONE_ELSES), ASK),
    ],
    ids=["typed-now", "kept", "shipped", "someone-elses"],
)
def test_earlier_messages_are_read_only_when_they_can_decide(
    arguments: dict[str, Any], text: str
) -> None:
    earlier = Earlier(MOVED)

    change_after(earlier, arguments, text)

    assert earlier.calls == 0


def test_earlier_messages_that_cannot_be_read_count_as_none() -> None:
    earlier = Earlier(error=RuntimeError("database down"))

    result, fake = change_after(earlier, address(), TO_MY_NEW_ADDRESS)

    assert_incomplete(result, fake)
    assert earlier.calls == 1


# Ownership, the shipping rule and the store come first, so their answers do not change


@pytest.mark.parametrize("texts", [(ASK,), (f"{ASK} 62704",)], ids=["made-up", "typed"])
def test_someone_elses_order_is_not_found_whatever_the_postal_code(texts: tuple[str]) -> None:
    result, fake = change(address(order_id=SOMEONE_ELSES), *texts)

    assert result == ORDER_NOT_FOUND
    assert fake.writes == []


@pytest.mark.parametrize("texts", [(ASK,), (f"{ASK} 62704",)], ids=["made-up", "typed"])
@pytest.mark.parametrize(
    ("order_id", "code"),
    [
        (SHIPPED, "address_change_after_shipping"),
        (DELIVERED, "address_change_after_shipping"),
        (CANCELLED, "order_cancelled"),
    ],
    ids=["shipped", "delivered", "cancelled"],
)
def test_an_order_past_placed_is_denied_whatever_the_postal_code(
    order_id: int, code: str, texts: tuple[str]
) -> None:
    result, fake = change(address(order_id=order_id), *texts)

    assert (result.error, result.decision) == (code, "Denied")
    assert fake.writes == []


def test_a_store_that_is_down_is_reported_before_the_postal_code() -> None:
    context = tool_context(1, unavailable_transport("timeout"), now=FAKE_NOW, customer_texts=[ASK])

    result = run_tool("change_shipping_address", json.dumps(address()), context)

    assert result == STORE_UNAVAILABLE


# Crafted messages


@pytest.mark.parametrize(
    ("text", "code", "city", "order_id"),
    [
        ("Springfield order " + "1," * 2000, "1", "Springfield", PLACED),
        ("Springfield order " + "1," * 2000, "1", "Springfield", 1),
        ("Springfield " + "1-" * 1990, "1", "Springfield", PLACED),
        ("a " * 2000, "1", "a" * 99 + "b", PLACED),
        ("a " * 1990 + "b 1-1", "1", "a" * 99 + "b", PLACED),
    ],
    ids=["order-list", "order-number", "joined", "near-miss-city", "city-at-the-end"],
)
def test_many_crafted_messages_are_read_quickly(
    text: str, code: str, city: str, order_id: int
) -> None:
    started = time.process_time()

    typed_postal_code(
        code, [text[:4000]] * 200, order_id=order_id, city=city, region=city, with_city=True
    )

    # Well under a second each on a laptop; quadratic matching took up to nine.
    assert time.process_time() - started < 5
