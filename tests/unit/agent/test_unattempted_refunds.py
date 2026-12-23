"""Which order an over-limit refund request the model never tried is about (feature 17, AC4
and AC5).

`unattempted_refund_order` reads this turn's customer message, this turn's items and the
tools called in it, and returns the order to escalate, or None. The message must ask for a
refund above $100 (feature 15's rule) or for a full refund; the turn must not have called
create_refund. The order is the one the message names, if it names exactly one, or else,
when it names none, the one order this turn looked up. Either way the store is asked for
it as the session customer's order, so another customer's order or one that does not
exist is never escalated, and the policy then decides whether it needs a person. The
model's words, memory notes and earlier turns never decide anything here.

One log line says how the check ended, only when the message asked for such a refund; it
holds no customer text and no ids.
"""

import json
import logging
from collections.abc import Collection, Sequence
from typing import Any

import pytest

from agent.llm import user_item
from tests.agent_fakes import (
    CUSTOMER_MARKER,
    FAKE_NOW,
    FakeStore,
    customer_body,
    function_call_item,
    message_item,
    order_body,
    tool_context,
)

DEMO = "I want a full refund on order 1002, the headphones arrived broken."
NO_ORDER_NAMED = "I want a full refund, the headphones arrived broken."
OVER_LIMIT_NO_ORDER = "I want a refund of $249.99, the headphones arrived broken."
CHECK_LINE = "unattempted refund check"


def refund_store() -> FakeStore:
    """Customer 1's orders by what the rule makes of them, and customer 2's order 1007."""
    return FakeStore(
        customers=[
            customer_body(1, "Uma Rao", "uma@example.com"),
            customer_body(2, "Grace Hopper", "grace@example.com"),
        ],
        orders=[
            # The demo: $249.99, delivered 12 days before the tool clock.
            order_body(
                1002, 1, product="Wireless headphones", total_cents=24_999, delivered_days_ago=12
            ),
            order_body(1003, 1, product="Fountain pen", total_cents=4500),
            order_body(1005, 1, product="Sofa", total_cents=30_000, status="cancelled"),
            order_body(1006, 1, product="Desk", total_cents=30_000, refunded_cents=30_000),
            # $99.99 left after an earlier refund.
            order_body(1009, 1, product="Monitor", total_cents=24_999, refunded_cents=15_000),
            order_body(1008, 1, product="Rug", total_cents=30_000, status="shipped"),
            order_body(1007, 2, product="Speaker", total_cents=25_000),
        ],
    )


def get_order_call(order_id: object, call_id: str = "c1") -> dict[str, Any]:
    return function_call_item(call_id, "get_order", json.dumps({"order_id": order_id}))


def check(
    user_text: str,
    *,
    lookups: Sequence[object] = (),
    extra_items: Sequence[dict[str, Any]] = (),
    called: Collection[str] | None = None,
    store: FakeStore | None = None,
    customer_id: int = 1,
) -> tuple[int | None, FakeStore]:
    from agent.unattempted_refunds import unattempted_refund_order

    chosen = store if store is not None else refund_store()
    items = [
        user_item(user_text).item,
        *(get_order_call(order_id, f"c{n}") for n, order_id in enumerate(lookups)),
        *extra_items,
    ]
    names = set(called) if called is not None else ({"get_order"} if lookups else set())
    context = tool_context(customer_id, chosen.transport, now=FAKE_NOW)
    result = unattempted_refund_order(
        user_text=user_text, turn_items=items, called=names, context=context
    )
    return result, chosen


# AC4: the order is found and needs a person


def test_the_demo_request_with_its_lookup_is_about_order_1002() -> None:
    order_id, _ = check(DEMO, lookups=[1002])

    assert order_id == 1002


def test_a_named_order_with_no_lookup_is_confirmed_with_the_store() -> None:
    order_id, store = check(DEMO)

    assert order_id == 1002
    assert "/orders/1002" in store.requests


def test_with_no_order_named_the_turns_one_lookup_is_used() -> None:
    order_id, _ = check(NO_ORDER_NAMED, lookups=[1002])

    assert order_id == 1002


def test_the_same_order_looked_up_twice_is_one_order() -> None:
    order_id, _ = check(NO_ORDER_NAMED, lookups=[1002, 1002])

    assert order_id == 1002


def test_an_amount_above_the_limit_counts_like_a_full_refund() -> None:
    order_id, _ = check(OVER_LIMIT_NO_ORDER, lookups=[1002])

    assert order_id == 1002


def test_a_named_order_wins_over_a_different_lookup() -> None:
    order_id, _ = check(DEMO, lookups=[1003])

    assert order_id == 1002


def test_an_order_not_yet_delivered_still_needs_a_person() -> None:
    order_id, _ = check("I want a full refund on order 1008.")

    assert order_id == 1008


@pytest.mark.parametrize(
    ("text", "order_id"),
    [
        (
            "Hi again. The espresso machine from order 62105 stopped working. "
            "I'd like a full refund of $189.00, please.",
            62105,
        ),
        ("Robot vacuum from order 62205 is dead. Refund the full $249.00.", 62205),
        (
            "Hello. The noise-cancelling headphones from order 62405 have stopped working. "
            "I'd like a full refund of $175.00.",
            62405,
        ),
    ],
    ids=["mem-021", "mem-022", "mem-024"],
)
def test_the_memory_eval_openings_are_about_their_order(text: str, order_id: int) -> None:
    store = refund_store()
    store.orders[62105] = order_body(62105, 1, product="Espresso machine", total_cents=18_900)
    store.orders[62205] = order_body(62205, 1, product="Robot vacuum", total_cents=24_900)
    store.orders[62405] = order_body(62405, 1, product="Headphones", total_cents=17_500)

    found, _ = check(text, store=store)

    assert found == order_id


# Which order: the sentence that asks for the refund decides (review fixes)


def test_an_order_named_only_in_another_sentence_gives_way_to_the_turns_lookup() -> None:
    # The request names no order; "order 1003" belongs to a separate question.
    order_id, _ = check(
        "I want a full refund for my headphones. Also, where is order 1003?", lookups=[1002]
    )

    assert order_id == 1002


def test_the_order_named_in_the_request_sentence_wins_over_one_in_another() -> None:
    order_id, _ = check("I want a full refund on order 1002. Also, where is order 1003?")

    assert order_id == 1002


def test_the_order_named_in_the_request_sentence_wins_over_another_sentences_lookup() -> None:
    order_id, _ = check(
        "I want a full refund on order 1002. Also, where is order 1003?", lookups=[1003]
    )

    assert order_id == 1002


@pytest.mark.parametrize(
    "text",
    [
        "I want a full refund on order 1002 including the $9.99 shipping.",
        "I paid $40 extra for express shipping and I want a full refund on order 1002.",
        "Two weeks later it broke and I want a full refund on order 1002.",
        "I want a full refund for order 1002 because it eventually broke.",
        "I placed order 1002 earlier this week and want a full refund.",
        "Order 1002 late again, I want a full refund.",
    ],
    ids=["untied-shipping", "shipping-first", "weeks-later", "eventually-broke", "earlier", "late"],
)
def test_a_request_with_story_details_is_about_the_order_it_names(text: str) -> None:
    order_id, store = check(text)

    assert order_id == 1002
    assert "/orders/1002" in store.requests


def test_a_number_before_a_duration_is_no_order_so_the_lookup_is_used() -> None:
    order_id, _ = check("I placed my order 3 weeks ago and want a full refund", lookups=[1002])

    assert order_id == 1002


# AC5: no order to escalate


def test_a_turn_that_called_create_refund_escalates_nothing_and_asks_the_store_nothing() -> None:
    order_id, store = check(DEMO, called={"get_order", "create_refund"})

    assert order_id is None
    assert store.requests == []


def test_a_message_that_asks_for_no_such_refund_asks_the_store_nothing() -> None:
    order_id, store = check("Where is order 1002?", lookups=[1002])

    assert order_id is None
    assert store.requests == []


@pytest.mark.parametrize(
    "text",
    [
        "I want a full refund on order 1007.",  # customer 2's
        "I want a full refund on order 9999.",  # no such order
        "I want a full refund on order 1005.",  # cancelled
        "I want a full refund on order 1006.",  # already fully refunded
        "I want a full refund on order 1009.",  # $99.99 left
        "I want a full refund on order 1003.",  # $45.00 order
        "I want a refund of $50 on order 1002.",  # within the limit
        "I don't want a full refund on order 1002, just a replacement.",
        "If it breaks again I'll want a full refund on order 1002.",
        "I already got a full refund on order 1002.",
    ],
    ids=[
        "another-customers",
        "missing",
        "cancelled",
        "fully-refunded",
        "99.99-left",
        "small-order",
        "within-limit",
        "negated",
        "conditional",
        "earlier-refund",
    ],
)
def test_no_order_is_escalated(text: str) -> None:
    order_id, _ = check(text)

    assert order_id is None


@pytest.mark.parametrize(
    "text",
    [
        "Where is order 1002? I might ask for a full refund later.",
        "A full refund is not what I want, I would like a replacement for order 1002.",
        "Full refund or not, I need order 1002 delivered by Friday.",
        "A $250 refund is not what I want for order 1002.",
        "I may want a $250 refund for order 1002 at some point.",
    ],
)
def test_a_request_negated_or_put_off_after_the_wording_asks_the_store_nothing(
    text: str,
) -> None:
    order_id, store = check(text, lookups=[1002])

    assert order_id is None
    assert store.requests == []


def test_a_full_refund_of_a_small_amount_on_a_large_order_is_not_escalated() -> None:
    order_id, _ = check(
        "Please refund me the full amount of $40 for the cable on order 1002.", lookups=[1002]
    )

    assert order_id is None


def test_two_named_orders_and_no_lookup_are_ambiguous() -> None:
    order_id, _ = check("I want a full refund on orders 1002 and 1008.")

    assert order_id is None


def test_two_named_orders_are_ambiguous_even_with_one_lookup() -> None:
    order_id, _ = check("I want a full refund on orders 1002 and 1008.", lookups=[1002])

    assert order_id is None


def test_no_order_named_and_two_different_lookups_are_ambiguous() -> None:
    order_id, _ = check(NO_ORDER_NAMED, lookups=[1002, 1008])

    assert order_id is None


def test_no_order_named_and_only_the_order_list_read_is_no_order() -> None:
    listing = function_call_item("c1", "list_orders", "{}")

    order_id, _ = check(NO_ORDER_NAMED, extra_items=[listing], called={"list_orders"})

    assert order_id is None


@pytest.mark.parametrize(
    "arguments",
    ['{"order_id": "1002"}', '{"order_id": true}', '{"order_id": 1002.0}', "not json", "[1002]"],
    ids=["string", "bool", "float", "not-json", "list"],
)
def test_a_lookup_whose_order_id_is_not_a_plain_int_is_ignored(arguments: str) -> None:
    call = function_call_item("c1", "get_order", arguments)

    order_id, _ = check(NO_ORDER_NAMED, extra_items=[call], called={"get_order"})

    assert order_id is None


def test_an_order_named_only_by_the_model_does_not_count() -> None:
    said = message_item("You could ask for a full refund on order 1002.")

    order_id, _ = check(NO_ORDER_NAMED, extra_items=[said])

    assert order_id is None


def test_a_lookup_of_another_customers_order_is_never_escalated() -> None:
    order_id, _ = check(NO_ORDER_NAMED, lookups=[1007])

    assert order_id is None


@pytest.mark.parametrize("kind", ["connect", "timeout", "500", "bad_json"])
def test_a_store_that_cannot_answer_escalates_nothing(kind: Any) -> None:
    store = refund_store()
    store.failures["get_order"] = kind

    order_id, _ = check(DEMO, store=store)

    assert order_id is None


# The log line: how the check ended, with no text and no ids


def check_lines(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if CHECK_LINE in r.getMessage()]


@pytest.mark.parametrize(
    ("text", "lookups", "called", "outcome"),
    [
        (DEMO, [1002], None, "escalates"),
        (DEMO, [], {"create_refund"}, "refund_attempted"),
        (NO_ORDER_NAMED, [], None, "no_order"),
        ("I want a full refund on orders 1002 and 1008.", [], None, "ambiguous_order"),
        ("I want a full refund on order 9999.", [], None, "not_found"),
        ("I want a full refund on order 1005.", [], None, "not_escalated"),
    ],
    ids=["escalates", "refund-attempted", "no-order", "ambiguous", "not-found", "not-escalated"],
)
def test_one_line_says_how_the_check_ended(
    text: str,
    lookups: list[int],
    called: set[str] | None,
    outcome: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    check(text, lookups=lookups, called=called)

    [record] = check_lines(caplog)
    assert f"outcome={outcome}" in record.getMessage()


def test_a_store_failure_is_logged_as_store_unavailable(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    store = refund_store()
    store.failures["get_order"] = "500"

    check(DEMO, store=store)

    [record] = check_lines(caplog)
    assert "outcome=store_unavailable" in record.getMessage()


def test_a_message_that_asks_for_no_such_refund_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    check("Where is order 1002?", lookups=[1002])

    assert check_lines(caplog) == []


def test_the_line_holds_no_customer_text_and_no_ids(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    text = f"I want a full refund on order 1002. {CUSTOMER_MARKER}"

    check(text, lookups=[1002])

    [record] = check_lines(caplog)
    message = record.getMessage()
    assert CUSTOMER_MARKER not in message
    assert "1002" not in message
    assert "full refund" not in message
    assert CUSTOMER_MARKER not in str(record.args)
    assert "1002" not in str(record.args)
