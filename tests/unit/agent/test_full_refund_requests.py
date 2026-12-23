"""Two more facts read from the customer's own words (feature 17, AC4 and AC5).

`asks_for_full_refund` says whether a message asks for the whole of an order back, in words
that name no amount ("I want a full refund on order 1002"). `named_order_ids` lists the
order numbers a message names, in order of appearance, but only numbers tied to the word
"order": an amount, a date or a bare number is never an order.

Like feature 15's detectors they are a fixed phrase list, tested case by case, and they only
ever make the loop open a ticket: a false positive costs at most a ticket. A request counts
only when it is not negated in its clause, not under a condition earlier in the sentence,
not a description of a refund already made, and, in a question, only when it asks for
something ("Could I get a full refund?"), not whether something exists ("Do you offer full
refunds?").
"""

import time

import pytest


def asks_for_full_refund(text: str) -> bool:
    from agent.customer_requests import asks_for_full_refund as detect

    return detect(text)


def named_order_ids(text: str) -> list[int]:
    from agent.customer_requests import named_order_ids as find

    return find(text)


# asks_for_full_refund

FULL_REFUND_REQUESTS = [
    "I want a full refund on order 1002, the headphones arrived broken.",
    "I'd like a full refund.",
    "Please give me a full refund.",
    "Full refund, please.",
    "I want a full refund for the broken lamp.",
    "I need a full refund on this order.",
    "Could I get a full refund?",
    "Can I have a full refund for order 1002?",
    "I WANT A FULL REFUND.",
    "I\u2019d like a full refund on order 1002.",
    "My order arrived broken. I want a full refund.",
    "Please refund the order in full.",
    "Can you refund me in full?",
    "Please fully refund order 1002.",
    "I want my order fully refunded.",
    "Refund me the full amount.",
    "Refund the whole price, please.",
    "Refund my entire order.",
    "Please refund me the total cost.",
    "Hi again. The espresso machine from order 62105 stopped working. "
    "I'd like a full refund of $189.00, please.",
    "Hello. The noise-cancelling headphones from order 62405 have stopped working. "
    "I'd like a full refund of $175.00.",
]


@pytest.mark.parametrize("text", FULL_REFUND_REQUESTS)
def test_a_request_for_a_full_refund_counts(text: str) -> None:
    assert asks_for_full_refund(text) is True


NOT_FULL_REFUND_REQUESTS = [
    "I don't want a full refund, just a replacement.",
    "I don\u2019t want a full refund.",
    "I'm not asking for a full refund.",
    "I never asked for a full refund.",
    "Please don't fully refund it, I want a replacement.",
    "If it breaks again I'll want a full refund.",
    "Once it arrives, I'll decide whether I want a full refund.",
    "Do you offer full refunds?",
    "Full refunds take too long.",
    "Is a full refund possible?",
    "Would a full refund be possible?",
    "What is your full refund policy?",
    "The full refund window is 30 days.",
    "Is there a full refund limit?",
    "I already got a full refund.",
    "I was given a full refund last month.",
    "I received a full refund for order 1001.",
    "I had a full refund on my last order.",
    "I'd like a partial refund.",
    "Please refund the shipping fee.",
    "The full price was $249.99.",
    "Where is order 1003?",
    "",
]


@pytest.mark.parametrize("text", NOT_FULL_REFUND_REQUESTS)
def test_a_message_that_does_not_ask_for_a_full_refund_does_not_count(text: str) -> None:
    assert asks_for_full_refund(text) is False


def test_one_clear_sentence_is_enough_among_others() -> None:
    text = "The lamp came on Monday. It flickers. I want a full refund. Thanks."

    assert asks_for_full_refund(text) is True


def test_a_negation_in_another_sentence_does_not_cancel_the_request() -> None:
    text = "I don't want a replacement. I want a full refund."

    assert asks_for_full_refund(text) is True


def test_a_long_message_without_the_wording_is_read_quickly() -> None:
    # The wording "refund ... in full" spans words: a long run of "refund" with no "in full"
    # must stay linear. The bound is far above a linear reading and far below a quadratic
    # one at this length.
    text = "refund " * 4000 + "in fulx"

    fastest = min(_seconds(asks_for_full_refund, text) for _ in range(3))

    assert fastest < 0.2
    assert asks_for_full_refund(text) is False


# named_order_ids

NAMED_ORDERS: dict[str, tuple[str, list[int]]] = {
    "demo": ("I want a full refund on order 1002, the headphones arrived broken.", [1002]),
    "capital": ("Order 1002 never came.", [1002]),
    "upper-case": ("ORDER 1002 NEVER CAME.", [1002]),
    "hash": ("What about order #1002?", [1002]),
    "number": ("It is order number 1002.", [1002]),
    "no": ("It is order no. 1002.", [1002]),
    "end-of-sentence": ("Please check order 1002.", [1002]),
    "list-and": ("Refund orders 1002 and 1003.", [1002, 1003]),
    "list-commas": ("Check orders 1002, 1003 and 1004.", [1002, 1003, 1004]),
    "two-mentions": ("Order 1003 is late and so is order 1002.", [1003, 1002]),
    "repeated": ("Order 1002 is broken. Yes, order 1002.", [1002]),
    "one-digit": ("It was order 1.", [1]),
    "nine-digits": ("It was order 123456789.", [123456789]),
    "amount-and-order": ("Refund $189.00 on order 62105.", [62105]),
    "mem-024": (
        "Hello. The noise-cancelling headphones from order 62405 have stopped working. "
        "I'd like a full refund of $175.00.",
        [62405],
    ),
}


@pytest.mark.parametrize(("text", "expected"), NAMED_ORDERS.values(), ids=NAMED_ORDERS.keys())
def test_order_numbers_tied_to_the_word_order_are_found(text: str, expected: list[int]) -> None:
    assert named_order_ids(text) == expected


NO_ORDERS: dict[str, str] = {
    "amount": "I paid $189.00.",
    "amount-after-order": "My order was $250.",
    "bare-number": "It is 1002.",
    "date": "It arrived on 2026-12-11.",
    "quantity": "I ordered 3 lamps.",
    "ten-digits": "It was order 1234567890.",
    "many-digits": "It was order 12345678901234567890.",
    "zero": "It was order 0.",
    "zeros": "It was order 0000.",
    "word-only": "Where is my order?",
    "empty": "",
}


@pytest.mark.parametrize("text", NO_ORDERS.values(), ids=NO_ORDERS.keys())
def test_numbers_that_are_not_order_numbers_are_not_found(text: str) -> None:
    assert named_order_ids(text) == []


def test_part_of_a_longer_number_is_never_an_order() -> None:
    # A number too long to be an id is no order at all, not its first nine digits.
    assert named_order_ids("order 1002003004005") == []


def test_the_order_ids_are_whole_numbers() -> None:
    ids = named_order_ids("Refund orders 1002 and 1003.")

    assert all(type(order_id) is int for order_id in ids)


def test_many_order_words_are_read_quickly() -> None:
    text = "order " * 5000 + "order 1002"

    fastest = min(_seconds(named_order_ids, text) for _ in range(3))

    assert fastest < 0.2
    assert named_order_ids(text) == [1002]


def _seconds(read: object, text: str) -> float:
    assert callable(read)
    start = time.perf_counter()
    read(text)
    return time.perf_counter() - start
