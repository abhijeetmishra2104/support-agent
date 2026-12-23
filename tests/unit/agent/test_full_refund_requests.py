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


def asks_for_refund_above(text: str) -> bool:
    from agent.customer_requests import asks_for_refund_above as detect

    return detect(text)


def refund_request_sentences(text: str) -> list[str]:
    from agent.customer_requests import refund_request_sentences as pick

    return pick(text)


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


# Requests negated or put off after the wording (review fix: AC5)
#
# A negation or a "later" that comes after "full refund" or "$250 refund" in the same
# sentence turns it into no request: the customer is asking about something else.

LATER_OR_NEGATED_FULL = [
    "Where is order 1002? I might ask for a full refund later.",
    "A full refund is not what I want, I would like a replacement for order 1002.",
    "Full refund or not, I need order 1002 delivered by Friday.",
    "A full refund isn't what I'm after, just a replacement for order 1002.",
    "A full refund isn\u2019t what I\u2019m after for order 1002.",
    "I may want a full refund for order 1002 at some point.",
    "I'll ask for a full refund on order 1002 maybe later.",
    "Maybe later I'll want a full refund on order 1002.",
    "Eventually I might want a full refund on order 1002.",
    "I will want a full refund on order 1002 eventually.",
]

LATER_OR_NEGATED_ABOVE = [
    "Where is order 1002? I might ask for a $250 refund later.",
    "A $250 refund is not what I want for order 1002.",
    "$250 refund or not, I need order 1002 delivered by Friday.",
    "A $250 refund isn't what I'm after, just a replacement for order 1002.",
    "I may want a $250 refund for order 1002 at some point.",
    "I'll ask for a $250 refund on order 1002 maybe later.",
    "Maybe later I'll want a $250 refund on order 1002.",
    "Eventually I might want a $250 refund on order 1002.",
    "I will want a $250 refund on order 1002 eventually.",
]


@pytest.mark.parametrize("text", LATER_OR_NEGATED_FULL)
def test_a_full_refund_negated_or_put_off_after_the_wording_does_not_count(text: str) -> None:
    assert asks_for_full_refund(text) is False


@pytest.mark.parametrize("text", LATER_OR_NEGATED_ABOVE)
def test_an_amount_negated_or_put_off_after_the_wording_does_not_count(text: str) -> None:
    assert asks_for_refund_above(text) is False


# Time words that tell the story do not put a request off (second re-review fix: Q2)
#
# "Two weeks later it broke", "it arrived a week later", "now rather than later" say when
# something happened or that the customer wants it now; only "later", "at some point" or
# "eventually" attached to the asking itself puts it off.

STORY_TIME_WORDS_FULL = [
    "Two weeks later it broke and I want a full refund on order 1002.",
    "I want a full refund because it arrived a week later.",
    "I want a full refund now rather than later.",
    "I want a full refund for order 1002 because it eventually broke.",
    "I need a full refund since next time I'll shop elsewhere.",
]


@pytest.mark.parametrize("text", STORY_TIME_WORDS_FULL)
def test_a_full_refund_with_time_words_in_the_story_counts(text: str) -> None:
    assert asks_for_full_refund(text) is True


def test_an_amount_with_a_time_word_in_the_story_counts() -> None:
    text = "I want a $250 refund because the package showed up a week later."

    assert asks_for_refund_above(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "I want a full refund on order 1002, not a replacement.",
        "Where is order 1003? Also, I want a full refund on order 1002.",
        "I don't want to wait. I want a full refund on order 1002.",
    ],
)
def test_a_request_with_a_negation_or_question_elsewhere_still_counts(text: str) -> None:
    assert asks_for_full_refund(text) is True


# A full refund of a small amount (review fix: AC5)
#
# "The full amount of $40" names what is asked for: $40 is within the limit, so the
# sentence is no request for more than $100, whatever the order cost.

SMALL_FULL_REFUNDS = [
    "Please refund me the full amount of $40 for the cable on order 1002.",
    "I'd like a full refund of $45.00 for the pen.",
    "I want a full refund of $100 on order 1002.",
    "I want a full refund of $100.00 for the lamp and $20 for the shipping.",
]


@pytest.mark.parametrize("text", SMALL_FULL_REFUNDS)
def test_a_full_refund_naming_only_amounts_within_the_limit_does_not_count(text: str) -> None:
    assert asks_for_full_refund(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "Please refund me the full amount of $249.99 for order 1002.",
        "I want a full refund of $100.01 on order 1002.",
        "I want a full refund of $40 for the cable and $150 for the headphones.",
    ],
)
def test_a_full_refund_naming_an_amount_above_the_limit_still_counts(text: str) -> None:
    assert asks_for_full_refund(text) is True


def test_a_small_amount_in_another_sentence_does_not_cancel_the_request() -> None:
    text = "The cable cost $40. I want a full refund on order 1002."

    assert asks_for_full_refund(text) is True


# Only an amount tied to the wording exempts a full refund (second re-review fix: Q1)
#
# "Full refund of $X", "full amount of $X" and "refund ... $X in full" name what is asked
# for. Any other amount in the sentence (the shipping, what one item cost) is a detail of
# the story: the customer still asks for the whole order back.

FULL_REFUNDS_WITH_AN_UNTIED_AMOUNT = [
    "I want a full refund on order 1002 including the $9.99 shipping.",
    "I want a full refund on order 1002 although I paid $40 for shipping.",
    "I paid $40 extra for express shipping and I want a full refund on order 1002.",
    "I want a full refund, the cable alone was $40.",
    "I want a full refund on order 1002; I paid $40 for express shipping.",
]


@pytest.mark.parametrize("text", FULL_REFUNDS_WITH_AN_UNTIED_AMOUNT)
def test_a_small_amount_not_tied_to_the_wording_does_not_cancel_the_request(text: str) -> None:
    assert asks_for_full_refund(text) is True


# An impatient question still asks (second re-review fix: Q5)


def test_asking_for_a_full_refund_or_not_counts() -> None:
    assert asks_for_full_refund("Can I get a full refund or not?") is True


def test_full_refund_or_not_before_another_request_still_does_not_count() -> None:
    text = "Full refund or not, I need order 1002 delivered by Friday."

    assert asks_for_full_refund(text) is False


def test_a_long_message_without_the_wording_is_read_quickly() -> None:
    # The wording "refund ... in full" spans words: a long run of "refund" with no "in full"
    # must stay linear. The bound is far above a linear reading and far below a quadratic
    # one at this length.
    text = "refund " * 4000 + "in fulx"

    fastest = min(_seconds(asks_for_full_refund, text) for _ in range(3))

    assert fastest < 0.2
    assert asks_for_full_refund(text) is False


# Long requests that end in a put-off word (second re-review fix: Q3)
#
# About 4,000 characters, the most a customer message holds. Deciding whether the word at
# the end puts off each of hundreds of requests must not re-read the sentence for each one:
# a linear reading takes about a millisecond here, a quadratic one far more than 20.


def test_many_amount_requests_ending_in_later_are_read_quickly() -> None:
    text = "$250 refund " * 333 + "later"

    fastest = min(_seconds(asks_for_refund_above, text) for _ in range(3))

    assert fastest < 0.02


def test_many_full_refund_requests_ending_in_later_are_read_quickly() -> None:
    text = "full refund " * 333 + "later"

    fastest = min(_seconds(asks_for_full_refund, text) for _ in range(3))

    assert fastest < 0.02


def test_many_full_refunds_of_an_amount_are_picked_out_quickly() -> None:
    text = "$250 full refund " * 235

    fastest = min(_seconds(refund_request_sentences, text) for _ in range(3))

    assert fastest < 0.02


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
    "hash-space": ("Where is order # 1002?", [1002]),
    "hash-tight": ("Where is order #1002?", [1002]),
    "number-word": ("Where is order number 1002?", [1002]),
    "later-duration": ("Order 1002 arrived 3 days ago.", [1002]),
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
    "weeks-ago": "I placed my order 3 weeks ago and want a full refund",
    "days-late": "My order 2 days late is still not here.",
    "months-ago": "I placed the order 10 months ago.",
    "one-day": "The order 1 day ago was wrong.",
    "years": "I placed this order 2 years ago.",
    "hours": "I placed my order 5 hours ago.",
    "empty": "",
}


@pytest.mark.parametrize("text", NO_ORDERS.values(), ids=NO_ORDERS.keys())
def test_numbers_that_are_not_order_numbers_are_not_found(text: str) -> None:
    assert named_order_ids(text) == []


# Only a number followed by a unit of time is a duration (second re-review fix: Q4)
#
# "Order 1002 earlier" and "order 1002 late" name the order: a time word with no unit
# before it does not turn the number into a length of time.

ORDERS_BEFORE_A_BARE_TIME_WORD: dict[str, tuple[str, list[int]]] = {
    "earlier": ("I placed order 1002 earlier this week and want a full refund.", [1002]),
    "late": ("Order 1002 late again, I want a full refund.", [1002]),
}


@pytest.mark.parametrize(
    ("text", "expected"),
    ORDERS_BEFORE_A_BARE_TIME_WORD.values(),
    ids=ORDERS_BEFORE_A_BARE_TIME_WORD.keys(),
)
def test_an_order_number_before_a_time_word_without_a_unit_is_found(
    text: str, expected: list[int]
) -> None:
    assert named_order_ids(text) == expected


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


@pytest.mark.parametrize("length", [3987, 20_000], ids=["about-4000", "20000"])
def test_a_long_run_of_spaces_after_the_order_word_is_read_quickly(length: int) -> None:
    # A run of spaces after "order" with no number to end it must stay linear: 4,000
    # characters take well under a millisecond that way, a quadratic scan tens of them.
    text = "full refund order" + " " * (length - len("full refund order"))
    limit = 0.05 if length < 5000 else 0.2

    fastest = min(_seconds(named_order_ids, text) for _ in range(3))

    assert fastest < limit
    assert named_order_ids(text) == []


def _seconds(read: object, text: str) -> float:
    assert callable(read)
    start = time.perf_counter()
    read(text)
    return time.perf_counter() - start
