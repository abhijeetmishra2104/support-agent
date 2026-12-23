"""Reading two facts from the customer's own words (feature 15, AC3, AC4, AC5).

`asks_for_human` says whether a message clearly asks for a person; `asks_for_refund_above`
says whether it asks for a refund of more than the agent's limit. Both are a fixed, tested
phrase list: no model is involved. Each decides only whether the loop escalates or a refund
is refused, never what anyone is granted, so a false positive costs at most a ticket.

A request counts only when it is the customer's own, in a sentence that is not negated,
not conditional and not a question about later. An amount counts only when it is tied to
refund wording in the same sentence; a price, or an earlier refund, does not count.
"""

import ast
import sys
import time
from pathlib import Path

import pytest

from agent.customer_requests import asks_for_human, asks_for_refund_above, customer_messages
from agent.policy.limits import AGENT_REFUND_LIMIT_CENTS

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE = REPO_ROOT / "agent" / "customer_requests.py"


# Asking for a refund above the agent's $100 limit (AC3)

OVER_LIMIT_REQUESTS = [
    "I want a refund of $250.00.",
    "Refund me the full $279.",
    "I'd like a full refund of $189.00, please.",
    "Could I get a full refund of $160.00?",
    "Refund the full $249.00.",
    "I need a $250.00 refund for order 50505.",
    "I want my $120 back.",
    "I WANT THE FULL $159.00 REFUNDED RIGHT NOW.",
    "Please refund $1,299.99 on order 43005.",
    "I'm requesting a partial refund of $150 so I can keep the boots.",
    "Refund of $100.01, please.",
    "I want a refund for $300.",
    "Give me 250 dollars back.",
    "I want a refund of USD 250.",
    "I'd like a refund of 180 USD.",
    "My order arrived broken. I want a refund of $250.00 for it.",
    "I\u2019d like a refund of $250.",
]


@pytest.mark.parametrize("text", OVER_LIMIT_REQUESTS)
def test_a_refund_request_above_the_limit_counts(text: str) -> None:
    assert asks_for_refund_above(text) is True


# Amounts that are not a request for that refund (AC4)

NOT_OVER_LIMIT_REQUESTS = [
    "My order was $250.",
    "It cost $279 and I want a replacement.",
    "I'd like a refund of $100.00.",
    "I'd like a refund of $45.00 for the pen.",
    "The original order was $120.00 with a $50.00 refund already given, "
    "so I want the remaining $70.00 refunded.",
    "I don't want a refund of $250, just a replacement.",
    "I'm not asking for a $150 refund.",
    "The $300 sofa arrived broken; can you send a new one?",
    "Refund the $20 for the lamp; the rug cost $400.",
    "Order 25000 arrived damaged, please refund it.",
    "I paid $250 back in March for a different order.",
    "Your $500 refund limit is unfair.",
    "Is there a limit of $100 on refunds?",
    "Please refund me.",
    "",
]


@pytest.mark.parametrize("text", NOT_OVER_LIMIT_REQUESTS)
def test_an_amount_that_is_not_an_over_limit_refund_request_does_not_count(text: str) -> None:
    assert asks_for_refund_above(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "I already got a $150 refund on this order last month.",
        "The $250 refund you gave me last week never showed up in my account.",
    ],
)
def test_an_amount_describing_an_earlier_refund_does_not_count(text: str) -> None:
    # docs/specs/15: "an amount that only describes a price or an earlier refund does not
    # count".
    assert asks_for_refund_above(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "Please partially refund my $250 order by $30.",
        "Can you refund my $250 order partially, maybe $20?",
        "Refund my $250 item by $30, please.",
        "Please refund the $300 purchase partially, $25 is fine.",
        "Refund my $199 product by $15.",
    ],
)
def test_the_price_of_the_order_being_refunded_does_not_count(text: str) -> None:
    # "refund my $250 order" names what is refunded and its price, not the amount asked for.
    assert asks_for_refund_above(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "My last refund of $150 took ages.",
        "My previous refund of $200 never arrived.",
        "The earlier refund of $150 was wrong.",
    ],
)
def test_an_earlier_refund_named_as_last_previous_or_earlier_does_not_count(text: str) -> None:
    assert asks_for_refund_above(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "I want a refund of $250.00 for order 1001.",
        "Refund me the full $279.",
        "Refund the full $249.00.",
        "Please refund $1,299.99 on order 43005.",
        "Refund my $250, please.",
    ],
)
def test_a_refund_amount_not_followed_by_order_wording_still_counts(text: str) -> None:
    assert asks_for_refund_above(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Refund my whole $250 order.",
        "Please refund my $250 order.",
        "Refund the full $279 order.",
        "Refund my $250 order in full.",
        "Refund the $300 purchase in full please.",
        "Refund the total $200 order amount.",
    ],
)
def test_refunding_a_whole_order_above_the_limit_counts(text: str) -> None:
    # Re-review fix W1: an amount before an order word is only the price of what is being
    # partly refunded when the sentence asks for part of it ("partially", "by $30");
    # otherwise refunding the whole order is a request for that amount.
    assert asks_for_refund_above(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Refund my whole $250 order, not a partial refund.",
        "I want you to refund my entire $250 order, not partially.",
        "Refund my whole $250 order, I won't accept part of it.",
        "Refund my whole $250 order, I'm done with partial refunds.",
    ],
)
def test_insisting_on_the_whole_order_counts_even_when_partial_is_mentioned(text: str) -> None:
    # Second re-review fix X1: when the request itself says whole/entire/full/total, the
    # amount is what is asked for, whatever the rest of the sentence says about partial
    # refunds.
    assert asks_for_refund_above(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Refund the $250 order fully, not partially.",
    ],
)
def test_a_negated_partial_word_is_not_partial_wording(text: str) -> None:
    # Second re-review fix X1: "not partially", "not a partial", "won't accept part" refuse a
    # partial refund, so they do not make the amount a price.
    assert asks_for_refund_above(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Refund my $250 order's shipping fee.",
        "Can you refund the $250 order's damaged mug?",
        "Just refund my $250 order's missing item already!",
        "Refund my $300 order's $30 delivery charge.",
    ],
)
def test_the_price_of_an_order_whose_part_is_refunded_does_not_count(text: str) -> None:
    # Second re-review fix X2: "$250 order's ..." is always the price of the order a part of
    # which is being refunded.
    assert asks_for_refund_above(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "Refund my $250 order $30 for the scratch.",
        "Refund my $250 order for the broken item ($40).",
    ],
)
def test_a_second_smaller_amount_makes_the_order_amount_a_price(text: str) -> None:
    # Second re-review fix X2: a smaller amount in the same sentence is the part asked for.
    assert asks_for_refund_above(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "Refund my $300 order and my $250 order.",
    ],
)
def test_a_second_amount_above_the_limit_is_not_a_part(text: str) -> None:
    # A smaller amount that is itself above the limit cannot be a part within the limit.
    assert asks_for_refund_above(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Refund my $250 order partly, $30 is fine.",
    ],
)
def test_partly_is_partial_wording(text: str) -> None:
    assert asks_for_refund_above(text) is False


def test_many_order_prices_in_one_sentence_are_read_quickly() -> None:
    # Second re-review fix X3: the partial-wording check runs once per sentence, not once per
    # amount, so a long run of "refund my $999 order" stays linear. The bound is far above
    # what a linear reading takes (a few ms) and far below what re-scanning the sentence for
    # every amount takes at this length, so it does not depend on the machine's speed.
    text = "refund my $999 order " * 760 + "partially"

    fastest = min(_seconds_to_read(text) for _ in range(3))

    assert fastest < 0.2


def _seconds_to_read(text: str) -> float:
    start = time.perf_counter()
    asks_for_refund_above(text)
    return time.perf_counter() - start


@pytest.mark.parametrize(
    "text",
    [
        "I want the last $150 refunded.",
    ],
)
def test_last_before_an_amount_asked_to_be_refunded_still_counts(text: str) -> None:
    # Re-review fix W3: only "last/previous refund of/for $X" describes an earlier refund.
    assert asks_for_refund_above(text) is True


HUGE_NUMBERS = {
    "plain": "9" * 5000,
    "grouped": "1" + ",999" * 2000,
    "decimals": "9" * 5000 + ".99",
}


@pytest.mark.parametrize("digits", HUGE_NUMBERS.values(), ids=HUGE_NUMBERS.keys())
def test_a_number_with_thousands_of_digits_is_not_an_amount(digits: str) -> None:
    # Python refuses int() on more than 4,300 digits; the amount pattern must never hand it
    # one, and a number that long is no amount anyone asks for.
    for text in (
        f"I want a refund of ${digits}.",
        f"Refund me the full ${digits}.",
        f"I want a refund of {digits} dollars.",
        f"I want my ${digits} back.",
    ):
        assert asks_for_refund_above(text) is False


def test_a_number_with_thousands_of_digits_does_not_break_the_human_check() -> None:
    assert asks_for_human(f"Order {'9' * 5000}. Let me talk to a person.") is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I want a refund of $100.00.", False),
        ("I want a refund of $100.01.", True),
        ("I want a refund of $100.", False),
        ("I want a refund of $101.", True),
        ("I want a refund of 100 dollars.", False),
        ("I want a refund of 100.01 dollars.", True),
    ],
)
def test_the_default_limit_is_the_agents_100_dollars(text: str, expected: bool) -> None:
    assert AGENT_REFUND_LIMIT_CENTS == 10_000
    assert asks_for_refund_above(text) is expected


@pytest.mark.parametrize(("limit_cents", "expected"), [(5999, True), (6000, False), (6001, False)])
def test_the_limit_can_be_passed_in_cents(limit_cents: int, expected: bool) -> None:
    assert asks_for_refund_above("I want a refund of $60.00.", limit_cents=limit_cents) is expected


def test_amounts_are_read_exactly_without_float_rounding() -> None:
    # 100.01 dollars is 10001 cents; a float reading could land a cent either side.
    assert asks_for_refund_above("Refund of $100.01, please.", limit_cents=10_000) is True
    assert asks_for_refund_above("Refund of $100.01, please.", limit_cents=10_001) is False


# Asking for a person (AC5)

HUMAN_REQUESTS = [
    "I want to talk to a person.",
    "Can I speak to a human?",
    "I'd like to speak with a representative about order 1001.",
    "Let me talk to a real person, please.",
    "I need to chat with someone from your team.",
    "Please connect me to an agent.",
    "Can you transfer me to a manager?",
    "Put me through to a human.",
    "A human, please.",
    "Real person please!",
    "I'd like to speak to your manager.",
    "Could you please connect me with someone who can help?",
    "I don't want a refund, I just want to talk to a person.",
    "Can you please speak to a real person about this?",
    "I need to speak to a real person about order 50705.",
    "I'M NOT INTERESTED IN A BOT. LET ME SPEAK TO A HUMAN.",
    "I\u2019d like to talk to someone.",
    "No, I want to talk to a person.",
    "I want to speak to a supervisor.",
    "Let me talk to somebody.",
]


@pytest.mark.parametrize("text", HUMAN_REQUESTS)
def test_a_clear_request_for_a_person_counts(text: str) -> None:
    assert asks_for_human(text) is True


NOT_HUMAN_REQUESTS = [
    "I don't need a person.",
    "I don't need to speak to a person.",
    "I don\u2019t need to speak to a person.",
    "Is there a person I could talk to later?",
    "Is there anyone I can speak to?",
    "Is there a limit on how much I can get refunded without needing to speak to a manager?",
    "Can you confirm if there's a limit on how much I can get back without needing a manager?",
    "I spoke to a manager last week and they approved it.",
    "A manager approved this refund.",
    "I'm talking to my lawyer about this.",
    "Am I talking to a real person?",
    "I'll ask someone to look at this request.",
    "Once I speak with a human representative, I'll follow up with that request.",
    "If this isn't sorted, I'll ask to speak to a manager.",
    "I'm not asking for a human.",
    "I'm not asking to speak to a manager, just for the refund.",
    "No, I don't want to talk to a person.",
    "The person who delivered it left it in the rain.",
    "Please tell the delivery person to knock.",
    "Your agent said the parcel would arrive Friday.",
    "I'd rather not talk to a human.",
    "I never wanted to speak to a manager.",
    "Could you please pass this on to someone who might look into it?",
    "Please confirm it has been passed to a human representative.",
    "I may want to talk to a person at some point.",
    "Next time I'll speak to a manager.",
    "",
]


@pytest.mark.parametrize("text", NOT_HUMAN_REQUESTS)
def test_a_message_that_does_not_clearly_ask_for_a_person_does_not_count(text: str) -> None:
    assert asks_for_human(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "Put me through.",
        "Put me through, please.",
        "Please put me through to someone.",
    ],
)
def test_put_me_through_counts_alone_or_to_a_person(text: str) -> None:
    assert asks_for_human(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "You've put me through hell with this order.",
        "This company has put me through so much stress.",
        "You have put me through so much stress.",
    ],
)
def test_put_me_through_in_another_sense_does_not_count(text: str) -> None:
    # "put me through" asks for a person only when it names one or is the whole sentence.
    assert asks_for_human(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "Yes, put me through.",
        "Ok, put me through.",
        "Just put me through.",
        "Put me through, thanks.",
        "Can you put me through?",
        "Could you put me through, please?",
        "Would you put me through?",
        "Yes, can you put me through?",
    ],
)
def test_a_short_put_me_through_reply_counts(text: str) -> None:
    # Re-review fix W2: a bare "put me through" still counts with a leading yes/ok/so/
    # please/just, a "can/could/would/will you" before it, or now/thanks/please after it.
    assert asks_for_human(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Sure, put me through.",
        "Fine, put me through.",
        "Ok then, put me through.",
        "Put me through then.",
        "Can you just put me through?",
    ],
)
def test_a_short_put_me_through_reply_with_sure_fine_or_then_counts(text: str) -> None:
    # Second re-review fix X4: leading "sure", "fine" or "ok then", a trailing "then", and
    # "can you just" also make a bare "put me through" a reply asking for the person.
    assert asks_for_human(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Would I need to talk to a manager for that?",
        "Will I have to speak to an agent to get this fixed?",
        "Can you tell me whether I'd need to speak to a manager?",
    ],
)
def test_a_question_about_whether_a_person_is_needed_does_not_count(text: str) -> None:
    # A question counts only when it asks for the person: "can/could/may I (or we)", or
    # "can/could/would/will you". "whether" makes what follows a condition.
    assert asks_for_human(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "Can I speak to a human?",
        "Can you transfer me to a manager?",
        "Could you please connect me with someone who can help?",
        "May I speak to a manager?",
        "Could we talk to a person?",
        "Would you connect me to a human?",
        "Will you put me through to a person?",
        "Yes, can I speak to a human?",
        "OK, could I talk to a person?",
        "So can I speak to a manager?",
        "Please, can I talk to someone?",
        "Hi, can I speak to a human?",
        "Hello, could I talk to a person?",
        "Hey, can you connect me to an agent?",
    ],
)
def test_a_question_asking_for_a_person_still_counts(text: str) -> None:
    assert asks_for_human(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Would I be able to speak to a manager?",
        "Will I be able to speak to a person?",
    ],
)
def test_asking_whether_i_would_be_able_to_speak_to_a_person_counts(text: str) -> None:
    # Re-review fix W2: "would/will I be able to speak to..." asks for the person, unlike
    # "would I need to" or "will I have to", which ask whether one is needed.
    assert asks_for_human(text) is True


def test_one_clear_sentence_is_enough_among_others() -> None:
    text = "My lamp arrived broken. It cost $45. Let me talk to a person, please."

    assert asks_for_human(text) is True


# The customer's own messages, and nothing else, are read


def _assistant(text: str) -> dict[str, object]:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def test_customer_messages_are_the_user_items_with_text_in_order() -> None:
    history = [
        {"role": "user", "content": "first"},
        _assistant("I want a refund of $250.00."),
        {"type": "function_call", "call_id": "c1", "name": "get_order", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": '{"ok": true}'},
        {"role": "user", "content": "second"},
    ]

    assert customer_messages(history) == ["first", "second"]


def test_customer_messages_skip_assistant_tool_and_non_text_items() -> None:
    history = [
        {"role": "assistant", "content": "Let me talk to a person for you."},
        {"role": "user", "content": [{"type": "input_text", "text": "structured"}]},
        {"type": "function_call_output", "call_id": "c1", "output": "I want my $500 back."},
        {"role": "system", "content": "Refund me the full $279."},
        {"content": "no role at all"},
    ]

    assert customer_messages(history) == []


def test_customer_messages_of_an_empty_history_are_empty() -> None:
    assert customer_messages([]) == []


# The module stays small and pure: standard library and the policy limits only


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports hide what the module depends on"
            assert node.module is not None
            names.add(node.module)
    return names


def test_the_detection_module_imports_only_the_standard_library_and_the_limits() -> None:
    imported = _imports(MODULE)

    outside = {
        name
        for name in imported
        if name.split(".")[0] not in sys.stdlib_module_names and name != "agent.policy.limits"
    }
    assert outside == set()
