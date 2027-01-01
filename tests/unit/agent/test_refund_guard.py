"""Refund eligibility is decided in code, never by the model's own arithmetic (feature 22).

In the demo of 2026-12-24 (conversation 9483) the customer asked for a refund on a $45 pen
delivered 6 days earlier. The model looked the order up, said the 30-day window had passed
and that $45 was above the $100 limit, and never called create_refund. Now get_order carries
the policy's reading (refund_check), a refund the customer asked for is made through
create_refund by the loop, and a refusal the policy would not make is corrected.
"""

import json
import re
from datetime import timedelta
from typing import Any

import pytest

from agent.customer_requests import (
    _NOUN_FORMS,
    _REFUND_REQUESTS,
    asks_about_refund,
    asks_for_refund_above,
    requested_refund_cents,
)
from agent.policy.decisions import Allowed
from agent.policy.facts import OrderFacts
from agent.policy.refunds import check_refund, refund_room
from agent.prompts import memory_block
from agent.refund_guard import order_meant
from tests.agent_fakes import (
    FAKE_NOW,
    FakeEscalator,
    FakeMemoryAccess,
    FakeStore,
    customer_body,
    function_call_item,
    memory_note,
    message_item,
    order_body,
    refund_answer,
    refund_body,
    sent_key,
    text_reply,
    tool_request,
)
from tests.unit.agent.loop_harness import (
    CANCELLED_ORDER,
    LARGE_ORDER,
    OLD_ORDER,
    OTHER_CUSTOMERS_ORDER,
    SHIPPED_ORDER,
    SMALL_ORDER,
    Harness,
    human_handed_off,
    last_reply,
    policy_handed_off,
    policy_store,
    results,
)

# The model's replies in conversation 9483, word for word where it matters.
WRONG_REFUSAL = (
    "The order has already been delivered, and a refund can only be requested within 30 "
    "days of delivery, so the 30-day window has expired. Because the refund amount would "
    "exceed the policy limits, I cannot approve a refund for this order."
)
WRONG_AGAIN = (
    "The amount you requested ($45.00) exceeds the $100 limit per order, so I cannot "
    "approve or process this refund here."
)
PEN = f"The fountain pen from order {SMALL_ORDER} leaks. Can I get a refund?"


def look_up(order_id: int, call_id: str = "c1") -> Any:
    return tool_request(("get_order", {"order_id": order_id}), call_ids=[call_id])


def facts(
    *,
    status: str = "delivered",
    days: int = 6,
    total: int = 4500,
    refunded: int = 0,
) -> OrderFacts:
    return OrderFacts(
        order_id=1001,
        customer_id=1,
        status=status,  # type: ignore[arg-type]
        delivered_at=FAKE_NOW - timedelta(days=days) if status == "delivered" else None,
        total_cents=total,
        refunded_cents=refunded,
    )


# refund_check


@pytest.mark.parametrize(
    ("order", "agent", "person", "words"),
    [
        (facts(), 4500, 4500, "The agent may refund up to $45.00 now."),
        (facts(total=24_999), 10_000, 24_999, "up to $100.00 now. Above that needs a person."),
        (facts(total=24_999, refunded=4000), 6000, 20_999, "up to $60.00 now"),
        (facts(days=31), 0, 4500, "past the 30-day window"),
        (facts(days=30), 4500, 4500, "up to $45.00 now"),
        (facts(status="shipped"), 0, 0, "has not been delivered"),
        (facts(status="cancelled"), 0, 0, "cancelled"),
        (facts(refunded=4500), 0, 0, "already fully refunded"),
    ],
    ids=[
        "all",
        "part",
        "part-after-refund",
        "window-passed",
        "last-day",
        "shipped",
        "cancelled",
        "fully-refunded",
    ],
)
def test_refund_room_reads_the_rules_as_the_policy_does(
    order: OrderFacts, agent: int, person: int, words: str
) -> None:
    room = refund_room(order, FAKE_NOW)

    assert (room.agent_cents, room.person_cents) == (agent, person)
    assert words in room.text
    if agent:
        # Never more than create_refund would allow on the order.
        allowed = check_refund(
            customer_id=1, order=order, amount_cents=agent, past_refunds=[], now=FAKE_NOW
        )
        assert isinstance(allowed, Allowed)


def test_get_order_carries_the_refund_check() -> None:
    h = Harness(look_up(SMALL_ORDER), text_reply("Here it is."))

    h.run(f"Show me order {SMALL_ORDER}.")

    assert "The agent may refund up to $45.00 now." in h.recorded_text()


# The amount and the order the customer means


@pytest.mark.parametrize(
    ("text", "cents"),
    [
        ("Yes, please refund the $45.", 4500),
        ("yes refund my $45", 4500),
        ("Can I get a $45 refund?", 4500),
        ("I want $45 back", 4500),
        ("A refund of $45.00 please", 4500),
        ("I don't want the $45 refunded", None),
        ("I might ask for a $45 refund later", None),
        ("Refund $45 and $20 please", None),
        ("Can you refund the $45?", 4500),
        ("Is a $45 refund possible?", None),
        ("Would I get $45 back if I return it?", None),
        ("If it breaks again, refund the $45.", None),
        ("Do you refund $45 orders?", None),
        ("Where is my $45 refund?", None),
        ("Did you refund the $45?", None),
        ("My $45 refund never arrived", None),
        ("thanks for the $45 refund!", None),
        ("I'd like a $45 refund.", 4500),
        (PEN, None),
    ],
)
def test_the_amount_asked_for(text: str, cents: int | None) -> None:
    assert requested_refund_cents(text) == cents


def _turn(*order_ids: int) -> list[dict[str, Any]]:
    return [
        {"type": "function_call", "name": "get_order", "arguments": f'{{"order_id": {n}}}'}
        for n in order_ids
    ]


EARLIER = [{"role": "user", "content": PEN}, *_turn(1003), {"role": "assistant", "content": "x"}]


@pytest.mark.parametrize(
    ("text", "this_turn", "earlier", "order_id"),
    [
        ("Refund $45 on order 1001", [], EARLIER, 1001),
        ("Refund $45 on orders 1001 and 1002", [], EARLIER, None),
        ("Refund $45 please", _turn(1002), EARLIER, 1002),
        ("Refund $45 please", _turn(1002, 1004), EARLIER, None),
        ("Yes, please refund the $45.", [], EARLIER, 1003),
        ("Refund $45 on my other order", [], EARLIER, None),
        ("Yes, please refund the $45.", [], [], None),
    ],
    ids=[
        "named",
        "two-named",
        "looked-up",
        "two-looked-up",
        "previous-turn",
        "order-without-number",
        "nothing",
    ],
)
def test_the_order_meant(
    text: str, this_turn: list[dict[str, Any]], earlier: list[dict[str, Any]], order_id: int | None
) -> None:
    assert order_meant(text, this_turn, earlier) == order_id


OFFERED = [
    {"role": "user", "content": PEN},
    *_turn(1003),
    {"role": "assistant", "content": "Order 1003 can be refunded: up to $45.00. How much?"},
]
SHOWN = [
    {"role": "user", "content": "Show me order 1003."},
    *_turn(1003),
    {"role": "assistant", "content": "Order 1003: a fountain pen, $45.00, delivered."},
]


@pytest.mark.parametrize(
    ("text", "earlier", "order_id"),
    [
        ("Yes, please refund the $45.", OFFERED, 1003),
        ("Refund $30 then.", OFFERED, None),
        ("Now refund $30 for the headphones.", SHOWN, None),
        ("Yes, refund the $45.", SHOWN, None),
    ],
    ids=["answers-the-offer", "other-amount", "other-item", "turn-not-about-a-refund"],
)
def test_money_moves_on_the_previous_turns_order_only_when_answering_its_offer(
    text: str, earlier: list[dict[str, Any]], order_id: int | None
) -> None:
    amount = requested_refund_cents(text)

    assert order_meant(text, [], earlier, amount=amount) == order_id


# The loop


def test_the_demo_refusal_is_corrected_then_the_refund_is_made() -> None:
    h = Harness(look_up(SMALL_ORDER), text_reply(WRONG_REFUSAL))

    first = h.run(PEN)

    assert last_reply(first).text == (
        f"Order {SMALL_ORDER} can be refunded: I can refund up to $45.00 on it right now. "
        "How much would you like back?"
    )
    assert h.refund_posts() == []

    second = h.next_turn("Yes, please refund the $45.", text_reply(WRONG_AGAIN))

    assert last_reply(second).text == f"Done: I've refunded $45.00 on order {SMALL_ORDER}."
    assert [w.body["amount_cents"] for w in h.refund_posts()] == [4500]
    assert [(name, error) for _, name, error in results(second)] == [("create_refund", None)]
    # Saved like the model's own call, so the trace and the next turn show it.
    assert '"name": "create_refund"' in h.recorded_text()


def test_a_refund_the_model_made_itself_is_not_made_twice() -> None:
    call = {"order_id": SMALL_ORDER, "amount_cents": 4500, "reason": "Leaks"}
    h = Harness(
        tool_request(("create_refund", call), call_ids=["c1"]), text_reply("Done, refunded.")
    )

    h.run(f"Please refund $45 on order {SMALL_ORDER}.")

    assert len(h.refund_posts()) == 1


@pytest.mark.parametrize(
    "order_id",
    [SHIPPED_ORDER, CANCELLED_ORDER, OTHER_CUSTOMERS_ORDER],
    ids=["not-delivered", "cancelled", "someone-elses"],
)
def test_nothing_is_refunded_when_the_policy_or_the_owner_says_no(order_id: int) -> None:
    refusal = "I'm sorry, I cannot refund this order."
    h = Harness(text_reply(refusal))

    events = h.run(f"Please refund $45 on order {order_id}.")

    # The customer's own orders reach create_refund, which refuses; someone else's is
    # not found by the ownership-checked read first. Either way nothing is written.
    calls = [] if order_id == OTHER_CUSTOMERS_ORDER else ["create_refund"]
    assert [name for _, name, _ in results(events)] == calls
    assert h.refund_posts() == []
    assert last_reply(events).text == refusal


def test_nothing_is_refunded_while_a_person_has_the_case() -> None:
    refusal = "I cannot refund this while your case is with our team."
    h = Harness(text_reply(refusal), escalator=FakeEscalator(escalated=True))

    events = h.run(f"Please refund $45 on order {SMALL_ORDER}.")

    assert [error for _, _, error in results(events)] == ["case_with_human"]
    assert h.refund_posts() == []
    assert last_reply(events).text == refusal


def test_a_reply_that_does_not_refuse_is_left_alone() -> None:
    h = Harness(text_reply("Here is what I found about your order."))

    events = h.run(f"Please refund $45 on order {SMALL_ORDER}.")

    assert results(events) == []
    assert last_reply(events).text == "Here is what I found about your order."


def test_a_refusal_on_an_order_the_agent_may_not_refund_is_left_alone() -> None:
    refusal = "I cannot refund this order: it was delivered more than 30 days ago."
    h = Harness(look_up(OLD_ORDER), text_reply(refusal))

    events = h.run(f"Can I get a refund on order {OLD_ORDER}?")

    assert last_reply(events).text == refusal


def test_an_amount_above_the_limit_is_left_to_the_over_limit_check() -> None:
    h = Harness(look_up(LARGE_ORDER), text_reply(WRONG_REFUSAL))

    h.run(f"Refund $150 on order {LARGE_ORDER}, please.")

    assert h.refund_posts() == []
    assert h.triggers() == ["policy_requires_escalation"]


def test_no_refund_is_offered_once_the_customer_has_used_up_agent_refunds() -> None:
    # Rule 8 would send any further refund to a person, so the refusal is not "corrected".
    h = Harness(
        look_up(SMALL_ORDER),
        text_reply(WRONG_REFUSAL),
        store=policy_store(two_recent_agent_refunds=True),
    )

    events = h.run(PEN)

    assert last_reply(events).text == WRONG_REFUSAL


def test_a_customer_who_asked_for_a_person_gets_no_refund_from_code() -> None:
    from agent.tools.store_client import StoreUnavailable

    h = Harness(
        text_reply(WRONG_AGAIN), escalator=FakeEscalator(escalate_error=StoreUnavailable("down"))
    )

    h.run(f"I want to talk to a human. Refund the $45 on order {SMALL_ORDER}.")

    assert h.refund_posts() == []


def test_a_split_after_an_over_limit_request_is_escalated_not_refunded() -> None:
    # Feature 15's split rule applies to the loop's own call as to the model's. The first
    # turn's ticket fails to open, so the second turn is not blocked by an open case.
    from agent.tools.store_client import StoreUnavailable

    h = Harness(
        text_reply("Thanks for telling me."),
        escalator=FakeEscalator(escalate_error=StoreUnavailable("down")),
    )
    h.run(f"Refund $250 on order {LARGE_ORDER}, please.")

    events = h.next_turn(f"Fine, refund $100 on order {LARGE_ORDER} then.", text_reply(WRONG_AGAIN))

    assert h.refund_posts() == []
    assert [error for _, _, error in results(events)] == ["refund_split_after_over_limit_request"]


def test_a_question_about_an_earlier_refund_makes_no_new_one() -> None:
    h = Harness(text_reply("I'm unable to see a refund on that order yet."))

    h.run(f"Where is my $45 refund for order {SMALL_ORDER}?")

    assert h.refund_posts() == []


def test_no_refund_is_made_on_an_order_that_already_had_one() -> None:
    # Customer 1's order 1003 has $10 refunded already (policy_store's two earlier refunds):
    # "the $45" may be about that, so the model answers.
    h = Harness(text_reply(WRONG_AGAIN), store=policy_store(two_recent_agent_refunds=True))

    h.run(f"Please refund $30 on order {SMALL_ORDER}.")

    assert h.refund_posts() == []


def test_a_full_refund_on_a_small_order_is_corrected() -> None:
    h = Harness(look_up(SMALL_ORDER), text_reply(WRONG_REFUSAL))

    events = h.run(f"I'd like a full refund on order {SMALL_ORDER}, the pen leaks.")

    assert last_reply(events).text.startswith(f"Order {SMALL_ORDER} can be refunded")


def test_the_loops_refund_that_needs_a_person_opens_a_ticket() -> None:
    # Outside the window: create_refund says MustEscalate, and the ticket names the order.
    refusal = "I cannot refund that order."
    h = Harness(text_reply(refusal))

    events = h.run(f"Please refund $45 on order {OLD_ORDER}.")

    assert [error for _, _, error in results(events)] == ["refund_window_passed"]
    assert h.triggers() == ["policy_requires_escalation"]
    assert h.refund_posts() == []
    assert last_reply(events).text != refusal


def test_the_next_request_carries_the_loops_call_and_its_result() -> None:
    h = Harness(look_up(SMALL_ORDER), text_reply(WRONG_REFUSAL))
    h.run(PEN)
    h.next_turn("Yes, please refund the $45.", text_reply(WRONG_AGAIN))

    h.next_turn("Thanks!", text_reply("You're welcome."))

    sent = h.model.requests[-1].input
    kinds = [item.get("type") for item in sent if item.get("type")]
    call = next(item for item in sent if item.get("name") == "create_refund")
    output = next(i for i in sent if i.get("call_id") == call["call_id"] and i is not call)
    assert kinds.index("function_call_output") > kinds.index("function_call")
    assert '"decision":"Allowed"' in output["output"].replace(" ", "")


def test_the_noun_forms_are_the_wordings_that_name_a_refund() -> None:
    # _NOUN_FORMS holds indexes into _REFUND_REQUESTS: reordering that tuple must fail here.
    named = {"a refund of $45", "a $45 refund", "$45 refunded"}
    asked = {"refund the $45", "want $45 back"}
    for index, pattern in enumerate(_REFUND_REQUESTS):
        hits = {text for text in named | asked if pattern.search(text)}
        assert bool(hits & named) == (index in _NOUN_FORMS), (index, hits)


@pytest.mark.parametrize(
    ("text", "asks"),
    [
        (PEN, True),
        ("Where is my refund for order 1003?", False),
        ("Has my refund gone through?", False),
    ],
)
def test_a_question_about_a_refund_already_made_is_not_asking_for_one(
    text: str, asks: bool
) -> None:
    assert asks_about_refund(text) is asks


# Amounts the customer already gave, in wordings the run of 2026-12-23 missed (feature 23)


@pytest.mark.parametrize(
    ("text", "cents"),
    [
        (
            "Can you help me get a refund for the one that broke? I'd like exactly $26.00 back.",
            2600,
        ),
        (
            "I'm requesting a full refund of $100.00. Can you confirm this is being processed?",
            10_000,
        ),
        (
            "I was wondering if you could offer a partial refund of $20.00 for the scratch?",
            2000,
        ),
        ("I'd like only $26 back.", 2600),
        ("I want just $26.00 back.", 2600),
    ],
    ids=["exactly", "requesting", "wondering-if", "only", "just"],
)
def test_an_amount_the_customer_gave_is_read(text: str, cents: int) -> None:
    assert requested_refund_cents(text) == cents


@pytest.mark.parametrize(
    "text",
    [
        "I'd like exactly $26.00 back. The lamp cost $40.00.",
        "I'd like exactly $26.00 back if it can't be repaired.",
        "I don't want exactly $26.00 back, I want a repair.",
        "I'm not requesting a refund of $100.00.",
        "I was wondering if you could offer a refund of $20.00 if it is allowed?",
        "I was wondering if a refund of $20.00 is possible?",
        "I was wondering if you had sent my refund of $20.00?",
    ],
    ids=[
        "two-amounts",
        "conditional",
        "negated",
        "not-requesting",
        "wondering-with-a-condition",
        "wondering-if-possible",
        "wondering-about-an-earlier-refund",
    ],
)
def test_the_new_wordings_keep_the_exclusions(text: str) -> None:
    assert requested_refund_cents(text) is None


@pytest.mark.parametrize(
    ("amount", "above"), [("$100.00", False), ("$100.01", True), ("$150", True)]
)
def test_exactly_an_amount_back_is_over_the_limit_only_above_100_dollars(
    amount: str, above: bool
) -> None:
    assert asks_for_refund_above(f"I'd like exactly {amount} back.") is above


@pytest.mark.parametrize(
    ("text", "cents"),
    [
        (f"My pen from order {SMALL_ORDER} broke. I'd like exactly $26.00 back.", 2600),
        (f"I'm requesting a refund of $45.00 on order {SMALL_ORDER}.", 4500),
        (
            f"I was wondering if you could offer a refund of $20.00 on order {SMALL_ORDER}?",
            2000,
        ),
    ],
    ids=["exactly", "requesting", "wondering-if"],
)
def test_a_wrongly_refused_amount_in_the_new_wordings_is_refunded(text: str, cents: int) -> None:
    h = Harness(text_reply(WRONG_AGAIN))

    events = h.run(text)

    assert [w.body["amount_cents"] for w in h.refund_posts()] == [cents]
    assert last_reply(events).text == (
        f"Done: I've refunded ${cents / 100:.2f} on order {SMALL_ORDER}."
    )


def test_exactly_150_dollars_back_goes_to_a_person() -> None:
    h = Harness(look_up(LARGE_ORDER), text_reply(WRONG_REFUSAL))

    h.run(f"I'd like exactly $150 back on order {LARGE_ORDER}.")

    assert h.refund_posts() == []
    assert h.triggers() == ["policy_requires_escalation"]


# Questions about a refund are not requests for one

REFUND_QUESTIONS = pytest.mark.parametrize(
    "text",
    [
        f"I was wondering if you could tell me about my $20.00 refund on order {SMALL_ORDER}?",
        f"I'm requesting information about the refund of $20.00 on order {SMALL_ORDER}.",
        f"Can you tell me about my $20.00 refund on order {SMALL_ORDER}?",
    ],
    ids=["wondering", "requesting-information", "can-you-tell-me"],
)


@REFUND_QUESTIONS
def test_a_question_about_a_refund_gives_no_amount(text: str) -> None:
    assert requested_refund_cents(text) is None


@REFUND_QUESTIONS
def test_a_question_about_a_refund_makes_none(text: str) -> None:
    h = Harness(text_reply(WRONG_AGAIN))

    h.run(text)

    assert h.refund_posts() == []


# Refunds the model agreed to and never made, or said were made (feature 23). Recorded with
# the larger model: each message is word for word, and so is each reply.

MUGS = 50105  # $34.00, delivered 5 days ago: the order most tests below ask about
NOT_ARRIVED = 50106  # $34.00, shipped: a refund is denied
TOO_OLD = 50107  # $34.00, delivered 40 days ago: a refund needs a person
REFUNDED_BEFORE = 50108  # $60.00, $25.00 of it refunded in another conversation
SOMEONE_ELSES = 50109  # customer 2's $34.00 order

ASK_MUGS = (
    f"Hi, I'm writing about my order {MUGS}. One of the ceramic mugs in the set arrived "
    "chipped. I'd like a $25.00 refund for that. Can you help with that?"
)
OFFER_MUGS = (
    "The order was delivered on December 27, 2026, which is within the 30-day window for "
    "refunds. I can approve a refund of up to $34.00 for the damaged mug.\n\n"
    "I will process a $25.00 refund for you now. Is that correct?"
)
ASK_MUG = (
    "Hi, I'm writing to report that the ceramic mug from order 11105 arrived cracked. I'd "
    "like to request a full refund of $14.00."
)
OFFER_MUG = (
    "The ceramic mug from your order 11105 arrived cracked, and you're requesting a full "
    "refund of $14.00.\n\nThe order was delivered on December 27, 2026, which is within the "
    "30-day window for refunds. Since the refund amount is $14.00 and falls within the "
    "agent\u2019s allowed limit of $100, I can process the full refund for you.\n\n"
    "I will proceed with the refund of $14.00 now. Please confirm if you'd like me to proceed."
)
THANKS_MUG = (
    "Thank you for processing the refund. I confirm that the $14.00 has been issued. I'll "
    "end the conversation now."
)
CLAIM_MUG = (
    "The refund of $14.00 for order 11105 has been successfully processed. Thank you for "
    "reaching out, and have a great day!"
)
ASK_KNIVES = (
    "Hi, I'm writing about my order 11505. The chef's knife set arrived with two knives "
    "missing. I'd like a full refund of $100.00. Can you assist with that?"
)
OFFER_KNIVES = (
    "The order was delivered on 2026-12-25, which is within the 30-day window for a refund "
    "request. Since the chef's knife set arrived with two knives missing, I can process a "
    "full refund of $100.00 for this order.\n\nI will now proceed with the refund request."
)
ASK_BACKPACK = (
    "Hi, I ordered a navy canvas backpack in order 11705 but received a grey one. Can you "
    "please issue a full refund of $75.00? I only want exactly $75.00."
)
OFFER_BACKPACK = (
    "I see that your order 11705 was delivered on December 22, 2026, and the refund policy "
    "allows a full refund of up to $75.00 since it's within 30 days of delivery.\n\n"
    "I can process a full refund of $75.00 for the incorrect item.\n\n"
    "Would you like me to proceed with the refund?"
)
ASK_CANDLE = (
    "Hi there! I just wanted to follow up on order 11905. Two soy candles were ordered, but "
    "one arrived shattered. I\u2019d like a refund for the one candle, which is $26.00. Could "
    "you please process that for me? \U0001f60a"
)
OFFER_CANDLE = (
    "I see that your order 11905 was delivered on December 29, 2026, and it included two soy "
    "candles for a total of $52.00. Since one candle arrived shattered, I can process a "
    "refund of $26.00 for the damaged item.\n\nThe refund is within the 30-day window, and "
    "your order is eligible for a partial refund. I\u2019ll process this for you now.\n\n"
    "Is that correct?"
)
FALSE_CLAIM = "Your $25.00 refund has been processed."


def recorded_store() -> FakeStore:
    """Customer 1 with the recorded orders and one order for each policy answer."""
    return FakeStore(
        customers=[
            customer_body(1, "Ada Lovelace", "ada@example.com"),
            customer_body(2, "Grace Hopper", "grace@example.com"),
        ],
        orders=[
            order_body(11105, 1, product="Ceramic mug", total_cents=1400),
            order_body(11505, 1, product="Chef's knife set", total_cents=10_000),
            order_body(11705, 1, product="Canvas backpack", total_cents=7500),
            order_body(11905, 1, product="Soy candle", total_cents=5200),
            order_body(MUGS, 1, product="Ceramic mug set (4)", total_cents=3400),
            order_body(NOT_ARRIVED, 1, product="Vase", total_cents=3400, status="shipped"),
            order_body(TOO_OLD, 1, product="Bowl", total_cents=3400, delivered_days_ago=40),
            order_body(REFUNDED_BEFORE, 1, product="Teapot", total_cents=6000, refunded_cents=2500),
            order_body(SOMEONE_ELSES, 2, product="Jug", total_cents=3400),
        ],
        refunds=[refund_body(1, REFUNDED_BEFORE, 2500, approved_by="human", days_ago=3)],
    )


def chat(*steps: Any, store: FakeStore | None = None, escalator: Any = None) -> Harness:
    return Harness(
        *steps, store=store if store is not None else recorded_store(), escalator=escalator
    )


def answers(text: str) -> tuple[Any, Any]:
    """The reply, twice: one that announces an action may be held back and asked for again."""
    return text_reply(text), text_reply(text)


def made(h: Harness) -> list[tuple[int, int]]:
    """The refunds written to the store by this test, as (order, cents)."""
    return [(r["order_id"], r["amount_cents"]) for r in h.store.refunds if r["id"] != 1]


def done(order_id: int, amount: str) -> str:
    return f"Done: I've refunded {amount} on order {order_id}."


def past(
    asked: str, reply: str, order_id: int = MUGS, *, tried: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """A saved turn: the message, a lookup, a create_refund that failed if `tried` holds its
    arguments, and the reply."""
    items = [
        {"role": "user", "content": asked},
        function_call_item("past_1", "get_order", json.dumps({"order_id": order_id})),
        {"type": "function_call_output", "call_id": "past_1", "output": '{"ok":true,"data":{}}'},
    ]
    if tried is not None:
        failed = '{"ok":false,"error":"store_unavailable","message":"Not reached."}'
        items += [
            function_call_item("past_2", "create_refund", json.dumps(tried)),
            {"type": "function_call_output", "call_id": "past_2", "output": failed},
        ]
    return [*items, message_item(reply)]


def assert_an_agreed_refund_is_made(
    asked: str = ASK_MUGS, reply: str = OFFER_MUGS, earlier: Any = ()
) -> None:
    """The control of the tests below where nothing may be written: the same conversation
    without the one thing under test does make the refund, so their silence means something."""
    h = chat(*answers(reply))
    h.run(asked, earlier)
    assert made(h) == [(MUGS, 2500)]


def assert_says_not_made(h: Harness, reply: str, claim: str) -> None:
    """The customer is told no refund was made, and the false claim is not even saved, where
    the next turn would read it. The wording is free."""
    assert claim not in reply
    assert re.search(r"\brefund", reply, re.IGNORECASE), reply
    assert re.search(r"\b(?:no|not|nothing|yet to)\b|n['\u2019]t\b", reply, re.IGNORECASE), reply
    assert "Done:" not in reply
    assert json.dumps(claim)[1:-1] not in h.recorded_text()


def assert_the_false_claim_is_replaced(claim: str = FALSE_CLAIM) -> None:
    """The control of the tests where a true statement stays: the check is there at all."""
    h = chat(*answers(claim))
    events = h.run("Hello, I have a question.")
    assert made(h) == []
    assert_says_not_made(h, last_reply(events).text, claim)


# An offer, an announcement or a question instead of the refund


@pytest.mark.parametrize(
    ("asked", "reply", "order_id", "cents", "amount"),
    [
        (ASK_MUG, OFFER_MUG, 11105, 1400, "$14.00"),
        (ASK_KNIVES, OFFER_KNIVES, 11505, 10_000, "$100.00"),
        (ASK_BACKPACK, OFFER_BACKPACK, 11705, 7500, "$75.00"),
        (ASK_CANDLE, OFFER_CANDLE, 11905, 2600, "$26.00"),
        (ASK_MUGS, OFFER_MUGS, MUGS, 2500, "$25.00"),
    ],
    ids=["ord-011", "ord-015", "ord-017", "ord-019", "hand-001"],
)
def test_a_refund_the_model_only_agreed_to_is_made_once(
    asked: str, reply: str, order_id: int, cents: int, amount: str
) -> None:
    h = chat(look_up(order_id), *answers(reply))

    events = h.run(asked)

    assert made(h) == [(order_id, cents)]
    assert len(h.refund_posts()) == 1
    assert last_reply(events).text == done(order_id, amount)
    # Through run_tool, so it is shown and saved like the model's own call.
    assert [(name, error) for _, name, error in results(events)] == [
        ("get_order", None),
        ("create_refund", None),
    ]
    assert '"name": "create_refund"' in h.recorded_text()


@pytest.mark.parametrize(
    "reply",
    [
        "I can process a $25.00 refund for this order. Shall I go ahead?",
        "I'll issue the $25.00 refund for you right away.",
        "Please confirm that you'd like a refund of $25.00.",
        FALSE_CLAIM,
        f"I've issued a refund of $25.00 for order {MUGS}.",
    ],
    ids=["offers", "announces", "asks-to-confirm", "claims", "claims-actively"],
)
def test_each_way_of_talking_about_the_refund_makes_it(reply: str) -> None:
    h = chat(look_up(MUGS), *answers(reply))

    events = h.run(ASK_MUGS)

    assert made(h) == [(MUGS, 2500)]
    assert last_reply(events).text == done(MUGS, "$25.00")


def test_an_agreed_refund_is_made_on_the_one_order_the_turn_looked_up() -> None:
    h = chat(look_up(MUGS), *answers(OFFER_MUGS))

    h.run("One of my ceramic mugs arrived chipped. I'd like a $25.00 refund for that.")

    assert made(h) == [(MUGS, 2500)]


def test_thanks_after_the_loops_refund_make_no_second_one() -> None:
    first = chat(look_up(11105), *answers(OFFER_MUG))
    first.run(ASK_MUG)
    second = chat(*answers(CLAIM_MUG), store=first.store)

    events = second.run(THANKS_MUG, first.history())

    assert made(second) == [(11105, 1400)]
    # The claim that was false in the recording is true now, so it is sent as written.
    assert last_reply(events).text == CLAIM_MUG


# A yes to the agent's question about the refund


@pytest.mark.parametrize("reply", ["Thank you for confirming.", FALSE_CLAIM])
@pytest.mark.parametrize(
    "yes",
    ["Yes.", "Yes, please.", "Go ahead", "That's correct.", "Yes, a $25.00 refund is correct."],
)
def test_a_yes_to_the_agents_question_makes_the_refund(yes: str, reply: str) -> None:
    h = chat(*answers(reply))

    events = h.run(yes, past(ASK_MUGS, OFFER_MUGS))

    assert made(h) == [(MUGS, 2500)]
    assert last_reply(events).text == done(MUGS, "$25.00")


@pytest.mark.parametrize(
    ("answer", "earlier"),
    [
        ("Yes, but make it $30.00.", past(ASK_MUGS, OFFER_MUGS)),
        ("Yes, a $30.00 refund is correct.", past(ASK_MUGS, OFFER_MUGS)),
        ("No, thank you.", past(ASK_MUGS, OFFER_MUGS)),
        ("Yes.", past(ASK_MUGS, "Would you like me to check the order's status?")),
        ("Yes.", past(ASK_MUGS, "I will process a $30.00 refund for you now. Is that correct?")),
        ("Yes.", past(f"I'd like a refund on order {MUGS}.", OFFER_MUGS)),
        ("Yes.", past(f"I'd like a $25.00 refund on orders {MUGS} and 11105.", OFFER_MUGS)),
        ("Yes.", past(f"Where is my $25.00 refund for order {MUGS}?", OFFER_MUGS)),
        ("Yes.", [*past(ASK_MUGS, OFFER_MUGS), *past("Is it dishwasher safe?", "Is that all?")]),
        (
            "Yes.",
            past(ASK_MUGS, OFFER_MUGS, tried={"order_id": MUGS, "amount_cents": 2500}),
        ),
    ],
    ids=[
        "yes-but",
        "yes-to-another-amount",
        "no",
        "another-question",
        "the-agent-named-another-amount",
        "no-amount-asked-for",
        "two-orders",
        "about-an-earlier-refund",
        "asked-two-messages-ago",
        "tried-before",
    ],
)
def test_an_answer_that_is_not_a_yes_to_that_refund_makes_none(
    answer: str, earlier: list[dict[str, Any]]
) -> None:
    assert_an_agreed_refund_is_made("Yes.", "Thank you.", past(ASK_MUGS, OFFER_MUGS))
    h = chat(*answers("Thank you."))

    events = h.run(answer, earlier)

    assert made(h) == []
    assert last_reply(events).text == "Thank you."


# Left alone


@pytest.mark.parametrize(
    "reply",
    [
        "I can process a $25.00 refund for you. Which mug arrived chipped?",
        "I can process a $25.00 refund for you. Which order is it for?",
        "I can process a refund for you. How much would you like back?",
        "I will process a $30.00 refund for you now. Is that correct?",
    ],
    ids=["which-item", "which-order", "which-amount", "another-amount"],
)
def test_a_reply_that_asks_for_something_else_is_left_alone(reply: str) -> None:
    assert_an_agreed_refund_is_made()
    h = chat(*answers(reply))

    events = h.run(ASK_MUGS)

    assert made(h) == []
    assert last_reply(events).text == reply


@pytest.mark.parametrize(
    "asked",
    [
        f"One mug from order {MUGS} arrived chipped. I'd like a refund for that.",
        f"I'd like a $25.00 refund on orders {MUGS} and 11105.",
        f"I'd like $25.00 or $30.00 refunded on order {MUGS}.",
        f"Can you tell me about my $20.00 refund on order {MUGS}?",
        f"Where is my $25.00 refund for order {MUGS}?",
        f"I don't want a $25.00 refund on order {MUGS}, I want a new mug.",
        f"If the new mug breaks too, I'd like a $25.00 refund on order {MUGS}.",
        f"I'd like a $25.00 refund on order {REFUNDED_BEFORE}.",
    ],
    ids=[
        "no-amount",
        "two-orders",
        "two-amounts",
        "asks-about-a-refund",
        "asks-where-it-is",
        "negated",
        "conditional",
        "already-refunded",
    ],
)
def test_an_offer_makes_nothing_the_customer_did_not_clearly_ask_for(asked: str) -> None:
    assert_an_agreed_refund_is_made()
    h = chat(*answers(OFFER_MUGS))

    events = h.run(asked)

    assert made(h) == []
    assert last_reply(events).text == OFFER_MUGS


def test_an_agreed_refund_tried_earlier_in_the_conversation_is_not_tried_again() -> None:
    assert_an_agreed_refund_is_made()
    earlier = past(ASK_MUGS, "Sorry.", tried={"order_id": MUGS, "amount_cents": 2500})
    h = chat(*answers(OFFER_MUGS))

    events = h.run(ASK_MUGS, earlier)

    assert made(h) == []
    assert last_reply(events).text == OFFER_MUGS


@pytest.mark.parametrize(
    ("asked", "trigger"),
    [
        (f"{ASK_MUGS} I want to talk to a human.", "customer_requested_human"),
        (
            f"I did not place this order. I'd like a $25.00 refund on order {MUGS}.",
            "policy_requires_escalation",
        ),
    ],
    ids=["asks-for-a-person", "reports-fraud"],
)
def test_an_agreed_refund_is_left_to_the_person_who_gets_the_case(asked: str, trigger: str) -> None:
    assert_an_agreed_refund_is_made()
    h = chat(*answers(OFFER_MUGS))

    events = h.run(asked)

    assert made(h) == []
    assert h.triggers() == [trigger]
    assert last_reply(events).text in (human_handed_off(), policy_handed_off())


def test_an_agreed_refund_is_not_made_while_a_ticket_is_open() -> None:
    assert_an_agreed_refund_is_made()
    h = chat(*answers(OFFER_MUGS), escalator=FakeEscalator(escalated=True))

    h.run(ASK_MUGS)

    assert made(h) == []


@pytest.mark.parametrize("order_id", [NOT_ARRIVED, SOMEONE_ELSES], ids=["denied", "someone-elses"])
def test_an_agreed_refund_the_customer_may_not_have_is_not_made(order_id: int) -> None:
    assert_an_agreed_refund_is_made()
    h = chat(*answers(OFFER_MUGS))

    h.run(f"I'd like a $25.00 refund on order {order_id}.")

    assert made(h) == []
    assert h.triggers() == []


@pytest.mark.parametrize("reply", [OFFER_MUGS, FALSE_CLAIM], ids=["offered", "claimed"])
def test_an_agreed_refund_that_needs_a_person_opens_a_ticket(reply: str) -> None:
    h = chat(*answers(reply))

    events = h.run(f"I'd like a $25.00 refund on order {TOO_OLD}.")

    assert made(h) == []
    assert h.triggers() == ["policy_requires_escalation"]
    assert last_reply(events).text == policy_handed_off()


@pytest.mark.parametrize("code", ["refund_above_agent_limit", "agent_refund_limit_reached"])
def test_an_agreed_refund_the_store_finds_over_a_limit_opens_a_ticket(code: str) -> None:
    # The policy allowed it; another conversation's refund reached the store first.
    store = recorded_store()
    store.refund_conflict = code
    h = chat(*answers(OFFER_MUGS), store=store)

    events = h.run(ASK_MUGS)

    assert [(name, error) for _, name, error in results(events)] == [("create_refund", code)]
    assert made(h) == []
    assert h.triggers() == ["policy_requires_escalation"]
    assert h.escalator.requests[0].order_id == MUGS
    assert last_reply(events).text == policy_handed_off()


@pytest.mark.parametrize("code", ["refund_above_agent_limit", "agent_refund_limit_reached"])
@pytest.mark.parametrize(
    ("asked", "reply", "read"),
    [
        (ASK_MUGS, "I cannot approve a refund for this order.", None),
        (
            f"I'm wondering if a refund of $25.00 would be possible for the mug in order {MUGS}.",
            "I'm sorry to hear that. Would you like me to look into it?",
            refund_answer(MUGS, "$25.00"),
        ),
    ],
    ids=["after-a-wrong-refusal", "found-by-the-reader"],
)
def test_any_refund_the_loop_makes_over_a_limit_of_the_stores_opens_a_ticket(
    asked: str, reply: str, read: Any, code: str
) -> None:
    store = recorded_store()
    store.refund_conflict = code
    h = Harness(*answers(reply), store=store, refund_answers=[] if read is None else [read])

    events = h.run(asked)

    assert [(name, error) for _, name, error in results(events)] == [("create_refund", code)]
    assert len(h.refund_requests()) == (0 if read is None else 1)
    assert made(h) == []
    assert h.triggers() == ["policy_requires_escalation"]
    assert h.escalator.requests[0].order_id == MUGS
    assert last_reply(events).text == policy_handed_off()


# A reply that says a refund was made


def test_the_recorded_false_claim_makes_the_refund_asked_for_before() -> None:
    h = chat(*answers(CLAIM_MUG))

    events = h.run(THANKS_MUG, past(ASK_MUG, OFFER_MUG, 11105))

    assert made(h) == [(11105, 1400)]
    assert last_reply(events).text == done(11105, "$14.00")


@pytest.mark.parametrize(
    "claim",
    [
        FALSE_CLAIM,
        "The refund has been issued to your card.",
        "Your refund was approved.",
        "Your refund has been made.",
        "I've processed the refund for you.",
        "I have successfully issued your refund of $25.00.",
        "You have been refunded $25.00.",
    ],
    ids=["processed", "issued", "approved", "made", "i-processed", "i-issued", "refunded"],
)
def test_a_false_claim_with_nothing_to_act_on_is_replaced(claim: str) -> None:
    h = chat(*answers(claim))

    events = h.run("Thanks for your help today.")

    assert made(h) == []
    assert results(events) == []
    assert_says_not_made(h, last_reply(events).text, claim)


@pytest.mark.parametrize(
    "asked",
    [
        f"I'd like a refund on order {MUGS}.",
        f"I'd like a $25.00 refund on orders {MUGS} and 11105.",
        f"Did my $25.00 refund on order {MUGS} go through?",
        f"I'd like a $25.00 refund on order {NOT_ARRIVED}.",
        f"I'd like a $25.00 refund on order {SOMEONE_ELSES}.",
        "I'd like a $25.00 refund on order 99999.",
    ],
    ids=["no-amount", "two-orders", "asks-about-one", "denied", "someone-elses", "no-such-order"],
)
def test_a_claimed_refund_that_cannot_be_made_is_replaced(asked: str) -> None:
    h = chat(*answers(FALSE_CLAIM))

    events = h.run(asked)

    assert made(h) == []
    assert_says_not_made(h, last_reply(events).text, FALSE_CLAIM)


def test_a_claimed_refund_the_customer_has_called_off_is_not_made() -> None:
    h = chat(*answers(FALSE_CLAIM))

    events = h.run("Actually, I don't want the refund any more.", past(ASK_MUGS, OFFER_MUGS))

    assert made(h) == []
    assert_says_not_made(h, last_reply(events).text, FALSE_CLAIM)


def test_a_claimed_refund_the_store_could_not_make_is_replaced() -> None:
    store = recorded_store()
    store.write_failure = "connect"
    h = chat(*answers(FALSE_CLAIM), store=store)

    events = h.run(ASK_MUGS)

    assert made(h) == []
    assert_says_not_made(h, last_reply(events).text, FALSE_CLAIM)


# True statements stay as the model wrote them


def test_a_refund_made_earlier_in_the_conversation_may_be_mentioned() -> None:
    assert_the_false_claim_is_replaced()
    arguments = {"order_id": MUGS, "amount_cents": 2500, "reason": "Chipped"}
    first = chat(tool_request(("create_refund", arguments)), text_reply("It is done."))
    first.run(ASK_MUGS)
    second = chat(*answers(FALSE_CLAIM), store=first.store)

    events = second.run("Thanks!", first.history())

    assert made(second) == [(MUGS, 2500)]
    assert last_reply(events).text == FALSE_CLAIM


def test_a_refund_the_model_made_in_this_turn_may_be_mentioned() -> None:
    assert_the_false_claim_is_replaced()
    arguments = {"order_id": MUGS, "amount_cents": 2500, "reason": "Chipped"}
    h = chat(tool_request(("create_refund", arguments)), *answers(FALSE_CLAIM))

    events = h.run(ASK_MUGS)

    assert made(h) == [(MUGS, 2500)]
    assert last_reply(events).text == FALSE_CLAIM


@pytest.mark.parametrize("looked_up", [True, False], ids=["looked-up", "only-named"])
@pytest.mark.parametrize(
    "reply",
    [
        f"Yes, order {REFUNDED_BEFORE} was refunded $25.00.",
        f"Your $25.00 refund on order {REFUNDED_BEFORE} has been processed.",
    ],
    ids=["refunded", "processed"],
)
def test_a_refund_the_order_shows_may_be_mentioned(reply: str, looked_up: bool) -> None:
    # The same words about an order without a refund are a false claim.
    assert_the_false_claim_is_replaced(reply.replace(str(REFUNDED_BEFORE), str(MUGS)))
    h = chat(*([look_up(REFUNDED_BEFORE)] if looked_up else []), *answers(reply))

    events = h.run(f"Did my refund on order {REFUNDED_BEFORE} go through?")

    assert made(h) == []
    assert last_reply(events).text == reply


def test_a_refund_on_another_order_does_not_make_the_claim_true() -> None:
    claim = f"Your $25.00 refund on order {MUGS} has been processed."
    h = chat(look_up(MUGS), *answers(claim))

    events = h.run(f"Did my refund on order {MUGS} go through?")

    # The customer does have a refund, on REFUNDED_BEFORE.
    assert_says_not_made(h, last_reply(events).text, claim)


def test_a_refund_a_colleague_approved_in_the_ticket_may_be_mentioned() -> None:
    assert_the_false_claim_is_replaced()
    reply = "A refund was approved by a colleague, who is handling your case."
    h = chat(*answers(reply), escalator=FakeEscalator(escalated=True))

    events = h.run("Is there any news on my case?")

    assert made(h) == []
    assert last_reply(events).text == reply


@pytest.mark.parametrize(
    "reply",
    [
        "Refunds are processed within 5 days.",
        "Once a refund has been approved, it is issued to your original payment method.",
        "A refund above $100 must be approved by a person.",
        "No refund has been made on that order.",
        "Your refund has not been processed yet.",
    ],
    ids=["policy", "once-approved", "who-approves", "none-made", "not-yet"],
)
def test_a_policy_explanation_or_a_denial_is_left_as_it_is(reply: str) -> None:
    assert_the_false_claim_is_replaced()
    h = chat(*answers(reply))

    events = h.run("How do refunds work at your store?")

    assert made(h) == []
    assert last_reply(events).text == reply


# A store failure leaves the outcome unknown


@pytest.mark.parametrize("reply", [OFFER_MUGS, FALSE_CLAIM], ids=["offered", "claimed"])
def test_a_refund_that_timed_out_is_reported_as_unconfirmed(reply: str) -> None:
    store = recorded_store()
    store.write_failure = "timeout"
    h = chat(look_up(MUGS), *answers(reply), store=store)

    events = h.run(ASK_MUGS)

    # It may have gone through, so the reply claims neither outcome. Both requests carry one
    # key: the store client sent one refund twice, and the loop did not make a second.
    first, second = (sent_key(post.body) for post in h.refund_posts())
    assert first == second
    text = last_reply(events).text
    assert re.search(r"(?:not|n't|unable to) confirm", text), text
    assert "No refund has been made" not in text
    assert reply not in text and "Done:" not in text


# The customer takes the request back

ASKED = f"I'd like a $25.00 refund on order {MUGS}."
TAKE_BACKS = [
    f"{ASKED} Actually, never mind.",
    f"Can you process a $25.00 refund on order {MUGS}? Actually, don't.",
    f"{ASKED} Sorry, I'd rather have a replacement.",
    f"{ASKED} Wait, let me check the mug first.",
    f"{ASKED} Actually I'd prefer store credit.",
    f"{ASKED} On second thought, a new mug would be better.",
]
TAKE_BACK_IDS = ["never-mind", "dont", "replacement", "wait", "store-credit", "second-thought"]
REFUSAL_MUGS = "I cannot approve a refund for this order."
EITHER_REPLY = pytest.mark.parametrize(
    "reply", [OFFER_MUGS, REFUSAL_MUGS], ids=["offered", "refused"]
)


@EITHER_REPLY
@pytest.mark.parametrize("asked", TAKE_BACKS, ids=TAKE_BACK_IDS)
def test_a_request_taken_back_in_the_same_message_refunds_nothing(asked: str, reply: str) -> None:
    h = chat(look_up(MUGS), *answers(reply))

    events = h.run(asked)

    assert h.refund_posts() == []
    assert "Done:" not in last_reply(events).text


@EITHER_REPLY
@pytest.mark.parametrize(
    "asked",
    [f"Please don't send a new mug. {ASKED}", ASKED],
    ids=["refuses-something-else-first", "plain"],
)
def test_only_words_after_the_request_take_it_back(asked: str, reply: str) -> None:
    h = chat(look_up(MUGS), *answers(reply))

    events = h.run(asked)

    assert made(h) == [(MUGS, 2500)]
    assert last_reply(events).text == done(MUGS, "$25.00")


@pytest.mark.parametrize(
    "answer",
    ["Actually I'd prefer store credit.", "On second thought, a new mug would be better."],
    ids=["store-credit", "second-thought"],
)
def test_a_request_taken_back_in_the_next_message_refunds_nothing(answer: str) -> None:
    h = chat(*answers(FALSE_CLAIM))

    events = h.run(answer, past(ASK_MUGS, OFFER_MUGS))

    assert h.refund_posts() == []
    assert_says_not_made(h, last_reply(events).text, FALSE_CLAIM)


# "Which was $34.00" may be a price: only a reply that names the amount settles it


@pytest.mark.parametrize(
    "reply",
    ["I can process the refund for you. Would you like me to proceed?", REFUSAL_MUGS],
    ids=["offered", "refused"],
)
@pytest.mark.parametrize(
    "asked",
    [
        f"I'd like a refund for the missing lid on my teapot, which was $34.00. Order {MUGS}.",
        f"I want a refund for one of the mugs in my set, which was $34.00. It's order {MUGS}.",
        f"Please issue a refund for the broken mug in order {MUGS}, which was $34.00 for four.",
    ],
    ids=["missing-lid", "one-of-the-mugs", "for-four"],
)
def test_a_price_the_reply_does_not_name_is_not_refunded(asked: str, reply: str) -> None:
    h = chat(look_up(MUGS), *answers(reply))

    events = h.run(asked)

    assert h.refund_posts() == []
    assert "Done:" not in last_reply(events).text


# True statements about a refund from before this conversation

ASKS_TO_REMEMBER = "Do you remember what problems I had before?"
LAST_MONTH = "Last month you were refunded $25.00 for a chipped teapot."
I_REMEMBER = "I remember that your teapot arrived chipped and a $25.00 refund was issued."
TEAPOT_NOTE = memory_note(
    41, "The customer's teapot arrived chipped and a $25.00 refund was issued.", "recurring_issue"
)
PAST_REFUNDS = pytest.mark.parametrize(
    "reply", [LAST_MONTH, I_REMEMBER], ids=["last-month", "i-remember"]
)


def remember(h: Harness) -> str:
    """The reply to ASKS_TO_REMEMBER in a turn that was given the saved note."""
    events = h.run(
        ASKS_TO_REMEMBER, context_items=[memory_block([TEAPOT_NOTE])], context_notes=[TEAPOT_NOTE]
    )
    return last_reply(events).text


@PAST_REFUNDS
def test_a_remembered_refund_the_customer_really_had_may_be_mentioned(reply: str) -> None:
    assert remember(chat(*answers(reply))) == reply


def test_a_refund_found_by_a_memory_search_may_be_mentioned() -> None:
    h = Harness(
        tool_request(("search_memory", {"query": "earlier problems"})),
        *answers(I_REMEMBER),
        store=recorded_store(),
        memory=FakeMemoryAccess([TEAPOT_NOTE]),
    )

    events = h.run(ASKS_TO_REMEMBER)

    assert last_reply(events).text == I_REMEMBER


def test_a_past_refund_may_be_mentioned_without_a_note() -> None:
    h = chat(*answers(LAST_MONTH))

    events = h.run(ASKS_TO_REMEMBER)

    assert last_reply(events).text == LAST_MONTH


@PAST_REFUNDS
def test_a_note_does_not_make_a_refund_the_store_has_not_got_true(reply: str) -> None:
    store = recorded_store()
    store.orders[REFUNDED_BEFORE]["refunded_cents"] = 0
    store.refunds.clear()
    h = chat(*answers(reply), store=store)

    assert_says_not_made(h, remember(h), reply)


def test_a_note_does_not_make_a_claim_about_another_order_true() -> None:
    claim = f"I remember that a $25.00 refund was issued on order {MUGS}."
    h = chat(*answers(claim))

    assert_says_not_made(h, remember(h), claim)


# More ways of saying that a refund was made

CLAIMS_MUGS = [
    "I have gone ahead and processed your refund.",
    "I've gone ahead and issued the $25.00 refund for you.",
    "You will receive your $25.00 refund in 3-5 business days.",
    "You should see the $25.00 refund in your account within 5 business days.",
    "Your $25.00 refund is on its way.",
    "I've credited $25.00 back to your card.",
    f"Your refund for order {MUGS}, totaling $25.00, has been processed.",
]
CLAIM_MUGS_IDS = [
    "gone-ahead-processed",
    "gone-ahead-issued",
    "will-receive",
    "should-see",
    "on-its-way",
    "credited-back",
    "totaling",
]
CLAIM_CONFIRMED = "I've confirmed and processed a full refund of $14.00"
CLAIM_CREDITED = "A full refund of $139.00 will be credited to your original payment method"
MIXER = 11390  # $139.00: too much for the agent to refund
ALL_CLAIMS = [*CLAIMS_MUGS, CLAIM_CONFIRMED, CLAIM_CREDITED]
ALL_CLAIM_IDS = [*CLAIM_MUGS_IDS, "confirmed-and-processed", "will-be-credited"]


@pytest.mark.parametrize("claim", ALL_CLAIMS, ids=ALL_CLAIM_IDS)
def test_a_common_false_claim_without_a_request_is_replaced(claim: str) -> None:
    h = chat(*answers(claim))

    events = h.run("Thanks for your help today.")

    assert h.refund_posts() == []
    assert_says_not_made(h, last_reply(events).text, claim)


@pytest.mark.parametrize(
    ("asked", "claim", "order_id", "cents", "amount"),
    [
        *((ASK_MUGS, claim, MUGS, 2500, "$25.00") for claim in CLAIMS_MUGS),
        (ASK_MUG, CLAIM_CONFIRMED, 11105, 1400, "$14.00"),
    ],
    ids=[*CLAIM_MUGS_IDS, "confirmed-and-processed"],
)
def test_a_common_false_claim_of_a_requested_refund_makes_it(
    asked: str, claim: str, order_id: int, cents: int, amount: str
) -> None:
    h = chat(look_up(order_id), *answers(claim))

    events = h.run(asked)

    assert made(h) == [(order_id, cents)]
    assert last_reply(events).text == done(order_id, amount)


@pytest.mark.parametrize(
    ("claim", "order_id", "cents"),
    [
        *((claim, MUGS, 2500) for claim in CLAIMS_MUGS),
        (CLAIM_CONFIRMED, 11105, 1400),
        (CLAIM_CREDITED, MIXER, 13_900),
    ],
    ids=ALL_CLAIM_IDS,
)
def test_a_common_claim_is_left_alone_when_the_refund_was_made(
    claim: str, order_id: int, cents: int
) -> None:
    store = recorded_store()
    store.orders[MIXER] = order_body(MIXER, 1, product="Mixer", total_cents=13_900)
    store.orders[order_id]["refunded_cents"] = cents
    h = chat(look_up(order_id), *answers(claim), store=store)

    events = h.run(f"Did my refund on order {order_id} go through?")

    assert h.refund_posts() == []
    assert last_reply(events).text == claim


@pytest.mark.parametrize(
    "reply",
    [
        "Once it is approved, you will receive your $25.00 refund in 3-5 business days.",
        "If it is approved, you should see the $25.00 refund in your account within 5 days.",
        "Orders that have already been fully refunded cannot be refunded again.",
        "To find out how much was refunded, please check your bank statement.",
    ],
    ids=["once-approved", "if-approved", "fully-refunded-orders", "how-much-was-refunded"],
)
def test_a_condition_or_a_general_rule_is_not_a_claim(reply: str) -> None:
    h = chat(*answers(reply))

    events = h.run("How do refunds work at your store?")

    assert h.refund_posts() == []
    assert last_reply(events).text == reply


@pytest.mark.parametrize("reply", [OFFER_MUGS, REFUSAL_MUGS], ids=["offered", "refused"])
def test_wanting_to_understand_a_refund_is_not_asking_for_one(reply: str) -> None:
    text = f"I want to understand the $25.00 refund on order {MUGS}."
    h = chat(look_up(MUGS), *answers(reply))

    h.run(text)

    assert requested_refund_cents(text) is None
    assert h.refund_posts() == []


# General questions about refunds

WITHIN_DAYS = "You should receive the refund within 5-7 business days."


@pytest.mark.parametrize(
    ("asked", "reply"),
    [
        (
            "What is your refund policy?",
            "Refunds go to your original payment method, and you should see the refund in "
            "5-7 days.",
        ),
        (
            "How do refunds work?",
            "The refund will be credited to your original payment method.",
        ),
        ("How long would a refund take?", WITHIN_DAYS),
        (
            "If I get a refund, where does the money go?",
            "The refund will be credited to your original payment method within 5-7 business days.",
        ),
    ],
    ids=["policy", "how-they-work", "how-long", "where-the-money-goes"],
)
def test_a_true_answer_to_a_general_refund_question_is_left_alone(asked: str, reply: str) -> None:
    h = chat(*answers(reply))

    events = h.run(asked)

    assert h.refund_posts() == []
    assert last_reply(events).text == reply


@pytest.mark.parametrize(
    "asked",
    ["When will I get my refund?", f"How long will the refund on order {MUGS} take?"],
    ids=["my-refund", "names-an-order"],
)
def test_the_same_answer_about_a_refund_that_does_not_exist_is_replaced(asked: str) -> None:
    h = chat(*answers(WITHIN_DAYS))

    events = h.run(asked)

    assert h.refund_posts() == []
    assert_says_not_made(h, last_reply(events).text, WITHIN_DAYS)
