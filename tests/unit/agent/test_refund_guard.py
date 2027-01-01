"""Refund eligibility is decided in code, never by the model's own arithmetic (feature 22).

In the demo of 2026-12-24 (conversation 9483) the customer asked for a refund on a $45 pen
delivered 6 days earlier. The model looked the order up, said the 30-day window had passed
and that $45 was above the $100 limit, and never called create_refund. Now get_order carries
the policy's reading (refund_check), a refund the customer asked for is made through
create_refund by the loop, and a refusal the policy would not make is corrected.
"""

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
from agent.refund_guard import order_meant
from tests.agent_fakes import FAKE_NOW, FakeEscalator, text_reply, tool_request
from tests.unit.agent.loop_harness import (
    CANCELLED_ORDER,
    LARGE_ORDER,
    OLD_ORDER,
    OTHER_CUSTOMERS_ORDER,
    SHIPPED_ORDER,
    SMALL_ORDER,
    Harness,
    last_reply,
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
