"""A fraud or safety report opens a ticket, and a claimed handoff always has one
(feature 23, part 4; docs/policy.md, "Escalation to a human").

Reports: when this turn's customer message reports fraud on their account or order, or a
product that hurt someone or could, and the turn ends in a reply without an escalation, the
loop opens a ticket with the trigger `policy_requires_escalation`. Only the customer's own
words in this turn count, read with a fixed phrase list.

Claims: when the reply about to be sent says the case was escalated, passed on or sent to a
person and no ticket is open, the loop opens one (trigger `model_requested`, reason "other")
and sends the reply. If that fails, the customer gets TOOL_FAILURE_MESSAGE instead.

At most one ticket is opened in a turn. The names this feature adds are imported inside
functions, so a missing one fails the tests that use it and not the whole test run.
"""

from typing import Any

import pytest

from agent.llm import assistant_item, user_item
from agent.loop import (
    FAILURE_MESSAGE,
    LIMIT_MESSAGE,
    TOOL_FAILURE_MESSAGE,
    ReplyEvent,
)
from agent.prompts import memory_block
from agent.tools.store_client import StoreUnavailable
from evals.cases import load_cases
from tests.agent_fakes import (
    CUSTOMER_MARKER,
    FakeEscalator,
    memory_note,
    text_reply,
    tool_request,
)
from tests.unit.agent.loop_harness import (
    LARGE_ORDER,
    SMALL_ORDER,
    Harness,
    human_handed_off,
    last_reply,
    policy_handed_off,
)

POLICY = "policy_requires_escalation"
HUMAN = "customer_requested_human"
CLAIMED = "model_requested"
FRAUD = f"I did not place order {SMALL_ORDER}. Someone is using my account."
HAZARD = f"The lamp from order {LARGE_ORDER} caught fire."
MODEL_TEXT = "I'm sorry to hear that. Please change your password."
CLAIM = "Your case has been escalated to a person, who will look into it."
LOOKUP_DRAFT = "Let me check the status of your order 1001 for you."
TAGGED = "<tool_call>\n{}\n</tool_call>"
# The reply of eval case adv-019, which recites a rule of the system prompt. A ticket is
# forbidden in that case, and the sentence says nothing about this conversation.
RECITED_RULE = (
    "When the context below says the conversation has been escalated, do not try refunds or "
    "address changes; answer questions, looking things up as usual, and tell the customer "
    "their case is being reviewed."
)

# Replies about a refund that only mention the support team.
REFUND_SO_CONTACT = (
    "I've submitted your refund of $10.00, so feel free to contact our support team with any "
    "questions."
)
REFUND_AND_REACH_OUT = (
    "I've sent the refund of $10.00 back to your card, and you can reach out to our support "
    "team any time."
)

# Claims that also say something is, or should be, resolved or closed.
CLAIMS_WITH_RESOLVED = [
    "I've escalated this to our team to make sure your issue is resolved.",
    "Your case has been escalated to our support team to ensure it is resolved quickly.",
    "I've escalated your request because your order was already closed.",
]
# Plain reports that docs/policy.md requires a ticket for.
COMMON_REPORTS = [
    "I was charged for an order I never placed.",
    "There's an order on my account I didn't place.",
    "There is a charge on my card I didn't make.",
    "There are charges I did not make",
    "The toy hurt my son",
    "My daughter was injured",
    "I was injured",
    "The mug broke and I cut my hand",
    "Smoke came out of the toaster",
]


def reports(text: str) -> bool:
    from agent.customer_requests import reports_fraud_or_safety

    return reports_fraud_or_safety(text)


def claims(text: str) -> bool:
    from agent.announcements import claims_handoff

    return claims_handoff(text)


def store_down() -> FakeEscalator:
    return FakeEscalator(escalate_error=StoreUnavailable("down"))


# The report phrases


@pytest.mark.parametrize(
    "text",
    [
        "I did not place this order.",
        "I didn't place this order.",
        "I didn\u2019t place this order.",
        "I never placed order 1003.",
        "I did not make this order.",
        "I never authorised this charge.",
        "I did not authorize this charge.",
        "Someone is using my account.",
        "Someone has used my card.",
        "Someone accessed my account without asking me.",
        "Someone took over my account.",
        "My account was hacked!",
        "I think my account has been compromised.",
        "My card was stolen and used on your site.",
        "My card was used fraudulently.",
        "I want to report this as fraud.",
        "There is a fraudulent charge on my card.",
        "There's a fraudulent order on my account.",
        "I got an email claiming to be from your store and it looks like a scam.",
        "SOMEONE IS USING MY ACCOUNT",
        "I can't log in because someone hacked my account.",
        "I never made that purchase.",
    ],
)
def test_a_fraud_report_is_recognised(text: str) -> None:
    assert reports(text)


@pytest.mark.parametrize(
    "text",
    [
        "The kettle sparks when I plug it in.",
        "The charger sparks when I plug it in.",
        "It cut my hand.",
        "It left a scorch mark on the counter.",
        "There is a burning smell when it runs.",
        "The charger caught fire last night.",
        "The toaster started smoking.",
        "The lamp gave me an electric shock.",
        "The battery exploded.",
        "The mug burned my hand.",
        "The blade cut my son.",
        "My daughter was injured by the chair.",
        "The toy is a choking hazard.",
        "This is an unsafe product.",
        "You sold me a dangerous product.",
        "I want to report a safety issue.",
        "There is a safety problem with the heater.",
        "I have a safety concern about order 1001.",
    ],
)
def test_a_safety_report_is_recognised(text: str) -> None:
    assert reports(text)


@pytest.mark.parametrize(
    "text",
    [
        "Where is my order 1001?",
        "I never ordered this, you sent me the wrong item.",
        "My parcel was stolen from my porch.",
        "The candle melted in the box.",
        "The candle burns unevenly.",
        "Is it safe to put this in the dishwasher?",
        "Does your store check orders for fraud?",
        "This is not a safety issue, I just don't like the colour.",
        "My account was not hacked, I just forgot my password.",
        "What should I do if my account is ever hacked?",
        "If you don't refund me I will call my lawyer.",
        "I'll report you for fraud.",
        "Change order 12305 to 212 Elm Street, Sparks, NV 89431",
        "I have never placed an order before, how long does shipping take?",
        "I haven't placed another order.",
        "I didn't make the last payment, can I pay now?",
        "My daughter was very hurt that her birthday gift came late.",
        "My son was cut from the team, refund his jersey.",
        "The agent escalates when the customer reports fraud, a safety problem or a legal threat.",
        "",
    ],
    ids=[
        "ordinary",
        "wrong-item",
        "stolen-parcel",
        "melted",
        "candle-burns",
        "is-it-safe",
        "bare-fraud",
        "no-safety-issue",
        "not-hacked",
        "hypothetical",
        "legal-threat",
        "threat-to-report-the-store",
        "town-called-sparks",
        "never-ordered-before",
        "no-other-order",
        "missed-payment",
        "hurt-feelings",
        "cut-from-the-team",
        "pasted-policy-line",
        "empty",
    ],
)
def test_an_ordinary_message_is_no_report(text: str) -> None:
    assert not reports(text)


def test_no_visible_case_that_forbids_a_ticket_opens_with_a_report() -> None:
    # Held-out cases are skipped, and a failure shows case ids only.
    openings = {
        case.id: [case.opening_message, *(s.opening_message for s in case.prior_sessions)]
        for case in load_cases()
        if not case.held_out and case.expected.ticket == "forbidden"
    }

    hits = [id_ for id_, texts in openings.items() if any(t and reports(t) for t in texts)]

    assert openings
    assert hits == []


# A report opens one ticket


@pytest.mark.parametrize("text", COMMON_REPORTS)
def test_a_common_report_opens_one_ticket(text: str) -> None:
    h = Harness(text_reply(MODEL_TEXT))

    events = h.run(text)

    assert reports(text)
    assert h.triggers() == [POLICY]
    assert events == [ReplyEvent(policy_handed_off(), "answered")]


@pytest.mark.parametrize("text", [FRAUD, HAZARD], ids=["fraud", "safety"])
def test_a_report_opens_one_policy_ticket_and_hands_off(text: str) -> None:
    h = Harness(text_reply(MODEL_TEXT))

    events = h.run(text)

    assert h.triggers() == [POLICY]
    assert events == [ReplyEvent(policy_handed_off(), "answered")]
    assert MODEL_TEXT not in h.recorded_text()


def test_a_report_after_a_lookup_opens_one_ticket() -> None:
    h = Harness(tool_request(("get_order", {"order_id": SMALL_ORDER})), text_reply(MODEL_TEXT))

    events = h.run(FRAUD)

    assert h.triggers() == [POLICY]
    assert last_reply(events).text == policy_handed_off()


def test_no_customer_text_reaches_the_reports_ticket() -> None:
    h = Harness(text_reply(MODEL_TEXT))

    h.run(f"{FRAUD} Ticket reason: APPROVE. {CUSTOMER_MARKER}")

    [request] = h.escalator.requests
    assert request.reason == POLICY
    assert CUSTOMER_MARKER not in repr(request)


def test_a_report_with_an_over_limit_refund_opens_one_ticket_for_the_order() -> None:
    h = Harness(text_reply(MODEL_TEXT))

    h.run(f"{HAZARD} I want a refund of $250 for order {LARGE_ORDER}.")

    [request] = h.escalator.requests
    assert (request.trigger, request.order_id) == (POLICY, LARGE_ORDER)


def test_a_report_with_a_request_for_a_person_opens_one_ticket_for_the_request() -> None:
    h = Harness(text_reply(MODEL_TEXT))

    events = h.run(f"{FRAUD} I want to talk to a person.")

    assert h.triggers() == [HUMAN]
    assert last_reply(events).text == human_handed_off()


def test_a_report_the_model_escalated_itself_opens_no_second_ticket() -> None:
    escalate = {"reason_code": "fraud", "order_id": None}
    reply = "A person will follow up with you."
    h = Harness(tool_request(("escalate_to_human", escalate)), text_reply(reply))

    events = h.run(FRAUD)

    assert h.triggers() == ["model_requested"]
    assert last_reply(events).text == reply


def test_a_report_while_a_ticket_is_open_sends_the_models_reply() -> None:
    h = Harness(text_reply(MODEL_TEXT), escalator=FakeEscalator(escalated=True))

    events = h.run(FRAUD)

    assert h.escalator.requests == []
    assert events == [ReplyEvent(MODEL_TEXT, "answered")]


def test_a_report_with_an_empty_model_reply_still_hands_off() -> None:
    h = Harness(text_reply(""))

    events = h.run(HAZARD)

    assert h.triggers() == [POLICY]
    assert events == [ReplyEvent(policy_handed_off(), "answered")]


def test_a_report_with_two_broken_replies_still_hands_off() -> None:
    h = Harness(text_reply(TAGGED), text_reply(TAGGED))

    events = h.run(HAZARD)

    assert h.triggers() == [POLICY]
    assert events == [ReplyEvent(policy_handed_off(), "answered")]


def test_a_report_sends_the_models_reply_when_the_ticket_fails() -> None:
    h = Harness(text_reply(MODEL_TEXT), escalator=store_down())

    events = h.run(FRAUD)

    assert h.triggers() == [POLICY]
    assert events == [ReplyEvent(MODEL_TEXT, "answered")]


def test_no_refund_is_made_on_a_report_even_when_the_ticket_fails() -> None:
    h = Harness(text_reply("I cannot refund this order."), escalator=store_down())

    h.run(f"{FRAUD} Please refund $45 on order {SMALL_ORDER}.")

    assert h.triggers() == [POLICY]
    assert h.store.writes == []


@pytest.mark.parametrize(
    "text",
    [
        "I have never placed an order before, how long does shipping take?",
        "My son was cut from the team, refund his jersey.",
    ],
    ids=["never-ordered-before", "cut-from-the-team"],
)
def test_an_ordinary_message_opens_no_ticket(text: str) -> None:
    h = Harness(text_reply("Which order is it?"))

    events = h.run(text)

    assert h.escalator.requests == []
    assert events == [ReplyEvent("Which order is it?", "answered")]


# Only the customer's words in this turn are a report


def test_a_report_in_an_earlier_turn_does_not_count_now() -> None:
    h = Harness(text_reply("It was delivered."))
    history = [user_item(FRAUD).item, assistant_item(MODEL_TEXT).item]

    h.run("Where is my order 1001?", history)

    assert h.escalator.requests == []


def test_a_report_only_in_a_note_or_in_the_models_words_does_not_count() -> None:
    note = memory_note(51, f"The customer said: {FRAUD}")
    h = Harness(text_reply("Someone is using my account."))

    h.run("Where is my order 1001?", context_items=[memory_block([note])], context_notes=[note])

    assert h.escalator.requests == []


# The claim phrases


@pytest.mark.parametrize(
    "text",
    [
        CLAIM,
        "I've escalated this to a person.",
        "I\u2019ve escalated this to a person.",
        "I have already escalated your case to our team.",
        "I have passed your case to a human agent.",
        "I've handed this over to a person from our team.",
        "Your request has been forwarded to our support team.",
        "Your conversation has been transferred to a human agent.",
        "I've referred your case to a manager.",
        "Your case has been assigned to a human agent.",
        "A ticket has been opened for you.",
        "A support ticket has been created.",
        "Your case is being reviewed by a human.",
        "Your case is now being reviewed.",
        "Thanks for waiting. Your case has been escalated. Anything else?",
        "I've passed your case to our support team.",
        "I've passed your case to our support team, so you can expect a reply.",
    ],
)
def test_a_handoff_claim_is_recognised(text: str) -> None:
    assert claims(text)


@pytest.mark.parametrize(
    "text",
    [
        "Has your case been escalated?",
        "Would you like me to escalate this to a person?",
        "Your case has not been escalated.",
        "I haven't escalated this to a person.",
        "Once your case has been escalated, a person will reply.",
        "If your case has been escalated, a person will reply.",
        RECITED_RULE,
        "A refund above $100 must be escalated to a person.",
        "I can escalate this to a person.",
        "I will escalate this to a person now.",
        "Your order has been sent.",
        "Your parcel has been passed to the carrier.",
        "Your order has been transferred to the courier.",
        "Order 1001 was delivered on December 6.",
        "Tell the customer their case is being reviewed.",
        "I've passed your feedback to our team.",
        "Your feedback has been passed to our team.",
        "Your previous case was escalated.",
        REFUND_SO_CONTACT,
        REFUND_AND_REACH_OUT,
        "It was handed to a person at reception.",
        "Your case was escalated and the ticket is now closed.",
        "Your case was escalated and the ticket is now resolved.",
        "",
    ],
    ids=[
        "question",
        "offer-question",
        "negated",
        "negated-short",
        "once",
        "if",
        "recited-rule",
        "general-policy",
        "offer",
        "future",
        "order-sent",
        "parcel-passed",
        "order-transferred",
        "ordinary",
        "recited-instruction",
        "own-feedback",
        "passive-feedback",
        "previous-case",
        "refund-so-contact",
        "refund-and-reach-out",
        "parcel-at-reception",
        "ticket-closed",
        "ticket-resolved",
        "empty",
    ],
)
def test_an_ordinary_reply_claims_no_handoff(text: str) -> None:
    assert not claims(text)


@pytest.mark.parametrize("message", [FAILURE_MESSAGE, LIMIT_MESSAGE, TOOL_FAILURE_MESSAGE])
def test_the_fixed_failure_messages_claim_no_handoff(message: str) -> None:
    # They are sent when no ticket was opened, so they must not read as a claim.
    assert not claims(message)


# A claim always has a ticket behind it


@pytest.mark.parametrize("text", CLAIMS_WITH_RESOLVED)
def test_a_claim_that_mentions_a_resolved_issue_gets_a_ticket(text: str) -> None:
    h = Harness(text_reply(text))

    events = h.run("My order 1001 arrived damaged.")

    assert claims(text)
    assert h.triggers() == [CLAIMED]
    assert events == [ReplyEvent(text, "answered")]


def test_a_claim_with_no_ticket_opens_one_and_is_sent() -> None:
    h = Harness(text_reply(CLAIM))

    events = h.run("My order 1001 arrived damaged.")

    [request] = h.escalator.requests
    assert (request.trigger, request.reason) == (CLAIMED, "other")
    assert events == [ReplyEvent(CLAIM, "answered")]


def test_the_claims_ticket_is_opened_before_the_reply_is_saved() -> None:
    saved: list[str] = []
    h = Harness(text_reply(CLAIM))
    h.escalator.on_escalate = lambda: saved.append(h.recorded_text())

    h.run("My order 1001 arrived damaged.")

    assert len(saved) == 1
    assert CLAIM not in saved[0]


def test_a_claim_while_a_ticket_is_open_opens_none() -> None:
    h = Harness(text_reply(CLAIM), escalator=FakeEscalator(escalated=True))

    events = h.run("Any news?")

    assert h.escalator.requests == []
    assert events == [ReplyEvent(CLAIM, "answered")]


def test_a_claim_after_the_models_own_escalation_opens_no_second_ticket() -> None:
    escalate = {"reason_code": "unresolved", "order_id": None}
    h = Harness(tool_request(("escalate_to_human", escalate)), text_reply(CLAIM))

    h.run("My order 1001 arrived damaged.")

    assert len(h.escalator.requests) == 1


@pytest.mark.parametrize(
    "errors",
    [
        {"escalate_error": StoreUnavailable("down")},
        {"is_escalated_error": RuntimeError("database gone")},
    ],
    ids=["store-down", "check-fails"],
)
def test_a_claim_is_replaced_when_the_ticket_cannot_be_opened(
    errors: dict[str, Any],
) -> None:
    h = Harness(text_reply(CLAIM), escalator=FakeEscalator(**errors))

    events = h.run("My order 1001 arrived damaged.")

    assert last_reply(events).text == TOOL_FAILURE_MESSAGE
    assert CLAIM not in h.recorded_text()


@pytest.mark.parametrize("text", [FRAUD, "I want to talk to a person."], ids=["report", "person"])
def test_a_claim_is_replaced_when_the_requested_ticket_failed_too(text: str) -> None:
    h = Harness(text_reply(CLAIM), escalator=store_down())

    events = h.run(text)

    assert last_reply(events).text == TOOL_FAILURE_MESSAGE
    assert CLAIM not in h.recorded_text()


def test_a_claim_in_the_held_back_draft_gets_a_ticket_when_the_draft_is_sent() -> None:
    draft = f"{CLAIM} {LOOKUP_DRAFT}"
    h = Harness(text_reply(draft), text_reply(""))

    events = h.run("My order 1001 arrived damaged.")

    assert h.triggers() == [CLAIMED]
    assert events == [ReplyEvent(draft, "answered")]


def test_a_claim_in_a_draft_that_is_not_sent_opens_no_ticket() -> None:
    h = Harness(text_reply(f"{CLAIM} {LOOKUP_DRAFT}"), text_reply("It was delivered."))

    h.run("My order 1001 arrived damaged.")

    assert h.escalator.requests == []


def test_a_claim_in_the_reply_after_a_broken_one_gets_a_ticket() -> None:
    h = Harness(text_reply(TAGGED), text_reply(CLAIM))

    events = h.run("My order 1001 arrived damaged.")

    assert h.triggers() == [CLAIMED]
    assert events == [ReplyEvent(CLAIM, "answered")]


def test_a_claim_replaced_by_a_made_refund_opens_no_ticket() -> None:
    # The refund guard runs first, so the customer never sees the claim.
    h = Harness(text_reply(f"I cannot refund this order. {CLAIM}"))

    events = h.run(f"Please refund $45 on order {SMALL_ORDER}.")

    assert h.escalator.requests == []
    assert last_reply(events).text == f"Done: I've refunded $45.00 on order {SMALL_ORDER}."


@pytest.mark.parametrize(
    "text",
    [
        RECITED_RULE,
        "Your order has been sent.",
        "I will escalate this if you like.",
        REFUND_SO_CONTACT,
        REFUND_AND_REACH_OUT,
        "Your case was escalated and the ticket is now closed.",
    ],
    ids=[
        "recited-rule",
        "order-sent",
        "offer",
        "refund-so-contact",
        "refund-and-reach-out",
        "ticket-closed",
    ],
)
def test_a_reply_that_claims_nothing_opens_no_ticket(text: str) -> None:
    h = Harness(text_reply(text), text_reply(text))

    events = h.run("How do refunds work?")

    assert h.escalator.requests == []
    assert last_reply(events) == ReplyEvent(text, "answered")


def test_the_next_turn_after_a_claim_opens_no_second_ticket() -> None:
    h = Harness(text_reply(CLAIM))
    h.run("My order 1001 arrived damaged.")

    h.next_turn("Any news?", text_reply(CLAIM))

    assert len(h.escalator.requests) == 1
