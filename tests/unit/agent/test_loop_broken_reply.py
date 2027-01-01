"""A broken reply is retried once and never reaches the customer (feature 23, part 3).

A reply is broken when it is text with no tool call and it starts with a blank line, or
holds a <tool_call> or </tool_call> tag. It is held back and the model is asked once more,
with a short fixed instruction added to the end of the instructions. The broken text itself
is not put back into that request. The extra call is the same one a turn may spend on an
announced action (test_loop_follow_through.py), so a turn never makes two.

If the second answer is broken or empty too, the customer gets a fixed message asking them
to say it again. A tag in text written next to a valid tool call is dropped before saving,
because the saved conversation is shown again on reload.

The names this feature adds are imported inside functions, so a missing one fails the tests
that use it and not the whole test run.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from agent.llm import assistant_item, classify_output_items, user_item
from agent.loop import FAILURE_MESSAGE, MAX_TOOL_ROUNDS, ReplyEvent
from agent.prompts import follow_through_prompt
from agent.tools import TOOLS
from tests.agent_fakes import (
    FakeEscalator,
    permanent,
    text_reply,
    tool_request,
    transient,
)
from tests.unit.agent.loop_harness import (
    CANCELLED_ORDER,
    INSTRUCTIONS,
    LARGE_ORDER,
    SMALL_ORDER,
    Harness,
    handed_off,
    human_handed_off,
    last_reply,
    refund,
    results,
)

QUESTION = f"Where is my order {LARGE_ORDER}?"
ANSWER = f"Order {LARGE_ORDER} was delivered on December 6."
LOOKUP_DRAFT = f"Let me check the status of your order {LARGE_ORDER} for you."
TAGGED = '<tool_call>\n{"name": "get_order", "arguments": {"order_id": 1001}}\n</tool_call>'
NEVER = "never reached"
PROMPT_FILE = Path(__file__).resolve().parents[3] / "agent" / "prompts" / "broken_reply.md"

BROKEN = pytest.mark.parametrize(
    "broken",
    [
        "\n\nYour order was delivered.",
        " \n\nYour order was delivered.",
        TAGGED,
        "Let me see. <tool_call>",
        "Your order was delivered.</tool_call>",
        "<TOOL_CALL>{}</TOOL_CALL>",
        "<|tool_call|>{}",
        "<|TOOL_CALL|>{}",
        "<tool_response>\n{}",
        "Your order was delivered.</tool_response>",
        "<Tool_Response>{}</Tool_Response>",
        "<function=get_order>",
        "Let me see. <FUNCTION=get_order>",
    ],
    ids=[
        "blank-line",
        "space-then-blank",
        "tag-pair",
        "open-tag",
        "close-tag",
        "upper-case",
        "pipe-tag",
        "pipe-tag-upper-case",
        "response-tag",
        "close-response-tag",
        "response-mixed-case",
        "function-tag",
        "function-tag-upper-case",
    ],
)


def broken_message() -> str:
    from agent.loop import BROKEN_REPLY_MESSAGE

    return BROKEN_REPLY_MESSAGE


def with_retry_prompt(instructions: str) -> str:
    from agent.prompts import with_broken_reply

    return with_broken_reply(instructions)


def is_broken(text: str) -> bool:
    from agent.announcements import is_broken_reply

    return is_broken_reply(text)


def look_up(call_id: str = "c1", text: str = "") -> Any:
    return tool_request(("get_order", {"order_id": LARGE_ORDER}), call_ids=[call_id], text=text)


def lookups(count: int) -> list[Any]:
    return [tool_request(("list_orders", {}), call_ids=[f"l{n}"]) for n in range(count)]


# What counts as broken


@BROKEN
def test_a_blank_start_or_a_tag_is_broken(broken: str) -> None:
    assert is_broken(broken)


@pytest.mark.parametrize(
    "text",
    [
        ANSWER,
        "Here are your orders:\n\n- 1001\n- 1002",
        "  Your order was delivered.",
        "Your order was delivered.\n\n",
        "I can call you a taxi, but not a tool.",
        "The total is < $100 and > $50.",
        '{"name": "get_order", "arguments": {"order_id": 1001}}',
        "The main function = lighting your desk.",
    ],
    ids=[
        "plain",
        "blank-line-inside",
        "leading-spaces",
        "blank-end",
        "words",
        "angle-brackets",
        "raw-json",
        "function-in-words",
    ],
)
def test_an_ordinary_reply_is_not_broken(text: str) -> None:
    assert not is_broken(text)


# Held back and asked once more


@BROKEN
def test_a_broken_reply_is_held_back_and_the_next_one_is_sent(broken: str) -> None:
    h = Harness(text_reply(broken), text_reply(ANSWER), text_reply(NEVER))

    events = h.run(QUESTION)

    assert events == [ReplyEvent(ANSWER, "answered")]
    assert h.calls() == 2


def test_a_broken_reply_is_not_saved() -> None:
    final = text_reply(ANSWER)
    h = Harness(text_reply(TAGGED), final)

    h.run(QUESTION)

    assert h.recorder.items == [user_item(QUESTION), *classify_output_items(final.output_items)]


def test_the_retry_adds_the_instruction_and_leaves_the_broken_text_out() -> None:
    h = Harness(text_reply(TAGGED), text_reply(ANSWER))

    h.run(QUESTION)

    first, second = h.model.requests
    assert second.instructions == with_retry_prompt(INSTRUCTIONS)
    assert second.instructions.startswith(INSTRUCTIONS)
    assert second.input == first.input
    assert second.tools == first.tools


def test_the_next_turn_sees_neither_the_broken_reply_nor_the_instruction() -> None:
    h = Harness(text_reply(TAGGED), text_reply(ANSWER))
    h.run(QUESTION)

    h.next_turn("Thanks!", text_reply("You're welcome."))

    request = h.model.requests[-1]
    assert request.instructions == INSTRUCTIONS
    assert "<tool_call>" not in json.dumps(request.input)


def test_both_calls_are_recorded_as_turn_calls() -> None:
    h = Harness(text_reply(TAGGED), text_reply(ANSWER))

    h.run(QUESTION)

    assert [c.status for c in h.recorder.model_calls] == ["ok", "ok"]
    assert h.recorder.purposes == ["turn", "turn"]


def test_tool_calls_from_the_retry_run_as_a_normal_round() -> None:
    h = Harness(text_reply(TAGGED), look_up(), text_reply(ANSWER))

    events = h.run(QUESTION)

    assert results(events) == [("c1", "get_order", None)]
    assert last_reply(events) == ReplyEvent(ANSWER, "answered")
    assert h.model.requests[2].instructions == INSTRUCTIONS


def test_a_broken_reply_after_a_tool_round_is_retried() -> None:
    h = Harness(look_up(), text_reply(TAGGED), text_reply(ANSWER))

    events = h.run(QUESTION)

    assert last_reply(events) == ReplyEvent(ANSWER, "answered")
    assert h.calls() == 3


# Broken or empty again


@pytest.mark.parametrize(
    "second",
    ["", "  \n\t ", TAGGED, "\n\nHello."],
    ids=["empty", "whitespace", "tag", "blank-start"],
)
def test_a_second_bad_answer_sends_the_fixed_message(second: str) -> None:
    h = Harness(text_reply(TAGGED), text_reply(second), text_reply(NEVER))

    events = h.run(QUESTION)

    assert events == [ReplyEvent(broken_message(), "model_failure")]
    assert h.recorder.items == [user_item(QUESTION), assistant_item(broken_message())]
    assert h.calls() == 2


def test_the_fixed_message_asks_to_say_it_again_and_promises_nothing() -> None:
    message = broken_message()

    assert "again" in message.lower()
    assert "person" not in message.lower()
    assert "tool_call" not in message
    assert message != FAILURE_MESSAGE


def test_the_fixed_message_opens_no_ticket() -> None:
    h = Harness(text_reply(TAGGED), text_reply(TAGGED))

    events = h.run(QUESTION)

    assert last_reply(events).text == broken_message()
    assert h.escalator.requests == []


def test_a_broken_reply_that_also_announces_is_never_used_as_the_fallback() -> None:
    h = Harness(text_reply(f"\n\n{LOOKUP_DRAFT}"), text_reply(""))

    events = h.run(QUESTION)

    assert events == [ReplyEvent(broken_message(), "model_failure")]
    assert LOOKUP_DRAFT not in h.recorded_text()


# The one extra call a turn may make is shared with announced actions


def test_an_announced_draft_is_sent_when_the_extra_answer_is_broken() -> None:
    h = Harness(text_reply(LOOKUP_DRAFT), text_reply(TAGGED), text_reply(NEVER))

    events = h.run(QUESTION)

    assert events == [ReplyEvent(LOOKUP_DRAFT, "answered")]
    assert "tool_call" not in h.recorded_text()
    assert h.calls() == 2


def test_an_announcement_after_a_broken_reply_gets_no_second_extra_call() -> None:
    h = Harness(text_reply(TAGGED), text_reply(LOOKUP_DRAFT), text_reply(NEVER))

    events = h.run(QUESTION)

    assert events == [ReplyEvent(LOOKUP_DRAFT, "answered")]
    assert h.calls() == 2


@pytest.mark.parametrize("first", [TAGGED, LOOKUP_DRAFT], ids=["broken", "announced"])
def test_a_broken_reply_after_the_extra_round_ran_a_tool_gets_no_second_call(first: str) -> None:
    h = Harness(text_reply(first), look_up(), text_reply(TAGGED), text_reply(NEVER))

    events = h.run(QUESTION)

    assert last_reply(events) == ReplyEvent(broken_message(), "model_failure")
    assert h.calls() == 3
    assert "tool_call>" not in h.recorded_text()


def test_each_turn_gets_its_own_retry() -> None:
    h = Harness(text_reply(TAGGED), text_reply(ANSWER))
    h.run(QUESTION)

    events = h.next_turn("And now?", text_reply("\n\nHm."), text_reply("It is the same."))

    assert events == [ReplyEvent("It is the same.", "answered")]


# The last round


def test_a_broken_reply_in_the_last_round_sends_the_fixed_message() -> None:
    h = Harness(*lookups(MAX_TOOL_ROUNDS), text_reply(TAGGED), text_reply(NEVER))

    events = h.run(QUESTION)

    assert last_reply(events) == ReplyEvent(broken_message(), "model_failure")
    assert h.calls() == MAX_TOOL_ROUNDS + 1


def test_a_broken_reply_one_round_before_the_last_is_retried() -> None:
    h = Harness(*lookups(MAX_TOOL_ROUNDS - 1), text_reply(TAGGED), text_reply(ANSWER))

    events = h.run(QUESTION)

    assert last_reply(events) == ReplyEvent(ANSWER, "answered")


# The model fails on the retry


@pytest.mark.parametrize(
    "steps",
    [[permanent()], [transient(), transient(), transient()]],
    ids=["permanent", "three-transient"],
)
def test_a_failing_retry_hands_off_and_the_broken_text_goes_nowhere(steps: list[Exception]) -> None:
    h = Harness(text_reply(TAGGED), *steps)

    events = h.run(QUESTION)

    assert events == [ReplyEvent(handed_off(), "model_failure")]
    assert h.triggers() == ["model_failure"]
    assert "tool_call>" not in h.recorded_text()
    assert "tool_call>" not in json.dumps(h.escalator.pendings)


# The other checks run on the result


@pytest.mark.parametrize("second", [ANSWER, TAGGED], ids=["fine", "broken"])
def test_a_request_for_a_person_is_still_met_after_a_broken_reply(second: str) -> None:
    h = Harness(text_reply(TAGGED), text_reply(second))

    events = h.run("I want to talk to a person.")

    assert h.calls() == 2
    assert h.triggers() == ["customer_requested_human"]
    assert events == [ReplyEvent(human_handed_off(), "answered")]


def test_a_wrong_refusal_in_the_second_reply_is_still_corrected() -> None:
    h = Harness(text_reply(TAGGED), text_reply("I cannot refund this order."))

    events = h.run(f"Please refund $45 on order {SMALL_ORDER}.")

    assert [w.body["amount_cents"] for w in h.refund_posts()] == [4500]
    assert last_reply(events).text.startswith("Done: I've refunded $45.00")


def test_a_broken_reply_while_a_person_has_the_case_opens_no_second_ticket() -> None:
    h = Harness(text_reply(TAGGED), text_reply(TAGGED), escalator=FakeEscalator(escalated=True))

    events = h.run(QUESTION)

    assert last_reply(events).text == broken_message()
    assert h.escalator.requests == []


# A tag next to a valid tool call


def test_tagged_text_next_to_a_tool_call_is_not_saved_but_the_call_is() -> None:
    h = Harness(look_up(text=TAGGED), text_reply(ANSWER))

    events = h.run(QUESTION)

    assert last_reply(events) == ReplyEvent(ANSWER, "answered")
    assert "tool_call>" not in h.recorded_text()
    assert [item.kind for item in h.recorder.items] == [
        "user",
        "tool_call",
        "tool_result",
        "assistant",
    ]


def test_tagged_text_next_to_a_tool_call_is_not_sent_back_to_the_model() -> None:
    h = Harness(look_up(text=TAGGED), text_reply(ANSWER))

    h.run(QUESTION)

    sent = h.model.requests[1].input
    assert "tool_call>" not in json.dumps(sent)
    assert [item.get("type") for item in sent[1:]] == ["function_call", "function_call_output"]


def test_ordinary_text_next_to_a_tool_call_is_still_saved() -> None:
    h = Harness(look_up(text="One moment."), text_reply(ANSWER))

    h.run(QUESTION)

    assert "One moment." in h.recorded_text()


# The instruction: fixed, short text from its own file


def test_the_instruction_is_read_from_its_markdown_file() -> None:
    text = PROMPT_FILE.read_text(encoding="utf-8").strip()

    assert with_retry_prompt("Rules.") == f"Rules.\n\n{text}"


def test_the_instruction_is_fixed_and_no_longer_than_the_follow_up() -> None:
    added = with_retry_prompt("")

    assert added.strip()
    # The follow-up request, draft included, is already the largest extra request a turn
    # makes, so a shorter instruction and no draft never make a larger one.
    assert len(added) <= len(f"\n\n{follow_through_prompt()}")
    assert "{" not in added
    assert "<tool_call" not in added.lower()
    assert [tool.name for tool in TOOLS if tool.name in added] == []
    assert not any(character.isdigit() for character in added)


@pytest.mark.parametrize(
    "tag",
    ["<|tool_call|>", "<tool_response>", "</tool_response>", "<function=get_order>"],
)
def test_the_other_tags_next_to_a_tool_call_are_not_saved(tag: str) -> None:
    h = Harness(look_up(text=f"{tag}{{}}"), text_reply(ANSWER))

    events = h.run(QUESTION)

    assert last_reply(events) == ReplyEvent(ANSWER, "answered")
    assert tag not in h.recorded_text()


# A refund was made before the replies broke: the customer is told, not asked to repeat it

REFUND_ASK = f"Please refund $20 on order {SMALL_ORDER} for the scratch."


def refund_call(order_id: int = SMALL_ORDER) -> Any:
    return tool_request(("create_refund", refund(order_id, 2000)), call_ids=["r1"])


@pytest.mark.parametrize("second", [TAGGED, "\n\nHello.", ""], ids=["tag", "blank-start", "empty"])
def test_a_refund_made_this_turn_is_confirmed_when_the_replies_are_broken(second: str) -> None:
    h = Harness(refund_call(), text_reply(TAGGED), text_reply(second), text_reply(NEVER))

    reply = last_reply(h.run(REFUND_ASK))

    assert [w.body["amount_cents"] for w in h.refund_posts()] == [2000]
    assert reply.text != broken_message()
    assert "$20.00" in reply.text
    assert str(SMALL_ORDER) in reply.text
    assert "again" not in reply.text.lower()
    assert h.recorder.items[-1] == assistant_item(reply.text)


def test_a_refund_before_a_broken_reply_in_the_last_round_is_confirmed() -> None:
    h = Harness(refund_call(), *lookups(MAX_TOOL_ROUNDS - 1), text_reply(TAGGED))

    reply = last_reply(h.run(REFUND_ASK))

    assert reply.text != broken_message()
    assert "$20.00" in reply.text


def test_a_good_reply_after_the_refund_is_sent_as_it_is() -> None:
    h = Harness(refund_call(), text_reply(TAGGED), text_reply("Your $20.00 is on its way."))

    events = h.run(REFUND_ASK)

    assert last_reply(events) == ReplyEvent("Your $20.00 is on its way.", "answered")


def test_a_refused_refund_is_not_confirmed_when_the_replies_are_broken() -> None:
    h = Harness(refund_call(CANCELLED_ORDER), text_reply(TAGGED), text_reply(TAGGED))

    events = h.run(f"Please refund $20 on order {CANCELLED_ORDER}.")

    assert h.refund_posts() == []
    assert last_reply(events).text == broken_message()


def test_a_refund_from_an_earlier_turn_is_not_confirmed_again() -> None:
    h = Harness(refund_call(), text_reply("Your $20.00 is on its way."))
    h.run(REFUND_ASK)

    events = h.next_turn(QUESTION, text_reply(TAGGED), text_reply(TAGGED))

    assert last_reply(events).text == broken_message()


@pytest.mark.parametrize("second", [TAGGED, ""], ids=["broken", "empty"])
def test_a_refund_is_confirmed_when_an_announced_draft_is_followed_by_no_usable_reply(
    second: str,
) -> None:
    h = Harness(refund_call(), text_reply("Let me check your order."), text_reply(second))

    reply = last_reply(h.run(REFUND_ASK))

    assert h.calls() == 3
    assert len(h.refund_posts()) == 1
    assert "$20.00" in reply.text
    assert str(SMALL_ORDER) in reply.text
