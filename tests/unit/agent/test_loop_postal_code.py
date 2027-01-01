"""The loop tells the address tool what the customer typed (feature 25).

A postal code counts only when it is in the customer's own messages of this conversation,
this turn's or an earlier one's, or in the messages stored from an earlier conversation
(test_tools_address_postal_code.py). The model's replies, tool results, saved notes and a
transcript replayed to the model are not the customer's words. A refused code is a question
to ask, not a failing tool and not a policy decision, so it never opens a ticket.

The order ships to Springfield, IL 62701 before any change.
"""

import json
from typing import Any

import pytest

from agent.llm import ModelResponse
from agent.loop import ReplyEvent
from agent.prompts import memory_block
from agent.tools import run_tool
from agent.tools.base import ToolContext, ToolResult
from tests.agent_fakes import (
    FakeStore,
    customer_body,
    memory_note,
    message_item,
    order_body,
    text_reply,
    tool_request,
)
from tests.unit.agent.loop_harness import Harness, handed_off, last_reply, results

ORDER = 12305
CHANGE = "change_shipping_address"
ASK = f"Please change the address on order {ORDER} to 42 Elm Street, Springfield."
QUESTION = "What is the postal code of the new address?"
CODE = "62704"


def harness(*steps: ModelResponse | Exception) -> Harness:
    store = FakeStore(
        customers=[customer_body(1, "Ada Lovelace", "ada@example.com")],
        orders=[order_body(ORDER, 1, product="Desk lamp", total_cents=4500, status="placed")],
    )
    return Harness(*steps, store=store)


def change(call_id: str = "c1", **overrides: Any) -> ModelResponse:
    """The model calls the address tool, by default with a postal code the test must place."""
    arguments = {
        "order_id": ORDER,
        "line1": "42 Elm Street",
        "line2": None,
        "city": "Springfield",
        "region": "IL",
        "postal_code": CODE,
        "country": "US",
        **overrides,
    }
    return tool_request((CHANGE, arguments), call_ids=[call_id])


def customer_item(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def saved_codes(h: Harness) -> list[str]:
    return [write.body["postal_code"] for write in h.store.writes]


def errors(events: list[Any]) -> list[str | None]:
    return [error for _, name, error in results(events) if name == CHANGE]


# What the loop passes


def test_the_tool_gets_every_customer_message_oldest_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, ...]] = []

    def spy(name: str, arguments: str, context: ToolContext) -> ToolResult:
        seen.append(context.customer_texts)
        return run_tool(name, arguments, context)

    monkeypatch.setattr("agent.loop.run_tool", spy)
    h = harness(tool_request(("get_order", {"order_id": ORDER})), text_reply("Not shipped yet."))

    h.run(
        "Third message",
        [
            customer_item("First message"),
            message_item("A reply"),
            customer_item("Second message"),
            message_item("Another reply"),
        ],
    )

    assert seen == [("First message", "Second message", "Third message")]


# Typed by the customer


def test_a_code_typed_in_this_message_is_saved() -> None:
    h = harness(change(), text_reply("It is changed."))

    events = h.run(f"{ASK} The ZIP is {CODE}.")

    assert errors(events) == [None]
    assert saved_codes(h) == [CODE]


def test_a_code_typed_in_an_earlier_turn_is_saved() -> None:
    h = harness(change(), text_reply("It is changed."))
    history = [
        customer_item(f"I moved to 42 Elm Street, Springfield, IL {CODE}."),
        message_item("Which order is this about?"),
    ]

    events = h.run(f"Order {ORDER}, please.", history)

    assert errors(events) == [None]
    assert saved_codes(h) == [CODE]


def test_the_change_is_saved_once_the_customer_answers_the_question() -> None:
    h = harness(change(), text_reply(QUESTION))
    first = h.run(ASK)

    second = h.next_turn(f"It's {CODE}.", change("c2"), text_reply("It is changed."))

    assert errors(first) == ["address_incomplete"]
    assert last_reply(first) == ReplyEvent(QUESTION, "answered")
    assert errors(second) == [None]
    assert saved_codes(h) == [CODE]


# Not typed by the customer


def test_a_made_up_code_is_refused_and_the_question_goes_out() -> None:
    h = harness(change(), text_reply(QUESTION))

    events = h.run(ASK)

    assert errors(events) == ["address_incomplete"]
    assert h.store.writes == []
    assert last_reply(events) == ReplyEvent(QUESTION, "answered")


def test_a_code_only_in_the_models_reply_is_refused_even_after_a_yes() -> None:
    h = harness(change(), text_reply(QUESTION))
    history = [
        customer_item("I moved to 42 Elm Street, Springfield."),
        message_item(f"Is that 42 Elm Street, Springfield, IL {CODE}?"),
    ]

    events = h.run("Yes.", history)

    assert errors(events) == ["address_incomplete"]
    assert h.store.writes == []


def test_a_code_only_in_a_tool_result_is_refused() -> None:
    lookup = tool_request(("get_order", {"order_id": ORDER}), call_ids=["c0"])
    # The looked-up order's own code, sent along with a new city.
    h = harness(lookup, change(city="Chicago", postal_code="62701"), text_reply(QUESTION))

    events = h.run(f"Please change the address on order {ORDER} to 42 Elm Street, Chicago.")

    assert "62701" in h.recorded_text()
    assert errors(events) == ["address_incomplete"]
    assert h.store.writes == []


def test_a_code_only_in_a_saved_note_is_refused() -> None:
    note = memory_note(51, f"The customer moved to 42 Elm Street, Springfield, IL {CODE}.")
    h = harness(change(), text_reply(QUESTION))

    events = h.run(ASK, context_items=[memory_block([note])], context_notes=[note])

    assert CODE in json.dumps(h.model.requests[0].input)
    assert errors(events) == ["address_incomplete"]
    assert h.store.writes == []


def test_a_code_only_in_a_replayed_transcript_is_refused() -> None:
    h = harness(change(), text_reply(QUESTION))

    events = h.run(ASK, context_items=[customer_item(f"My ZIP is {CODE}.")])

    assert errors(events) == ["address_incomplete"]
    assert h.store.writes == []


# It is not a failing tool


def test_two_refused_codes_in_one_turn_open_no_ticket() -> None:
    h = harness(change(), change("c2", postal_code="62705"), text_reply(QUESTION))

    events = h.run(ASK)

    assert errors(events) == ["address_incomplete", "address_incomplete"]
    assert h.escalator.requests == []
    assert last_reply(events) == ReplyEvent(QUESTION, "answered")


def test_two_refused_codes_in_two_turns_open_no_ticket() -> None:
    h = harness(change(), text_reply(QUESTION))
    first = h.run(ASK)

    second = h.next_turn("I don't remember it.", change("c2"), text_reply(QUESTION))

    assert [*errors(first), *errors(second)] == ["address_incomplete", "address_incomplete"]
    assert h.escalator.requests == []
    assert last_reply(second) == ReplyEvent(QUESTION, "answered")


@pytest.mark.parametrize(
    "asked",
    ["", " I want to talk to a human.", " Someone used my account without my permission."],
    ids=["plain", "human", "fraud"],
)
def test_guessing_up_to_the_round_limit_hands_off_like_any_turn(asked: str) -> None:
    from agent.loop import MAX_TOOL_ROUNDS

    h = harness(*(change(f"c{i}") for i in range(MAX_TOOL_ROUNDS + 1)))

    events = h.run(ASK + asked)

    assert errors(events) == ["address_incomplete"] * MAX_TOOL_ROUNDS
    assert h.triggers() == ["round_limit"]
    assert h.store.writes == []
    assert last_reply(events) == ReplyEvent(handed_off(), "tool_limit")


# What the model does not see, and what the loop calls itself


def test_a_code_typed_in_a_turn_left_out_of_the_request_is_saved() -> None:
    h = harness(change(), text_reply("It is changed."))
    history = [
        customer_item(f"I moved to 42 Elm Street, Springfield, IL {CODE}. " + "Hello. " * 500),
        message_item("Which order is this about?"),
    ]

    events = h.run(f"Order {ORDER}, please.", history, context_tokens=1000)

    assert CODE not in json.dumps(h.model.requests[0].input)
    assert errors(events) == [None]
    assert saved_codes(h) == [CODE]


def test_the_loops_own_call_passes_with_the_address_the_customer_typed() -> None:
    fields = {
        "line1": "42 Elm Street",
        "line2": None,
        "city": "Springfield",
        "region": "IL",
        "postal_code": CODE,
        "country": None,
    }
    h = harness(text_reply("Shall I go ahead?"), text_reply(json.dumps(fields)))

    events = h.run(
        f"Please change the address on order {ORDER} to 42 Elm Street, Springfield, IL {CODE}."
    )

    assert errors(events) == [None]
    assert saved_codes(h) == [CODE]


def test_the_loop_makes_the_change_once_the_address_is_whole() -> None:
    fields = {
        "line1": "42 Elm Street",
        "line2": None,
        "city": "Springfield",
        "region": "IL",
        "postal_code": CODE,
        "country": None,
    }
    h = harness(change(), text_reply(QUESTION))
    first = h.run(ASK)

    second = h.next_turn(
        f"Please change the address on order {ORDER} to 42 Elm Street, Springfield, IL {CODE}.",
        text_reply("Shall I go ahead?"),
        text_reply(json.dumps(fields)),
    )

    assert errors(first) == ["address_incomplete"]
    assert errors(second) == [None]
    assert saved_codes(h) == [CODE]
