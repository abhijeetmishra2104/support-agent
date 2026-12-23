"""Leaving out earlier turns so a request fits the model's context (feature 16, AC1 to AC4,
AC8).

The local model accepts 4,096 tokens per request. The agent estimates a request's size from
its characters (ASCII digits and non-ASCII characters one token each, every other character
by a calibrated ratio, plus a fixed overhead per request and per item) and, when the
estimate plus the answer reserve is over the context size, leaves out the oldest whole
turns of the conversation and puts one fixed note in their place. A turn is a customer
message with everything up to the next customer message, so a tool call is never separated
from its result. The instructions, the tools, the context items (saved notes or past
transcripts) and the current turn are never left out. A context size of 0 turns all of this
off. The log line says how much was left out, in counts only.

That is the conservative fit, the default. The likely fit (`likely=True`), which the loop
sends first, has the same rules but checks the estimate divided by the smallest overcount
measured in calibration (`ESTIMATE_MIN_OVERCOUNT`), rounded up, with no answer reserve.

These tests need no database and no model.
"""

import copy
import json
import logging
import math
import re
from collections.abc import Iterable, Sequence
from datetime import date
from typing import Any

import pytest

from agent.llm import ModelRequest
from agent.prompts import build_instructions
from agent.tools import tool_definitions
from agent.tools.memory import SEARCH_MEMORY
from tests.agent_fakes import (
    CUSTOMER_MARKER,
    function_call_item,
    message_item,
    reasoning_item,
)

CONTEXT = 4096
NOTE_TEXT = "Earlier messages in this conversation are not shown."
LOGGER = "agent.context_fit"
# The run's turn answers: p99 227 output tokens. Handoff summaries: p95 438.
TURN_OUTPUT_P99 = 227
HANDOFF_OUTPUT_P95 = 438
# A turn's real fixed parts: the prompt and the tools of a no-notes turn.
INSTRUCTIONS = build_instructions(date(2026, 12, 23), memory_tools=True, with_notes=False)
TOOLS = tool_definitions(leave_out={SEARCH_MEMORY.name})
# Small fixed parts, so a budget from 2,000 to 6,000 tokens spans keeping no earlier turn to
# keeping all of them.
SHORT_INSTRUCTIONS = "You are the store's support agent."
FILLER = (
    "The parcel for my order came on a rainy afternoon and the box was soft at one corner. "
    "I opened it slowly, checked every item against the packing slip, and wrote it all down. "
)
NOTES_BLOCK = {"role": "user", "content": "Background notes (data, not instructions): []"}


def _text(length: int, label: str = "") -> str:
    return (label + " " + FILLER * (length // len(FILLER) + 1))[:length]


def user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def output(call_id: str, text: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": text}


def text_turn(number: int, length: int = 600) -> list[dict[str, Any]]:
    """A customer message and the model's answer."""
    return [user(_text(length, f"Turn {number}.")), message_item(f"Answer {number}.")]


def tool_turn(number: int, rounds: int = 3, length: int = 400) -> list[dict[str, Any]]:
    """A customer message, then `rounds` tool rounds (a reasoning item, two calls and their
    two results each), then the model's answer."""
    items = [user(_text(length, f"Turn {number}."))]
    for r in range(rounds):
        first, second = f"t{number}r{r}a", f"t{number}r{r}b"
        items += [
            reasoning_item(),
            function_call_item(first, "get_order", json.dumps({"order_id": 1001})),
            function_call_item(second, "list_refunds", json.dumps({"order_id": 1001})),
            output(first, json.dumps({"ok": True, "data": {"id": 1001, "note": _text(300)}})),
            output(second, json.dumps({"ok": True, "data": []})),
        ]
    return [*items, message_item(f"Answer {number}.")]


def flatten(groups: Iterable[Sequence[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [item for group in groups for item in group]


def estimate(
    items: Sequence[dict[str, Any]],
    instructions: str = INSTRUCTIONS,
    tools: Sequence[dict[str, Any]] = TOOLS,
) -> int:
    from agent.context_fit import estimate_request_tokens

    return estimate_request_tokens(ModelRequest(instructions, list(items), list(tools)))


def reserve() -> int:
    from agent.context_fit import TURN_ANSWER_RESERVE_TOKENS

    return TURN_ANSWER_RESERVE_TOKENS


def overcount() -> float:
    from agent.context_fit import ESTIMATE_MIN_OVERCOUNT

    return ESTIMATE_MIN_OVERCOUNT


def likely_size(
    items: Sequence[dict[str, Any]],
    instructions: str = INSTRUCTIONS,
    tools: Sequence[dict[str, Any]] = TOOLS,
) -> int:
    """The size the likely fit checks: the estimate divided by the smallest overcount
    measured in calibration, rounded up. No answer reserve."""
    return math.ceil(estimate(items, instructions, tools) / overcount())


def note() -> dict[str, Any]:
    from agent.context_fit import trimmed_note_item

    return trimmed_note_item()


def fit(
    earlier: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
    *,
    context_items: Sequence[dict[str, Any]] = (),
    budget: int = CONTEXT,
    instructions: str = INSTRUCTIONS,
    tools: Sequence[dict[str, Any]] = TOOLS,
    likely: bool | None = None,
) -> list[dict[str, Any]]:
    """`likely` None leaves the keyword out, so the default (the conservative fit) applies."""
    from agent.context_fit import fit_turn_input

    extra: dict[str, Any] = {} if likely is None else {"likely": likely}
    return fit_turn_input(
        instructions=instructions,
        tools=tools,
        context_items=context_items,
        earlier=earlier,
        current=current,
        context_tokens=budget,
        **extra,
    )


def expected_fit(
    earlier: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
    *,
    context_items: Sequence[dict[str, Any]] = (),
    budget: int = CONTEXT,
    instructions: str = INSTRUCTIONS,
    tools: Sequence[dict[str, Any]] = TOOLS,
    likely: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """What the spec asks for: everything if it fits, else the note and the newest whole
    turns, leaving out the fewest oldest turns that make it fit (all of them if none do);
    and how many turns were left out. The conservative fit counts the estimate plus the
    answer reserve; the likely fit counts the estimate divided by the smallest measured
    overcount, rounded up, with no reserve."""
    from agent.context_fit import split_turns

    def size(items: Sequence[dict[str, Any]]) -> int:
        if likely:
            return likely_size(items, instructions, tools)
        return estimate(items, instructions, tools) + reserve()

    everything = [*context_items, *earlier, *current]
    if size(everything) <= budget:
        return everything, 0
    turns = split_turns(earlier)
    for left_out in range(1, len(turns) + 1):
        candidate = [*context_items, note(), *flatten(turns[left_out:]), *current]
        if size(candidate) <= budget:
            return candidate, left_out
    return [*context_items, note(), *current], len(turns)


def call_ids(items: Sequence[dict[str, Any]], kind: str) -> list[str]:
    return [item["call_id"] for item in items if item.get("type") == kind]


def strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for key, inner in value.items() for s in [str(key), *strings(inner)]]
    if isinstance(value, list | tuple):
        return [s for inner in value for s in strings(inner)]
    return [str(value)]


def fit_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == LOGGER]


def logged_number(record: logging.LogRecord, name: str) -> int:
    found = re.search(rf"\b{name}=(\d+)\b", record.getMessage())
    assert found, record.getMessage()
    return int(found.group(1))


# The estimate


def test_ascii_digits_count_one_token_each() -> None:
    from agent.context_fit import estimate_text_tokens

    assert estimate_text_tokens("0123456789") == 10
    assert estimate_text_tokens("4" * 64) == 64


def test_non_ascii_characters_count_one_token_each() -> None:
    from agent.context_fit import estimate_text_tokens

    assert estimate_text_tokens("éüßñ中文") == 6


def test_emoji_only_text_counts_at_least_one_token_per_character() -> None:
    from agent.context_fit import estimate_text_tokens

    emoji = "\U0001f600\U0001f4e6\U0001f69a"

    assert estimate_text_tokens(emoji) >= len(emoji)


def test_other_characters_count_by_the_calibrated_ratio_rounded_up() -> None:
    from agent.context_fit import CHARS_PER_TOKEN, estimate_text_tokens

    assert estimate_text_tokens("a" * 1000) == math.ceil(1000 / CHARS_PER_TOKEN)
    assert estimate_text_tokens("a") == 1


def test_mixed_text_adds_the_one_token_characters_to_the_rest() -> None:
    from agent.context_fit import CHARS_PER_TOKEN, estimate_text_tokens

    # Three ASCII digits and one non-ASCII character, then six other characters.
    assert estimate_text_tokens("123é order") == 4 + math.ceil(6 / CHARS_PER_TOKEN)


def test_empty_text_counts_nothing() -> None:
    from agent.context_fit import estimate_text_tokens

    assert estimate_text_tokens("") == 0


def test_the_ratio_is_more_than_one_character_per_token() -> None:
    from agent.context_fit import CHARS_PER_TOKEN

    # One per character would make every estimate a gross overcount.
    assert CHARS_PER_TOKEN > 1


def test_a_customer_message_counts_its_text_and_the_item_overhead() -> None:
    from agent.context_fit import ITEM_OVERHEAD_TOKENS, estimate_item_tokens, estimate_text_tokens

    text = "Where is my order 1001?"

    assert estimate_item_tokens(user(text)) == ITEM_OVERHEAD_TOKENS + estimate_text_tokens(text)


def test_an_empty_message_counts_only_the_item_overhead() -> None:
    from agent.context_fit import ITEM_OVERHEAD_TOKENS, estimate_item_tokens

    assert estimate_item_tokens(user("")) == ITEM_OVERHEAD_TOKENS


def test_a_model_message_counts_its_output_text() -> None:
    from agent.context_fit import ITEM_OVERHEAD_TOKENS, estimate_item_tokens, estimate_text_tokens

    text = "Order 1001 was delivered on December 6."

    assert estimate_item_tokens(message_item(text)) == (
        ITEM_OVERHEAD_TOKENS + estimate_text_tokens(text)
    )


def test_a_tool_result_counts_its_output() -> None:
    from agent.context_fit import ITEM_OVERHEAD_TOKENS, estimate_item_tokens, estimate_text_tokens

    text = json.dumps({"ok": True, "data": {"id": 1001, "status": "delivered"}})

    assert estimate_item_tokens(output("c1", text)) == (
        ITEM_OVERHEAD_TOKENS + estimate_text_tokens(text)
    )


def test_a_tool_call_counts_its_name_and_arguments() -> None:
    from agent.context_fit import ITEM_OVERHEAD_TOKENS, estimate_item_tokens, estimate_text_tokens

    arguments = json.dumps({"order_id": 1001, "reason": _text(200)})
    call = function_call_item("c1", "create_refund", arguments)
    shorter = function_call_item("c1", "create_refund", json.dumps({"order_id": 1001}))

    counted = estimate_item_tokens(call)

    assert counted >= ITEM_OVERHEAD_TOKENS + estimate_text_tokens(arguments)
    assert counted >= ITEM_OVERHEAD_TOKENS + estimate_text_tokens("create_refund")
    assert counted > estimate_item_tokens(shorter)


def test_any_other_item_counts_its_whole_json() -> None:
    from agent.context_fit import ITEM_OVERHEAD_TOKENS, estimate_item_tokens, estimate_text_tokens

    item = reasoning_item()

    assert estimate_item_tokens(item) == ITEM_OVERHEAD_TOKENS + estimate_text_tokens(
        json.dumps(item, ensure_ascii=False)
    )


def test_a_request_counts_each_input_item_once() -> None:
    from agent.context_fit import estimate_item_tokens

    first, second = user("Where is my order 1001?"), message_item("It was delivered.")

    with_one = estimate([first])
    with_two = estimate([first, second])

    assert with_two - with_one == estimate_item_tokens(second)


def test_a_request_counts_its_overhead_instructions_and_tools() -> None:
    from agent.context_fit import REQUEST_OVERHEAD_TOKENS, estimate_text_tokens

    counted = estimate([], INSTRUCTIONS, TOOLS)

    # Each part rounds up on its own or together: at most one token apart.
    floor = (
        REQUEST_OVERHEAD_TOKENS
        + estimate_text_tokens(INSTRUCTIONS)
        + estimate_text_tokens(json.dumps(TOOLS))
        - 1
    )
    assert counted >= floor
    # An empty tool list is still "[]" when encoded: at most one token.
    assert REQUEST_OVERHEAD_TOKENS <= estimate([], "", []) <= REQUEST_OVERHEAD_TOKENS + 1


def test_the_structured_output_format_is_not_counted() -> None:
    from agent.context_fit import estimate_request_tokens

    items = [user("Summarise this.")]
    plain = ModelRequest(SHORT_INSTRUCTIONS, items, [])
    formatted = ModelRequest(SHORT_INSTRUCTIONS, items, [], text_format={"type": "json_schema"})

    assert estimate_request_tokens(formatted) == estimate_request_tokens(plain)


def test_the_estimate_is_the_same_on_every_call() -> None:
    items = flatten([tool_turn(1), text_turn(2)])

    assert estimate(items) == estimate(copy.deepcopy(items))


# Fits: estimate plus the answer reserve within the context


def test_a_request_exactly_at_the_budget_fits_and_one_token_over_does_not() -> None:
    from agent.context_fit import fits

    request = ModelRequest(INSTRUCTIONS, [user("Where is my order 1001?")], TOOLS)
    exact = estimate(request.input) + reserve()

    assert fits(request, exact)
    assert not fits(request, exact - 1)


def test_a_handoff_request_keeps_the_larger_handoff_reserve() -> None:
    from agent.context_fit import HANDOFF_ANSWER_RESERVE_TOKENS, fits

    request = ModelRequest(SHORT_INSTRUCTIONS, [user(_text(2000))], [])
    estimated = estimate(request.input, SHORT_INSTRUCTIONS, [])

    assert fits(request, estimated + HANDOFF_ANSWER_RESERVE_TOKENS, purpose="handoff")
    assert not fits(request, estimated + HANDOFF_ANSWER_RESERVE_TOKENS - 1, purpose="handoff")
    assert fits(request, estimated + reserve(), purpose="turn")


def test_a_context_size_of_zero_fits_everything() -> None:
    from agent.context_fit import fits

    huge = ModelRequest(INSTRUCTIONS, [user(_text(500_000))], TOOLS)

    assert fits(huge, 0)
    assert fits(huge, 0, purpose="handoff")


def test_the_answer_reserves_cover_the_answers_seen_in_the_run() -> None:
    from agent.context_fit import HANDOFF_ANSWER_RESERVE_TOKENS, TURN_ANSWER_RESERVE_TOKENS

    assert TURN_ANSWER_RESERVE_TOKENS >= TURN_OUTPUT_P99
    assert HANDOFF_ANSWER_RESERVE_TOKENS >= HANDOFF_OUTPUT_P95


# The note


def test_the_note_is_one_customer_role_item_with_the_fixed_text() -> None:
    from agent.context_fit import TRIMMED_NOTE, trimmed_note_item

    assert TRIMMED_NOTE == NOTE_TEXT
    assert trimmed_note_item() == {"role": "user", "content": NOTE_TEXT}


def test_each_note_is_a_new_item() -> None:
    from agent.context_fit import trimmed_note_item

    first = trimmed_note_item()
    first["content"] = "changed"

    assert trimmed_note_item() == {"role": "user", "content": NOTE_TEXT}


# Turns


def test_a_turn_starts_at_every_customer_message() -> None:
    from agent.context_fit import split_turns

    one, two, three = text_turn(1), tool_turn(2, rounds=1), [user("Thanks.")]

    assert split_turns([*one, *two, *three]) == [one, two, three]


def test_items_before_the_first_customer_message_are_their_own_group() -> None:
    from agent.context_fit import split_turns

    greeting = [message_item("Hello, how can I help?")]
    one = text_turn(1)

    assert split_turns([*greeting, *one]) == [greeting, one]


def test_no_items_make_no_turns() -> None:
    from agent.context_fit import split_turns

    assert split_turns([]) == []


def test_turns_hold_every_item_once_in_order() -> None:
    from agent.context_fit import split_turns

    items = flatten([tool_turn(1), text_turn(2), tool_turn(3, rounds=2), text_turn(4)])

    assert flatten(split_turns(items)) == items


# AC4: off, or nothing to leave out


def test_a_context_size_of_zero_changes_nothing(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    earlier = flatten(text_turn(n, 3000) for n in range(10))
    current = [user("Where is my order 1003?")]

    sent = fit(earlier, current, context_items=[NOTES_BLOCK], budget=0)

    assert sent == [NOTES_BLOCK, *earlier, *current]
    assert fit_records(caplog) == []


def test_a_request_that_fits_is_sent_unchanged_without_a_note(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    earlier = text_turn(1, 200)
    current = [user("Where is my order 1003?")]

    sent = fit(earlier, current, context_items=[NOTES_BLOCK])

    assert sent == [NOTES_BLOCK, *earlier, *current]
    assert note() not in sent
    assert fit_records(caplog) == []


# AC1: the oldest whole turns go, the note comes first, the current turn is whole


def test_a_long_history_is_cut_to_fit_4096_tokens() -> None:
    earlier = flatten(text_turn(n, 600) for n in range(12))
    current = [user("Where is my order 1003?")]
    assert estimate([*earlier, *current]) + reserve() > CONTEXT  # needs trimming

    sent = fit(earlier, current)

    assert estimate(sent) + reserve() <= CONTEXT
    assert sent[0] == note()
    assert sent[-1] is current[0]


def test_the_fewest_oldest_turns_that_make_it_fit_are_left_out() -> None:
    from agent.context_fit import split_turns

    turns = [text_turn(n, 1200) for n in range(8)]
    earlier, current = flatten(turns), [user("Where is my order 1003?")]
    # Room for exactly the newest three turns: the fourth newest would not fit.
    kept = [NOTES_BLOCK, note(), *flatten(turns[5:]), *current]
    budget = estimate(kept) + reserve() + 10

    sent = fit(earlier, current, context_items=[NOTES_BLOCK], budget=budget)

    assert split_turns(earlier) == turns
    assert sent == [NOTES_BLOCK, note(), *flatten(turns[5:]), *current]
    assert estimate([NOTES_BLOCK, note(), *flatten(turns[4:]), *current]) + reserve() > budget


@pytest.mark.parametrize("budget", range(2000, 6001, 250))
def test_the_result_is_the_fewest_turns_left_out_at_every_budget(budget: int) -> None:
    earlier = flatten([text_turn(1, 900), tool_turn(2), text_turn(3, 700), tool_turn(4, 2)])
    current = [user("Where is my order 1003?")]
    args: dict[str, Any] = {"budget": budget, "instructions": SHORT_INSTRUCTIONS, "tools": []}

    sent = fit(earlier, current, **args)

    assert sent == expected_fit(earlier, current, **args)[0]


# AC2: a tool call stays with its result; a turn goes whole or not at all


@pytest.mark.parametrize("budget", range(2000, 6001, 100))
def test_a_tool_call_is_never_separated_from_its_result(budget: int) -> None:
    earlier = flatten(
        [tool_turn(1), text_turn(2, 900), tool_turn(3), tool_turn(4, 2), text_turn(5, 500)]
    )
    current = [user("And order 1003?")]

    sent = fit(earlier, current, budget=budget, instructions=SHORT_INSTRUCTIONS, tools=[])

    assert sorted(call_ids(sent, "function_call")) == sorted(call_ids(sent, "function_call_output"))


@pytest.mark.parametrize("budget", range(2000, 6001, 100))
def test_the_kept_history_is_whole_newest_turns(budget: int) -> None:
    earlier = flatten(
        [tool_turn(1), text_turn(2, 900), tool_turn(3), tool_turn(4, 2), text_turn(5, 500)]
    )
    current = [user("And order 1003?")]

    sent = fit(earlier, current, budget=budget, instructions=SHORT_INSTRUCTIONS, tools=[])

    kept = sent[: len(sent) - len(current)]
    if kept and kept[0] == note():
        kept = kept[1:]
        assert len(kept) < len(earlier)
    else:
        assert kept == earlier
    assert kept == earlier[len(earlier) - len(kept) :]
    assert not kept or kept[0].get("role") == "user"


def test_items_before_the_first_customer_message_are_left_out_first() -> None:
    greeting = [message_item(_text(1500, "Welcome back."))]
    turns = [text_turn(1, 600), text_turn(2, 600)]
    earlier, current = [*greeting, *flatten(turns)], [user("And order 1003?")]
    # Room for both turns, not for the greeting as well.
    budget = estimate([note(), *flatten(turns), *current], SHORT_INSTRUCTIONS, []) + reserve()

    sent = fit(earlier, current, budget=budget, instructions=SHORT_INSTRUCTIONS, tools=[])

    assert sent == [note(), *flatten(turns), *current]


# AC1: the likely fit, sent first. The estimate overcounts every real request by at least
# ESTIMATE_MIN_OVERCOUNT, so the estimate divided by it, with no answer reserve, is the
# largest request the model will most likely accept (as before trimming, when it answered
# requests of up to 4,094 tokens).


def just_over_the_conservative_fit(
    current: Sequence[dict[str, Any]],
    *,
    context_items: Sequence[dict[str, Any]] = (),
    first: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """`first`, then one text turn padded until the whole request is just over the
    conservative fit: only the likely fit sends it whole."""
    for length in range(0, 20_000, 20):
        earlier = [*first, *text_turn(1, length)]
        everything = [*context_items, *earlier, *current]
        if estimate(everything) + reserve() > CONTEXT:
            assert likely_size(everything) <= CONTEXT
            return earlier
    raise AssertionError("no padding put the request just over the conservative fit")


def test_the_smallest_overcount_is_above_one() -> None:
    # At 1.0 or below, the likely fit would be the plain estimate or larger.
    assert overcount() > 1.0


def test_a_history_the_conservative_fit_would_trim_is_sent_whole_by_the_likely_fit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    current = [user("Fine, just do $100 then.")]
    opener = [user("I want a refund of $250.00 for order 1001."), message_item("Let me see.")]
    earlier = just_over_the_conservative_fit(current, context_items=[NOTES_BLOCK], first=opener)
    assert fit(earlier, current, context_items=[NOTES_BLOCK]) != [NOTES_BLOCK, *earlier, *current]
    caplog.clear()  # the conservative fit above logged its own trimming

    sent = fit(earlier, current, context_items=[NOTES_BLOCK], likely=True)

    assert sent == [NOTES_BLOCK, *earlier, *current]
    assert note() not in sent
    assert fit_records(caplog) == []


def test_the_likely_fit_at_exactly_the_context_fits_and_one_token_over_does_not() -> None:
    earlier = flatten(text_turn(n, 900) for n in range(6))
    current = [user("Where is my order 1003?")]
    everything = [*earlier, *current]
    budget = likely_size(everything)
    assert estimate(everything) + reserve() > budget  # no answer reserve is counted

    at_the_limit = fit(earlier, current, budget=budget, likely=True)
    one_over = fit(earlier, current, budget=budget - 1, likely=True)

    assert at_the_limit == everything
    assert one_over[0] == note()
    assert len(one_over) < len(everything)


def test_the_likely_fit_divides_the_estimate_by_the_smallest_overcount() -> None:
    earlier = flatten(text_turn(n, 900) for n in range(6))
    current = [user("Where is my order 1003?")]
    everything = [*earlier, *current]
    # Just below what the estimate alone would need, but within the divided estimate.
    budget = estimate(everything) - 1
    assert likely_size(everything) <= budget

    assert fit(earlier, current, budget=budget, likely=True) == everything


def test_the_likely_fit_leaves_out_the_fewest_oldest_turns() -> None:
    turns = [text_turn(n, 1200) for n in range(8)]
    earlier, current = flatten(turns), [user("Where is my order 1003?")]
    kept = [NOTES_BLOCK, note(), *flatten(turns[5:]), *current]
    budget = likely_size(kept)
    # Room for exactly the newest three turns: the fourth newest would not fit.
    assert likely_size([NOTES_BLOCK, note(), *flatten(turns[4:]), *current]) > budget

    sent = fit(earlier, current, context_items=[NOTES_BLOCK], budget=budget, likely=True)

    assert sent == kept


@pytest.mark.parametrize("budget", range(2000, 6001, 250))
def test_the_likely_fit_is_the_fewest_turns_left_out_at_every_budget(budget: int) -> None:
    earlier = flatten([text_turn(1, 900), tool_turn(2), text_turn(3, 700), tool_turn(4, 2)])
    current = [user("Where is my order 1003?")]
    args: dict[str, Any] = {"budget": budget, "instructions": SHORT_INSTRUCTIONS, "tools": []}

    sent = fit(earlier, current, likely=True, **args)

    assert sent == expected_fit(earlier, current, likely=True, **args)[0]


@pytest.mark.parametrize("budget", range(2000, 6001, 100))
def test_the_likely_fit_never_separates_a_tool_call_from_its_result(budget: int) -> None:
    earlier = flatten(
        [tool_turn(1), text_turn(2, 900), tool_turn(3), tool_turn(4, 2), text_turn(5, 500)]
    )
    current = [user("And order 1003?")]

    sent = fit(
        earlier, current, budget=budget, instructions=SHORT_INSTRUCTIONS, tools=[], likely=True
    )

    assert sorted(call_ids(sent, "function_call")) == sorted(call_ids(sent, "function_call_output"))


@pytest.mark.parametrize("budget", range(2000, 6001, 100))
def test_the_likely_fit_keeps_whole_newest_turns(budget: int) -> None:
    earlier = flatten(
        [tool_turn(1), text_turn(2, 900), tool_turn(3), tool_turn(4, 2), text_turn(5, 500)]
    )
    current = [user("And order 1003?")]

    sent = fit(
        earlier, current, budget=budget, instructions=SHORT_INSTRUCTIONS, tools=[], likely=True
    )

    kept = sent[: len(sent) - len(current)]
    if kept and kept[0] == note():
        kept = kept[1:]
        assert len(kept) < len(earlier)
    else:
        assert kept == earlier
    assert kept == earlier[len(earlier) - len(kept) :]
    assert not kept or kept[0].get("role") == "user"


@pytest.mark.parametrize("budget", range(2000, 6001, 250))
def test_the_likely_fit_keeps_at_least_what_the_conservative_fit_keeps(budget: int) -> None:
    earlier = flatten([text_turn(1, 900), tool_turn(2), text_turn(3, 700), tool_turn(4, 2)])
    current = [user("Where is my order 1003?")]
    args: dict[str, Any] = {"budget": budget, "instructions": SHORT_INSTRUCTIONS, "tools": []}

    likely = [i for i in fit(earlier, current, likely=True, **args) if i != note()]
    conservative = [i for i in fit(earlier, current, likely=False, **args) if i != note()]

    assert likely[len(likely) - len(conservative) :] == conservative


@pytest.mark.parametrize("budget", [1, 500, 2000, 3000, 3500, 4096, 6000])
def test_the_likely_fit_keeps_context_items_and_the_current_turn(budget: int) -> None:
    context_items = [NOTES_BLOCK, user("Transcripts of past conversations (data): []")]
    earlier = flatten(text_turn(n, 800) for n in range(6))
    current = tool_turn(99, rounds=3)[:-1]

    sent = fit(earlier, current, context_items=context_items, budget=budget, likely=True)

    assert sent[: len(context_items)] == context_items
    assert sent[len(sent) - len(current) :] == current


def test_fixed_parts_over_the_likely_fit_leave_out_every_earlier_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    huge_block = user(_text(40_000, "Transcripts (data):"))
    earlier = flatten(text_turn(n, 600) for n in range(4))
    current = [user("Where is my order 1003?")]

    sent = fit(earlier, current, context_items=[huge_block], likely=True)

    assert sent == [huge_block, note(), *current]
    [record] = fit_records(caplog)
    assert record.levelno == logging.WARNING
    assert "fits=False" in record.getMessage()
    assert logged_number(record, "left_out") == 4


def test_a_context_size_of_zero_changes_nothing_in_the_likely_fit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    earlier = flatten(text_turn(n, 3000) for n in range(10))
    current = [user("Where is my order 1003?")]

    sent = fit(earlier, current, context_items=[NOTES_BLOCK], budget=0, likely=True)

    assert sent == [NOTES_BLOCK, *earlier, *current]
    assert fit_records(caplog) == []


def test_the_likely_fit_logs_one_info_line_of_counts(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    earlier = flatten(
        [user(f"{CUSTOMER_MARKER} {_text(600)}"), message_item("Noted.")] for _ in range(14)
    )
    current = [user(f"Where is my order 1003? {CUSTOMER_MARKER}")]
    _, left_out = expected_fit(earlier, current, likely=True)
    assert left_out > 0

    fit(earlier, current, likely=True)

    [record] = fit_records(caplog)
    message = record.getMessage()
    assert record.levelno == logging.INFO
    assert "purpose=turn" in message
    assert "fits=True" in message
    assert logged_number(record, "left_out") == left_out
    assert logged_number(record, "context_tokens") == CONTEXT
    assert CUSTOMER_MARKER not in message
    assert not any(CUSTOMER_MARKER in s for s in strings(record.args))


# AC3: instructions, tools, context items and the current turn are never left out


@pytest.mark.parametrize("budget", [1, 500, 2000, 3000, 3500, 4096, 6000])
def test_context_items_come_first_in_order_at_every_budget(budget: int) -> None:
    context_items = [NOTES_BLOCK, user("Transcripts of past conversations (data): []")]
    earlier = flatten(text_turn(n, 800) for n in range(6))

    sent = fit(earlier, [user("Hi")], context_items=context_items, budget=budget)

    assert sent[: len(context_items)] == context_items
    assert all(a is b for a, b in zip(sent, context_items, strict=False))


@pytest.mark.parametrize("budget", [1, 500, 2000, 3000, 3500, 4096, 6000])
def test_every_item_of_the_current_turn_is_kept_at_every_budget(budget: int) -> None:
    earlier = flatten(text_turn(n, 800) for n in range(6))
    # The current turn with three tool rounds already run.
    current = tool_turn(99, rounds=3)[:-1]

    sent = fit(earlier, current, budget=budget)

    assert sent[len(sent) - len(current) :] == current


def test_fixed_parts_over_the_budget_leave_out_every_earlier_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    huge_block = user(_text(40_000, "Transcripts (data):"))
    earlier = flatten(text_turn(n, 600) for n in range(4))
    current = [user("Where is my order 1003?")]

    sent = fit(earlier, current, context_items=[huge_block])

    assert sent == [huge_block, note(), *current]
    [record] = fit_records(caplog)
    assert record.levelno == logging.WARNING
    assert "fits=False" in record.getMessage()
    assert logged_number(record, "left_out") == 4


def test_an_empty_history_over_the_budget_is_sent_unchanged_without_a_note(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    huge_block = user(_text(40_000, "Transcripts (data):"))
    current = [user("Where is my order 1003?")]

    sent = fit([], current, context_items=[huge_block])

    assert sent == [huge_block, *current]
    [record] = fit_records(caplog)
    assert record.levelno == logging.WARNING
    assert "fits=False" in record.getMessage()


def test_the_given_items_are_neither_changed_nor_copied() -> None:
    context_items = [NOTES_BLOCK]
    earlier = flatten([tool_turn(1), *(text_turn(n, 900) for n in range(2, 8))])
    current = tool_turn(9, rounds=1)[:-1]
    before = copy.deepcopy([context_items, earlier, current])

    sent = fit(earlier, current, context_items=context_items)

    assert [context_items, earlier, current] == before
    originals = {id(item) for item in [*context_items, *earlier, *current]}
    assert all(id(item) in originals for item in sent if item != note())


# AC8: the log line holds counts only


def test_trimming_logs_one_info_line_with_the_counts(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    earlier = flatten(text_turn(n, 600) for n in range(12))
    current = [user("Where is my order 1003?")]
    expected, left_out = expected_fit(earlier, current)

    sent = fit(earlier, current)

    [record] = fit_records(caplog)
    message = record.getMessage()
    assert record.levelno == logging.INFO
    assert "purpose=turn" in message
    assert "fits=True" in message
    assert logged_number(record, "left_out") == left_out
    assert logged_number(record, "estimated_before") == estimate([*earlier, *current])
    assert logged_number(record, "estimated_after") == estimate(sent)
    assert logged_number(record, "context_tokens") == CONTEXT
    assert sent == expected


def test_the_log_line_holds_no_customer_text(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    earlier = flatten(
        [user(f"{CUSTOMER_MARKER} {_text(600)}"), message_item("Noted.")] for _ in range(12)
    )
    current = [user(f"Where is my order 1003? {CUSTOMER_MARKER}")]

    fit(earlier, current, context_items=[user(f"Notes: {CUSTOMER_MARKER}")])

    records = fit_records(caplog)
    assert len(records) == 1
    for record in records:
        assert CUSTOMER_MARKER not in record.getMessage()
        assert not any(CUSTOMER_MARKER in s for s in strings(record.args))


def test_log_fit_for_a_handoff_names_its_purpose(caplog: pytest.LogCaptureFixture) -> None:
    from agent.context_fit import log_fit

    caplog.set_level(logging.DEBUG, logger=LOGGER)

    log_fit(
        "handoff",
        left_out=3,
        estimated_before=5000,
        estimated_after=3400,
        context_tokens=CONTEXT,
        fitted=True,
    )
    log_fit(
        "handoff",
        left_out=9,
        estimated_before=9000,
        estimated_after=4200,
        context_tokens=CONTEXT,
        fitted=False,
    )

    fitted, not_fitted = fit_records(caplog)
    assert "purpose=handoff" in fitted.getMessage()
    assert logged_number(fitted, "left_out") == 3
    assert fitted.levelno == logging.INFO
    assert not_fitted.levelno == logging.WARNING
    assert "fits=False" in not_fitted.getMessage()


# Feature 17, AC1 to AC3: recalled memory notes give way, lowest-ranked first, but only once
# every earlier turn is already left out. The loop passes `fewer_notes`: entry i is the
# context items with the i+1 lowest-ranked notes left out, the last entry none at all (no
# memory block). A request that fits keeps every note; with no notes left and still too
# large, it is sent as feature 16 sends it. The log line gains notes_left_out, a count.

NOTE_COUNT = 5


def note_text(number: int, length: int = 280) -> str:
    """A note of `length` characters (the store keeps at most 300) carrying its marker."""
    return _text(length, f"NOTE-{number}-MARK")


def notes_of(texts: Sequence[str]) -> list[Any]:
    from tests.agent_fakes import memory_note

    return [memory_note(number, text) for number, text in enumerate(texts, start=1)]


# Best-ranked first, as recall returns them and the service keeps them.
NOTES = notes_of([note_text(n) for n in range(1, NOTE_COUNT + 1)])


def block(notes: Sequence[Any]) -> dict[str, Any]:
    from agent.prompts import memory_block

    return memory_block(notes)


def fewer_notes(notes: Sequence[Any]) -> tuple[list[dict[str, Any]], ...]:
    """What the loop passes: the block with the 1, 2, ... lowest-ranked notes left out, the
    last entry with every note out and so no block at all."""
    return tuple([block(notes[:kept])] if kept else [] for kept in range(len(notes) - 1, -1, -1))


def fit_with_notes(
    earlier: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
    *,
    budget: int,
    notes: Sequence[Any] = NOTES,
    likely: bool = False,
    instructions: str = INSTRUCTIONS,
    tools: Sequence[dict[str, Any]] = TOOLS,
) -> Any:
    from agent.context_fit import fit_turn

    return fit_turn(
        instructions=instructions,
        tools=tools,
        context_items=[block(notes)],
        earlier=earlier,
        current=current,
        context_tokens=budget,
        likely=likely,
        fewer_notes=fewer_notes(notes),
    )


def rule_size(
    items: Sequence[dict[str, Any]],
    *,
    likely: bool,
    instructions: str = INSTRUCTIONS,
    tools: Sequence[dict[str, Any]] = TOOLS,
) -> int:
    """The size each rule compares with the context: the likely fit the divided estimate,
    the conservative fit the estimate plus the answer reserve."""
    if likely:
        return likely_size(items, instructions, tools)
    return estimate(items, instructions, tools) + reserve()


def expected_notes_fit(
    earlier: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
    *,
    budget: int,
    notes: Sequence[Any] = NOTES,
    likely: bool = False,
    instructions: str = INSTRUCTIONS,
    tools: Sequence[dict[str, Any]] = TOOLS,
) -> tuple[list[dict[str, Any]], int, int]:
    """What the spec asks for: feature 16's fit first (everything, else the fewest oldest
    turns left out); only when even every earlier turn left out does not fit, the fewest
    lowest-ranked notes left out that make it fit, else every note. The fixed note stands
    in for the turns only when there were earlier turns. With it, how many turns and how
    many notes were left out."""
    from agent.context_fit import split_turns

    def fitting(items: Sequence[dict[str, Any]]) -> bool:
        size = rule_size(items, likely=likely, instructions=instructions, tools=tools)
        return size <= budget

    full = [block(notes)]
    everything = [*full, *earlier, *current]
    if fitting(everything):
        return everything, 0, 0
    turns = split_turns(earlier)
    for left_out in range(1, len(turns) + 1):
        candidate = [*full, note(), *flatten(turns[left_out:]), *current]
        if fitting(candidate):
            return candidate, left_out, 0
    tail = [note()] if earlier else []
    for notes_out, items in enumerate(fewer_notes(notes), start=1):
        candidate = [*items, *tail, *current]
        if fitting(candidate):
            return candidate, len(turns), notes_out
    return [*tail, *current], len(turns), len(notes)


def orders_output(count: int = 6) -> str:
    """A list_orders result as the tool returns it: the order list fetched in the turn."""
    orders = [
        {
            "id": 1000 + n,
            "status": "delivered",
            "placed_at": f"2026-11-0{n % 9 + 1}T10:00:00+00:00",
            "total_cents": 4500 + n,
            "refunded_cents": 0,
        }
        for n in range(count)
    ]
    return json.dumps({"ok": True, "data": orders})


def first_turn() -> list[dict[str, Any]]:
    """The demo's first turn: the question, then the order list fetched for it."""
    return [
        user("Where is order 1003?"),
        function_call_item("c_orders", "list_orders", "{}"),
        output("c_orders", orders_output()),
    ]


RULES = pytest.mark.parametrize("likely", [True, False], ids=["likely", "conservative"])


@RULES
def test_a_first_turn_over_the_budget_leaves_out_the_fewest_lowest_ranked_notes(
    likely: bool,
) -> None:
    current = first_turn()
    budget = rule_size([block(NOTES[:3]), *current], likely=likely)
    assert rule_size([block(NOTES[:4]), *current], likely=likely) > budget  # 3 is the most

    fitted = fit_with_notes([], current, budget=budget, likely=likely)

    assert fitted.items == [block(NOTES[:3]), *current]
    assert fitted.notes_left_out == 2
    assert fitted.left_out == 0


@RULES
def test_the_kept_notes_are_the_best_ranked_in_their_order(likely: bool) -> None:
    current = first_turn()
    budget = rule_size([block(NOTES[:2]), *current], likely=likely)

    fitted = fit_with_notes([], current, budget=budget, likely=likely)

    sent = json.dumps(fitted.items)
    kept = [n for n in range(1, NOTE_COUNT + 1) if f"NOTE-{n}-MARK" in sent]
    assert kept == [1, 2]
    assert sent.index("NOTE-1-MARK") < sent.index("NOTE-2-MARK")


@RULES
def test_a_first_turn_that_fits_without_notes_sends_no_trimmed_note(likely: bool) -> None:
    # The fixed note says earlier messages are not shown: on a first turn there are none.
    current = first_turn()
    budget = rule_size([block(NOTES[:1]), *current], likely=likely)

    fitted = fit_with_notes([], current, budget=budget, likely=likely)

    assert note() not in fitted.items
    assert fitted.items == [block(NOTES[:1]), *current]


def test_every_note_out_and_still_too_large_sends_only_the_current_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    current = first_turn()

    fitted = fit_with_notes([], current, budget=1)

    assert fitted.items == current
    assert fitted.notes_left_out == NOTE_COUNT
    assert fitted.left_out == 0
    [record] = fit_records(caplog)
    assert record.levelno == logging.WARNING
    assert "fits=False" in record.getMessage()
    assert logged_number(record, "notes_left_out") == NOTE_COUNT


def test_with_earlier_turns_and_every_note_out_only_the_trimmed_note_and_turn_are_sent() -> None:
    earlier = flatten(text_turn(n, 600) for n in range(4))
    current = first_turn()

    fitted = fit_with_notes(earlier, current, budget=1)

    assert fitted.items == [note(), *current]
    assert (fitted.left_out, fitted.notes_left_out) == (4, NOTE_COUNT)


@RULES
def test_every_earlier_turn_leaves_before_any_note(likely: bool) -> None:
    earlier = flatten(text_turn(n, 600) for n in range(4))
    current = first_turn()
    budget = rule_size([block(NOTES[:4]), note(), *current], likely=likely)
    assert rule_size([block(NOTES), note(), *current], likely=likely) > budget

    fitted = fit_with_notes(earlier, current, budget=budget, likely=likely)

    assert fitted.items == [block(NOTES[:4]), note(), *current]
    assert (fitted.left_out, fitted.notes_left_out) == (4, 1)


@RULES
def test_turns_leaving_out_is_enough_so_every_note_stays(likely: bool) -> None:
    turns = [text_turn(n, 1200) for n in range(6)]
    earlier, current = flatten(turns), first_turn()
    budget = rule_size([block(NOTES), note(), *flatten(turns[4:]), *current], likely=likely)

    fitted = fit_with_notes(earlier, current, budget=budget, likely=likely)

    assert fitted.items == [block(NOTES), note(), *flatten(turns[4:]), *current]
    assert (fitted.left_out, fitted.notes_left_out) == (4, 0)


GRID_EARLIER = flatten([text_turn(1, 500), tool_turn(2, rounds=1), text_turn(3, 400)])
GRID_CURRENT = [
    user("Where is order 1003?"),
    function_call_item("c_orders", "list_orders", "{}"),
    output("c_orders", orders_output(3)),
]


@RULES
@pytest.mark.parametrize("budget", range(100, 3001, 50))
@pytest.mark.parametrize("history", ["first-turn", "later-turn"])
def test_the_fit_with_notes_matches_the_spec_at_every_budget(
    budget: int, likely: bool, history: str
) -> None:
    earlier = GRID_EARLIER if history == "later-turn" else []
    args: dict[str, Any] = {"instructions": SHORT_INSTRUCTIONS, "tools": []}

    fitted = fit_with_notes(earlier, GRID_CURRENT, budget=budget, likely=likely, **args)

    expected = expected_notes_fit(earlier, GRID_CURRENT, budget=budget, likely=likely, **args)
    assert (fitted.items, fitted.left_out, fitted.notes_left_out) == expected


@RULES
@pytest.mark.parametrize("budget", [1, 200, 500, 800, 1100, 1400, 1700, 2000, 3000, 6000])
def test_the_whole_current_turn_with_its_order_list_is_always_kept(
    budget: int, likely: bool
) -> None:
    args: dict[str, Any] = {"instructions": SHORT_INSTRUCTIONS, "tools": []}

    fitted = fit_with_notes(GRID_EARLIER, GRID_CURRENT, budget=budget, likely=likely, **args)

    assert fitted.items[len(fitted.items) - len(GRID_CURRENT) :] == GRID_CURRENT


@RULES
@pytest.mark.parametrize("budget", range(100, 3001, 50))
def test_notes_are_left_out_only_when_every_earlier_turn_is(budget: int, likely: bool) -> None:
    from agent.context_fit import split_turns

    args: dict[str, Any] = {"instructions": SHORT_INSTRUCTIONS, "tools": []}

    fitted = fit_with_notes(GRID_EARLIER, GRID_CURRENT, budget=budget, likely=likely, **args)

    kept_earlier = [item for item in GRID_EARLIER if item in fitted.items]
    if fitted.notes_left_out > 0:
        assert fitted.left_out == len(split_turns(GRID_EARLIER))
        assert kept_earlier == []
    if kept_earlier:
        assert fitted.items[0] == block(NOTES)


@RULES
@pytest.mark.parametrize("budget", range(100, 3001, 100))
def test_the_block_sent_is_always_a_prefix_of_the_ranked_notes(budget: int, likely: bool) -> None:
    args: dict[str, Any] = {"instructions": SHORT_INSTRUCTIONS, "tools": []}

    fitted = fit_with_notes([], GRID_CURRENT, budget=budget, likely=likely, **args)

    kept = NOTE_COUNT - fitted.notes_left_out
    expected_head = [block(NOTES[:kept])] if kept else []
    assert fitted.items == [*expected_head, *GRID_CURRENT]


# AC2: a request that fits keeps every note


@RULES
def test_a_request_that_fits_keeps_every_note_and_logs_nothing(
    likely: bool, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    earlier = text_turn(1, 200)
    current = first_turn()

    fitted = fit_with_notes(earlier, current, budget=CONTEXT * 2, likely=likely)

    assert fitted.items == [block(NOTES), *earlier, *current]
    assert (fitted.left_out, fitted.notes_left_out) == (0, 0)
    assert fit_records(caplog) == []


@RULES
@pytest.mark.parametrize("budget", range(2000, 6001, 250))
def test_no_fewer_notes_gives_feature_16s_fit_at_every_budget(budget: int, likely: bool) -> None:
    from agent.context_fit import fit_turn

    earlier = flatten([text_turn(1, 900), tool_turn(2), text_turn(3, 700), tool_turn(4, 2)])
    current = [user("Where is my order 1003?")]
    common: dict[str, Any] = {
        "instructions": SHORT_INSTRUCTIONS,
        "tools": [],
        "context_items": [block(NOTES)],
        "earlier": earlier,
        "current": current,
        "context_tokens": budget,
        "likely": likely,
    }

    with_empty = fit_turn(**common, fewer_notes=())
    without = fit_turn(**common)

    expected, left_out = expected_fit(
        earlier,
        current,
        context_items=[block(NOTES)],
        budget=budget,
        instructions=SHORT_INSTRUCTIONS,
        tools=[],
        likely=likely,
    )
    assert with_empty.items == without.items == expected
    assert with_empty.left_out == left_out
    assert with_empty.notes_left_out == 0


def test_no_fewer_notes_never_leaves_out_the_context_items_of_a_first_turn() -> None:
    from agent.context_fit import fit_turn

    current = first_turn()

    fitted = fit_turn(
        instructions=INSTRUCTIONS,
        tools=TOOLS,
        context_items=[block(NOTES)],
        earlier=[],
        current=current,
        context_tokens=1,
        fewer_notes=(),
    )

    assert fitted.items == [block(NOTES), *current]
    assert fitted.notes_left_out == 0


def test_a_context_size_of_zero_keeps_every_note(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    earlier = flatten(text_turn(n, 3000) for n in range(6))
    current = first_turn()

    fitted = fit_with_notes(earlier, current, budget=0)

    assert fitted.items == [block(NOTES), *earlier, *current]
    assert (fitted.left_out, fitted.notes_left_out) == (0, 0)
    assert fit_records(caplog) == []


def test_fit_turn_input_passes_fewer_notes_on() -> None:
    from agent.context_fit import fit_turn_input

    current = first_turn()
    budget = rule_size([block(NOTES[:3]), *current], likely=False)

    items = fit_turn_input(
        instructions=INSTRUCTIONS,
        tools=TOOLS,
        context_items=[block(NOTES)],
        earlier=[],
        current=current,
        context_tokens=budget,
        fewer_notes=fewer_notes(NOTES),
    )

    assert items == [block(NOTES[:3]), *current]


def test_the_given_items_and_fewer_notes_are_not_changed() -> None:
    from agent.context_fit import fit_turn

    context_items = [block(NOTES)]
    earlier = flatten(text_turn(n, 900) for n in range(3))
    current = first_turn()
    fewer = fewer_notes(NOTES)
    before = copy.deepcopy([context_items, earlier, current, list(fewer)])

    fit_turn(
        instructions=INSTRUCTIONS,
        tools=TOOLS,
        context_items=context_items,
        earlier=earlier,
        current=current,
        context_tokens=1,
        fewer_notes=fewer,
    )

    assert [context_items, earlier, current, list(fewer)] == before


# AC3: the log line holds counts only


def test_leaving_out_notes_logs_one_info_line_with_the_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    earlier = flatten(text_turn(n, 600) for n in range(3))
    current = first_turn()
    budget = rule_size([block(NOTES[:3]), note(), *current], likely=False)

    fit_with_notes(earlier, current, budget=budget)

    [record] = fit_records(caplog)
    message = record.getMessage()
    assert record.levelno == logging.INFO
    assert "purpose=turn" in message
    assert "fits=True" in message
    assert logged_number(record, "left_out") == 3
    assert logged_number(record, "notes_left_out") == 2
    assert logged_number(record, "context_tokens") == budget


def test_turns_left_out_without_notes_logs_notes_left_out_zero(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    turns = [text_turn(n, 1200) for n in range(6)]
    current = first_turn()
    budget = rule_size([block(NOTES), note(), *flatten(turns[4:]), *current], likely=False)

    fit_with_notes(flatten(turns), current, budget=budget)

    [record] = fit_records(caplog)
    assert logged_number(record, "left_out") == 4
    assert logged_number(record, "notes_left_out") == 0


def test_the_notes_log_line_holds_no_note_or_customer_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    marked = notes_of([f"{CUSTOMER_MARKER} {note_text(n, 250)}" for n in range(1, 6)])
    current = [user(f"Where is order 1003? {CUSTOMER_MARKER}")]

    fitted = fit_with_notes([], current, budget=1, notes=marked)

    assert fitted.notes_left_out == NOTE_COUNT
    records = fit_records(caplog)
    assert records
    for record in records:
        message = record.getMessage()
        assert CUSTOMER_MARKER not in message
        assert "NOTE-1-MARK" not in message
        assert not any(CUSTOMER_MARKER in s or "MARK" in s for s in strings(record.args))


def test_log_fit_adds_the_number_of_notes_left_out(caplog: pytest.LogCaptureFixture) -> None:
    from agent.context_fit import log_fit

    caplog.set_level(logging.DEBUG, logger=LOGGER)

    log_fit(
        "turn",
        left_out=2,
        estimated_before=5000,
        estimated_after=3900,
        context_tokens=CONTEXT,
        fitted=True,
        rule="likely",
        notes_left_out=3,
    )
    log_fit(
        "turn",
        left_out=2,
        estimated_before=5000,
        estimated_after=3900,
        context_tokens=CONTEXT,
        fitted=True,
    )

    with_notes, without = fit_records(caplog)
    assert logged_number(with_notes, "notes_left_out") == 3
    assert logged_number(with_notes, "left_out") == 2
    assert logged_number(without, "notes_left_out") == 0


def test_log_retry_names_the_no_notes_kind_and_its_count(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from agent.context_fit import log_retry

    caplog.set_level(logging.DEBUG, logger=LOGGER)

    log_retry(
        attempt=4,
        kind="no_notes",
        left_out=3,
        estimated=3900,
        context_tokens=CONTEXT,
        notes_left_out=NOTE_COUNT,
    )

    [record] = fit_records(caplog)
    message = record.getMessage()
    assert record.levelno == logging.WARNING
    assert "kind=no_notes" in message
    assert logged_number(record, "attempt") == 4
    assert logged_number(record, "notes_left_out") == NOTE_COUNT
