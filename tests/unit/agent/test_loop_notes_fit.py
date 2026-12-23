"""The loop leaves out recalled memory notes before a turn fails (feature 17, AC1 to AC3).

A demo turn failed before any conversation: five recalled notes, the instructions, the tools
and the order list fetched in the turn were too large for the 4,096-token model, and with no
earlier turn to leave out feature 16 had nothing left to try. Now, when a request does not
fit even with every earlier turn left out, the notes in the memory block are left out,
lowest-ranked first, until it fits or none is left. The order of attempts is otherwise
feature 16's: the likely fit, the conservative fit, every earlier turn left out, and then,
new, every earlier turn and every note left out. A first turn gets at most three requests, a
later turn at most four, and no input is ever sent twice.

Only the memory block the service builds from the recalled notes can give way: any other
context item (past transcripts, or anything next to the block) is never left out. The
instructions, the tools and the current turn are never left out. Nothing saved changes, and
the turn still reports every recalled note.

The model is scripted and records every request; the store and escalator are fakes.
"""

import json
import logging
import math
import re
from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

import pytest

from agent.llm import ModelRequest, user_item
from agent.prompts import build_instructions, memory_block
from agent.tools import tool_definitions
from agent.tools.base import MemoryNote
from tests.agent_fakes import (
    FAKE_NOW,
    FakeEscalator,
    FakeStore,
    InMemoryRecorder,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    customer_body,
    memory_note,
    message_item,
    order_body,
    permanent,
    text_reply,
    tool_context,
    tool_request,
)
from tests.unit.agent.loop_harness import INSTRUCTIONS, Harness, handed_off, last_reply

CONTEXT = 4096
LOGGER = "agent.context_fit"
NOTE = {"role": "user", "content": "Earlier messages in this conversation are not shown."}
QUESTION = "Where is order 1003?"
ANSWER = "Order 1003 was delivered five days ago."
NEVER = "never reached"
EARLIER = "EARLIER-TURN-4b1d"
FILLER = (
    "The parcel came on a rainy afternoon and the box was soft at one corner. I opened it "
    "slowly, checked every item against the packing slip, and wrote it all down for you. "
)


def _text(length: int, label: str) -> str:
    return (label + " " + FILLER * (length // len(FILLER) + 1))[:length]


def marker(number: int) -> str:
    return f"NOTE-{number}-MARK"


def make_notes(length: int, count: int = 5) -> list[MemoryNote]:
    """Recalled notes, best-ranked first, each carrying its marker."""
    return [memory_note(n, _text(length, marker(n))) for n in range(1, count + 1)]


# Long enough that the likely and the conservative fit keep different numbers of notes.
NOTES = make_notes(600)
# Short enough that the block always fits next to the current turn.
SMALL_NOTES = make_notes(120)


def question() -> dict[str, Any]:
    return user_item(QUESTION).item


def strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for key, inner in value.items() for s in [str(key), *strings(inner)]]
    if isinstance(value, list | tuple):
        return [s for inner in value for s in strings(inner)]
    return [str(value)]


def holds(request: ModelRequest, text: str) -> bool:
    return any(text in s for s in strings(request.input))


def holds_a_note(request: ModelRequest) -> bool:
    return holds(request, "NOTE-")


def estimate(items: Sequence[dict[str, Any]]) -> int:
    from agent.context_fit import estimate_request_tokens

    return estimate_request_tokens(ModelRequest(INSTRUCTIONS, list(items), tool_definitions()))


def likely_size(items: Sequence[dict[str, Any]]) -> int:
    from agent.context_fit import ESTIMATE_MIN_OVERCOUNT

    return math.ceil(estimate(items) / ESTIMATE_MIN_OVERCOUNT)


def conservative_size(items: Sequence[dict[str, Any]]) -> int:
    from agent.context_fit import TURN_ANSWER_RESERVE_TOKENS

    return estimate(items) + TURN_ANSWER_RESERVE_TOKENS


def kept_notes(size: Callable[[Sequence[dict[str, Any]]], int], context: int) -> int:
    """How many of NOTES a first turn keeps under `size`'s rule: the most that fit."""
    for kept in range(len(NOTES), 0, -1):
        if size([memory_block(NOTES[:kept]), question()]) <= context:
            return kept
    return 0


def first_turn_context(likely: int, conservative: int) -> int:
    """A context size at which a first turn's likely fit keeps `likely` notes and its
    conservative fit `conservative` notes."""
    for context in range(500, 12_000):
        kept = (kept_notes(likely_size, context), kept_notes(conservative_size, context))
        if kept == (likely, conservative):
            return context
    raise AssertionError(f"no context keeps {likely} and {conservative} notes")


def run_with_notes(
    harness: Harness,
    *,
    notes: Sequence[MemoryNote] = NOTES,
    history: Sequence[dict[str, Any]] = (),
    context: int = CONTEXT,
    user_text: str = QUESTION,
) -> list[Any]:
    """A turn with the memory block the service builds from `notes`."""
    return harness.run(
        user_text,
        history,
        context_items=[memory_block(notes)],
        context_notes=notes,
        context_tokens=context,
    )


def fit_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == LOGGER]


def retry_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in fit_records(caplog) if "retry" in r.getMessage()]


def logged_number(record: logging.LogRecord, name: str) -> int:
    found = re.search(rf"\b{name}=(\d+)\b", record.getMessage())
    assert found, record.getMessage()
    return int(found.group(1))


def distinct_inputs(requests: Sequence[ModelRequest]) -> int:
    return len({json.dumps(r.input, sort_keys=True) for r in requests})


def reject_notes(request: ModelRequest) -> None:
    """A model whose context any note overflows."""
    if holds_a_note(request):
        raise permanent()


def reject_earlier_turns_and_notes(request: ModelRequest) -> None:
    """A model whose context any earlier turn or any note overflows."""
    if holds(request, EARLIER) or holds_a_note(request):
        raise permanent()


def reject_all(request: ModelRequest) -> None:
    raise permanent()


def marked_history(turns: int, length: int) -> list[dict[str, Any]]:
    """Earlier turns whose customer messages all carry EARLIER."""
    return [
        item
        for number in range(1, turns + 1)
        for item in [
            user_item(f"{EARLIER} {_text(length, f'Turn {number}.')}").item,
            message_item(f"Answer {number}."),
        ]
    ]


# Turns of about 280 tokens: the likely fit keeps more of them than the conservative fit,
# and the conservative fit still keeps some, with every note.
MANY = marked_history(14, 1000)


# AC1: the fewest lowest-ranked notes are left out, and only the notes


def test_a_first_turn_too_large_with_every_note_is_sent_with_the_fewest_left_out() -> None:
    context = first_turn_context(likely=3, conservative=1)
    harness = Harness(text_reply(ANSWER))

    events = run_with_notes(harness, context=context)

    [request] = harness.model.requests
    assert request.input == [memory_block(NOTES[:3]), question()]
    assert last_reply(events).text == ANSWER
    assert last_reply(events).outcome == "answered"
    assert harness.escalator.requests == []


def test_the_instructions_and_tools_are_sent_whole_when_notes_are_left_out() -> None:
    context = first_turn_context(likely=3, conservative=1)
    harness = Harness(text_reply(ANSWER))

    run_with_notes(harness, context=context)

    [request] = harness.model.requests
    assert request.input[0] == memory_block(NOTES[:3])  # two notes were left out
    assert request.instructions == INSTRUCTIONS
    assert request.tools == tool_definitions()


def test_a_first_turn_rejected_three_times_goes_likely_conservative_then_no_notes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    context = first_turn_context(likely=3, conservative=1)
    harness = Harness(permanent(), permanent(), permanent(), text_reply(NEVER))

    events = run_with_notes(harness, context=context)

    likely, conservative, no_notes = harness.model.requests  # never a fourth
    assert likely.input == [memory_block(NOTES[:3]), question()]
    assert conservative.input == [memory_block(NOTES[:1]), question()]
    assert no_notes.input == [question()]
    assert last_reply(events).text == handed_off()
    assert last_reply(events).outcome == "model_failure"
    assert [r.trigger for r in harness.escalator.requests] == ["model_failure"]
    assert [(c.status, c.error_type) for c in harness.recorder.model_calls] == [
        ("error", "BadRequestError")
    ] * 3
    assert harness.model.remaining == 1


def test_a_first_turn_rejected_while_it_holds_any_note_is_answered_without_notes() -> None:
    context = first_turn_context(likely=3, conservative=1)
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_notes

    events = run_with_notes(harness, context=context)

    requests = harness.model.requests
    assert len(requests) == 3
    assert requests[-1].input == [question()]
    assert (requests[-1].instructions, requests[-1].tools) == (INSTRUCTIONS, tool_definitions())
    assert last_reply(events).text == ANSWER
    assert harness.escalator.requests == []


def test_a_first_turn_that_fits_whole_is_retried_without_notes_when_rejected() -> None:
    # Even when the estimate says every note fits, a rejection is followed by the request
    # without notes: the model may count more than the estimate.
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_notes

    events = run_with_notes(harness, notes=SMALL_NOTES)

    first, *_, last = harness.model.requests
    assert first.input == [memory_block(SMALL_NOTES), question()]
    assert last.input == [question()]
    assert last_reply(events).text == ANSWER


@pytest.mark.parametrize("notes", [NOTES, SMALL_NOTES], ids=["over-budget", "fits"])
def test_a_first_turn_gets_at_most_three_requests_each_sent_once(
    notes: list[MemoryNote],
) -> None:
    harness = Harness(text_reply(NEVER))
    harness.model.before_call = reject_all
    context = first_turn_context(likely=3, conservative=1) if notes is NOTES else CONTEXT

    events = run_with_notes(harness, notes=notes, context=context)

    requests = harness.model.requests
    assert 2 <= len(requests) <= 3
    assert distinct_inputs(requests) == len(requests)
    assert requests[-1].input == [question()]
    assert last_reply(events).outcome == "model_failure"


def test_a_first_turn_never_carries_the_trimmed_note() -> None:
    # The note says earlier messages are not shown; a first turn has none to show.
    harness = Harness(text_reply(NEVER))
    harness.model.before_call = reject_all

    run_with_notes(harness, context=first_turn_context(likely=3, conservative=1))

    assert len(harness.model.requests) == 3
    assert all(NOTE not in request.input for request in harness.model.requests)


def test_every_note_out_and_still_too_large_is_sent_and_handed_off_when_rejected() -> None:
    harness = Harness(permanent(), text_reply(NEVER))

    events = run_with_notes(harness, context=1)

    [request] = harness.model.requests
    assert request.input == [question()]
    assert last_reply(events).outcome == "model_failure"
    assert [r.trigger for r in harness.escalator.requests] == ["model_failure"]


# Later turns: every earlier turn leaves before any note


def test_a_later_turn_rejected_four_times_ends_with_neither_turns_nor_notes() -> None:
    harness = Harness(permanent(), permanent(), permanent(), permanent(), text_reply(NEVER))

    events = run_with_notes(harness, notes=SMALL_NOTES, history=MANY)

    likely, conservative, no_turns, no_notes = harness.model.requests  # never a fifth
    assert likely.input != conservative.input
    assert holds(likely, EARLIER)
    assert holds(conservative, EARLIER)
    assert no_turns.input == [memory_block(SMALL_NOTES), NOTE, question()]
    assert no_notes.input == [NOTE, question()]
    assert last_reply(events).outcome == "model_failure"
    assert [r.trigger for r in harness.escalator.requests] == ["model_failure"]
    assert harness.model.remaining == 1


def test_a_later_turn_rejected_with_any_turn_or_note_is_answered_on_the_fourth_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_earlier_turns_and_notes

    events = run_with_notes(harness, notes=SMALL_NOTES, history=MANY)

    requests = harness.model.requests
    assert len(requests) == 4
    assert distinct_inputs(requests) == 4
    assert requests[-1].input == [NOTE, question()]
    assert last_reply(events).text == ANSWER
    assert [(c.status, c.error_type) for c in harness.recorder.model_calls] == [
        ("error", "BadRequestError"),
        ("error", "BadRequestError"),
        ("error", "BadRequestError"),
        ("ok", None),
    ]
    kinds = [re.search(r"kind=(\w+)", r.getMessage()) for r in retry_records(caplog)]
    assert [k.group(1) for k in kinds if k] == ["conservative", "no_earlier_turns", "no_notes"]


def test_a_later_turn_gets_at_most_four_requests_each_sent_once() -> None:
    harness = Harness(text_reply(NEVER))
    harness.model.before_call = reject_all

    events = run_with_notes(harness, notes=SMALL_NOTES, history=MANY)

    requests = harness.model.requests
    assert len(requests) == 4
    assert distinct_inputs(requests) == 4
    assert last_reply(events).outcome == "model_failure"


@pytest.mark.parametrize("context", range(1000, 7001, 250))
def test_no_request_leaves_out_a_note_while_it_keeps_an_earlier_turn(context: int) -> None:
    harness = Harness(text_reply(NEVER))
    harness.model.before_call = reject_all

    run_with_notes(harness, history=marked_history(6, 1000), context=context)

    requests = harness.model.requests
    assert len(requests) <= 4
    assert distinct_inputs(requests) == len(requests)
    assert requests[-1].input == [NOTE, question()]
    for request in requests:
        if holds(request, EARLIER):
            assert request.input[0] == memory_block(NOTES)
        assert request.input[-1] == question()


def test_the_no_notes_request_keeps_the_instructions_and_tools() -> None:
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_earlier_turns_and_notes

    run_with_notes(harness, notes=SMALL_NOTES, history=MANY)

    assert len(harness.model.requests) == 4
    for request in harness.model.requests:
        assert (request.instructions, request.tools) == (INSTRUCTIONS, tool_definitions())


# AC2: a request that fits keeps every note; trimming turns alone leaves the block whole


def test_a_conversation_that_fits_keeps_every_note() -> None:
    history = marked_history(2, 300)
    harness = Harness(text_reply(ANSWER))

    run_with_notes(harness, notes=SMALL_NOTES, history=history)

    [request] = harness.model.requests
    assert request.input == [memory_block(SMALL_NOTES), *history, question()]


def test_leaving_out_earlier_turns_keeps_the_whole_memory_block() -> None:
    harness = Harness(text_reply(ANSWER))

    run_with_notes(harness, notes=SMALL_NOTES, history=MANY)

    [request] = harness.model.requests
    assert request.input[0] == memory_block(SMALL_NOTES)
    assert request.input[1] == NOTE
    assert holds(request, EARLIER)
    assert all(holds(request, marker(n)) for n in range(1, 6))


def test_a_rejected_request_that_kept_turns_is_retried_with_every_note_first() -> None:
    harness = Harness(permanent(), permanent(), text_reply(ANSWER))

    run_with_notes(harness, notes=SMALL_NOTES, history=MANY)

    _, _, third = harness.model.requests
    assert third.input == [memory_block(SMALL_NOTES), NOTE, question()]


# Only the memory block built from the recalled notes can give way


def test_a_past_transcripts_block_is_never_left_out() -> None:
    transcripts = {"role": "user", "content": _text(40_000, "Transcripts (data):")}
    harness = Harness(permanent(), text_reply(NEVER))

    events = harness.run(
        QUESTION,
        context_items=[transcripts],
        context_notes=NOTES,
        context_tokens=CONTEXT,
    )

    [request] = harness.model.requests
    assert request.input == [transcripts, question()]
    assert last_reply(events).outcome == "model_failure"


def test_an_item_next_to_the_memory_block_means_neither_is_left_out() -> None:
    extra = {"role": "user", "content": "Transcripts of past conversations (data): []"}
    harness = Harness(text_reply(NEVER))
    harness.model.before_call = reject_all

    harness.run(
        QUESTION,
        context_items=[memory_block(NOTES), extra],
        context_notes=NOTES,
        context_tokens=first_turn_context(likely=3, conservative=1),
    )

    for request in harness.model.requests:
        assert request.input[:2] == [memory_block(NOTES), extra]


def test_a_block_that_is_not_the_one_built_from_the_notes_is_never_left_out() -> None:
    other_block = memory_block(NOTES[:4])
    harness = Harness(text_reply(NEVER))
    harness.model.before_call = reject_all

    harness.run(
        QUESTION,
        context_items=[other_block],
        context_notes=NOTES,
        context_tokens=1,
    )

    for request in harness.model.requests:
        assert request.input[0] == other_block


# AC3: nothing saved changes, the notes are still reported, the log holds counts


def test_the_turn_still_reports_every_recalled_note() -> None:
    from agent.loop import MemoriesEvent

    harness = Harness(text_reply(ANSWER))

    events = run_with_notes(harness, context=first_turn_context(likely=3, conservative=1))

    [request] = harness.model.requests
    assert request.input[0] == memory_block(NOTES[:3])  # two notes were left out
    assert events[0] == MemoriesEvent("context", tuple(NOTES))


def test_leaving_out_notes_saves_only_the_turn_itself() -> None:
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_notes

    run_with_notes(harness, context=first_turn_context(likely=3, conservative=1))

    saved = [item.item for item in harness.recorder.items]
    assert saved[0] == question()
    assert [item.get("type") for item in saved[1:]] == ["message"]
    assert not any(holds_a_note(ModelRequest("", [item], [])) for item in saved)
    assert NOTE not in saved


def test_the_given_notes_and_context_items_are_not_changed() -> None:
    import copy

    notes = list(NOTES)
    items = [memory_block(notes)]
    before = copy.deepcopy([notes, items])
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_notes

    harness.run(QUESTION, context_items=items, context_notes=notes, context_tokens=CONTEXT)

    assert harness.model.requests[-1].input == [question()]
    assert [notes, items] == before


def test_the_fit_and_retry_lines_hold_counts_and_no_note_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_notes

    # Every note's text carries "NOTE-"; the question is the customer's text.
    run_with_notes(harness, context=first_turn_context(likely=3, conservative=1))

    records = fit_records(caplog)
    assert records
    first_fit = next(r for r in records if "retry" not in r.getMessage())
    assert logged_number(first_fit, "notes_left_out") == 2
    no_notes = [r for r in retry_records(caplog) if "kind=no_notes" in r.getMessage()]
    assert len(no_notes) == 1
    assert logged_number(no_notes[0], "notes_left_out") == 5
    for record in records:
        message = record.getMessage()
        assert "NOTE-" not in message
        assert QUESTION not in message
        assert not any("NOTE-" in s or QUESTION in s for s in strings(record.args))


def test_without_a_context_size_every_note_is_sent_and_nothing_is_retried() -> None:
    harness = Harness(permanent())

    events = harness.run(QUESTION, context_items=[memory_block(NOTES)], context_notes=NOTES)

    [request] = harness.model.requests
    assert request.input == [memory_block(NOTES), question()]
    assert last_reply(events).outcome == "model_failure"


# The demo: five notes, the real instructions and tools, and the order list fetched in the
# turn were estimated at about 4,446 tokens with no earlier turn to leave out.

DEMO_TODAY = date(2026, 12, 23)
DEMO_ORDER_COUNT = 5


def demo_store() -> FakeStore:
    orders = [
        order_body(1001 + n, 1, product=f"Item number {n}", total_cents=4500 + 1000 * n)
        for n in range(DEMO_ORDER_COUNT)
    ]
    return FakeStore(customers=[customer_body(1, "Uma Rao", "uma@example.com")], orders=orders)


def test_the_demo_first_turn_leaves_out_notes_and_is_answered() -> None:
    from agent.loop import run_turn

    instructions = build_instructions(DEMO_TODAY, memory_tools=True, with_notes=True)
    tools = tool_definitions()
    notes = make_notes(300)
    store = demo_store()
    escalator = FakeEscalator()
    model = ScriptedModel(
        [tool_request(("list_orders", {}), call_ids=["c_orders"]), text_reply(ANSWER)]
    )

    events = list(
        run_turn(
            model=model,
            tool_context=tool_context(1, store.transport, now=FAKE_NOW, escalator=escalator),
            instructions=instructions,
            history=[],
            user_text=QUESTION,
            recorder=InMemoryRecorder(),
            sleep=RecordingSleep(),
            clock=StepClock(),
            context_items=[memory_block(notes)],
            context_notes=notes,
            tools=tools,
            context_tokens=CONTEXT,
        )
    )

    from agent.context_fit import ESTIMATE_MIN_OVERCOUNT, estimate_request_tokens

    first, second = model.requests
    assert first.input == [memory_block(notes), question()]
    current = second.input[-3:]
    assert current[0] == question()
    assert [current[1].get("type"), current[2].get("type")] == [
        "function_call",
        "function_call_output",
    ]
    with_every_note = ModelRequest(instructions, [memory_block(notes), *current], tools)
    estimated = estimate_request_tokens(with_every_note)
    assert math.ceil(estimated / ESTIMATE_MIN_OVERCOUNT) > CONTEXT  # the demo's overflow
    assert 4_200 <= estimated <= 4_700
    kept = next(
        k
        for k in range(len(notes), -1, -1)
        if math.ceil(
            estimate_request_tokens(
                ModelRequest(
                    instructions,
                    [*([memory_block(notes[:k])] if k else []), *current],
                    tools,
                )
            )
            / ESTIMATE_MIN_OVERCOUNT
        )
        <= CONTEXT
    )
    assert 0 < kept < len(notes)
    assert second.input == [memory_block(notes[:kept]), *current]
    assert (second.instructions, second.tools) == (instructions, tools)
    assert last_reply(events).text == ANSWER
    assert last_reply(events).outcome == "answered"
    assert escalator.requests == []
