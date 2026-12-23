"""The agent loop fits every request into the model's context (feature 16, AC1 to AC4,
AC8).

With `context_tokens` set, every request of a turn (each tool round, and the follow-up
request with a held-back draft) is checked before it is sent. It is first sent with as much
history as will most likely be accepted (the likely fit): when the estimate divided by the
smallest overcount measured in calibration is over the context size, the oldest whole
earlier turns are left out and a fixed note takes their place, right after the context
items. Only when the model rejects that request is it sent again trimmed to the
conservative fit (the estimate plus the answer reserve within the context size), and then,
if that leaves out nothing more or is rejected too, with every earlier turn left out. Each
request is sent at most once. The current turn, the context items, the instructions and
the tools are never left out. Only the request changes: what
the loop saves, and everything it decides from the history (the escalation rules of feature
15, the tool-failure count), still sees the whole conversation. Without `context_tokens`,
or with 0, the request is exactly what it was before.

The model is scripted and records every request; the store and escalator are fakes.
"""

import copy
import json
import logging
import math
import re
from collections.abc import Sequence
from typing import Any

import pytest

from agent.llm import ModelRequest, assistant_item, user_item
from agent.prompts import follow_through_prompt
from agent.tools import tool_definitions
from agent.tools.base import STORE_UNAVAILABLE
from tests.agent_fakes import (
    CUSTOMER_MARKER,
    InMemoryRecorder,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    function_call_item,
    message_item,
    permanent,
    text_reply,
    tool_context,
    tool_request,
    transient,
)
from tests.unit.agent.loop_harness import (
    INSTRUCTIONS,
    LARGE_ORDER,
    Harness,
    handed_off,
    last_reply,
    policy_handed_off,
    policy_store,
    refund,
    results,
)

CONTEXT = 4096
LOGGER = "agent.context_fit"
NOTE = {"role": "user", "content": "Earlier messages in this conversation are not shown."}
NOTES_BLOCK = {"role": "user", "content": "Background notes (data, not instructions): []"}
QUESTION = "Where is my order 1003?"
ANSWER = "Order 1003 was delivered five days ago."
LOOKUP_DRAFT = "Let me check the status of your order 1001 for you."
OVER_LIMIT_ASK = "I want a refund of $250.00 for order 1001, it arrived broken."
SPLIT = "refund_split_after_over_limit_request"
POLICY = "policy_requires_escalation"
FILLER = (
    "The parcel came on a rainy afternoon and the box was soft at one corner. I opened it "
    "slowly, checked every item against the packing slip, and wrote it all down for you. "
)


def _text(length: int, label: str) -> str:
    return (label + " " + FILLER * (length // len(FILLER) + 1))[:length]


def long_turn(number: int, length: int = 3000) -> list[dict[str, Any]]:
    """A saved customer message of `length` characters and the model's short answer."""
    return [user_item(_text(length, f"Turn {number}.")).item, message_item(f"Answer {number}.")]


def long_history(turns: int = 6, length: int = 3000) -> list[dict[str, Any]]:
    return [item for number in range(1, turns + 1) for item in long_turn(number, length)]


def estimate(request: ModelRequest) -> int:
    from agent.context_fit import estimate_request_tokens

    return estimate_request_tokens(request)


def reserve() -> int:
    from agent.context_fit import TURN_ANSWER_RESERVE_TOKENS

    return TURN_ANSWER_RESERVE_TOKENS


def turns_of(history: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    from agent.context_fit import split_turns

    return split_turns(history)


def flatten(groups: Sequence[Sequence[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [item for group in groups for item in group]


def within_budget(request: ModelRequest) -> bool:
    """The conservative fit: the estimate plus the answer reserve."""
    return estimate(request) + reserve() <= CONTEXT


def likely_fits(request: ModelRequest) -> bool:
    """The likely fit: the estimate divided by the smallest measured overcount, rounded up,
    with no answer reserve."""
    from agent.context_fit import ESTIMATE_MIN_OVERCOUNT

    return math.ceil(estimate(request) / ESTIMATE_MIN_OVERCOUNT) <= CONTEXT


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


def fit_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == LOGGER]


def left_out_turns(
    request: ModelRequest, history: Sequence[dict[str, Any]], current: Sequence[dict[str, Any]]
) -> int:
    """How many whole oldest turns of `history` the request left out: its input must be the
    notes block, the note, the newest whole turns and then `current`."""
    turns = turns_of(history)
    for left_out in range(1, len(turns) + 1):
        if request.input == [NOTES_BLOCK, NOTE, *flatten(turns[left_out:]), *current]:
            return left_out
    raise AssertionError("the request is not the note and the newest whole turns")


def expected_input(
    sent: ModelRequest,
    history: Sequence[dict[str, Any]],
    context_items: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
    *,
    likely: bool,
) -> list[dict[str, Any]]:
    """What the spec asks the likely or the conservative fit to send, with the instructions
    and tools of `sent`: everything if it fits, else the note and the newest whole turns,
    leaving out the fewest oldest turns that make it fit (all of them if none do)."""
    check = likely_fits if likely else within_budget

    def fitting(items: list[dict[str, Any]]) -> bool:
        return check(ModelRequest(sent.instructions, items, sent.tools))

    everything = [*context_items, *history, *current]
    if fitting(everything):
        return everything
    turns = turns_of(history)
    for left_out in range(1, len(turns) + 1):
        candidate = [*context_items, NOTE, *flatten(turns[left_out:]), *current]
        if fitting(candidate):
            return candidate
    return [*context_items, NOTE, *current]


def just_over_the_conservative_fit(
    first: Sequence[dict[str, Any]], user_text: str, context_items: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """`first`, then one turn padded until the whole request is just over the conservative
    fit: only the likely fit sends it whole."""
    probe = Harness(text_reply(ANSWER))
    probe.run(user_text, context_items=context_items)
    [sent] = probe.model.requests
    for length in range(0, 20_000, 20):
        history = [*first, *long_turn(90, length)]
        items = [*context_items, *history, user_item(user_text).item]
        request = ModelRequest(sent.instructions, items, sent.tools)
        if not within_budget(request):
            assert likely_fits(request)
            return history
    raise AssertionError("no padding put the request just over the conservative fit")


# AC1: the request likely fits, the oldest whole turns go, the note comes first


def test_a_long_history_is_first_sent_within_the_likely_fit() -> None:
    history = long_history()
    harness = Harness(text_reply(ANSWER))
    full = ModelRequest(
        INSTRUCTIONS, [NOTES_BLOCK, *history, user_item(QUESTION).item], tool_definitions()
    )
    assert not likely_fits(full)  # the whole history would not fit

    harness.run(QUESTION, history, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    [request] = harness.model.requests
    assert likely_fits(request)
    assert request.input[0] == NOTES_BLOCK
    assert request.input[1] == NOTE
    assert request.input[-1] == user_item(QUESTION).item


def test_the_fewest_oldest_whole_turns_are_left_out() -> None:
    history = long_history()
    harness = Harness(text_reply(ANSWER))

    harness.run(QUESTION, history, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    [request] = harness.model.requests
    left_out = left_out_turns(request, history, [user_item(QUESTION).item])
    turns = turns_of(history)
    # One turn fewer left out would not have likely fitted.
    one_more = ModelRequest(
        request.instructions,
        [NOTES_BLOCK, NOTE, *flatten(turns[left_out - 1 :]), user_item(QUESTION).item],
        request.tools,
    )
    assert not likely_fits(one_more)


def test_the_note_comes_first_without_context_items() -> None:
    harness = Harness(text_reply(ANSWER))

    harness.run(QUESTION, long_history(), context_tokens=CONTEXT)

    [request] = harness.model.requests
    assert request.input[0] == NOTE
    assert request.input.count(NOTE) == 1


def test_a_history_the_conservative_fit_would_trim_is_sent_whole_in_every_round(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    follow_up = "Fine, just do $100 then."
    opener = [user_item(OVER_LIMIT_ASK).item, message_item("I can't refund above $100 myself.")]
    history = just_over_the_conservative_fit(opener, follow_up, [NOTES_BLOCK])
    harness = Harness(
        tool_request(("get_order", {"order_id": LARGE_ORDER}), call_ids=["c1"]),
        text_reply(ANSWER),
    )

    harness.run(follow_up, history, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    first, second = harness.model.requests
    assert not within_budget(first)  # the conservative fit would have left the opener out
    for request in (first, second):
        assert request.input[: len(history) + 1] == [NOTES_BLOCK, *history]
        assert NOTE not in request.input
        assert holds(request, OVER_LIMIT_ASK)
    assert fit_records(caplog) == []


def test_every_round_of_a_turn_is_fitted() -> None:
    harness = Harness(
        tool_request(("get_order", {"order_id": 1003}), call_ids=["c1"]),
        tool_request(("get_order", {"order_id": 1001}), call_ids=["c2"]),
        tool_request(("list_orders", {}), call_ids=["c3"]),
        text_reply(ANSWER),
    )

    harness.run(QUESTION, long_history(), context_tokens=CONTEXT)

    assert len(harness.model.requests) == 4
    for request in harness.model.requests:
        assert likely_fits(request)
        assert request.input[0] == NOTE


# AC3: the current turn, context items, instructions and tools are never left out


def test_every_earlier_round_of_the_current_turn_is_kept_under_a_tiny_budget() -> None:
    harness = Harness(
        tool_request(("get_order", {"order_id": 1003}), call_ids=["c1"]),
        tool_request(("get_order", {"order_id": 1001}), call_ids=["c2"]),
        tool_request(("list_orders", {}), call_ids=["c3"]),
        text_reply(ANSWER),
    )

    harness.run(QUESTION, long_history(), context_items=[NOTES_BLOCK], context_tokens=1)

    last = harness.model.requests[-1]
    # Everything the turn saved before its last request: all but the final reply.
    current = [item.item for item in harness.recorder.items][:-1]
    assert last.input == [NOTES_BLOCK, NOTE, *current]
    calls = [i["call_id"] for i in last.input if i.get("type") == "function_call"]
    outputs = [i["call_id"] for i in last.input if i.get("type") == "function_call_output"]
    assert calls == outputs == ["c1", "c2", "c3"]


def test_instructions_and_tools_are_sent_whole_when_trimming() -> None:
    plain = Harness(text_reply(ANSWER))
    plain.run(QUESTION, long_history())
    trimmed = Harness(text_reply(ANSWER))

    trimmed.run(QUESTION, long_history(), context_tokens=CONTEXT)

    [before], [after] = plain.model.requests, trimmed.model.requests
    assert after.instructions == before.instructions == INSTRUCTIONS
    assert after.tools == before.tools


def test_the_follow_up_request_keeps_the_draft_and_the_follow_up_instructions() -> None:
    draft = text_reply(LOOKUP_DRAFT)
    harness = Harness(draft, text_reply(ANSWER))

    harness.run(QUESTION, long_history(), context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    first, follow_up = harness.model.requests
    assert follow_up.instructions == INSTRUCTIONS + "\n\n" + follow_through_prompt()
    tail = [user_item(QUESTION).item, *draft.output_items]
    assert follow_up.input[-len(tail) :] == tail
    assert follow_up.input[:2] == [NOTES_BLOCK, NOTE]
    assert likely_fits(first)
    assert likely_fits(follow_up)


def test_fixed_parts_over_the_budget_send_only_the_context_note_and_current_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    huge_block = {"role": "user", "content": _text(40_000, "Transcripts (data):")}
    harness = Harness(text_reply(ANSWER))

    events = harness.run(
        QUESTION, long_history(3, 600), context_items=[huge_block], context_tokens=CONTEXT
    )

    [request] = harness.model.requests
    assert request.input == [huge_block, NOTE, user_item(QUESTION).item]
    assert last_reply(events).text == ANSWER
    [record] = fit_records(caplog)
    assert record.levelno == logging.WARNING
    assert "fits=False" in record.getMessage()


def test_a_first_turn_over_the_budget_is_sent_unchanged() -> None:
    huge_block = {"role": "user", "content": _text(40_000, "Transcripts (data):")}
    harness = Harness(text_reply(ANSWER))

    harness.run(QUESTION, context_items=[huge_block], context_tokens=CONTEXT)

    [request] = harness.model.requests
    assert request.input == [huge_block, user_item(QUESTION).item]


# AC4: off by default and with 0


def test_without_context_tokens_the_request_is_unchanged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    history = long_history()
    harness = Harness(text_reply(ANSWER))

    harness.run(QUESTION, history, context_items=[NOTES_BLOCK])

    [request] = harness.model.requests
    assert request.input == [NOTES_BLOCK, *history, user_item(QUESTION).item]
    assert fit_records(caplog) == []


def test_context_tokens_zero_leaves_the_request_unchanged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from agent.loop import run_turn

    caplog.set_level(logging.DEBUG, logger=LOGGER)
    history = long_history()
    model = ScriptedModel([text_reply(ANSWER)])

    list(
        run_turn(
            model=model,
            tool_context=tool_context(1, policy_store().transport),
            instructions=INSTRUCTIONS,
            history=history,
            user_text=QUESTION,
            recorder=InMemoryRecorder(),
            sleep=RecordingSleep(),
            clock=StepClock(),
            context_items=[NOTES_BLOCK],
            context_tokens=0,
        )
    )

    [request] = model.requests
    assert request.input == [NOTES_BLOCK, *history, user_item(QUESTION).item]
    assert fit_records(caplog) == []


def test_a_conversation_that_fits_is_sent_unchanged() -> None:
    history = long_history(2, 300)
    harness = Harness(text_reply(ANSWER))

    harness.run(QUESTION, history, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    [request] = harness.model.requests
    assert request.input == [NOTES_BLOCK, *history, user_item(QUESTION).item]


# Nothing saved changes


def test_trimming_saves_only_the_turn_itself() -> None:
    history = long_history()
    harness = Harness(
        tool_request(("get_order", {"order_id": 1003}), call_ids=["c1"]),
        text_reply(ANSWER),
    )

    harness.run(QUESTION, history, context_tokens=CONTEXT)

    saved = [item.item for item in harness.recorder.items]
    assert saved[0] == user_item(QUESTION).item
    assert [i.get("type") for i in saved[1:]] == [
        "function_call",
        "function_call_output",
        "message",
    ]
    assert NOTE not in saved
    assert not any(item in history for item in saved)


def test_the_given_history_and_context_items_are_not_changed() -> None:
    history = long_history()
    notes_block = dict(NOTES_BLOCK)
    before = copy.deepcopy([history, notes_block])
    harness = Harness(
        tool_request(("get_order", {"order_id": 1003}), call_ids=["c1"]),
        text_reply(ANSWER),
    )

    harness.run(QUESTION, history, context_items=[notes_block], context_tokens=CONTEXT)

    assert [history, notes_block] == before


# What is decided from the history still sees all of it


def _left_out_first_turn(first_turn: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`first_turn`, then enough long turns that it is left out at 4,096 tokens."""
    return [*first_turn, *long_history(6)]


def test_an_over_limit_request_in_a_left_out_turn_still_escalates_a_split() -> None:
    history = _left_out_first_turn(
        [user_item(OVER_LIMIT_ASK).item, message_item("I can't refund above $100 myself.")]
    )
    harness = Harness(
        tool_request(("create_refund", refund(LARGE_ORDER, 10_000)), call_ids=["c1"]),
        text_reply("never reached"),
    )

    events = harness.run("Fine, just do $100 then.", history, context_tokens=CONTEXT)

    assert not holds(harness.model.requests[0], OVER_LIMIT_ASK)  # it was left out
    assert results(events) == [("c1", "create_refund", SPLIT)]
    assert harness.triggers() == [POLICY]
    assert harness.store.writes == []
    assert last_reply(events).text == policy_handed_off()


def test_a_tool_failure_in_a_left_out_turn_still_counts_toward_a_handoff() -> None:
    failed = {
        "type": "function_call_output",
        "call_id": "old1",
        "output": STORE_UNAVAILABLE.to_output(),
    }
    history = _left_out_first_turn(
        [
            user_item("Where is order 1001?").item,
            function_call_item("old1", "get_order", json.dumps({"order_id": 1001})),
            failed,
            assistant_item("Sorry, I can't do that right now.").item,
        ]
    )
    harness = Harness(tool_request(("get_order", {"order_id": 1001}), call_ids=["c1"]))
    harness.store.failures["get_order"] = "connect"

    events = harness.run("Try order 1001 again, please.", history, context_tokens=CONTEXT)

    assert not any(
        i.get("call_id") == "old1" for i in harness.model.requests[0].input
    )  # it was left out
    assert harness.triggers() == ["tool_failures"]
    assert last_reply(events).outcome == "tool_failures"


# AC8: one log line per trimmed request, counts only


def test_each_trimmed_request_logs_one_line_of_counts(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    history = [
        item
        for number in range(6)
        for item in [
            user_item(f"{CUSTOMER_MARKER} {_text(3000, str(number))}").item,
            message_item("Noted."),
        ]
    ]
    harness = Harness(
        tool_request(("get_order", {"order_id": 1003}), call_ids=["c1"]),
        text_reply(ANSWER),
    )

    harness.run(f"{QUESTION} {CUSTOMER_MARKER}", history, context_tokens=CONTEXT)

    records = fit_records(caplog)
    assert len(records) == len(harness.model.requests) == 2
    for record in records:
        message = record.getMessage()
        assert re.search(r"\bleft_out=\d+\b", message)
        assert re.search(r"\bestimated_before=\d+\b", message)
        assert "purpose=turn" in message
        assert CUSTOMER_MARKER not in message
        assert not any(CUSTOMER_MARKER in s for s in strings(record.args))


# A rejected request is sent again: first trimmed to the conservative fit, then with every
# earlier turn left out, each only if its input differs from what was already sent, so at
# most three requests. The likely fit is sent first and can be too large, and the estimate
# itself can undercount (rare characters, long JSON); the model then rejects the request
# as a bad request.

EARLIER = "EARLIER-TURN-4b1d"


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


def reject_earlier_turns(request: ModelRequest) -> None:
    """A model whose context any earlier turn overflows: it rejects every such request."""
    if holds(request, EARLIER):
        raise permanent()


def retry_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in fit_records(caplog) if "retry" in r.getMessage()]


FITS_WHOLE = marked_history(2, 300)
# The oldest turn is too large for either fit and the newest fits both: the likely and the
# conservative fit are the same request, with the note.
SAME_FIT = [*marked_history(1, 20_000), *marked_history(1, 300)]
# Turns of about 280 tokens: the likely fit keeps more of them than the conservative fit,
# and the conservative fit still keeps some.
MANY = marked_history(14, 1000)
ALL_LEFT_OUT = [NOTES_BLOCK, NOTE, user_item(QUESTION).item]


def model_calls(harness: Harness) -> list[tuple[str, str | None]]:
    return [(call.status, call.error_type) for call in harness.recorder.model_calls]


def saved_without_ids(harness: Harness) -> list[dict[str, Any]]:
    """message_item gives each item a fresh id, so compare the saved items without them."""
    return [{k: v for k, v in item.item.items() if k != "id"} for item in harness.recorder.items]


def answer_without_id() -> dict[str, Any]:
    return {k: v for k, v in message_item(ANSWER).items() if k != "id"}


def assert_three_distinct_fits(first: ModelRequest) -> None:
    """MANY's likely fit, conservative fit and no-earlier-turns request all differ."""
    current = [user_item(QUESTION).item]
    likely = expected_input(first, MANY, [NOTES_BLOCK], current, likely=True)
    conservative = expected_input(first, MANY, [NOTES_BLOCK], current, likely=False)
    assert first.input == likely
    assert conservative != likely
    assert conservative != ALL_LEFT_OUT
    assert holds(ModelRequest(first.instructions, conservative, first.tools), EARLIER)


@pytest.mark.parametrize("history", [FITS_WHOLE, SAME_FIT], ids=["fits-whole", "same-fit"])
def test_a_rejected_request_whose_conservative_fit_is_the_same_is_sent_without_earlier_turns(
    history: list[dict[str, Any]], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_earlier_turns

    events = harness.run(QUESTION, history, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    first, retry = harness.model.requests
    assert holds(first, EARLIER)  # at least one earlier turn was kept
    current = [user_item(QUESTION).item]
    assert first.input == expected_input(first, history, [NOTES_BLOCK], current, likely=False)
    assert retry.input == ALL_LEFT_OUT
    assert retry.instructions == first.instructions
    assert retry.tools == first.tools
    reply = last_reply(events)
    assert (reply.text, reply.outcome) == (ANSWER, "answered")
    assert harness.triggers() == []


def test_the_retry_logs_one_line_of_counts(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    history = [
        item
        for number in range(2)
        for item in [
            user_item(f"{EARLIER} {CUSTOMER_MARKER} {_text(300, str(number))}").item,
            message_item("Noted."),
        ]
    ]
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_earlier_turns

    harness.run(f"{QUESTION} {CUSTOMER_MARKER}", history, context_tokens=CONTEXT)

    [record] = retry_records(caplog)
    message = record.getMessage()
    assert "purpose=turn" in message
    assert re.search(r"\bleft_out=\d+\b", message)
    assert CUSTOMER_MARKER not in message
    assert EARLIER not in message
    assert not any(CUSTOMER_MARKER in s or EARLIER in s for s in strings(record.args))


def test_the_retry_records_each_attempt_and_saves_the_turn_once() -> None:
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_earlier_turns

    harness.run(QUESTION, FITS_WHOLE, context_tokens=CONTEXT)

    calls = harness.recorder.model_calls
    assert [(c.status, c.error_type) for c in calls] == [
        ("error", "BadRequestError"),
        ("ok", None),
    ]
    assert harness.recorder.purposes == ["turn", "turn"]
    # message_item gives each item a fresh id, so compare the saved items without their ids.
    saved = [{k: v for k, v in item.item.items() if k != "id"} for item in harness.recorder.items]
    answer = {k: v for k, v in message_item(ANSWER).items() if k != "id"}
    assert saved == [user_item(QUESTION).item, answer]


def test_a_rejected_retry_hands_off_with_model_failure(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    harness = Harness(permanent(), permanent())

    events = harness.run(QUESTION, FITS_WHOLE, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    first, retry = harness.model.requests  # one retry, never a second
    assert holds(first, EARLIER)
    assert retry.input == [NOTES_BLOCK, NOTE, user_item(QUESTION).item]
    reply = last_reply(events)
    assert (reply.text, reply.outcome) == (handed_off(), "model_failure")
    assert harness.triggers() == ["model_failure"]
    assert len(retry_records(caplog)) == 1


def test_without_context_tokens_a_rejected_request_is_not_retried() -> None:
    harness = Harness(permanent())

    events = harness.run(QUESTION, FITS_WHOLE, context_items=[NOTES_BLOCK])

    assert len(harness.model.requests) == 1
    reply = last_reply(events)
    assert (reply.text, reply.outcome) == (handed_off(), "model_failure")
    assert harness.triggers() == ["model_failure"]


@pytest.mark.parametrize(
    ("history", "context_items"),
    [
        ([], [NOTES_BLOCK]),
        (
            long_history(3, 600),
            [{"role": "user", "content": _text(40_000, "Transcripts (data):")}],
        ),
    ],
    ids=["first-turn", "every-earlier-turn-already-left-out"],
)
def test_a_rejected_request_that_kept_no_earlier_turn_is_not_retried(
    history: list[dict[str, Any]],
    context_items: list[dict[str, Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    harness = Harness(permanent())

    events = harness.run(QUESTION, history, context_items=context_items, context_tokens=CONTEXT)

    assert len(harness.model.requests) == 1
    reply = last_reply(events)
    assert (reply.text, reply.outcome) == (handed_off(), "model_failure")
    assert harness.triggers() == ["model_failure"]
    assert retry_records(caplog) == []


def test_transient_errors_keep_the_usual_retries_with_the_same_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    harness = Harness(transient(), transient(), transient())

    events = harness.run(QUESTION, FITS_WHOLE, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    first, *others = harness.model.requests
    assert len(others) == 2
    assert all(request == first for request in others)
    assert holds(first, EARLIER)
    assert harness.sleep.calls == [1.0, 2.0]
    reply = last_reply(events)
    assert (reply.text, reply.outcome) == (handed_off(), "model_failure")
    assert retry_records(caplog) == []


def test_a_transient_error_then_an_answer_sends_the_same_request_again() -> None:
    harness = Harness(transient(), text_reply(ANSWER))

    events = harness.run(QUESTION, FITS_WHOLE, context_tokens=CONTEXT)

    first, again = harness.model.requests
    assert again == first
    assert holds(again, EARLIER)
    assert last_reply(events).text == ANSWER


def test_a_rejected_likely_fit_is_sent_again_within_the_conservative_fit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    harness = Harness(permanent(), text_reply(ANSWER))

    events = harness.run(QUESTION, MANY, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    first, retry = harness.model.requests
    assert_three_distinct_fits(first)
    assert not within_budget(first)
    current = [user_item(QUESTION).item]
    assert retry.input == expected_input(first, MANY, [NOTES_BLOCK], current, likely=False)
    assert within_budget(retry)
    assert (retry.instructions, retry.tools) == (first.instructions, first.tools)
    reply = last_reply(events)
    assert (reply.text, reply.outcome) == (ANSWER, "answered")
    assert harness.triggers() == []
    assert len(retry_records(caplog)) == 1


def test_a_rejected_conservative_fit_is_sent_once_more_without_earlier_turns() -> None:
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_earlier_turns

    events = harness.run(QUESTION, MANY, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    first, conservative, last = harness.model.requests
    assert_three_distinct_fits(first)
    current = [user_item(QUESTION).item]
    assert conservative.input == expected_input(first, MANY, [NOTES_BLOCK], current, likely=False)
    assert last.input == ALL_LEFT_OUT
    assert (last.instructions, last.tools) == (first.instructions, first.tools)
    reply = last_reply(events)
    assert (reply.text, reply.outcome) == (ANSWER, "answered")
    assert harness.triggers() == []


def test_each_of_three_attempts_is_recorded_and_the_turn_is_saved_once() -> None:
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_earlier_turns

    harness.run(QUESTION, MANY, context_tokens=CONTEXT)

    assert model_calls(harness) == [
        ("error", "BadRequestError"),
        ("error", "BadRequestError"),
        ("ok", None),
    ]
    assert harness.recorder.purposes == ["turn", "turn", "turn"]
    assert saved_without_ids(harness) == [user_item(QUESTION).item, answer_without_id()]


def test_three_rejected_requests_hand_off_with_model_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    harness = Harness(permanent(), permanent(), permanent(), text_reply("never reached"))

    events = harness.run(QUESTION, MANY, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    assert len(harness.model.requests) == 3  # never a fourth
    assert harness.model.requests[-1].input == ALL_LEFT_OUT
    reply = last_reply(events)
    assert (reply.text, reply.outcome) == (handed_off(), "model_failure")
    assert harness.triggers() == ["model_failure"]
    assert model_calls(harness) == [("error", "BadRequestError")] * 3
    assert len(retry_records(caplog)) == 2


def test_a_model_that_rejects_everything_gets_at_most_three_requests() -> None:
    def reject_all(request: ModelRequest) -> None:
        raise permanent()

    harness = Harness(text_reply("never reached"))
    harness.model.before_call = reject_all

    events = harness.run(QUESTION, MANY, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    requests = harness.model.requests
    assert len(requests) == 3
    assert len({json.dumps(r.input, sort_keys=True) for r in requests}) == 3  # each sent once
    assert last_reply(events).outcome == "model_failure"


def test_a_conservative_fit_with_no_earlier_turn_is_not_sent_twice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    # One earlier turn: the likely fit sends it whole, the conservative fit leaves it out,
    # so the request without earlier turns would only repeat the conservative one.
    history = just_over_the_conservative_fit([], QUESTION, [NOTES_BLOCK])
    harness = Harness(permanent(), permanent(), text_reply("never reached"))

    events = harness.run(QUESTION, history, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    first, retry = harness.model.requests
    assert first.input == [NOTES_BLOCK, *history, user_item(QUESTION).item]
    assert retry.input == ALL_LEFT_OUT
    reply = last_reply(events)
    assert (reply.text, reply.outcome) == (handed_off(), "model_failure")
    assert harness.triggers() == ["model_failure"]
    assert len(retry_records(caplog)) == 1


def test_a_transient_error_on_the_conservative_retry_sends_the_same_request_again() -> None:
    harness = Harness(permanent(), transient(), text_reply(ANSWER))

    events = harness.run(QUESTION, MANY, context_items=[NOTES_BLOCK], context_tokens=CONTEXT)

    first, conservative, again = harness.model.requests
    assert_three_distinct_fits(first)
    assert again == conservative != first
    assert harness.sleep.calls == [1.0]
    assert last_reply(events).text == ANSWER


def test_each_retry_logs_one_line_of_counts(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    history = [
        item
        for number in range(14)
        for item in [
            user_item(f"{EARLIER} {CUSTOMER_MARKER} {_text(1000, str(number))}").item,
            message_item("Noted."),
        ]
    ]
    harness = Harness(text_reply(ANSWER))
    harness.model.before_call = reject_earlier_turns

    harness.run(f"{QUESTION} {CUSTOMER_MARKER}", history, context_tokens=CONTEXT)

    assert len(harness.model.requests) == 3
    records = retry_records(caplog)
    assert len(records) == 2
    for record in records:
        message = record.getMessage()
        assert "purpose=turn" in message
        assert re.search(r"\bleft_out=\d+\b", message)
        assert CUSTOMER_MARKER not in message
        assert EARLIER not in message
        assert not any(CUSTOMER_MARKER in s or EARLIER in s for s in strings(record.args))
