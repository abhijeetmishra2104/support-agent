"""Fitting a request into the model's context.

The local model accepts at most 4,096 tokens per request: instructions, tools, every input
item and the answer together. A larger request is rejected, and the turn then ends in the
model_failure handoff. So the size of each request is estimated before it is sent.

The estimate needs no tokenizer. It counts characters: every ASCII digit and every
non-ASCII character as one token, every other character as 1/CHARS_PER_TOKEN of one, plus
a fixed overhead per request and per input item for what the chat template adds around
them. The constants were calibrated against the input tokens Ollama reported in the full
eval run 20261223T084720Z, so that the estimate is never below the real count for the
requests logged there (tests/unit/agent/test_context_fit_calibration.py checks it). Text
unlike those requests can still be undercounted (see estimate_text_tokens).

A turn request is fitted two ways. The likely fit, sent first, keeps as much history as
the model will most likely accept: the estimate divided by the smallest overcount measured
in calibration, with no room kept for the answer, within the context. The conservative fit,
sent only after the model rejected the likely one, keeps the estimate plus room for the
answer within the context. The loop's last resorts are every earlier turn left out, and
then every recalled memory note too.

When a turn's request would not fit, the oldest whole turns of the conversation are left
out of that request, and one fixed note takes their place. A turn is a customer message
and everything up to the next one, so a tool call always goes with its result. When even
every earlier turn left out is too large, the recalled memory notes give way next, the
lowest-ranked first (only when the caller offers smaller memory blocks; see fit_turn). The
instructions, the tools, any other context item and the current turn are never left out.
Only the request changes: nothing saved is touched, and every rule the code enforces still
reads the whole conversation.
"""

import json
import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, NamedTuple

from agent.llm import ModelRequest

# Room kept for the answer, which shares the context with the request. Turn answers in the
# run: p95 144 tokens, p99 227, max 1,408; 256 is the p99 rounded up to a multiple of 64.
# A longer answer is cut off by the context, which the model already handles today.
TURN_ANSWER_RESERVE_TOKENS: Final[int] = 256
# Handoff summaries in the run: p95 438, p99 and max 643. The p95 rounded up: reserving
# the p99 would leave the summary too little conversation to read, and a summary cut off
# fails its schema check, so code writes the sentences instead.
HANDOFF_ANSWER_RESERVE_TOKENS: Final[int] = 512
# The handoff summary request is almost all JSON (the conversation as one block of steps),
# which the estimate can undercount: a summary request built from 30 rounds of the
# calibration fixture's largest tool outputs was 3,752 tokens by Ollama's count against an
# estimate of 3,425, 9.5% under. So the summary's estimate is multiplied by this before it
# is compared with the context, which covers that case with about 5% to spare.
HANDOFF_ESTIMATE_FACTOR: Final[float] = 1.15
# Characters per token for everything but digits and non-ASCII characters. For each of the
# 40 requests in the calibration fixture, r = other characters / (reported tokens - digits
# - non-ASCII characters - overheads): min 4.09, p99 and max 4.54 (over all 2,245 turn
# requests of the run that could be rebuilt: min 4.09, max 4.64). The constant is the
# minimum times 0.95, rounded down to 0.01, so the estimate errs high: 1.047 to 1.155
# times the real count on the fixture, 1.047 to 1.179 on all 2,245 (at most 1.142 on the
# 466 first calls with no history), never below it. Part of that margin comes from the
# instructions and tool definitions, which the estimate overcounts by 360 to 480 tokens;
# conversation text alone has less, so the margin shrinks if those parts shrink. Today's
# no-notes prompt and tools with a short message and the answer reserve come to 3,437 of
# the 4,096.
CHARS_PER_TOKEN: Final[float] = 3.88
# The smallest estimate/real ratio measured: 1.047, over all 2,245 rebuilt turn requests of
# the run and over the calibration fixture. Rounded down, so an estimate divided by it is
# still at least the real count for every one of them. The likely fit divides by it: the
# request the model will most likely accept, without the conservative fit's margin. Before
# this feature Ollama answered requests of up to 4,094 tokens, so no answer reserve is kept
# for it: 771 of the run's 2,730 accepted turn requests were above 3,490 real tokens, the
# most the conservative fit lets through, and trimming them all lost what the customer
# first asked for.
ESTIMATE_MIN_OVERCOUNT: Final[float] = 1.04
# The chat template's own text around a request (system header, the tools preamble and
# the open assistant turn) and around each item (role markers, tool-call tags). Fitted
# together with CHARS_PER_TOKEN above.
REQUEST_OVERHEAD_TOKENS: Final[int] = 128
ITEM_OVERHEAD_TOKENS: Final[int] = 8

# Takes the place of the turns left out. Fixed text, so no customer text can reach it.
TRIMMED_NOTE: Final[str] = "Earlier messages in this conversation are not shown."

FitPurpose = Literal["turn", "handoff"]
FitRule = Literal["likely", "conservative"]

logger = logging.getLogger(__name__)

_ASCII_DIGITS: Final[bytes] = b"0123456789"


def estimate_text_tokens(text: str) -> int:
    """Tokens in `text`, rounded up. Digits are counted one each because the model's
    tokenizer splits numbers into single digits, and order numbers, amounts and dates are
    full of them. Every non-ASCII character is counted as one token.

    The calibration covers what the run sent: English text, JSON tool outputs and a little
    accented Latin. Text unlike it can be undercounted: rare emoji and combining marks
    (several tokens for one character), long runs of punctuation, and base64 or other
    random-looking strings (fewer characters per token than prose). The estimate is not a
    guarantee; when it lets through a request that is too large, the model rejects it and
    the loop's retry with every earlier turn left out is the backstop."""
    ascii_only = text.encode("ascii", "ignore")
    non_ascii = len(text) - len(ascii_only)
    digits = sum(ascii_only.count(digit) for digit in _ASCII_DIGITS)
    other = len(ascii_only) - digits
    return non_ascii + digits + math.ceil(other / CHARS_PER_TOKEN)


def estimate_item_tokens(item: Mapping[str, Any]) -> int:
    """Tokens of one input item: the text the template renders from it, plus the per-item
    overhead. An item of a shape this does not know is counted as its whole JSON, which can
    only overcount."""
    return ITEM_OVERHEAD_TOKENS + sum(estimate_text_tokens(text) for text in _item_texts(item))


def estimate_request_tokens(request: ModelRequest) -> int:
    """Tokens of the whole request. The structured output format is not counted: Ollama
    uses it to constrain the answer, not as prompt text."""
    return (
        REQUEST_OVERHEAD_TOKENS
        + estimate_text_tokens(request.instructions)
        + estimate_text_tokens(json.dumps(request.tools))
        + sum(estimate_item_tokens(item) for item in request.input)
    )


def answer_reserve(purpose: FitPurpose) -> int:
    return TURN_ANSWER_RESERVE_TOKENS if purpose == "turn" else HANDOFF_ANSWER_RESERVE_TOKENS


def fits(request: ModelRequest, context_tokens: int, *, purpose: FitPurpose = "turn") -> bool:
    """Whether the request and room for its answer fit `context_tokens`; 0 means no limit."""
    if context_tokens == 0:
        return True
    return estimate_request_tokens(request) + answer_reserve(purpose) <= context_tokens


def trimmed_note_item() -> dict[str, Any]:
    """The note as an input item; a new one each call, so no request shares it. A customer
    role item, like the context items, because the model reads it as part of the
    conversation."""
    return {"role": "user", "content": TRIMMED_NOTE}


def split_turns(items: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The items grouped into turns: a new turn starts at every customer message. Items
    before the first customer message form a group of their own, the first to be left out.
    A round's calls and their outputs are saved together within one turn, so no call is
    ever in a different group from its output."""
    turns: list[list[dict[str, Any]]] = []
    for item in items:
        if item.get("role") == "user" or not turns:
            turns.append([item])
        else:
            turns[-1].append(item)
    return turns


class TurnFit(NamedTuple):
    """A fitted turn input, how many earlier turns it leaves out and how many of the
    lowest-ranked memory notes."""

    items: list[dict[str, Any]]
    left_out: int
    notes_left_out: int = 0


def fit_turn_input(
    *,
    instructions: str,
    tools: Sequence[dict[str, Any]],
    context_items: Sequence[dict[str, Any]],
    earlier: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
    context_tokens: int,
    likely: bool = False,
    fewer_notes: Sequence[Sequence[dict[str, Any]]] = (),
) -> list[dict[str, Any]]:
    """The input of a turn request; see fit_turn."""
    return fit_turn(
        instructions=instructions,
        tools=tools,
        context_items=context_items,
        earlier=earlier,
        current=current,
        context_tokens=context_tokens,
        likely=likely,
        fewer_notes=fewer_notes,
    ).items


def fit_turn(
    *,
    instructions: str,
    tools: Sequence[dict[str, Any]],
    context_items: Sequence[dict[str, Any]],
    earlier: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
    context_tokens: int,
    likely: bool = False,
    fewer_notes: Sequence[Sequence[dict[str, Any]]] = (),
) -> TurnFit:
    """The input of a turn request: the context items, the earlier turns and the current
    turn, leaving out the fewest oldest earlier turns that make it fit. When any turn is
    left out, the note goes right after the context items. `likely` picks the likely fit,
    otherwise the conservative fit (see turn_fits).

    `fewer_notes` are smaller stand-ins for the context items, smallest last: entry i has
    the i+1 lowest-ranked memory notes left out, and the last entry has none (no memory
    block at all). Only when the request does not fit even with every earlier turn left
    out is the first entry that fits used in place of the context items, or else the last.
    Empty (the default), the context items are never left out.

    If it still does not fit, it is sent the smallest way anyway: that is the request most
    likely to be accepted, and if the model rejects it the loop hands off as for any model
    failure. The given items are returned as they are, never changed or copied.
    """
    everything = [*context_items, *earlier, *current]
    if context_tokens == 0:
        return TurnFit(everything, 0)
    rule: FitRule = "likely" if likely else "conservative"
    # The request is estimated part by part, which adds up to the same as estimating each
    # candidate whole, so trying every number of turns to leave out stays cheap.
    fixed = estimate_request_tokens(
        ModelRequest(instructions, [*context_items, *current], [*tools])
    )
    turns = split_turns(earlier)
    sizes = [sum(estimate_item_tokens(item) for item in turn) for turn in turns]
    before = fixed + sum(sizes)
    if turn_fits(before, context_tokens, rule):
        return TurnFit(everything, 0)
    # The note stands in for earlier turns, so a first turn never carries it.
    tail = [trimmed_note_item()] if turns else []
    left_out, after = len(turns), before
    if turns:
        left_out, after = _fewest_to_leave_out(
            fixed + estimate_item_tokens(tail[0]), sizes, context_tokens, rule
        )
    if turn_fits(after, context_tokens, rule) or not fewer_notes:
        log_fit(
            "turn",
            left_out=left_out,
            estimated_before=before,
            estimated_after=after,
            context_tokens=context_tokens,
            fitted=turn_fits(after, context_tokens, rule),
            rule=rule,
        )
        kept = [item for turn in turns[left_out:] for item in turn]
        return TurnFit([*context_items, *tail, *kept, *current], left_out)
    notes_left_out, after = _fewest_notes_to_leave_out(
        estimate_request_tokens(ModelRequest(instructions, [*tail, *current], [*tools])),
        fewer_notes,
        context_tokens,
        rule,
    )
    log_fit(
        "turn",
        left_out=left_out,
        estimated_before=before,
        estimated_after=after,
        context_tokens=context_tokens,
        fitted=turn_fits(after, context_tokens, rule),
        rule=rule,
        notes_left_out=notes_left_out,
    )
    smaller = fewer_notes[notes_left_out - 1]
    return TurnFit([*smaller, *tail, *current], left_out, notes_left_out)


def turn_fits(estimated: int, context_tokens: int, rule: FitRule) -> bool:
    """Whether a turn request of `estimated` tokens fits. The likely fit divides the
    estimate by the smallest measured overcount and keeps no room for the answer, as the
    model was used before this feature; the conservative fit keeps the estimate as it is
    and adds the answer reserve."""
    if rule == "likely":
        return math.ceil(estimated / ESTIMATE_MIN_OVERCOUNT) <= context_tokens
    return estimated + TURN_ANSWER_RESERVE_TOKENS <= context_tokens


def without_earlier_turns(
    context_items: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
    *,
    had_earlier: bool = True,
) -> list[dict[str, Any]]:
    """A turn input with every earlier turn left out and, when there were any
    (`had_earlier`), the note in their place. The loop retries with it when the model
    rejects a request, in case even the conservative fit was too large for the context."""
    return [*context_items, *([trimmed_note_item()] if had_earlier else []), *current]


def _fewest_to_leave_out(
    base: int, sizes: Sequence[int], context_tokens: int, rule: FitRule
) -> tuple[int, int]:
    """How many of the oldest turns (at least one) to leave out so that `base` plus the
    rest fits by `rule`, all of them if none does; and the resulting size."""
    left_out, remaining = 1, sum(sizes) - sizes[0]
    while not turn_fits(base + remaining, context_tokens, rule) and left_out < len(sizes):
        remaining -= sizes[left_out]
        left_out += 1
    return left_out, base + remaining


def _fewest_notes_to_leave_out(
    base: int, fewer_notes: Sequence[Sequence[dict[str, Any]]], context_tokens: int, rule: FitRule
) -> tuple[int, int]:
    """How many notes to leave out (at least one) so that `base` plus that entry of
    `fewer_notes` fits by `rule`, all of them if none does; and the resulting size."""
    after = base
    for notes_left_out, items in enumerate(fewer_notes, start=1):
        after = base + sum(estimate_item_tokens(item) for item in items)
        if turn_fits(after, context_tokens, rule):
            return notes_left_out, after
    return len(fewer_notes), after


def log_fit(
    purpose: FitPurpose,
    *,
    left_out: int,
    estimated_before: int,
    estimated_after: int,
    context_tokens: int,
    fitted: bool,
    rule: FitRule = "conservative",
    notes_left_out: int = 0,
) -> None:
    """One line for a request that was trimmed or still does not fit. Counts only, never
    any text of the request: `left_out` is turns for a turn request, steps for a handoff
    summary; `notes_left_out` how many memory notes were left out; `rule` is which fit (a
    handoff summary always uses the conservative one). A warning when it does not fit,
    since the model will probably reject it."""
    logger.log(
        logging.INFO if fitted else logging.WARNING,
        "context fit purpose=%s rule=%s left_out=%d estimated_before=%d estimated_after=%d "
        "context_tokens=%d fits=%s notes_left_out=%d",
        purpose,
        rule,
        left_out,
        estimated_before,
        estimated_after,
        context_tokens,
        fitted,
        notes_left_out,
    )


RetryKind = Literal["conservative", "no_earlier_turns", "no_notes"]


def log_retry(
    *,
    attempt: int,
    kind: RetryKind,
    left_out: int,
    estimated: int,
    context_tokens: int,
    notes_left_out: int = 0,
) -> None:
    """One line for a rejected turn request sent again smaller. Counts only, like log_fit:
    `attempt` is the request's number within the round (2 to 4; lower when a retry was
    skipped as already sent), `kind` which retry it is (the conservative fit, every earlier
    turn left out, or every earlier turn and every note left out), `left_out` how many
    earlier turns it leaves out, `notes_left_out` how many notes and `estimated` its
    estimate."""
    logger.warning(
        "context fit retry purpose=turn attempt=%d kind=%s left_out=%d estimated=%d "
        "context_tokens=%d notes_left_out=%d",
        attempt,
        kind,
        left_out,
        estimated,
        context_tokens,
        notes_left_out,
    )


def _item_texts(item: Mapping[str, Any]) -> list[str]:
    kind = item.get("type")
    if kind == "function_call":
        return [_as_text(item.get("name")), _as_text(item.get("arguments"))]
    if kind == "function_call_output":
        return [_as_text(item.get("output"))]
    if "role" in item:
        content = item.get("content")
        if isinstance(content, str):
            return [content]
        if isinstance(content, list):
            return [_part_text(part) for part in content]
    return [json.dumps(item, ensure_ascii=False)]


def _part_text(part: object) -> str:
    """A message part's text or refusal; any other part as its JSON."""
    if isinstance(part, Mapping):
        for key in ("text", "refusal"):
            if isinstance(part.get(key), str):
                return str(part[key])
    return json.dumps(part, ensure_ascii=False)


def _as_text(value: object) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
