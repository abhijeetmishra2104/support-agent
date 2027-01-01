"""The agent loop: one customer message in, one reply out, with tool calls in between.

Call the model with the conversation so far. If it asks for tools, run them, add their
results to the conversation and call it again. Stop when it answers in text, when the
tool-round limit is reached, when the same tool has failed twice, or when the model cannot
be reached. The last three hand the conversation to a person on their own.

A policy decision of MustEscalate also hands the conversation to a person as soon as its
tool round ends, unless a ticket is already open: the model is told why, but in practice it
often answered in text without escalating. Writes later in that round are saved as not run.
Once the customer has asked in this conversation for a refund above the agent's limit, the
refund tool is told so, and a smaller refund on a larger order must escalate rather than
split that request.

When this turn's customer message clearly asks for a person and the turn ends in a reply
without any escalation, the loop opens a ticket before replying, and the reply is a fixed
handoff message rather than the model's text. The same happens when the message asks for
a refund above the agent's limit (or a full refund) on an order of the customer's with more
than the limit left, and the model answered without ever calling create_refund, so the
refund policy never ran (agent/unattempted_refunds.py), and when the message reports fraud
or a safety problem (docs/policy.md, "Escalation to a human"). Customer text only ever decides
whether to escalate; every ticket the loop opens has its trigger's code as the reason.

Each handoff the loop opens replies with its trigger's fixed message (handoff_message): a
policy handoff says the request needs a person, a customer's request says they have been
passed to one, and a failure says the agent could not finish. None holds customer text.

When the turn ends in text without a change_shipping_address call although the customer
asked for that change, or said yes to the agent's question about it, the loop makes the call
itself (agent/address_guard.py). One extra model call splits the address into fields, code
checks them against the customer's words, and the call goes through run_tool like any other.

When the model agreed to the refund the customer asked for, or said it was made, without
calling create_refund, the loop makes it the same way (agent/refund_guard.py). If the turn
already looked the order up, it does so in place of the extra call described below. A reply
that says a refund was made when none was is replaced by a fixed message. So is any reply
after a create_refund that got no answer, whatever it says: nobody knows whether that refund
went through, and "it was not made" would invite a second one.

Those checks read fixed phrases. When they made no refund and the message mentions a refund and
an amount, one extra model call reads what was asked for, and code checks its answer against
the customer's words before making the refund the same way (agent/refund_reader.py).

The address tool saves a postal code only when it is in the customer's own messages: this
conversation's, which the loop passes to it, or earlier ones, which the service lets it read.
Without one its result asks for the code, which is no failure and no policy decision, so it
opens no ticket before the round limit.

When the reply about to go out says the case was escalated or handed to a person, or will
be now (claims_handoff, promises_handoff), and no ticket is open, the loop opens one first.
If that fails, a fixed message replaces the reply, so the customer is never told of a
handoff that did not happen.

The loop yields an event for each step so the API can stream progress. Everything it adds
to the conversation is saved through the recorder before the reply is yielded.

A text-only reply that announces an action the turn has not taken ("Let me check your
order", "I will escalate this") is held back once per turn: the model is called again with
that reply added to the input and a fixed follow-up instruction added to the end of the
instructions, and asked to take the action or answer without promising it. Neither is saved
or sent in any later request, except that an empty or broken answer to that call sends and
saves the held-back reply as the turn's reply (the follow-up instruction is never saved).

A broken reply (a blank first line, or a raw tool call tag) is held back the same way and
shares that one extra call, but its text is not put in the new request and is never sent or
saved: if no usable answer follows, the customer is told which refund or address change the
turn made, or, when it made none, is asked to say it again.

The service may hand the loop context items (the block of saved notes, or past
transcripts) to send ahead of the conversation. They are rebuilt for every turn and never
saved, so they cannot pile up in the stored history.

With a context size, every request of the turn is fitted to it before it is sent: the
oldest earlier turns may be left out of that request (agent/context_fit.py). Only the
request changes. What the loop saves, and everything it decides from the history (the
over-limit refund request, the tool-failure count), still reads the whole conversation.
Each request is first sent with as much history as the model will most likely accept (the
likely fit). Only when the model rejects it is it sent again trimmed to the conservative
fit, then with every earlier turn left out, and then with every recalled memory note left
out too: at most four requests (three on a first turn), none sent twice. Notes give way
only once every earlier turn is out, lowest-ranked first, and only from the memory block
built from the recalled notes; any other context item is never left out.
"""

import dataclasses
import functools
import json
import logging
import time
import uuid
from collections import Counter
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol

from agent.address_guard import (
    address_done_text,
    address_request,
    changeable_address,
    checked_arguments,
    extraction_request,
)
from agent.announcements import (
    claims_handoff,
    holds_tool_call_tag,
    is_broken_reply,
    promises_handoff,
    unkept_announcement,
)
from agent.context_fit import (
    RetryKind,
    estimate_request_tokens,
    fit_turn,
    log_retry,
    split_turns,
    without_earlier_turns,
)
from agent.customer_requests import (
    asks_for_human,
    asks_for_refund_above,
    customer_messages,
    may_ask_for_refund_above,
    reports_fraud_or_safety,
)
from agent.llm import (
    HistoryItem,
    ModelCallRecord,
    ModelClient,
    ModelRequest,
    ModelResponse,
    ModelUnavailable,
    PermanentModelError,
    ToolCall,
    assistant_item,
    classify_output_items,
    complete_with_retries,
    function_call_item,
    tool_output_item,
    user_item,
)
from agent.prompts import memory_block, with_broken_reply, with_follow_through
from agent.refund_guard import (
    UNCONFIRMED_MESSAGE,
    CorrectRefusal,
    MakeRefund,
    agreed_refund,
    claim_correction,
    correction_text,
    not_made_text,
    refund_arguments,
    refund_done_text,
    refund_guard,
)
from agent.refund_reader import checked_refund, reading_request, refundable_orders
from agent.tools import is_write, run_tool, tool_definitions
from agent.tools.base import (
    TOO_MANY_TOOL_CALLS,
    TOOL_NOT_RUN,
    EscalationRequest,
    EscalationTrigger,
    MemoryNote,
    ReasonCode,
    ToolContext,
    ToolResult,
)
from agent.tools.refunds import CREATE_REFUND, outcome_unknown
from agent.unattempted_refunds import looked_up_orders, unattempted_refund_order

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 10
# Calls past this in one response are answered without running, so one response cannot
# fan out into dozens of store requests.
MAX_TOOL_CALLS_PER_ROUND = 5
# A tool fails when the store is down or the tool broke. Policy decisions, bad arguments
# and "the case is with a person" are answers, not failures, so they never count.
AUTO_ESCALATE_ERRORS = frozenset({"store_unavailable", "tool_failed"})
AUTO_ESCALATE_AFTER = 2
# Escalating because escalation failed would only fail again.
NEVER_COUNTED_TOOLS = frozenset({"escalate_to_human"})

# Used only when a ticket was really opened or noted. This one for the failure triggers
# (model_failure, tool_failures, round_limit); the two below say why when nothing failed.
# None promises an outcome or a time, and "They'll" is never read as a promise to keep
# (agent/memory/promises.py).
HANDED_OFF_MESSAGE = (
    "Sorry, I couldn't finish this here, so I've passed your conversation to a person who "
    "will follow up with you."
)
POLICY_HANDOFF_MESSAGE: Final = (
    "This request needs a person from our team, so I've passed your conversation to them. "
    "They'll follow up with you here."
)
HUMAN_REQUEST_HANDOFF_MESSAGE: Final = (
    "I've passed your conversation to a person from our team. They'll follow up with you here."
)
_HANDOFF_MESSAGES: Final[Mapping[EscalationTrigger, str]] = MappingProxyType(
    {
        "policy_requires_escalation": POLICY_HANDOFF_MESSAGE,
        "customer_requested_human": HUMAN_REQUEST_HANDOFF_MESSAGE,
    }
)
# Used when the automatic escalation failed too, so they promise nothing.
LIMIT_MESSAGE = "Sorry, I couldn't complete that request. Please try again with a simpler question."
FAILURE_MESSAGE = (
    "Sorry, I'm having trouble answering right now. Please try again in a few minutes."
)
TOOL_FAILURE_MESSAGE = (
    "Sorry, I can't do that right now because of a problem on our side. Please try again later."
)
# Used when the model's answer and its retry were both unusable. It promises nothing.
BROKEN_REPLY_MESSAGE: Final = (
    "Sorry, something went wrong with my answer. Please send your message again."
)

Outcome = Literal["answered", "tool_limit", "model_failure", "tool_failures"]


@dataclass(frozen=True)
class ToolCallEvent:
    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolResultEvent:
    call_id: str
    name: str
    ok: bool
    error: str | None


@dataclass(frozen=True)
class ReplyEvent:
    text: str
    outcome: Outcome


@dataclass(frozen=True)
class MemoriesEvent:
    """Saved notes the turn used: those in the context block, or those a search found."""

    source: Literal["context", "search"]
    memories: tuple[MemoryNote, ...]


TurnEvent = ToolCallEvent | ToolResultEvent | ReplyEvent | MemoriesEvent


class TurnRecorder(Protocol):
    def add_items(self, items: Sequence[HistoryItem]) -> None: ...

    def add_model_call(self, record: ModelCallRecord) -> None: ...


def run_turn(
    *,
    model: ModelClient,
    tool_context: ToolContext,
    instructions: str,
    history: Sequence[dict[str, Any]],
    user_text: str,
    recorder: TurnRecorder,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
    recent_history: Sequence[dict[str, Any]] | None = None,
    context_items: Sequence[dict[str, Any]] = (),
    context_notes: Sequence[MemoryNote] = (),
    tools: Sequence[dict[str, Any]] | None = None,
    context_tokens: int = 0,
) -> Iterator[TurnEvent]:
    """`recent_history` is the part of `history` since the last escalation or ticket close,
    whose tool failures count toward an automatic escalation; by default, all of it.
    `context_items` go first in every request of the turn and are never recorded;
    `context_notes` are the saved notes they hold, reported before anything else. `tools`
    are the definitions offered to the model, by default every tool. `context_tokens` is the
    model's context size, which every request is fitted to; 0 (the default) sends each
    request whole."""
    question = user_item(user_text)
    recorder.add_items([question])
    # The customer's own messages only, and all of them, whatever a request later leaves out:
    # context items and notes are never scanned.
    customer_texts = (*customer_messages(history), user_text)
    tool_context = dataclasses.replace(
        tool_context,
        customer_texts=customer_texts,
        over_limit_refund_requested=tool_context.over_limit_refund_requested
        or _asked_over_limit(customer_texts),
    )
    if context_notes:
        yield MemoriesEvent("context", tuple(context_notes))
    # This turn's items so far; `history` holds the earlier turns, which fitting may leave out.
    current = [question.item]
    # Rebuilt from saved history, so failures in earlier turns count too.
    failures = failure_counts(history if recent_history is None else recent_history)
    offered = tool_definitions() if tools is None else list(tools)
    # Smaller memory blocks the fit may use in place of the whole one; none without a size.
    fewer_notes = _fewer_notes(context_items, context_notes) if context_tokens else ()
    # Tool names called in this turn only: a lookup in an earlier turn keeps no promise now.
    called: set[str] = set()
    extra_used = False
    # The reply held back for the next request only, whose instructions then also say why.
    withheld: _HeldBack | None = None

    # Rounds 0 to 9 may run tools. Round 10 is one last call that may only answer in text.
    for round_number in range(MAX_TOOL_ROUNDS + 1):
        parts = _request_parts(
            instructions,
            offered,
            withheld,
            context_items=context_items,
            earlier=history,
            current=current,
            context_tokens=context_tokens,
            fewer_notes=fewer_notes,
        )
        # Kept for this round only: an unusable answer to the extra call may fall back to it.
        held_back, withheld = withheld, None
        try:
            response = _complete_turn(model, parts, recorder, sleep, clock)
        except ModelUnavailable:
            yield _hand_off(
                recorder, tool_context, "model_failure", FAILURE_MESSAGE, "model_failure"
            )
            return

        if not response.tool_calls:
            reason = _extra_call_reason(response, called, extra_used, round_number)
            # One plain request outside the conversation, so there is nothing to fit.
            ask = functools.partial(_ask_besides_the_turn, model, recorder, sleep, clock)
            end = _TurnEnd(
                user_text, history, current, called, tool_context, recorder, ask, context_notes
            )
            if reason is not None and not (
                reason == "announced" and _refund_is_ready(end, response.text)
            ):
                extra_used = True
                withheld = _HeldBack(reason, response)
                continue
            yield from _final_events(end, _reply_to_send(response, held_back, current))
            return

        if round_number == MAX_TOOL_ROUNDS:
            # These calls are not run, so they are not saved either: a saved call without
            # its result would make the next turn's request invalid.
            yield _hand_off(recorder, tool_context, "round_limit", LIMIT_MESSAGE, "tool_limit")
            return

        response = _without_tagged_text(response)
        outputs: list[str] = []
        failed_twice = False
        must_escalate: list[ToolCall] = []
        try:
            for index, call in enumerate(response.tool_calls):
                yield ToolCallEvent(call.call_id, call.name, call.arguments)
                # A ticket opened by this call can then show the round that led to it.
                pending = _round_so_far(response, outputs)
                result = _run_call(
                    index, call, dataclasses.replace(tool_context, pending=pending), must_escalate
                )
                outputs.append(result.to_output())
                yield ToolResultEvent(call.call_id, call.name, result.ok, result.error)
                if result.decision == "MustEscalate":
                    must_escalate.append(call)
                if result.notes:
                    yield MemoriesEvent("search", result.notes)
                if _is_failure(call.name, result.error):
                    failures[call.name] += 1
                    # Exactly the second: a third failure after the handoff adds nothing.
                    if failures[call.name] == AUTO_ESCALATE_AFTER:
                        failed_twice = True
                        break  # the rest of the round is saved as not run
        finally:
            # Also runs when the turn is closed (the client went away) or interrupted
            # mid-round: what ran is saved, and the exception then carries on.
            round_items = _round_items(response, outputs)
            recorder.add_items(round_items)
        current.extend(item.item for item in round_items)
        called.update(call.name for call in response.tool_calls)
        if failed_twice:
            yield _hand_off(
                recorder, tool_context, "tool_failures", TOOL_FAILURE_MESSAGE, "tool_failures"
            )
            return
        if must_escalate:
            status = _escalate_unless_open(
                tool_context, "policy_requires_escalation", _order_id_in(must_escalate[0].arguments)
            )
            # "open": a person already has the case (the model escalated in this round, or
            # a ticket was open), so the model answers as before.
            if status != "open":
                # On failure, no promise of a follow-up, and no further call that could
                # try the refund again.
                text = (
                    handoff_message("policy_requires_escalation")
                    if status == "escalated"
                    else TOOL_FAILURE_MESSAGE
                )
                yield _canned_reply(recorder, text, "answered")
                return


ExtraCallReason = Literal["broken", "announced"]


@dataclass(frozen=True)
class _HeldBack:
    """A reply that was not sent, and why the model is asked once more."""

    reason: ExtraCallReason
    response: ModelResponse


@dataclass(frozen=True)
class _Reply:
    """The reply a turn ends in unless one of the last checks replaces it. `response` is the
    model's answer it comes from, or None for a fixed text written by our code."""

    text: str
    outcome: Outcome
    response: ModelResponse | None = None
    # Held back, and sent only because the extra call gave no usable answer.
    fallback: bool = False


@dataclass(frozen=True)
class _TurnEnd:
    """What the checks on a turn that ended in text read, where they save, and how they ask
    the model (raises ModelUnavailable)."""

    user_text: str
    earlier: Sequence[dict[str, Any]]
    # This turn's items and the names of the tools called in it.
    current: Sequence[dict[str, Any]]
    called: set[str]
    context: ToolContext
    recorder: TurnRecorder
    ask: Callable[[ModelRequest], ModelResponse]
    # The saved notes in the context block.
    notes: Sequence[MemoryNote] = ()


@dataclass(frozen=True)
class _RequestParts:
    """What one request of the turn is built from, before it is fitted to the context."""

    instructions: str
    tools: list[dict[str, Any]]
    context_items: Sequence[dict[str, Any]]
    earlier: Sequence[dict[str, Any]]
    current: list[dict[str, Any]]
    context_tokens: int
    # The memory block with the 1, 2, ... lowest-ranked notes left out; see _fewer_notes.
    fewer_notes: tuple[list[dict[str, Any]], ...] = ()

    def fitted(self, *, likely: bool) -> tuple[ModelRequest, int, int]:
        """The likely or the conservative fit, and how many earlier turns and notes it
        leaves out."""
        fit = fit_turn(
            instructions=self.instructions,
            tools=self.tools,
            context_items=self.context_items,
            earlier=self.earlier,
            current=self.current,
            context_tokens=self.context_tokens,
            likely=likely,
            fewer_notes=self.fewer_notes,
        )
        request = ModelRequest(self.instructions, fit.items, self.tools)
        return request, fit.left_out, fit.notes_left_out

    def without_earlier_turns(self, notes_left_out: int = 0) -> tuple[ModelRequest, int, int]:
        """Every earlier turn left out and `notes_left_out` notes, and how many turns that
        is."""
        context = self.fewer_notes[notes_left_out - 1] if notes_left_out else self.context_items
        items = without_earlier_turns(context, self.current, had_earlier=bool(self.earlier))
        request = ModelRequest(self.instructions, items, self.tools)
        return request, len(split_turns(self.earlier)), notes_left_out


def _request_parts(
    instructions: str,
    offered: list[dict[str, Any]],
    held_back: _HeldBack | None,
    *,
    context_items: Sequence[dict[str, Any]],
    earlier: Sequence[dict[str, Any]],
    current: list[dict[str, Any]],
    context_tokens: int,
    fewer_notes: tuple[list[dict[str, Any]], ...] = (),
) -> _RequestParts:
    """The parts of the next request; with a held-back reply, a fixed instruction goes after
    the instructions, in this request only. An announced draft also goes after the
    conversation, so the model knows what it announced; a broken reply is left out. Both
    additions count as the current turn, so fitting never leaves them out."""
    if held_back is not None and held_back.reason == "broken":
        instructions = with_broken_reply(instructions)
    elif held_back is not None:
        instructions = with_follow_through(instructions)
        current = [*current, *held_back.response.output_items]
    return _RequestParts(
        instructions, offered, context_items, earlier, current, context_tokens, fewer_notes
    )


def _fewer_notes(
    context_items: Sequence[dict[str, Any]], notes: Sequence[MemoryNote]
) -> tuple[list[dict[str, Any]], ...]:
    """The context items with the 1, 2, ... lowest-ranked notes left out, the last with every
    note out and so no memory block at all. The notes come best-ranked first, as recall
    ranks them. Only when the context items are exactly the memory block built from
    `notes`: a past-transcripts block, or anything next to the block, is never left out."""
    if not notes or list(context_items) != [memory_block(notes)]:
        return ()
    return tuple(
        [memory_block(notes[:kept])] if kept else [] for kept in range(len(notes) - 1, -1, -1)
    )


def _attempts(parts: _RequestParts) -> Iterator[ModelRequest]:
    """The requests to send, in order: the likely fit, then the conservative fit, then every
    earlier turn left out (keeping the notes the conservative fit kept), then every earlier
    turn and every note left out. A generator, so each later one is built only when the one
    before was rejected. One whose input was already sent is skipped: it would be rejected
    again. Without a context size, or with neither an earlier turn nor notes that may be
    left out, there is only the first."""
    first, _, _ = parts.fitted(likely=True)
    yield first
    if parts.context_tokens == 0 or not (parts.earlier or parts.fewer_notes):
        return
    sent = [first.input]
    conservative = parts.fitted(likely=False)
    yield from _unsent("conservative", conservative, sent, parts.context_tokens)
    no_turns = parts.without_earlier_turns(conservative[2])
    yield from _unsent("no_earlier_turns", no_turns, sent, parts.context_tokens)
    if parts.fewer_notes:
        no_notes = parts.without_earlier_turns(len(parts.fewer_notes))
        yield from _unsent("no_notes", no_notes, sent, parts.context_tokens)


def _unsent(
    kind: RetryKind,
    built: tuple[ModelRequest, int, int],
    sent: list[list[dict[str, Any]]],
    context_tokens: int,
) -> Iterator[ModelRequest]:
    """The built retry, logged, unless its input was already sent."""
    request, left_out, notes_left_out = built
    if request.input in sent:
        return
    sent.append(request.input)
    log_retry(
        attempt=len(sent),
        kind=kind,
        left_out=left_out,
        estimated=estimate_request_tokens(request),
        context_tokens=context_tokens,
        notes_left_out=notes_left_out,
    )
    yield request


def _complete_turn(
    model: ModelClient,
    parts: _RequestParts,
    recorder: TurnRecorder,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> ModelResponse:
    """The model's response to the turn's next request, each attempt with the usual retries
    for transient errors.

    A request the model rejects outright (a permanent error such as a bad request) is sent
    again smaller, if _attempts has a smaller one: a request too large for the context is
    rejected this way, and both the likely fit and the estimate can be too large. Every
    attempt is recorded as a model call. Raises ModelUnavailable when the last attempt
    fails, or when a failure is not a rejection.
    """
    attempts = _attempts(parts)
    request = next(attempts)
    while True:
        try:
            return complete_with_retries(
                model, request, recorder.add_model_call, sleep, clock, purpose="turn"
            )
        except ModelUnavailable as error:
            # Checked first, so a transient failure never builds a smaller request.
            rejected = isinstance(error.__cause__, PermanentModelError)
            smaller = next(attempts, None) if rejected else None
            if smaller is None:
                raise
            request = smaller


def _ask_besides_the_turn(
    model: ModelClient,
    recorder: TurnRecorder,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    request: ModelRequest,
) -> ModelResponse:
    """A model call besides the turn's own, recorded the same way, so its tokens count toward
    the turn's cost. One attempt only: a reply is already there and must not wait."""
    return complete_with_retries(
        model, request, recorder.add_model_call, sleep, clock, purpose="turn", max_attempts=1
    )


def _final_events(end: _TurnEnd, reply: _Reply) -> Iterator[TurnEvent]:
    """The turn's last events when the model answered in text: a ticket for what only a
    person may handle, else the refund or the address change the customer asked for, else the
    reply. Checked on the final reply only, after any held-back one, so the ticket shows
    everything the turn did. If a ticket is already open or opening one fails, the model's
    own reply goes out, unless it claims a handoff that did not happen."""
    due = _tickets_due(end)
    for trigger, order_id in due:
        if _escalate_unless_open(end.context, trigger, order_id) == "escalated":
            yield _canned_reply(end.recorder, handoff_message(trigger), "answered")
            return
    if _refund_unconfirmed(end.current):
        # An address change waits for the next turn, as after any refund made by code.
        yield _unconfirmed_reply(end, reply)
        return
    # A case for a person gets nothing made or offered by code, even when opening its ticket
    # failed: the person decides.
    replacement = None if due else (yield from _finish_request(end, reply))
    yield replacement if replacement is not None else _send_honestly(end, reply)


def _refund_is_ready(end: _TurnEnd, draft: str) -> bool:
    """Whether the loop can make the refund the draft announces itself, without asking the
    model once more. Only when the turn looked the order up: without that the model still
    has its own work to do. Not when the draft is also about an address, which the model may
    change in the extra call, nor when a person should get the case."""
    if "create_refund" in end.called or "address" in draft.lower():
        return False
    action = agreed_refund(
        user_text=end.user_text,
        reply_text=draft,
        turn_items=end.current,
        earlier=end.earlier,
        context=end.context,
    )
    return (
        action is not None
        and action.order_id in looked_up_orders(end.current)
        and not _tickets_due(end)
    )


def _tickets_due(end: _TurnEnd) -> list[tuple[EscalationTrigger, int | None]]:
    """The tickets this turn's customer message calls for, each with its checked order, in
    the order to try them. A refund only a person may approve that the model never tried
    comes first, so the one ticket names the order; then a customer who asked for a person,
    whom the model often offered help instead. A fraud or safety report counts only when
    neither applies: it would open the same ticket, or fail the same way."""
    due: list[tuple[EscalationTrigger, int | None]] = []
    order_id = unattempted_refund_order(
        user_text=end.user_text, turn_items=end.current, called=end.called, context=end.context
    )
    if order_id is not None:
        due.append(("policy_requires_escalation", order_id))
    if asks_for_human(end.user_text):
        due.append(("customer_requested_human", None))
    if not due and reports_fraud_or_safety(end.user_text):
        due.append(("policy_requires_escalation", None))
    return due


def _finish_request(end: _TurnEnd, reply: _Reply) -> Generator[TurnEvent, None, ReplyEvent | None]:
    """Finish what the customer asked for and the model only talked about, and return the
    reply that replaces the model's; None when that one should go out. The refund guard
    (agent/refund_guard.py) goes first. Unless it has a refund to make, the model may read the
    request, before a wrong refusal is corrected with "how much would you like back?". When
    one of them acts, an address change waits for the next turn, so a turn never makes two
    changes its one reply does not both confirm."""
    action = refund_guard(
        user_text=end.user_text,
        reply_text=reply.text,
        turn_items=end.current,
        earlier=end.earlier,
        called=end.called,
        context=end.context,
    )
    if not isinstance(action, MakeRefund) and not reply.fallback:
        action = _read_refund(end, reply.text) or action
    if isinstance(action, CorrectRefusal):
        return _reply_with_done(end, correction_text(action))
    if isinstance(action, MakeRefund) and not (action.agreed and reply.fallback):
        # A fallback draft goes out as if no check had run, so its promise starts nothing.
        return (yield from _make_refund(end, action, reply))
    return (yield from _change_address(end))


def _read_refund(end: _TurnEnd, reply_text: str) -> MakeRefund | None:
    """The refund the customer asked for in words the guard's phrases miss, read with one
    model call, or None."""
    orders = refundable_orders(
        user_text=end.user_text,
        turn_items=end.current,
        earlier=end.earlier,
        called=end.called,
        context=end.context,
    )
    if not orders:
        return None
    try:
        answer = end.ask(reading_request(end.user_text))
    except ModelUnavailable:
        # The model's reply is already there, so this is no reason for a handoff.
        return None
    return checked_refund(
        answer.text, user_text=end.user_text, reply_text=reply_text, orders=orders
    )


def _make_refund(
    end: _TurnEnd, action: MakeRefund, reply: _Reply
) -> Generator[TurnEvent, None, ReplyEvent | None]:
    """Call create_refund for the refund the customer asked for and return the reply that
    replaces the model's; None when the model's reply should go out as before (the call
    failed, or a person already has the case). A reply that agreed to the refund never goes
    out after a failed call: it would still promise it. Neither does any reply when nobody
    knows whether the refund was made."""
    result = yield from _own_call(end, "create_refund", refund_arguments(action))
    if result.decision == "Allowed":
        return _reply_with_done(end, refund_done_text(action.order_id, action.amount_cents))
    if result.decision == "MustEscalate":
        trigger: EscalationTrigger = "policy_requires_escalation"
        status = _escalate_unless_open(end.context, trigger, action.order_id)
        if status == "escalated":
            return _canned_reply(end.recorder, handoff_message(trigger), "answered")
        if status == "failed":
            return _canned_reply(end.recorder, TOOL_FAILURE_MESSAGE, "answered")
    if outcome_unknown(json.loads(result.to_output())):
        return _unconfirmed_reply(end, reply)
    if not action.agreed or result.error == "case_with_human":
        return None
    unknown = result.error in AUTO_ESCALATE_ERRORS
    text = UNCONFIRMED_MESSAGE if unknown else not_made_text(action.order_id)
    return _reply_with_done(end, text)


def _refund_unconfirmed(current: Sequence[Mapping[str, Any]]) -> bool:
    """Whether nobody knows if one of the turn's refunds went through, read from the saved
    calls and results. Only a later call for the same order that the policy decided settles
    it: the policy read that order's refunds again. A call that never got that far (bad
    arguments, not run) settles nothing, and an unknown one whose order cannot be read stays
    open under its own call id."""
    orders = {
        item["call_id"]: _order_id_in(item["arguments"])
        for item in current
        if item.get("type") == "function_call" and item.get("name") == CREATE_REFUND.name
    }
    unsettled: set[int | str] = set()
    for item in current:
        if item.get("type") != "function_call_output" or item["call_id"] not in orders:
            continue
        result = json.loads(item["output"])
        order_id = orders[item["call_id"]]
        refund = item["call_id"] if order_id is None else order_id
        if outcome_unknown(result):
            unsettled.add(refund)
        elif result.get("decision") is not None:
            unsettled.discard(refund)
    return bool(unsettled)


def _unconfirmed_reply(end: _TurnEnd, reply: _Reply) -> ReplyEvent:
    """The reply in place of the model's after a refund nobody can confirm. A handoff the
    model's reply speaks of is still made true, and the reply then tells of that instead."""
    text = UNCONFIRMED_MESSAGE
    if _speaks_of_handoff(reply):
        status = _escalate_unless_open(end.context, "model_requested", reason="other")
        if status != "failed":
            text = handoff_message("model_requested")
    return _reply_with_done(end, text)


def _speaks_of_handoff(reply: _Reply) -> bool:
    """Whether the reply says a person has the case, or is about to get it. A fallback draft
    goes out as if no check had run, so its promise starts nothing."""
    promised = promises_handoff(reply.text) and not reply.fallback
    return promised or claims_handoff(reply.text)


def _change_address(end: _TurnEnd) -> Generator[TurnEvent, None, ReplyEvent | None]:
    """Call change_shipping_address for the change the customer asked for and return the
    reply that confirms it; None when nothing was changed."""
    request = address_request(
        user_text=end.user_text, turn_items=end.current, earlier=end.earlier, called=end.called
    )
    current = changeable_address(request.order_id, end.context) if request else None
    if request is None or current is None:
        return None
    try:
        answer = end.ask(extraction_request(request.text))
    except ModelUnavailable:
        # The model's reply is already there, so this is no reason for a handoff.
        return None
    arguments = checked_arguments(answer.text, request, current)
    if arguments is None:
        return None
    result = yield from _own_call(end, "change_shipping_address", arguments)
    if result.decision != "Allowed":
        return None
    stored = result.data["shipping_address"]
    return _reply_with_done(end, address_done_text(request.order_id, stored))


def _reply_with_done(end: _TurnEnd, text: str) -> ReplyEvent:
    """A fixed reply in place of the model's, which also confirms what the model did itself."""
    return _canned_reply(end.recorder, " ".join([*_done_this_turn(end.current), text]), "answered")


def _own_call(end: _TurnEnd, name: str, arguments: str) -> Generator[TurnEvent, None, ToolResult]:
    """Run a tool call the loop makes itself, saved and shown like the model's own."""
    call_id = f"loop_{uuid.uuid4().hex}"
    call = function_call_item(call_id, name, arguments)
    yield ToolCallEvent(call_id, name, arguments)
    result = run_tool(name, arguments, dataclasses.replace(end.context, pending=(call.item,)))
    end.recorder.add_items([call, tool_output_item(call_id, result.to_output())])
    yield ToolResultEvent(call_id, name, result.ok, result.error)
    return result


def _send(recorder: TurnRecorder, reply: _Reply) -> ReplyEvent:
    """Save the reply, as the model's own items when it wrote it, and return its event."""
    if reply.response is None:
        return _canned_reply(recorder, reply.text, reply.outcome)
    recorder.add_items(classify_output_items(reply.response.output_items))
    return ReplyEvent(reply.text, reply.outcome)


def _send_honestly(end: _TurnEnd, reply: _Reply) -> ReplyEvent:
    """Send the reply; one that says a person has the case, or is about to get it, gets the
    ticket that makes it true, or is replaced when none can be opened. Only the fixed reason
    "other" reaches the ticket, none of the model's words. One that says a refund was made
    when none was is replaced first, whatever else it says."""
    correction = claim_correction(
        user_text=end.user_text,
        reply_text=reply.text,
        turn_items=end.current,
        earlier=end.earlier,
        context=end.context,
        recalled_refund=_recalled_refund(end),
    )
    if correction is not None:
        return _reply_with_done(end, correction)
    if _speaks_of_handoff(reply):
        status = _escalate_unless_open(end.context, "model_requested", reason="other")
        if status == "failed":
            return _canned_reply(end.recorder, TOOL_FAILURE_MESSAGE, "answered")
    return _send(end.recorder, reply)


def _recalled_refund(end: _TurnEnd) -> bool:
    """Whether a saved note this turn read, in the context block or by a search, is about a
    refund."""
    searches = {i.get("call_id") for i in end.current if i.get("name") == "search_memory"}
    found = [
        str(i.get("output")) for i in end.current if "output" in i and i["call_id"] in searches
    ]
    return any("refund" in text.lower() for text in [*(n.text for n in end.notes), *found])


def _reply_to_send(
    response: ModelResponse, held_back: _HeldBack | None, current: Sequence[Mapping[str, Any]]
) -> _Reply:
    """The reply for the model's last answer. An empty or broken answer to the extra call
    falls back to an announced draft, as if no check had run: in the first full eval run, 24
    conversations got the generic failure message because the extra call came back empty,
    and a reply that announces an action still tells the customer more than that message
    does. A broken reply is never a fallback. When the turn already made a refund or an
    address change, the reply says so: asking for the message again could repeat it."""
    empty = not response.text.strip()
    if not empty and not is_broken_reply(response.text):
        return _Reply(response.text, "answered", response)
    if done := _done_this_turn(current):
        return _Reply(" ".join(done), "answered")
    if held_back is not None and held_back.reason == "announced":
        return _Reply(held_back.response.text, "answered", held_back.response, fallback=True)
    if empty and held_back is None:
        return _Reply(FAILURE_MESSAGE, "model_failure")
    return _Reply(BROKEN_REPLY_MESSAGE, "model_failure")


def _done_this_turn(current: Sequence[Mapping[str, Any]]) -> list[str]:
    """A fixed confirmation of each refund and address change the model made in this turn,
    from the saved tool results, which our own code wrote. Only a write that went through
    carries the decision "Allowed"."""
    texts: list[str] = []
    for item in current:
        if item.get("type") != "function_call_output":
            continue
        result = json.loads(item["output"])
        if result.get("decision") != "Allowed":
            continue
        data = result["data"]
        if "amount_cents" in data:
            texts.append(refund_done_text(data["order_id"], data["amount_cents"]))
        else:
            texts.append(address_done_text(data["order_id"], data["shipping_address"]))
    return texts


def _extra_call_reason(
    response: ModelResponse, called: set[str], extra_used: bool, round_number: int
) -> ExtraCallReason | None:
    """Why a text-only reply should be held back for one more call, or None to go on with
    it. An empty answer is neither kind. Once per turn for both kinds together, so a turn
    costs at most one extra call; never in the last round, which has no round after it for
    that call.

    A reply held back in round 9 gets its extra call in round 10, which may only answer in
    text: any tool call there ends the turn in the round_limit handoff, as in any last
    round. That is accepted, because a turn that has used nine tool rounds and still only
    announces an action is better handed to a person."""
    if extra_used or round_number >= MAX_TOOL_ROUNDS or not response.text.strip():
        return None
    # Broken first: a broken reply that also announces must not be used as a fallback.
    if is_broken_reply(response.text):
        return "broken"
    return "announced" if unkept_announcement(response.text, called) else None


def _without_tagged_text(response: ModelResponse) -> ModelResponse:
    """The response without text that holds a raw tool call tag, its tool calls kept. Text
    next to a tool call is saved and shown when the customer reloads the conversation, so a
    tag in it would reach them that way."""
    kept = [item for item in response.output_items if not holds_tool_call_tag(_item_text(item))]
    return dataclasses.replace(response, output_items=kept)


def _item_text(item: Mapping[str, Any]) -> str:
    """The text of an output message item; "" for any other kind, such as a tool call, whose
    arguments may quote anything."""
    parts = item.get("content")
    if item.get("type") != "message" or not isinstance(parts, list):
        return ""
    return "".join(str(part.get("text", "")) for part in parts if isinstance(part, Mapping))


def failure_counts(history: Sequence[dict[str, Any]]) -> Counter[str]:
    """Tool failures per tool name in saved history items, counted as the loop counts them."""
    names = {
        item.get("call_id"): item.get("name", "")
        for item in history
        if item.get("type") == "function_call"
    }
    counts: Counter[str] = Counter()
    for item in history:
        if item.get("type") != "function_call_output":
            continue
        name = names.get(item.get("call_id"), "")
        if _is_failure(name, _error_code(item.get("output"))):
            counts[name] += 1
    return counts


def _is_failure(tool_name: str, error: str | None) -> bool:
    return tool_name not in NEVER_COUNTED_TOOLS and error in AUTO_ESCALATE_ERRORS


def _error_code(output: object) -> str | None:
    """The error code of a saved tool output, which our own code wrote as JSON."""
    try:
        payload = json.loads(output) if isinstance(output, str) else None
    except ValueError:
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    return error if isinstance(error, str) else None


def _run_call(
    index: int, call: ToolCall, context: ToolContext, must_escalate: Sequence[ToolCall]
) -> ToolResult:
    """Run one call of a round. Once a call in the round returned MustEscalate, a later write
    is not run: a refund or address change made next to the refused one would decide part
    of the case the person is about to review. Lookups and escalate_to_human still run, so
    the model can still escalate on its own."""
    if index >= MAX_TOOL_CALLS_PER_ROUND:
        return TOO_MANY_TOOL_CALLS
    if must_escalate and is_write(call.name):
        return TOOL_NOT_RUN
    return run_tool(call.name, call.arguments, context)


def _asked_over_limit(customer_texts: Sequence[str]) -> bool:
    """Whether any customer message so far, this turn's included, asked for a refund above
    the agent's limit."""
    return any(
        asks_for_refund_above(text) or may_ask_for_refund_above(text) for text in customer_texts
    )


def _order_id_in(arguments: str) -> int | None:
    """The order a call's arguments name, or None. A ticket takes it only after the tool
    returned a policy decision, which it gives only for an order it found on this customer's
    account."""
    try:
        parsed = json.loads(arguments)
    except (ValueError, RecursionError):  # RecursionError: deeply nested arrays
        return None
    value = parsed.get("order_id") if isinstance(parsed, dict) else None
    return value if type(value) is int else None


def _hand_off(
    recorder: TurnRecorder,
    context: ToolContext,
    trigger: EscalationTrigger,
    fallback_text: str,
    outcome: Outcome,
) -> ReplyEvent:
    """Escalate on the agent's own initiative and reply. The reply promises a follow-up only
    if a ticket was opened or noted; otherwise it is the old message, which promises none."""
    text = handoff_message(trigger) if _auto_escalate(context, trigger) else fallback_text
    return _canned_reply(recorder, text, outcome)


def handoff_message(trigger: EscalationTrigger) -> str:
    """The reply when the loop opened a ticket for `trigger`: why, when nothing failed, and
    the failure wording otherwise. A fixed text per trigger, so no customer text is in it."""
    return _HANDOFF_MESSAGES.get(trigger, HANDED_OFF_MESSAGE)


def _escalate_unless_open(
    context: ToolContext,
    trigger: EscalationTrigger,
    order_id: int | None = None,
    *,
    reason: ReasonCode | None = None,
) -> Literal["open", "escalated", "failed"]:
    """Open a ticket unless the conversation already has one, so no second ticket is ever
    opened for the same case."""
    try:
        if context.escalator.is_escalated():
            return "open"
    except Exception:
        logger.warning("Checking for an open ticket (%s) failed", trigger, exc_info=True)
        return "failed"
    return "escalated" if _auto_escalate(context, trigger, order_id, reason) else "failed"


def _auto_escalate(
    context: ToolContext,
    trigger: EscalationTrigger,
    order_id: int | None = None,
    reason: ReasonCode | None = None,
) -> bool:
    # The reason is a fixed code, by default the trigger's: nothing model-written or
    # customer-written goes into an automatic ticket.
    request = EscalationRequest(trigger=trigger, reason=reason or trigger, order_id=order_id)
    try:
        context.escalator.escalate(request)
    except Exception:
        # Whatever went wrong, the customer still gets an answer; the cause goes to the log.
        logger.warning("Automatic escalation (%s) failed", trigger, exc_info=True)
        return False
    return True


def _round_items(response: ModelResponse, outputs: Sequence[str]) -> list[HistoryItem]:
    """The round as saved, in one batch: the model's items, then one output per call.

    A call without an output would make the next request invalid, so calls that never ran
    get TOOL_NOT_RUN.
    """
    not_run = [TOOL_NOT_RUN.to_output()] * (len(response.tool_calls) - len(outputs))
    paired = zip(response.tool_calls, [*outputs, *not_run], strict=True)
    return [
        *classify_output_items(response.output_items),
        *(tool_output_item(call.call_id, output) for call, output in paired),
    ]


def _round_so_far(response: ModelResponse, outputs: Sequence[str]) -> tuple[dict[str, Any], ...]:
    """The round as it stands, not saved yet: the model's items and the outputs so far."""
    done = zip(response.tool_calls[: len(outputs)], outputs, strict=True)
    return (
        *response.output_items,
        *(tool_output_item(call.call_id, output).item for call, output in done),
    )


def _canned_reply(recorder: TurnRecorder, text: str, outcome: Outcome) -> ReplyEvent:
    """Save a reply our code wrote (not the model) and return its event."""
    recorder.add_items([assistant_item(text)])
    return ReplyEvent(text, outcome)
