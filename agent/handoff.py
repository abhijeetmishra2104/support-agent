"""Handing a conversation to a person: one store ticket per conversation, with a summary.

When the agent escalates, `ConversationHandoff.escalate` opens a ticket holding a
structured summary and the transcript. The model writes only three sentences: what the
customer wants, why the agent stopped and a next step. They come from a separate call that
must answer in a strict JSON schema, and are then checked twice, against the schema and for
grounding (agent/grounding.py): every number, email and phone number in them must come from
the tool results or the customer's own data. If the call fails or either check fails, code
writes the sentences instead, so an escalation is never lost because the summary failed.
What the agent checked and tried is always built by code from the tool results, so the
model cannot misstate a policy decision.

While the ticket is open the conversation is escalated. The state lives in one place, the
`conversation_tickets` row, and is read from the database on every check. A second
escalation adds a note to the open ticket rather than opening another.
"""

import json
import logging
import math
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from agent.context_fit import (
    HANDOFF_ANSWER_RESERVE_TOKENS,
    HANDOFF_ESTIMATE_FACTOR,
    estimate_request_tokens,
    log_fit,
)
from agent.conversations import (
    DbTurnRecorder,
    StoredItem,
    add_handoff_record,
    add_ticket_row,
    close_ticket_row,
    handoffs_since_last_user_message,
    last_note,
    lock_conversation,
    open_ticket,
    stored_items,
    ticket_rows,
    transcript_entries,
)
from agent.grounding import ToolStep, is_grounded, judged_amount, known_values
from agent.llm import ModelClient, ModelRequest, classify_output_items, complete_with_retries
from agent.prompts import handoff_prompt
from agent.schemas import TranscriptEntry
from agent.tools import TOOLS
from agent.tools.base import (
    REASON_CODES,
    EscalationRequest,
    EscalationResult,
    EscalationTrigger,
    OrderId,
    SafeText,
)
from agent.tools.refunds import CREATE_REFUND, outcome_unknown
from agent.tools.store_client import (
    StoreClient,
    StoreConflict,
    StoreNotFound,
    StoreUnavailable,
)
from agent.tools.tickets import ESCALATE_TO_HUMAN

logger = logging.getLogger(__name__)

# Limits of the summary. Each is at most the store's own limit (300 for the sentences, 200
# for labels, 10 items per list); the item fields and list sizes are tighter so that the
# longest summary still renders within the ticket's 5,000-character text.
SENTENCE_LIMIT = 300
LABEL_LIMIT = 80
DETAIL_LIMIT = 160
MAX_ITEMS = 5
# How much conversation the summary call reads: the first customer message, then the
# newest steps up to both caps.
SUMMARY_INPUT_STEPS = 80
SUMMARY_INPUT_CHARS = 60_000
# The ticket transcript stays inside the store's limits (500 entries, 256 KiB) with room to
# spare for the omitted-steps marker.
TICKET_TRANSCRIPT_ENTRIES = 400
TICKET_TRANSCRIPT_BYTES = 200 * 1024
_MARKER_RESERVE_BYTES = 64

Sentence = Annotated[SafeText, Field(min_length=1, max_length=SENTENCE_LIMIT)]
Label = Annotated[SafeText, Field(min_length=1, max_length=LABEL_LIMIT)]
Detail = Annotated[SafeText, Field(min_length=1, max_length=DETAIL_LIMIT)]
DecisionName = Literal["Allowed", "Denied", "MustEscalate"]


class _SummaryPart(BaseModel):
    # Matches the strict schema: no extra keys, and blank text is as good as missing.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class CheckedFact(_SummaryPart):
    what: Label
    found: Detail


class Attempt(_SummaryPart):
    action: Label
    result: Detail
    decision: DecisionName | None
    decision_reason: Detail | None


class HandoffSummary(_SummaryPart):
    """What the summary call must return: exactly these three sentences."""

    customer_goal: Sentence
    stop_reason: Sentence
    next_step: Sentence


class StoredHandoff(HandoffSummary):
    """The summary as the ticket stores it. Only the three sentences can come from the model;
    the rest is written by code: the checked order, the facts from the tool results, who
    wrote the sentences and what started the escalation."""

    order_id: OrderId | None
    checked: Annotated[list[CheckedFact], Field(max_length=MAX_ITEMS)]
    tried: Annotated[list[Attempt], Field(max_length=MAX_ITEMS)]
    source: Literal["model", "fallback"]
    trigger: EscalationTrigger


def _text(limit: int, description: str) -> dict[str, Any]:
    return {"type": "string", "maxLength": limit, "description": description}


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    # Strict structured output needs every field required and no others allowed.
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


SUMMARY_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "name": "handoff_summary",
    "strict": True,
    "schema": _object(
        {
            "customer_goal": _text(SENTENCE_LIMIT, "What the customer wants, in one sentence."),
            "stop_reason": _text(SENTENCE_LIMIT, "Why the agent stopped."),
            "next_step": _text(SENTENCE_LIMIT, "A suggested next step for the person."),
        }
    ),
}


# The summary call


def summary_request(
    entries: Sequence[TranscriptEntry],
    request: EscalationRequest,
    customer_id: int,
    *,
    in_progress: Sequence[TranscriptEntry] = (),
    context_tokens: int = 0,
) -> ModelRequest:
    """The summary call: the prompt from a file, and the conversation as one JSON block.

    Replayed as user and assistant turns, the customer's words could pass for messages to
    the summariser; one block of data keeps them data. `in_progress` is the round still
    running, which includes the escalate_to_human call that started this handoff; its steps
    are marked so the summary does not report them as unfinished attempts.

    With a context size (0 means none), more of the oldest steps are left out until the
    request fits it, as for a turn request, with the estimate raised by
    HANDOFF_ESTIMATE_FACTOR because the request is mostly JSON.
    """
    steps = [_step(entry) for entry in entries]
    steps += [{**_step(entry), "in_progress": True} for entry in in_progress]
    total = len(steps)
    steps, _ = _fit_for_summary(steps)
    summary = _summary_call(steps, total - len(steps), request, customer_id)
    if _summary_fits(summary, context_tokens):
        return summary
    return _fit_to_context(summary, steps, total, request, customer_id, context_tokens)


def _fit_to_context(
    summary: ModelRequest,
    steps: list[dict[str, Any]],
    total: int,
    request: EscalationRequest,
    customer_id: int,
    context_tokens: int,
) -> ModelRequest:
    """The summary call, built from `steps`, with the oldest steps left out one at a time
    until it fits the context. The first customer message and the round in progress always
    stay; if it still does not fit, it is sent with only those, and a summary the model
    cannot write falls back to the code-written one."""
    before = _summary_estimate(summary)
    left_out = 0
    while not _summary_fits(summary, context_tokens):
        oldest = _oldest_to_leave_out(steps)
        if oldest is None:
            break
        steps = [*steps[:oldest], *steps[oldest + 1 :]]
        left_out += 1
        summary = _summary_call(steps, total - len(steps), request, customer_id)
    log_fit(
        "handoff",
        left_out=left_out,
        estimated_before=before,
        estimated_after=_summary_estimate(summary),
        context_tokens=context_tokens,
        fitted=_summary_fits(summary, context_tokens),
    )
    return summary


def _summary_estimate(summary: ModelRequest) -> int:
    """The summary request's estimate times the safety factor for JSON, rounded up."""
    return math.ceil(estimate_request_tokens(summary) * HANDOFF_ESTIMATE_FACTOR)


def _summary_fits(summary: ModelRequest, context_tokens: int) -> bool:
    """Whether the summary request, by its raised estimate, and room for the summary fit
    `context_tokens`; 0 means no limit."""
    if context_tokens == 0:
        return True
    return _summary_estimate(summary) + HANDOFF_ANSWER_RESERVE_TOKENS <= context_tokens


def _oldest_to_leave_out(steps: Sequence[dict[str, Any]]) -> int | None:
    """The oldest step that is neither the first customer message nor in progress."""
    first = _first_customer_message(steps)
    return next(
        (i for i, step in enumerate(steps) if i != first and not step.get("in_progress")), None
    )


def _summary_call(
    steps: list[dict[str, Any]], omitted: int, request: EscalationRequest, customer_id: int
) -> ModelRequest:
    data = {
        "session_customer_id": customer_id,
        "escalation": {
            "trigger": request.trigger,
            "reason": request.reason,
            "order_id": request.order_id,
        },
        "omitted_steps": omitted,
        "conversation": steps,
    }
    content = "Conversation data (JSON):\n" + json.dumps(_storable(data), ensure_ascii=False)
    return ModelRequest(
        instructions=handoff_prompt(),
        input=[{"role": "user", "content": content}],
        tools=[],
        text_format=SUMMARY_FORMAT,
    )


def _step(entry: TranscriptEntry) -> dict[str, Any]:
    return entry.model_dump(mode="json", exclude_none=True, include=_STEP_FIELDS)


def _fit_for_summary(steps: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """The first customer message, which usually states the goal, plus the newest steps
    within the caps; and how many steps were left out."""
    first = _first_customer_message(steps)
    budget = SUMMARY_INPUT_CHARS - (_chars(steps[first]) if first is not None else 0)
    kept: list[int] = []
    for index in reversed(range(len(steps))):
        if index == first:
            continue
        size = _chars(steps[index])
        if len(kept) == SUMMARY_INPUT_STEPS or size > budget:
            break
        budget -= size
        kept.append(index)
    if first is not None:
        kept.append(first)
    kept.sort()
    return [steps[i] for i in kept], len(steps) - len(kept)


def _first_customer_message(steps: Sequence[dict[str, Any]]) -> int | None:
    return next((i for i, step in enumerate(steps) if step["kind"] == "user"), None)


_STEP_FIELDS = {"kind", "text", "tool_name", "call_id", "arguments", "output", "trigger", "action"}


def _chars(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False))


def parse_summary(text: str) -> HandoffSummary | None:
    """The summary in the call's answer, or None if it is not exactly the schema.

    A refusal comes back as empty text, which fails here like any other bad answer.
    """
    try:
        return HandoffSummary.model_validate_json(text)
    except ValidationError:
        return None


# The customer's own data, for the grounding check


class StoreOwnData:
    """The session customer's order ids and email, each read from the store the first time
    the grounding check asks for it, and None if the store cannot give it, which makes the
    check refuse whatever needed it."""

    def __init__(self, store: StoreClient, customer_id: int) -> None:
        self._store = store
        self.customer_id = customer_id
        self._order_ids: frozenset[int] | None = None
        self._email: str | None = None
        self._read: set[str] = set()

    def order_ids(self) -> frozenset[int] | None:
        if "orders" not in self._read:
            self._read.add("orders")
            with suppress(StoreUnavailable, StoreNotFound):
                orders = self._store.list_orders(self.customer_id)
                self._order_ids = frozenset(order.id for order in orders)
        return self._order_ids

    def email(self) -> str | None:
        if "email" not in self._read:
            self._read.add("email")
            with suppress(StoreUnavailable, StoreNotFound):
                self._email = self._store.get_customer(self.customer_id).email
        return self._email


# What was checked and tried: built by code from the tool calls and their results

# Fields of a tool result worth a person's glance. Free text such as names, addresses or
# reasons is left out: it may be the customer's own words.
_FACT_FIELDS = (
    "status",
    "placed_at",
    "shipped_at",
    "delivered_at",
    "total_cents",
    "refunded_cents",
    "amount_cents",
)
_CODE = re.compile(r"[a-z_]{1,60}")
_TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}
# Tools whose successful result is the order itself, so its `id` is the order id.
_ORDER_RESULTS = frozenset({"get_order", "change_shipping_address"})
# In place of "not done": a person who reads that would make the refund a second time.
_OUTCOME_UNKNOWN = (
    "outcome unknown: {code}. It may have gone through: check the order's refunds before "
    "making another."
)


@dataclass(frozen=True)
class ToolFacts:
    checked: list[CheckedFact]
    tried: list[Attempt]


def tool_steps(entries: Sequence[TranscriptEntry]) -> list[ToolStep]:
    """Each call to a registered tool that has a result, in order, with the call's arguments
    and its result parsed. Anything else (an unknown tool, unreadable JSON) is left out."""
    calls = {entry.call_id: entry for entry in entries if entry.kind == "tool_call"}
    steps: list[ToolStep] = []
    for result in entries:
        call = calls.get(result.call_id) if result.kind == "tool_result" else None
        if call is None or call.tool_name not in _TOOLS_BY_NAME:
            continue
        payload = _json_object(result.output)
        if payload is not None:
            steps.append(ToolStep(call.tool_name, _json_object(call.arguments) or {}, payload))
    return steps


def tool_facts(steps: Sequence[ToolStep]) -> ToolFacts:
    """One line per tool call, newest kept: lookups under `checked`, refunds and address
    changes under `tried` with the policy decision the tool returned.

    The pending escalate_to_human call is this handoff itself, so escalations are left out.
    """
    checked: list[CheckedFact] = []
    tried: list[Attempt] = []
    for step in steps:
        tool = _TOOLS_BY_NAME[step.tool_name]
        if tool is ESCALATE_TO_HUMAN:
            continue
        label = _label(step)
        try:
            if tool.writes:
                tried.append(_attempt(label, step))
            else:
                checked.append(CheckedFact(what=label, found=_found(step.result)))
        except ValidationError:
            continue  # text the store would refuse; a fact less beats a lost escalation
    return ToolFacts(checked=checked[-MAX_ITEMS:], tried=tried[-MAX_ITEMS:])


def _label(step: ToolStep) -> str:
    """The tool name, with the order number when the result names it (`order_id`, or `id`
    for a result that is the order itself). A policy refusal names none, but the policy ran
    only after the order was read as the customer's, so then the call's checked order_id is
    shown."""
    data = step.result.get("data")
    order_id: object = None
    if isinstance(data, dict):
        order_id = data.get(
            "order_id", data.get("id") if step.tool_name in _ORDER_RESULTS else None
        )
    elif step.result.get("decision") is not None and step.result.get("ok") is not True:
        order_id = step.arguments.get("order_id")
    if type(order_id) is int and order_id > 0:
        return f"{step.tool_name} {order_id}"[:LABEL_LIMIT]
    return step.tool_name


def _found(payload: dict[str, Any]) -> str:
    if payload.get("ok") is not True:
        return f"error: {_error(payload)}"
    data = payload.get("data")
    if isinstance(data, list):
        return f"{len(data)} found"
    if not isinstance(data, dict):
        return "found"
    parts = [f"{key} {data[key]}" for key in _FACT_FIELDS if _is_scalar(data.get(key))]
    return ("; ".join(parts) or "found")[:DETAIL_LIMIT]


def _attempt(label: str, step: ToolStep) -> Attempt:
    """A write and its outcome. With a policy decision, the amount the policy judged is part
    of the line, so a person sees what was refused."""
    payload = step.result
    decision = payload.get("decision")
    if decision not in ("Allowed", "Denied", "MustEscalate"):
        decision = None
    amount = judged_amount(step)
    if amount is not None:
        label = f"{label}, {amount} cents requested"[:LABEL_LIMIT]
    if payload.get("ok") is True:
        return Attempt(
            action=label,
            result=f"done: {_found(payload)}"[:DETAIL_LIMIT],
            decision=decision,
            decision_reason=None,
        )
    code = _error(payload)
    unknown = step.tool_name == CREATE_REFUND.name and outcome_unknown(payload)
    return Attempt(
        action=label,
        result=_OUTCOME_UNKNOWN.format(code=code) if unknown else f"not done: {code}",
        decision=decision,
        decision_reason=code if decision is not None else None,
    )


def _error(payload: dict[str, Any]) -> str:
    code = payload.get("error")
    return code if isinstance(code, str) and _CODE.fullmatch(code) else "unknown"


def _is_scalar(value: object) -> bool:
    return isinstance(value, str | int) and not isinstance(value, bool) and len(str(value)) < 40


def _json_object(text: str | None) -> dict[str, Any] | None:
    """A tool output or call's arguments as a JSON object, or None if it is not one."""
    try:
        value = json.loads(text) if text else None
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


# The ticket reason and the note: written by code from codes only


def ticket_reason(request: EscalationRequest) -> str:
    """The reason code the tool checked, or the trigger of an automatic escalation.

    Checked again here, so that only a listed code can ever reach the store.
    """
    if request.trigger == "model_requested" and request.reason in REASON_CODES:
        return request.reason
    return request.trigger


def note_body(trigger: EscalationTrigger, reason: str) -> str:
    return f"Escalated again. Trigger: {trigger}. Reason code: {reason}."


# The fallback: written by code only

_FALLBACK_STOP_REASONS: dict[EscalationTrigger, str] = {
    "model_requested": "The agent decided the case needs a person.",
    "tool_failures": "The same tool failed twice, so the agent could not finish.",
    "round_limit": "The agent reached its limit of tool steps without finishing.",
    "model_failure": "The language model could not be reached after retries.",
    "policy_requires_escalation": "The store policy needs a person to approve this request.",
    "customer_requested_human": "The customer asked for a person.",
}


def fallback_summary(request: EscalationRequest, facts: ToolFacts | None = None) -> StoredHandoff:
    """A summary written by code alone: fixed sentences, the trigger, the checked order and
    the facts code built from the tool results.

    It never holds anything the model wrote or the customer typed, so nothing unchecked can
    reach the ticket through it.
    """
    return StoredHandoff(
        source="fallback",
        trigger=request.trigger,
        customer_goal="Not summarised automatically: read the transcript for the request.",
        order_id=request.order_id,
        checked=facts.checked if facts is not None else [],
        tried=facts.tried if facts is not None else [],
        stop_reason=f"{_FALLBACK_STOP_REASONS[request.trigger]} (reason: {ticket_reason(request)})",
        next_step="Read the transcript, then contact the customer.",
    )


def render_summary(handoff: StoredHandoff) -> str:
    """The summary as the ticket's plain text, for anyone reading without the structure.

    The model's sentences are labelled as not verified, apart from the facts code built.
    The field limits keep the longest summary under the store's 5,000 characters.
    """
    if handoff.source == "model":
        written_by = "Written by the model from the conversation, not verified:"
    else:
        written_by = "Written by code (no model summary was used):"
    lines = [
        f"Handoff summary (trigger: {handoff.trigger})",
        written_by,
        f"- Customer wants: {handoff.customer_goal}",
        f"- Why the agent stopped: {handoff.stop_reason}",
        f"- Suggested next step: {handoff.next_step}",
        "From the tool results:",
        f"Order: {handoff.order_id if handoff.order_id is not None else 'none'}",
        "Checked:",
        *([f"- {f.what}: {f.found}" for f in handoff.checked] or ["- nothing"]),
        "Tried:",
        *([_attempt_line(a) for a in handoff.tried] or ["- nothing"]),
    ]
    return "\n".join(lines)


def _attempt_line(attempt: Attempt) -> str:
    line = f"- {attempt.action}: {attempt.result}"
    if attempt.decision is not None:
        line += f" (decision: {attempt.decision}"
        line += f", {attempt.decision_reason})" if attempt.decision_reason else ")"
    return line


# The transcript the ticket stores


def ticket_transcript(entries: Sequence[TranscriptEntry]) -> list[dict[str, Any]]:
    """Every step, tool calls and results included, newest kept when it must be cut.

    A cut transcript starts with {"kind": "omitted", "count": n}, so a reader knows.
    """
    items = [
        _storable(e.model_dump(mode="json", exclude_none=True, exclude={"id"})) for e in entries
    ]
    budget = TICKET_TRANSCRIPT_BYTES - _MARKER_RESERVE_BYTES
    kept = 0
    for item in reversed(items):
        size = len(json.dumps(item, separators=(",", ":"), ensure_ascii=False).encode()) + 1
        if kept == TICKET_TRANSCRIPT_ENTRIES or size > budget:
            break
        budget -= size
        kept += 1
    omitted = len(items) - kept
    newest = items[omitted:]
    return [{"kind": "omitted", "count": omitted}, *newest] if omitted else newest


_UNSTORABLE = re.compile(r"[\x00\ud800-\udfff]")


def _storable(value: Any) -> Any:
    """A copy with NUL and half surrogate pairs replaced: the store refuses both, and a
    refused ticket would lose the escalation."""
    if isinstance(value, str):
        return _UNSTORABLE.sub("�", value)
    if isinstance(value, list):
        return [_storable(element) for element in value]
    if isinstance(value, dict):
        return {_storable(key): _storable(element) for key, element in value.items()}
    return value


@dataclass(frozen=True)
class _Escalation:
    """One escalation as it is filed: the request, its checked reason code, and the id of
    the escalate_to_human call that asked for it if that call is still running."""

    request: EscalationRequest
    reason: str
    after_call_id: str | None

    @property
    def trigger(self) -> EscalationTrigger:
        return self.request.trigger


def _running_escalation(pending: Sequence[dict[str, Any]]) -> str | None:
    """The call id of the escalate_to_human call in progress: the round's first such call
    that has no output yet. None for an escalation no tool call asked for."""
    done = {item.get("call_id") for item in pending if item.get("type") == "function_call_output"}
    return next(
        (
            item.get("call_id")
            for item in pending
            if item.get("type") == "function_call"
            and item.get("name") == ESCALATE_TO_HUMAN.name
            and item.get("call_id") not in done
        ),
        None,
    )


# The conversation's handoff


class ConversationHandoff:
    """The Escalator for one conversation: its escalated state, its tickets and replies.

    Built per request by the service. Nothing here trusts the model: the ticket is always
    the session customer's, the summary is checked before it is stored, and the escalated
    state is read from the database on every call.
    """

    def __init__(
        self,
        *,
        sessions: sessionmaker[Session],
        conversation_id: int,
        customer_id: int,
        store: StoreClient,
        model: ModelClient,
        sleep: Callable[[float], None],
        clock: Callable[[], float],
        context_tokens: int = 0,
    ) -> None:
        """`context_tokens` is the model's context size, which the summary request is
        fitted to; 0 sends it whole."""
        self._sessions = sessions
        self._conversation_id = conversation_id
        self._customer_id = customer_id
        self._store = store
        self._model = model
        self._sleep = sleep
        self._clock = clock
        self._context_tokens = context_tokens
        self._recorder = DbTurnRecorder(sessions, conversation_id)

    def open_ticket_id(self) -> int | None:
        with self._sessions() as session:
            row = open_ticket(session, self._conversation_id)
            return row.ticket_id if row is not None else None

    def is_escalated(self) -> bool:
        return self.open_ticket_id() is not None

    @contextmanager
    def write_guard(self) -> Iterator[bool]:
        """Hold the conversation's row lock, the one escalate() takes to open a ticket, from
        a write tool's escalated check to the end of its store write. An escalation that
        starts meanwhile waits; a write that starts during an escalation waits, then sees
        the ticket."""
        with self._sessions.begin() as session:
            lock_conversation(session, self._conversation_id)
            yield open_ticket(session, self._conversation_id) is not None

    def sync(self) -> None:
        """Close the open ticket row if the store says a person closed the ticket.

        If the store cannot be asked, the conversation stays escalated: no write may run
        on a guess that the ticket is closed. A ticket the store does not know (or that is
        not this customer's) should never happen, so it is logged as an error, and the
        conversation stays escalated until someone looks.
        """
        with self._sessions.begin() as session:
            row = open_ticket(session, self._conversation_id)
            if row is None:
                return
            try:
                ticket = self._store.get_ticket(row.ticket_id, owner_id=self._customer_id)
            except StoreUnavailable:
                logger.warning(
                    "Could not check ticket %d of conversation %d; it stays escalated",
                    row.ticket_id,
                    self._conversation_id,
                )
                return
            except StoreNotFound:
                logger.error(
                    "Open ticket %d of conversation %d is not in the store for its customer; "
                    "the conversation stays escalated",
                    row.ticket_id,
                    self._conversation_id,
                )
                return
            if ticket.status == "closed":
                close_ticket_row(session, row.id)

    def escalate(
        self, request: EscalationRequest, pending: Sequence[dict[str, Any]] = ()
    ) -> EscalationResult:
        """Add a note to the open ticket, or open one. Raises StoreUnavailable, StoreNotFound
        or StoreConflict when the store refuses, and then nothing is saved; raises the
        database error if a ticket the store opened could not be recorded (logged)."""
        asked = _Escalation(request, ticket_reason(request), _running_escalation(pending))
        if self.is_escalated():
            with self._sessions.begin() as session:
                lock_conversation(session, self._conversation_id)
                noted = self._note_open_ticket(session, asked)
            if noted is not None:
                return noted
            # A person closed the ticket since the last sync, so a new one is needed.
        # Written before the lock is taken: the summary call can take seconds.
        stored = self._summary(request, pending)
        return self._create(asked, stored, pending)

    def _note_open_ticket(self, session: Session, asked: _Escalation) -> EscalationResult | None:
        """Note the conversation's open ticket. None if there is no open ticket to note,
        including one the store says was closed, whose row is then closed here."""
        row = open_ticket(session, self._conversation_id)
        if row is None:
            return None
        body = self._new_note(session, row.ticket_id, note_body(asked.trigger, asked.reason))
        if body is not None:
            sent = self._add_note(row.ticket_id, body)
            if sent == "closed":
                close_ticket_row(session, row.id)
                return None
            if sent == "full":
                body = None
        return self._record(session, row.ticket_id, asked, "noted", note=body)

    def _new_note(self, session: Session, ticket_id: int, body: str) -> str | None:
        """`body`, or None if it should not be sent: at most one note per turn, and never the
        same note twice in a row, so a customer asking again and again cannot flood the
        person's ticket."""
        if handoffs_since_last_user_message(session, self._conversation_id):
            return None
        if body == last_note(session, self._conversation_id, ticket_id):
            return None
        return body

    def _create(
        self, asked: _Escalation, stored: StoredHandoff, pending: Sequence[dict[str, Any]]
    ) -> EscalationResult:
        """Open a ticket with the conversation locked, so that a concurrent escalation waits
        and then notes this one's ticket. If another escalation opened one while the summary
        was being written, that ticket is noted instead.

        If the store opened the ticket but saving its row fails, the row is tried once more,
        since a ticket the conversation does not know about would leave writes unblocked.
        """
        ticket_id: int | None = None
        try:
            with self._sessions.begin() as session:
                lock_conversation(session, self._conversation_id)
                noted = self._note_open_ticket(session, asked)
                if noted is not None:
                    return noted
                saved, in_progress = self._entries(session, pending)
                ticket_id = self._store.create_ticket(
                    customer_id=self._customer_id,
                    order_id=asked.request.order_id,
                    reason=asked.reason,
                    summary=render_summary(stored),
                    handoff=stored.model_dump(mode="json"),
                    transcript=ticket_transcript([*saved, *in_progress]),
                ).id
                result = self._save_ticket(session, ticket_id, asked)
        except SQLAlchemyError:
            if ticket_id is None:
                raise
            result = self._save_ticket_again(ticket_id, asked)
        logger.info(
            "Conversation %d escalated (%s): ticket %d, summary by %s",
            self._conversation_id,
            asked.trigger,
            result.ticket_id,
            stored.source,
        )
        return result

    def _save_ticket(
        self, session: Session, ticket_id: int, asked: _Escalation
    ) -> EscalationResult:
        """The open-ticket row, which makes the conversation escalated, and its handoff
        entry, saved together."""
        add_ticket_row(session, self._conversation_id, ticket_id)
        return self._record(session, ticket_id, asked, "created")

    def _save_ticket_again(self, ticket_id: int, asked: _Escalation) -> EscalationResult:
        """The second and last try at saving a ticket the store has already opened. If it
        fails too, the ticket id is logged as an error for someone to link by hand, with no
        customer text, and the error is raised."""
        try:
            with self._sessions.begin() as session:
                lock_conversation(session, self._conversation_id)
                return self._save_ticket(session, ticket_id, asked)
        except SQLAlchemyError as error:
            logger.error(
                "Store ticket %d was opened for conversation %d but could not be recorded "
                "(%s); the conversation is not marked escalated",
                ticket_id,
                self._conversation_id,
                type(error).__name__,
            )
            raise

    def _record(
        self,
        session: Session,
        ticket_id: int,
        asked: _Escalation,
        action: Literal["created", "noted"],
        note: str | None = None,
    ) -> EscalationResult:
        """Save the escalation as a "handoff" entry of the transcript, and return it.

        It is saved now, in the same transaction as the ticket row, so the next escalation
        sees it at once. When a tool call asked for it, the recorder later moves it after
        the round with that call's result, so the transcript shows cause before effect.
        """
        add_handoff_record(
            session,
            self._conversation_id,
            ticket_id=ticket_id,
            trigger=asked.trigger,
            action=action,
            note=note,
            after_call_id=asked.after_call_id,
        )
        return EscalationResult(ticket_id=ticket_id, action=action)

    def _add_note(self, ticket_id: int, body: str) -> Literal["sent", "full", "closed"]:
        """ "closed" if the ticket is closed or gone, so a new one should be opened; "full"
        if it has as many notes as the store keeps, which still leaves the case with the
        person."""
        try:
            self._store.add_ticket_note(ticket_id, body=body)
        except StoreConflict as conflict:
            # ticket_closed: a person closed it since the last sync.
            return "full" if conflict.code == "note_limit" else "closed"
        except StoreNotFound:
            return "closed"
        return "sent"

    def _summary(
        self,
        request: EscalationRequest,
        pending: Sequence[dict[str, Any]],
    ) -> StoredHandoff:
        """The model's sentences if they pass both checks, otherwise the fallback's; with the
        facts code built from the tool results either way."""
        with self._sessions() as session:
            saved, in_progress = self._entries(session, pending)
        steps = tool_steps([*saved, *in_progress])
        facts = tool_facts(steps)
        # The model just failed after retries; asking it again would only add delay.
        if request.trigger == "model_failure":
            return fallback_summary(request, facts)
        try:
            response = complete_with_retries(
                self._model,
                summary_request(
                    saved,
                    request,
                    self._customer_id,
                    in_progress=in_progress,
                    context_tokens=self._context_tokens,
                ),
                lambda record: self._recorder.add_model_call(record, purpose="handoff"),
                self._sleep,
                self._clock,
                purpose="handoff",
            )
        except Exception as error:  # an escalation must never be lost to the summary
            logger.warning("Handoff summary call failed (%s); using the fallback", type(error))
            return fallback_summary(request, facts)
        summary = parse_summary(response.text)
        if summary is None:
            logger.warning("Handoff summary did not match the schema; using the fallback")
            return fallback_summary(request, facts)
        if not self._grounded(summary, steps, request):
            logger.warning("Handoff summary named data no tool result grounds; fallback")
            return fallback_summary(request, facts)
        return StoredHandoff(
            **summary.model_dump(),
            order_id=request.order_id,
            checked=facts.checked,
            tried=facts.tried,
            source="model",
            trigger=request.trigger,
        )

    def _entries(
        self, session: Session, pending: Sequence[dict[str, Any]]
    ) -> tuple[list[TranscriptEntry], list[TranscriptEntry]]:
        """This conversation's saved steps, and the current round's unsaved ones."""
        now = datetime.now(UTC)
        unsaved: list[StoredItem] = [(0, _pending_kind(item), item, now) for item in pending]
        saved = transcript_entries(stored_items(session, self._conversation_id))
        return saved, transcript_entries(unsaved)

    def _grounded(
        self,
        summary: HandoffSummary,
        steps: Sequence[ToolStep],
        request: EscalationRequest,
    ) -> bool:
        return is_grounded(
            [summary.customer_goal, summary.stop_reason, summary.next_step],
            known_values(steps),
            StoreOwnData(self._store, self._customer_id),
            # The tool read this order as the customer's before escalating.
            verified_order_ids=[request.order_id] if request.order_id is not None else [],
        )

    def human_replies(self) -> tuple[list[TranscriptEntry], bool]:
        """Replies people posted on this conversation's tickets, marked as human, and
        whether every ticket could be read. A ticket that is not this customer's is left
        out and logged."""
        with self._sessions() as session:
            ticket_ids = [row.ticket_id for row in ticket_rows(session, self._conversation_id)]
        entries: list[TranscriptEntry] = []
        complete = True
        for ticket_id in ticket_ids:
            try:
                ticket = self._store.get_ticket(ticket_id, owner_id=self._customer_id)
            except StoreUnavailable:
                complete = False
                continue
            except StoreNotFound:
                logger.warning(
                    "Ticket %d of conversation %d is not the customer's; replies left out",
                    ticket_id,
                    self._conversation_id,
                )
                continue
            entries += [
                TranscriptEntry(
                    id=reply.id,
                    kind="human",
                    created_at=reply.created_at,
                    text=reply.body,
                    ticket_id=ticket.id,
                )
                for reply in ticket.replies
            ]
        return entries, complete


def _pending_kind(item: dict[str, Any]) -> str:
    if item.get("type") == "function_call_output":
        return "tool_result"
    [classified] = classify_output_items([item])
    return classified.kind
