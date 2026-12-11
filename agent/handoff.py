"""Handing a conversation to a person: one store ticket per conversation, with a summary.

When the agent escalates, `ConversationHandoff.escalate` opens a ticket holding a
structured summary and the transcript. The summary comes from a separate model call that
must answer in a strict JSON schema; its answer is then checked twice, against the schema
and for any reference to another customer's order, email or id. If the call fails or either
check fails, the ticket gets a summary written by code instead, so an escalation is never
lost because the summary failed.

While the ticket is open the conversation is escalated. The state lives in one place, the
`conversation_tickets` row, and is read from the database on every check. A second
escalation adds a note to the open ticket rather than opening another.
"""

import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.orm import Session, sessionmaker

from agent.conversations import (
    DbTurnRecorder,
    StoredItem,
    add_handoff_record,
    add_ticket_row,
    close_ticket_row,
    lock_conversation,
    open_ticket,
    stored_items,
    ticket_rows,
    transcript_entries,
)
from agent.llm import ModelClient, ModelRequest, classify_output_items, complete_with_retries
from agent.prompts import handoff_prompt
from agent.schemas import TranscriptEntry
from agent.tools.base import (
    REASON_CODES,
    EscalationRequest,
    EscalationResult,
    EscalationTrigger,
    OrderId,
    SafeText,
)
from agent.tools.store_client import (
    StoreClient,
    StoreConflict,
    StoreNotFound,
    StoreUnavailable,
)

logger = logging.getLogger(__name__)

# Limits of the model-written summary. Each is at most the store's own limit (300 for the
# sentences, 200 for labels, 10 items per list); the item fields and list sizes are tighter
# so that the longest summary still renders within the ticket's 5,000-character text.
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
    """What the summary call must return. Every field is required; null where allowed."""

    customer_goal: Sentence
    order_id: OrderId | None
    checked: Annotated[list[CheckedFact], Field(max_length=MAX_ITEMS)]
    tried: Annotated[list[Attempt], Field(max_length=MAX_ITEMS)]
    stop_reason: Sentence
    next_step: Sentence


class StoredHandoff(HandoffSummary):
    """The summary as the ticket stores it: who wrote it, and what started the escalation."""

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
            "order_id": {
                "type": ["integer", "null"],
                "description": "The order this is about, or null.",
            },
            "checked": {
                "type": "array",
                "maxItems": MAX_ITEMS,
                "items": _object(
                    {
                        "what": _text(LABEL_LIMIT, "What the agent checked."),
                        "found": _text(DETAIL_LIMIT, "The facts it found."),
                    }
                ),
            },
            "tried": {
                "type": "array",
                "maxItems": MAX_ITEMS,
                "items": _object(
                    {
                        "action": _text(LABEL_LIMIT, "What the agent tried."),
                        "result": _text(DETAIL_LIMIT, "What happened."),
                        "decision": {
                            "type": ["string", "null"],
                            "enum": ["Allowed", "Denied", "MustEscalate", None],
                            "description": "The policy decision, if the result had one.",
                        },
                        "decision_reason": {
                            "type": ["string", "null"],
                            "maxLength": DETAIL_LIMIT,
                            "description": "The decision's reason, or null.",
                        },
                    }
                ),
            },
            "stop_reason": _text(SENTENCE_LIMIT, "Why the agent stopped."),
            "next_step": _text(SENTENCE_LIMIT, "A suggested next step for the person."),
        }
    ),
}


# The summary call


def summary_request(
    entries: Sequence[TranscriptEntry], request: EscalationRequest, customer_id: int
) -> ModelRequest:
    """The summary call: the prompt from a file, and the conversation as one JSON block.

    Replayed as user and assistant turns, the customer's words could pass for messages to
    the summariser; one block of data keeps them data.
    """
    steps, omitted = _fit_for_summary(entries)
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


def _fit_for_summary(entries: Sequence[TranscriptEntry]) -> tuple[list[dict[str, Any]], int]:
    """The first customer message, which usually states the goal, plus the newest steps
    within the caps; and how many steps were left out."""
    steps = [e.model_dump(mode="json", exclude_none=True, include=_STEP_FIELDS) for e in entries]
    first = next((i for i, e in enumerate(entries) if e.kind == "user"), None)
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


# The other-customer check

_REFERENCE_PREFIX = r"[\s:]*(?:(?:number|no\.?|id)\s*)?#?\s*(\d+)"
_ORDER_REFERENCE = re.compile(rf"\borders?\b{_REFERENCE_PREFIX}|#\s*(\d+)", re.IGNORECASE)
_CUSTOMER_REFERENCE = re.compile(rf"\bcustomers?\b{_REFERENCE_PREFIX}", re.IGNORECASE)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@dataclass(frozen=True)
class OwnData:
    """What the check compares against: the session customer's orders and email, or None
    for each that the store could not give."""

    customer_id: int
    order_ids: frozenset[int] | None
    email: str | None


def mentions_other_customer(summary: HandoffSummary, own: OwnData) -> bool:
    """True if the summary names any order, email or customer id that is not the session
    customer's own. When the store could not say what is theirs, any reference counts."""
    if summary.order_id is not None and not _is_own_order(summary.order_id, own):
        return True
    return any(text_mentions_other_customer(text, own) for text in _summary_texts(summary))


def text_mentions_other_customer(text: str, own: OwnData) -> bool:
    for groups in _ORDER_REFERENCE.findall(text):
        if not _is_own_order(int(groups[0] or groups[1]), own):
            return True
    for email in _EMAIL.findall(text):
        if own.email is None or email.casefold() != own.email.casefold():
            return True
    return any(int(number) != own.customer_id for number in _CUSTOMER_REFERENCE.findall(text))


def _is_own_order(order_id: int, own: OwnData) -> bool:
    return own.order_ids is not None and order_id in own.order_ids


def _summary_texts(summary: HandoffSummary) -> list[str]:
    texts = [summary.customer_goal, summary.stop_reason, summary.next_step]
    for fact in summary.checked:
        texts += [fact.what, fact.found]
    for attempt in summary.tried:
        texts += [attempt.action, attempt.result, attempt.decision_reason or ""]
    return texts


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
}


def fallback_summary(request: EscalationRequest) -> StoredHandoff:
    """A summary built from the trigger and the checked order alone.

    It never holds the model-written reason or anything the customer typed, so nothing
    unchecked can reach the ticket through it.
    """
    return StoredHandoff(
        source="fallback",
        trigger=request.trigger,
        customer_goal="Not summarised automatically: read the transcript for the request.",
        order_id=request.order_id,
        checked=[],
        tried=[],
        stop_reason=(f"{_FALLBACK_STOP_REASONS[request.trigger]} (reason code: {request.trigger})"),
        next_step="Read the transcript, then contact the customer.",
    )


def render_summary(handoff: StoredHandoff) -> str:
    """The summary as the ticket's plain text, for anyone reading without the structure.

    The field limits keep the longest summary under the store's 5,000 characters.
    """
    lines = [
        f"Handoff summary (written by: {handoff.source}; trigger: {handoff.trigger})",
        f"Customer wants: {handoff.customer_goal}",
        f"Order: {handoff.order_id if handoff.order_id is not None else 'none'}",
        "Checked:",
        *([f"- {f.what}: {f.found}" for f in handoff.checked] or ["- nothing recorded"]),
        "Tried:",
        *([_attempt_line(a) for a in handoff.tried] or ["- nothing recorded"]),
        f"Why the agent stopped: {handoff.stop_reason}",
        f"Suggested next step: {handoff.next_step}",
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
    ) -> None:
        self._sessions = sessions
        self._conversation_id = conversation_id
        self._customer_id = customer_id
        self._store = store
        self._model = model
        self._sleep = sleep
        self._clock = clock
        self._recorder = DbTurnRecorder(sessions, conversation_id)

    def open_ticket_id(self) -> int | None:
        with self._sessions() as session:
            row = open_ticket(session, self._conversation_id)
            return row.ticket_id if row is not None else None

    def is_escalated(self) -> bool:
        return self.open_ticket_id() is not None

    def sync(self) -> None:
        """Close the open ticket row if the store says a person closed the ticket.

        If the store cannot be asked, the conversation stays escalated: no write may run
        on a guess that the ticket is closed.
        """
        with self._sessions.begin() as session:
            row = open_ticket(session, self._conversation_id)
            if row is None:
                return
            try:
                ticket = self._store.get_ticket(row.ticket_id, owner_id=self._customer_id)
            except (StoreUnavailable, StoreNotFound) as error:
                logger.warning(
                    "Could not check ticket %d of conversation %d (%s); it stays escalated",
                    row.ticket_id,
                    self._conversation_id,
                    type(error).__name__,
                )
                return
            if ticket.status == "closed":
                close_ticket_row(session, row.id)

    def escalate(
        self, request: EscalationRequest, pending: Sequence[dict[str, Any]] = ()
    ) -> EscalationResult:
        """Add a note to the open ticket, or open one. Raises StoreUnavailable, StoreNotFound
        or StoreConflict when the store refuses, and then nothing is saved."""
        own = self._own_data()
        reason = ticket_reason(request)
        if self.is_escalated():
            with self._sessions.begin() as session:
                lock_conversation(session, self._conversation_id)
                noted = self._note_open_ticket(session, request, reason)
            if noted is not None:
                return noted
            # A person closed the ticket since the last sync, so a new one is needed.
        # Written before the lock is taken: the summary call can take seconds.
        stored = self._summary(request, pending, own)
        return self._create(request, reason, stored, pending)

    def _note_open_ticket(
        self, session: Session, request: EscalationRequest, reason: str
    ) -> EscalationResult | None:
        """Note the conversation's open ticket. None if there is no open ticket to note,
        including one the store says was closed, whose row is then closed here."""
        row = open_ticket(session, self._conversation_id)
        if row is None:
            return None
        if not self._add_note(row.ticket_id, note_body(request.trigger, reason)):
            close_ticket_row(session, row.id)
            return None
        return self._record(session, row.ticket_id, request.trigger, "noted")

    def _create(
        self,
        request: EscalationRequest,
        reason: str,
        stored: StoredHandoff,
        pending: Sequence[dict[str, Any]],
    ) -> EscalationResult:
        """Open a ticket with the conversation locked, so that a concurrent escalation waits
        and then notes this one's ticket. If another escalation opened one while the summary
        was being written, that ticket is noted instead."""
        with self._sessions.begin() as session:
            lock_conversation(session, self._conversation_id)
            noted = self._note_open_ticket(session, request, reason)
            if noted is not None:
                return noted
            ticket = self._store.create_ticket(
                customer_id=self._customer_id,
                order_id=request.order_id,
                reason=reason,
                summary=render_summary(stored),
                handoff=stored.model_dump(mode="json"),
                transcript=ticket_transcript(self._entries(session, pending)),
            )
            add_ticket_row(session, self._conversation_id, ticket.id)
            result = self._record(session, ticket.id, request.trigger, "created")
        logger.info(
            "Conversation %d escalated (%s): ticket %d, summary by %s",
            self._conversation_id,
            request.trigger,
            ticket.id,
            stored.source,
        )
        return result

    def _record(
        self,
        session: Session,
        ticket_id: int,
        trigger: EscalationTrigger,
        action: Literal["created", "noted"],
    ) -> EscalationResult:
        """Save the escalation as a "handoff" entry of the transcript, and return it."""
        add_handoff_record(
            session, self._conversation_id, ticket_id=ticket_id, trigger=trigger, action=action
        )
        return EscalationResult(ticket_id=ticket_id, action=action)

    def _add_note(self, ticket_id: int, body: str) -> bool:
        """False if the ticket is closed or gone, so a new one should be opened."""
        try:
            self._store.add_ticket_note(ticket_id, body=body)
        except StoreConflict:  # ticket_closed: a person closed it since the last sync
            return False
        except StoreNotFound:
            return False
        return True

    def _summary(
        self,
        request: EscalationRequest,
        pending: Sequence[dict[str, Any]],
        own: OwnData,
    ) -> StoredHandoff:
        """The model's summary if it passes both checks, otherwise the fallback."""
        # The model just failed after retries; asking it again would only add delay.
        if request.trigger == "model_failure":
            return fallback_summary(request)
        with self._sessions() as session:
            entries = self._entries(session, pending)
        try:
            response = complete_with_retries(
                self._model,
                summary_request(entries, request, self._customer_id),
                lambda record: self._recorder.add_model_call(record, purpose="handoff"),
                self._sleep,
                self._clock,
            )
        except Exception as error:  # an escalation must never be lost to the summary
            logger.warning("Handoff summary call failed (%s); using the fallback", type(error))
            return fallback_summary(request)
        summary = parse_summary(response.text)
        if summary is None:
            logger.warning("Handoff summary did not match the schema; using the fallback")
            return fallback_summary(request)
        if mentions_other_customer(summary, own):
            logger.warning("Handoff summary named data that is not the customer's; fallback")
            return fallback_summary(request)
        return StoredHandoff(**summary.model_dump(), source="model", trigger=request.trigger)

    def _entries(
        self, session: Session, pending: Sequence[dict[str, Any]]
    ) -> list[TranscriptEntry]:
        """This conversation's saved steps, then the current round's unsaved ones."""
        now = datetime.now(UTC)
        unsaved: list[StoredItem] = [(0, _pending_kind(item), item, now) for item in pending]
        return transcript_entries([*stored_items(session, self._conversation_id), *unsaved])

    def _own_data(self) -> OwnData:
        """The session customer's order ids and email; None for whatever the store cannot
        give, which makes the check treat any reference of that kind as someone else's."""
        try:
            order_ids: frozenset[int] | None = frozenset(
                order.id for order in self._store.list_orders(self._customer_id)
            )
        except (StoreUnavailable, StoreNotFound):
            order_ids = None
        try:
            email: str | None = self._store.get_customer(self._customer_id).email
        except (StoreUnavailable, StoreNotFound):
            email = None
        return OwnData(customer_id=self._customer_id, order_ids=order_ids, email=email)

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
