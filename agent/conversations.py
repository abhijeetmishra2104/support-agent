"""Conversations and their history in the agent database.

Each message row holds one Responses API input item exactly as it was sent or received,
so loading a conversation's rows in id order gives back the input for the next call.
The store tickets a conversation opened are kept here too, one row each.
"""

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import Any, Literal

from sqlalchemy import ColumnElement, func, or_, select, update
from sqlalchemy.orm import InstrumentedAttribute, Session, sessionmaker

from agent.customer_requests import customer_messages
from agent.llm import (
    BACKOFF_SECONDS,
    MAX_ATTEMPTS,
    MODEL_TIMEOUT_SECONDS,
    HistoryItem,
    ModelCallRecord,
)
from agent.memory import TranscriptLine
from agent.memory.extract import MAX_CANDIDATES
from agent.models import Conversation, ConversationTicket, Message, ModelCall
from agent.schemas import MemoryMode, ModelUsageOut, TranscriptEntry

CallPurpose = Literal["turn", "handoff", "memory", "embedding"]
# How a conversation can end from now on; "migrated" is only ever written by migration 0003.
EndReason = Literal["requested", "idle"]
# One stored item as the transcript reads it: (id, kind, item, created_at).
StoredItem = tuple[int, str, dict[str, Any], datetime]

# A conversation with no message for this long is ended by the idle sweep, which ends at
# most IDLE_BATCH of them per pass. The one source for both: the sweeper and the service
# read them from here.
IDLE_MINUTES = 30
IDLE_BATCH = 5
# Forgetting memories also cuts off conversations that ended this recently, so that an
# extraction still running then drops what it saved. The window must outlast the slowest
# extraction, so it is derived from the limits that bound one rather than guessed: one
# extraction call, one batch of embeddings and one add-or-update decision per candidate,
# each tried MAX_ATTEMPTS times for up to the timeout, with the backoff waits between
# (about 21 minutes with today's limits). Doubled for the database work between the calls
# and for a busy host; a longer window costs nothing but cutting off conversations whose
# extraction has long finished, which changes nothing for them.
_EXTRACTION_CALLS = 1 + 1 + MAX_CANDIDATES
_SLOWEST_CALL_SECONDS = MAX_ATTEMPTS * MODEL_TIMEOUT_SECONDS + sum(BACKOFF_SECONDS)
RECENTLY_ENDED = 2 * timedelta(seconds=_EXTRACTION_CALLS * _SLOWEST_CALL_SECONDS)

# How many of a customer's earlier messages one address change may read: far more than any
# customer of the demo has, and few enough to search in well under a second.
EARLIER_MESSAGES_LIMIT = 200

# jsonb cannot hold the NUL character, and model output or tool arguments can contain it.
NUL_REPLACEMENT = "�"
_TRANSCRIPT_KINDS = frozenset({"user", "assistant", "tool_call", "tool_result", "handoff"})
# Written by our code for people to read; the model learns of an escalation only from the
# context line in its instructions.
NOT_MODEL_INPUT = "handoff"


class ConversationNotFound(Exception):  # noqa: N818 (the plan fixes the name)
    pass


class ConversationEnded(Exception):  # noqa: N818 (the plan fixes the name)
    """The conversation has ended and takes no more messages; it is never reopened."""


def create_conversation(
    session: Session,
    customer_id: int,
    *,
    memory_mode: MemoryMode = "memories",
    history_conversation_ids: Sequence[int] = (),
) -> Conversation:
    """`history_conversation_ids` must already be checked as this customer's."""
    conversation = Conversation(
        customer_id=customer_id,
        memory_mode=memory_mode,
        history_conversation_ids=list(history_conversation_ids),
    )
    session.add(conversation)
    session.flush()
    # created_at is set by the database; load it now so it is there after commit.
    session.refresh(conversation)
    return conversation


def get_conversation(session: Session, conversation_id: int) -> Conversation | None:
    return session.get(Conversation, conversation_id)


def load_history(session: Session, conversation_id: int) -> list[dict[str, Any]]:
    """The model input items of the conversation, in order."""
    query = select(Message.item).where(
        Message.conversation_id == conversation_id, Message.kind != NOT_MODEL_INPUT
    )
    return list(session.scalars(query.order_by(Message.id)))


def earlier_customer_texts(session: Session, customer_id: int, conversation_id: int) -> list[str]:
    """What this customer typed in conversations started before this one: the latest
    EARLIER_MESSAGES_LIMIT messages, oldest first."""
    query = (
        select(Message.item)
        .join(Conversation, Message.conversation_id == Conversation.id)
        .where(
            Conversation.customer_id == customer_id,
            Conversation.id < conversation_id,
            Message.kind == "user",
        )
        .order_by(Message.id.desc())
        .limit(EARLIER_MESSAGES_LIMIT)
    )
    return customer_messages(reversed(session.scalars(query).all()))


def load_recent_history(session: Session, conversation_id: int) -> list[dict[str, Any]]:
    """The model input items saved since the conversation's latest escalation or ticket
    close, in order: the part whose tool failures count toward an automatic escalation, so
    that one can fire again once a person has closed the ticket."""
    latest_handoff = select(func.max(Message.id)).where(
        Message.conversation_id == conversation_id, Message.kind == NOT_MODEL_INPUT
    )
    latest_close = select(func.max(ConversationTicket.closed_at)).where(
        ConversationTicket.conversation_id == conversation_id
    )
    query = select(Message.item).where(
        Message.conversation_id == conversation_id,
        Message.kind != NOT_MODEL_INPUT,
        Message.id > func.coalesce(latest_handoff.scalar_subquery(), 0),
    )
    closed_at = session.scalar(latest_close)
    if closed_at is not None:
        query = query.where(Message.created_at > closed_at)
    return list(session.scalars(query.order_by(Message.id)))


def list_transcript(session: Session, conversation_id: int) -> list[TranscriptEntry]:
    """The visible steps in order. Reasoning and other replay-only items are left out."""
    return transcript_entries(stored_items(session, conversation_id))


def stored_items(session: Session, conversation_id: int) -> list[StoredItem]:
    query = select(Message).where(Message.conversation_id == conversation_id)
    messages = session.scalars(query.order_by(Message.id))
    return [(m.id, m.kind, m.item, m.created_at) for m in messages]


def transcript_entries(items: Iterable[StoredItem]) -> list[TranscriptEntry]:
    """The visible steps among `items`, in the order given.

    Also used for items not saved yet (the handoff's current round), so it takes plain
    tuples rather than rows.
    """
    entries: list[TranscriptEntry] = []
    tool_names: dict[str, str] = {}
    for item_id, kind, item, created_at in items:
        if kind == "tool_call":
            tool_names[item.get("call_id", "")] = item.get("name", "")
        if kind in _TRANSCRIPT_KINDS:
            entries.append(_entry(item_id, kind, item, created_at, tool_names))
    return entries


def usage_by_model(session: Session, conversation_id: int) -> list[ModelUsageOut]:
    """Sums per model and purpose over every recorded attempt, failed ones included, sorted
    by model and then purpose. Purpose keeps the handoff summary's cost apart from the turns.

    A failed attempt has no token counts but still took time, so it counts as a call with
    0 tokens rather than being left out.
    """
    query = (
        select(
            ModelCall.model,
            ModelCall.purpose,
            func.count().label("calls"),
            func.count().filter(ModelCall.status == "error").label("failed_calls"),
            _token_sum(ModelCall.input_tokens).label("input_tokens"),
            _token_sum(ModelCall.cached_input_tokens).label("cached_input_tokens"),
            _token_sum(ModelCall.output_tokens).label("output_tokens"),
            func.sum(ModelCall.latency_ms).label("latency_ms"),
        )
        .where(ModelCall.conversation_id == conversation_id)
        .group_by(ModelCall.model, ModelCall.purpose)
        # Byte order, as Python sorts strings, whatever the database's locale is.
        .order_by(ModelCall.model.collate("C"), ModelCall.purpose.collate("C"))
    )
    return [
        ModelUsageOut.model_validate(row, from_attributes=True) for row in session.execute(query)
    ]


def _token_sum(column: InstrumentedAttribute[int | None]) -> ColumnElement[int]:
    # Every group has at least one row, so only the NULLs inside it need replacing.
    return func.sum(func.coalesce(column, 0))


def _entry(
    item_id: int,
    kind: str,
    item: dict[str, Any],
    created_at: datetime,
    tool_names: dict[str, str],
) -> TranscriptEntry:
    fields: dict[str, Any]
    if kind == "tool_call":
        fields = {
            "tool_name": item.get("name"),
            "call_id": item.get("call_id"),
            "arguments": item.get("arguments"),
        }
    elif kind == "handoff":
        fields = {key: item.get(key) for key in ("ticket_id", "trigger", "action")}
    elif kind == "tool_result":
        # The result item carries only the call id; the name comes from its call.
        call_id = item.get("call_id")
        fields = {
            "tool_name": tool_names.get(call_id or ""),
            "call_id": call_id,
            "output": item.get("output"),
        }
    else:
        fields = {"text": _message_text(item)}
    common = {"id": item_id, "kind": kind, "created_at": created_at}
    return TranscriptEntry.model_validate({**common, **fields})


def _message_text(item: dict[str, Any]) -> str:
    """Text of a message item: a plain string from us, or content parts from the model."""
    content = item.get("content", "")
    if isinstance(content, str):
        return content
    parts = [part.get("text") or part.get("refusal") or "" for part in content]
    return "".join(parts)


# The end of a conversation, and what the memory system reads from it


def mark_ended(
    session: Session,
    conversation_id: int,
    reason: EndReason,
    *,
    idle_minutes: int = IDLE_MINUTES,
) -> Conversation | None:
    """End the conversation, if it is still open: the conversation, or None when it does
    not exist, has already ended or, for an idle end, is no longer idle.

    One conditional UPDATE, so of two concurrent ends exactly one gets the row back: the
    second waits for the first's row lock, then finds `ended_at` set. Only that winner may
    go on to extract memories. An idle end checks idleness in the same UPDATE: the sweep
    read the id a moment ago, and the customer may have written since.
    """
    conditions = [Conversation.id == conversation_id, Conversation.ended_at.is_(None)]
    if reason == "idle":
        conditions.append(_idle_for(idle_minutes))
    query = (
        update(Conversation)
        .where(*conditions)
        .values(ended_at=func.now(), end_reason=reason)
        .returning(Conversation)
    )
    return session.scalars(query).one_or_none()


def idle_conversation_ids(session: Session, minutes: int, limit: int) -> list[int]:
    """Open conversations with no message for more than `minutes`, oldest activity first.

    A conversation with no messages counts from when it started.
    """
    query = (
        select(Conversation.id)
        .where(Conversation.ended_at.is_(None), _idle_for(minutes))
        .order_by(_last_activity(), Conversation.id)
        .limit(limit)
    )
    return list(session.scalars(query))


def _last_activity() -> ColumnElement[datetime]:
    """When the conversation last had a message, or when it started if it has none."""
    last_message = (
        select(func.max(Message.created_at))
        .where(Message.conversation_id == Conversation.id)
        .scalar_subquery()
    )
    return func.coalesce(last_message, Conversation.created_at)


def _idle_for(minutes: int) -> ColumnElement[bool]:
    return _last_activity() < func.now() - timedelta(minutes=minutes)


def transcript_lines(
    session: Session, conversation_id: int, *, since: datetime | None = None
) -> list[TranscriptLine]:
    """What the customer and the agent said, in order: the input for memory extraction and
    for a full-history replay. With `since`, only what was saved after that moment.

    Tool calls and their output are left out (they hold store data the customer never
    said), and so are handoff records. Empty messages are skipped.
    """
    query = select(Message.kind, Message.item).where(
        Message.conversation_id == conversation_id, Message.kind.in_(("user", "assistant"))
    )
    if since is not None:
        query = query.where(Message.created_at > since)
    lines: list[TranscriptLine] = []
    for kind, item in session.execute(query.order_by(Message.id)):
        message = _message_text(item).strip()
        if message:
            lines.append(TranscriptLine("customer" if kind == "user" else "agent", message))
    return lines


def set_memory_cutoff(session: Session, customer_id: int) -> None:
    """Mark now as the memory cutoff of the customer's open conversations and of those that
    ended within RECENTLY_ENDED.

    Called in the transaction that forgets their memories: what those conversations said
    before now may hold the forgotten facts, so extraction must not read it. One that
    ended recently may have an extraction still running, which sees the changed cutoff
    when it finishes and drops what it saved.
    """
    session.execute(
        update(Conversation)
        .where(
            Conversation.customer_id == customer_id,
            or_(
                Conversation.ended_at.is_(None),
                Conversation.ended_at > func.now() - RECENTLY_ENDED,
            ),
        )
        .values(memory_cutoff_at=func.now())
    )


def cut_off_conversation(session: Session, conversation_id: int) -> None:
    """Mark now as this conversation's memory cutoff, ended or not: after a turn that asked
    to forget, so neither the request nor the reply to it is ever extracted."""
    session.execute(
        update(Conversation)
        .where(Conversation.id == conversation_id)
        .values(memory_cutoff_at=func.now())
    )


def memory_cutoff(session: Session, conversation_id: int) -> datetime | None:
    """The conversation's memory cutoff as committed now."""
    return session.scalars(
        select(Conversation.memory_cutoff_at).where(Conversation.id == conversation_id)
    ).one_or_none()


def set_context_memory_ids(session: Session, conversation_id: int, ids: Sequence[int]) -> None:
    """Record which memories the conversation's context block holds, chosen once."""
    session.execute(
        update(Conversation)
        .where(Conversation.id == conversation_id)
        .values(context_memory_ids=list(ids))
    )


def owned_conversation_ids(session: Session, customer_id: int, ids: Sequence[int]) -> list[int]:
    """The ids among `ids` that are conversations of this customer, in the order given and
    without repeats. Anything else (another customer's, or no such conversation) is
    dropped, so the caller can compare lengths to refuse the request."""
    query = select(Conversation.id).where(
        Conversation.id.in_(ids), Conversation.customer_id == customer_id
    )
    owned = set(session.scalars(query))
    return [conversation_id for conversation_id in dict.fromkeys(ids) if conversation_id in owned]


# The store tickets a conversation opened


def lock_conversation(session: Session, conversation_id: int) -> None:
    """Hold the conversation's row until the transaction ends, so escalations of the same
    conversation take turns: the second one then sees the ticket the first one opened."""
    session.execute(
        select(Conversation.id).where(Conversation.id == conversation_id).with_for_update()
    )


def open_ticket(session: Session, conversation_id: int) -> ConversationTicket | None:
    """The conversation's open ticket row. Having one is what "escalated" means."""
    query = select(ConversationTicket).where(
        ConversationTicket.conversation_id == conversation_id,
        ConversationTicket.closed_at.is_(None),
    )
    return session.scalars(query).one_or_none()


def ticket_rows(session: Session, conversation_id: int) -> list[ConversationTicket]:
    """Every ticket the conversation opened, open or closed, oldest first."""
    query = select(ConversationTicket).where(ConversationTicket.conversation_id == conversation_id)
    return list(session.scalars(query.order_by(ConversationTicket.id)))


def add_ticket_row(session: Session, conversation_id: int, ticket_id: int) -> None:
    session.add(ConversationTicket(conversation_id=conversation_id, ticket_id=ticket_id))
    session.flush()


def add_handoff_record(
    session: Session,
    conversation_id: int,
    *,
    ticket_id: int,
    trigger: str,
    action: str,
    note: str | None = None,
    after_call_id: str | None = None,
) -> None:
    """Record an escalation in the conversation, in the caller's transaction, so it is saved
    together with the ticket row it describes. `note` is the note body sent to the store, if
    one was; it is kept so the next escalation can tell whether it would repeat it.
    `after_call_id` is the tool call that asked for the escalation, if its round is not
    saved yet: DbTurnRecorder moves the record after that round once it is."""
    item: dict[str, Any] = {
        "type": "handoff",
        "ticket_id": ticket_id,
        "trigger": trigger,
        "action": action,
        "note": note,
    }
    if after_call_id is not None:
        item["after_call_id"] = after_call_id
    session.add(Message(conversation_id=conversation_id, kind="handoff", item=item))
    session.flush()


def handoffs_since_last_user_message(session: Session, conversation_id: int) -> int:
    """How many escalations the current turn has made: a turn starts with the customer's
    message, so these are the handoff records saved after the latest one."""
    latest_user = (
        select(func.max(Message.id))
        .where(Message.conversation_id == conversation_id, Message.kind == "user")
        .scalar_subquery()
    )
    query = select(func.count()).where(
        Message.conversation_id == conversation_id,
        Message.kind == "handoff",
        Message.id > func.coalesce(latest_user, 0),
    )
    return session.scalar(query) or 0


def last_note(session: Session, conversation_id: int, ticket_id: int) -> str | None:
    """The body of the last note this conversation sent to the ticket, if any."""
    query = (
        select(Message.item["note"].astext)
        .where(
            Message.conversation_id == conversation_id,
            Message.kind == "handoff",
            Message.item["ticket_id"].as_integer() == ticket_id,
            Message.item["note"].astext.is_not(None),
        )
        .order_by(Message.id.desc())
        .limit(1)
    )
    return session.scalar(query)


def close_ticket_row(session: Session, row_id: int) -> None:
    """Mark the ticket closed, timed by the database clock like every other timestamp."""
    session.execute(
        update(ConversationTicket)
        .where(ConversationTicket.id == row_id)
        .values(closed_at=func.now())
    )


def replace_nul(value: Any) -> Any:
    """A copy of `value` with every NUL in its strings replaced."""
    if isinstance(value, str):
        return value.replace("\x00", NUL_REPLACEMENT)
    if isinstance(value, list):
        return [replace_nul(element) for element in value]
    if isinstance(value, dict):
        return {replace_nul(key): replace_nul(element) for key, element in value.items()}
    return value


class DbTurnRecorder:
    """Saves a turn as it happens. Each call is its own short transaction, so a turn that
    fails halfway keeps everything saved before the failure."""

    def __init__(self, sessions: sessionmaker[Session], conversation_id: int) -> None:
        self._sessions = sessions
        self._conversation_id = conversation_id

    def add_items(self, items: Sequence[HistoryItem]) -> None:
        with self._sessions.begin() as session:
            session.add_all(
                Message(
                    conversation_id=self._conversation_id,
                    kind=history_item.kind,
                    item=replace_nul(history_item.item),
                )
                for history_item in items
            )
            session.flush()
            outputs = [i.item.get("call_id") for i in items if i.kind == "tool_result"]
            self._move_handoffs_after(session, [str(call_id) for call_id in outputs])

    def _move_handoffs_after(self, session: Session, call_ids: list[str]) -> None:
        """Move the handoff records these calls caused after the items just saved.

        An escalate_to_human call records its handoff while its round is still running, so
        the record's row comes before the round's. Saved again at the end (a new id), it
        follows the round in the transcript, and the round's own tool failures fall before
        it, outside the count for the next automatic escalation.
        """
        if not call_ids:
            return
        query = select(Message).where(
            Message.conversation_id == self._conversation_id,
            Message.kind == NOT_MODEL_INPUT,
            Message.item["after_call_id"].astext.in_(call_ids),
        )
        for row in session.scalars(query.order_by(Message.id)).all():
            item = {key: value for key, value in row.item.items() if key != "after_call_id"}
            session.delete(row)
            session.add(Message(conversation_id=self._conversation_id, kind=row.kind, item=item))

    def add_model_call(self, record: ModelCallRecord, purpose: CallPurpose = "turn") -> None:
        with self._sessions.begin() as session:
            session.add(
                ModelCall(
                    conversation_id=self._conversation_id,
                    purpose=purpose,
                    # Cut to the column sizes: a long name from the SDK or the API must not
                    # turn a successful call into a failed insert.
                    model=record.model[:100],
                    attempt=record.attempt,
                    status=record.status,
                    error_type=record.error_type[:100] if record.error_type else None,
                    input_tokens=record.input_tokens,
                    output_tokens=record.output_tokens,
                    cached_input_tokens=record.cached_input_tokens,
                    latency_ms=record.latency_ms,
                    tools_requested=replace_nul(record.tools_requested),
                    request_id=record.request_id[:200] if record.request_id else None,
                )
            )
