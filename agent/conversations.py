"""Conversations and their history in the agent database.

Each message row holds one Responses API input item exactly as it was sent or received,
so loading a conversation's rows in id order gives back the input for the next call.
"""

from collections.abc import Sequence
from typing import Any

from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import InstrumentedAttribute, Session, sessionmaker

from agent.llm import HistoryItem, ModelCallRecord
from agent.models import Conversation, Message, ModelCall
from agent.schemas import ModelUsageOut, TranscriptEntry

# jsonb cannot hold the NUL character, and model output or tool arguments can contain it.
NUL_REPLACEMENT = "�"
_TRANSCRIPT_KINDS = frozenset({"user", "assistant", "tool_call", "tool_result"})


class ConversationNotFound(Exception):  # noqa: N818 (the plan fixes the name)
    pass


def create_conversation(session: Session, customer_id: int) -> Conversation:
    conversation = Conversation(customer_id=customer_id)
    session.add(conversation)
    session.flush()
    # created_at is set by the database; load it now so it is there after commit.
    session.refresh(conversation)
    return conversation


def get_conversation(session: Session, conversation_id: int) -> Conversation | None:
    return session.get(Conversation, conversation_id)


def load_history(session: Session, conversation_id: int) -> list[dict[str, Any]]:
    query = select(Message.item).where(Message.conversation_id == conversation_id)
    return list(session.scalars(query.order_by(Message.id)))


def list_transcript(session: Session, conversation_id: int) -> list[TranscriptEntry]:
    """The visible steps in order. Reasoning and other replay-only items are left out."""
    query = select(Message).where(Message.conversation_id == conversation_id)
    entries: list[TranscriptEntry] = []
    tool_names: dict[str, str] = {}
    for message in session.scalars(query.order_by(Message.id)):
        item = message.item
        if message.kind == "tool_call":
            tool_names[item.get("call_id", "")] = item.get("name", "")
        if message.kind in _TRANSCRIPT_KINDS:
            entries.append(_entry(message, tool_names))
    return entries


def usage_by_model(session: Session, conversation_id: int) -> list[ModelUsageOut]:
    """Per-model sums over every recorded attempt, failed ones included, sorted by model.

    A failed attempt has no token counts but still took time, so it counts as a call with
    0 tokens rather than being left out.
    """
    query = (
        select(
            ModelCall.model,
            func.count().label("calls"),
            func.count().filter(ModelCall.status == "error").label("failed_calls"),
            _token_sum(ModelCall.input_tokens).label("input_tokens"),
            _token_sum(ModelCall.cached_input_tokens).label("cached_input_tokens"),
            _token_sum(ModelCall.output_tokens).label("output_tokens"),
            func.sum(ModelCall.latency_ms).label("latency_ms"),
        )
        .where(ModelCall.conversation_id == conversation_id)
        .group_by(ModelCall.model)
        # Byte order, as Python sorts strings, whatever the database's locale is.
        .order_by(ModelCall.model.collate("C"))
    )
    return [
        ModelUsageOut.model_validate(row, from_attributes=True) for row in session.execute(query)
    ]


def _token_sum(column: InstrumentedAttribute[int | None]) -> ColumnElement[int]:
    # Every group has at least one row, so only the NULLs inside it need replacing.
    return func.sum(func.coalesce(column, 0))


def _entry(message: Message, tool_names: dict[str, str]) -> TranscriptEntry:
    item = message.item
    fields: dict[str, Any]
    if message.kind == "tool_call":
        fields = {
            "tool_name": item.get("name"),
            "call_id": item.get("call_id"),
            "arguments": item.get("arguments"),
        }
    elif message.kind == "tool_result":
        # The result item carries only the call id; the name comes from its call.
        call_id = item.get("call_id")
        fields = {
            "tool_name": tool_names.get(call_id or ""),
            "call_id": call_id,
            "output": item.get("output"),
        }
    else:
        fields = {"text": _message_text(item)}
    common = {"id": message.id, "kind": message.kind, "created_at": message.created_at}
    return TranscriptEntry.model_validate({**common, **fields})


def _message_text(item: dict[str, Any]) -> str:
    """Text of a message item: a plain string from us, or content parts from the model."""
    content = item.get("content", "")
    if isinstance(content, str):
        return content
    parts = [part.get("text") or part.get("refusal") or "" for part in content]
    return "".join(parts)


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

    def add_model_call(self, record: ModelCallRecord) -> None:
        with self._sessions.begin() as session:
            session.add(
                ModelCall(
                    conversation_id=self._conversation_id,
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
