"""Tables in the agent database: conversations, their messages, every model call, and the
store tickets each conversation opened.

Customer and ticket ids point at the store, which lives in another database and is reached
only over HTTP, so `customer_id` and `ticket_id` are plain integers with no foreign key.

The `memories` table shares this `Base` but its model lives in `agent/memory/models.py`.
"""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    String,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# The same convention as the store's models, so the hand-written migration and these
# models agree on every constraint name. A migration that spells out a full CHECK name must
# wrap it in op.f() or the "ck_<table>_" prefix is added twice.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

# Kinds of stored history item. "reasoning" and "other" are model output items that are
# replayed to the model but never shown in a transcript. "handoff" is the reverse: a record
# our code writes when the conversation is escalated, shown but never sent to the model.
MESSAGE_KINDS = (
    "user",
    "assistant",
    "tool_call",
    "tool_result",
    "reasoning",
    "other",
    "handoff",
)
MODEL_CALL_STATUSES = ("ok", "error")
# What a model call was for: a step of the agent loop, the summary written on handoff,
# memory extraction and its add-update-skip decisions, or embedding memory text.
MODEL_CALL_PURPOSES = ("turn", "handoff", "memory", "embedding")
# Why a conversation ended. "migrated" marks conversations that existed before endings did.
CONVERSATION_END_REASONS = ("requested", "idle", "migrated")
# What a conversation gets from the past: saved memories, the full earlier transcripts (the
# eval comparison), or nothing at all (memory off, the eval ablation).
MEMORY_MODES = ("memories", "full_history", "off")


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Conversation(Base):
    """A conversation is open until `ended_at` is set; it ends once and is never reopened."""

    __tablename__ = "conversations"
    __table_args__ = (
        CheckConstraint("customer_id > 0", name="customer_id_positive"),
        CheckConstraint(f"end_reason IN {CONVERSATION_END_REASONS}", name="end_reason"),
        # Ended exactly when there is a reason, so neither can be set without the other.
        CheckConstraint("(ended_at IS NULL) = (end_reason IS NULL)", name="ended"),
        CheckConstraint(f"memory_mode IN {MEMORY_MODES}", name="memory_mode"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(index=True)
    # Timestamps come from Postgres so every row shares one clock.
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    end_reason: Mapped[str | None] = mapped_column(String(16))
    memory_mode: Mapped[str] = mapped_column(String(16), server_default="memories")
    # The memories chosen for the context block on the first message. NULL means not chosen
    # yet; an empty list means chosen, and there were none.
    context_memory_ids: Mapped[list[int] | None] = mapped_column(ARRAY(Integer))
    # In full_history mode, the earlier conversations whose transcripts are replayed.
    history_conversation_ids: Mapped[list[int]] = mapped_column(
        ARRAY(Integer), server_default=text("'{}'")
    )
    # When the customer's memories were last forgotten while this conversation was open.
    # Extraction reads only what was said after it, so a forgotten fact still in the
    # transcript is not saved again when the conversation ends.
    memory_cutoff_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Message(Base):
    """One item of conversation history, stored as the raw Responses API input item.

    The id gives the replay order: reasoning items must go back to the model in the order
    they came out, next to the tool calls they led to.
    """

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint(f"kind IN {MESSAGE_KINDS}", name="kind"),
        # Serves "this conversation's history, in order".
        Index("ix_messages_conversation_id_id", "conversation_id", "id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(16))
    item: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ModelCall(Base):
    """One attempt at a model call, successful or not: the source for cost and latency reports.

    Tokens are null when the call failed or the API reported no usage. Only the error's class
    name is kept, never its message, which can quote request content.
    """

    __tablename__ = "model_calls"
    __table_args__ = (
        CheckConstraint("attempt > 0", name="attempt_positive"),
        CheckConstraint(f"status IN {MODEL_CALL_STATUSES}", name="status"),
        CheckConstraint("input_tokens >= 0", name="input_tokens_not_negative"),
        CheckConstraint("output_tokens >= 0", name="output_tokens_not_negative"),
        CheckConstraint("cached_input_tokens >= 0", name="cached_input_tokens_not_negative"),
        CheckConstraint("latency_ms >= 0", name="latency_ms_not_negative"),
        CheckConstraint(f"purpose IN {MODEL_CALL_PURPOSES}", name="purpose"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    model: Mapped[str] = mapped_column(String(100))
    attempt: Mapped[int] = mapped_column(SmallInteger)
    status: Mapped[str] = mapped_column(String(8))
    error_type: Mapped[str | None] = mapped_column(String(100))
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    cached_input_tokens: Mapped[int | None]
    latency_ms: Mapped[int]
    tools_requested: Mapped[list[str]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    request_id: Mapped[str | None] = mapped_column(String(200))
    purpose: Mapped[str] = mapped_column(String(16), server_default="turn")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ConversationTicket(Base):
    """A store ticket opened for a conversation.

    The conversation is escalated exactly while it has a row with no `closed_at`: that is
    the one place the state is kept, and the partial unique index allows only one such row.
    """

    __tablename__ = "conversation_tickets"
    __table_args__ = (
        Index(
            "uq_conversation_tickets_one_open",
            "conversation_id",
            unique=True,
            postgresql_where=text("closed_at IS NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    ticket_id: Mapped[int] = mapped_column(unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
