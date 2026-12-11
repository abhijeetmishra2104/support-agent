"""Tables in the agent database: conversations, their messages, every model call, and the
store tickets each conversation opened.

Customer and ticket ids point at the store, which lives in another database and is reached
only over HTTP, so `customer_id` and `ticket_id` are plain integers with no foreign key.
"""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    MetaData,
    SmallInteger,
    String,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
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
# What a model call was for: a step of the agent loop, or the summary written on handoff.
MODEL_CALL_PURPOSES = ("turn", "handoff")


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (CheckConstraint("customer_id > 0", name="customer_id_positive"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(index=True)
    # Timestamps come from Postgres so every row shares one clock.
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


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
