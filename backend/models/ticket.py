"""Tickets the agent opens when it hands a conversation to a human, replies and notes."""

from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, String, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base

TICKET_STATUSES = ("open", "closed")


class Ticket(Base):
    __tablename__ = "tickets"
    __table_args__ = (CheckConstraint(f"status IN {TICKET_STATUSES}", name="status"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    order_id: Mapped[int | None] = mapped_column(ForeignKey("orders.id"))
    status: Mapped[str] = mapped_column(String(8), index=True)
    reason: Mapped[str] = mapped_column(String(200))
    summary: Mapped[str] = mapped_column(Text)
    transcript: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, server_default=text("'[]'::jsonb")
    )
    # The structured handoff summary. none_as_null stores a missing summary as SQL NULL
    # rather than the JSON value null, so "no summary" has one representation.
    handoff: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    # Write timestamps come from Postgres so every row shares one clock.
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    replies: Mapped[list["TicketReply"]] = relationship(
        lazy="selectin", order_by="(TicketReply.created_at, TicketReply.id)"
    )
    notes: Mapped[list["TicketNote"]] = relationship(
        lazy="selectin", order_by="(TicketNote.created_at, TicketNote.id)"
    )


class TicketReply(Base):
    __tablename__ = "ticket_replies"

    id: Mapped[int] = mapped_column(primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), index=True)
    body: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class TicketNote(Base):
    """A staff-only note. Never shown to the customer, unlike a reply."""

    __tablename__ = "ticket_notes"

    id: Mapped[int] = mapped_column(primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), index=True)
    body: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
