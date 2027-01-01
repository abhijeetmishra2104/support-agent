"""Refunds. Money is integer cents in USD throughout the store."""

from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.models.base import Base

REFUND_APPROVERS = ("agent", "human")
# Named here because refund creation recognises a reused key by this constraint alone.
IDEMPOTENCY_KEY_CONSTRAINT = "uq_refunds_idempotency_key"


class Refund(Base):
    __tablename__ = "refunds"
    __table_args__ = (
        CheckConstraint("amount_cents > 0", name="amount_positive"),
        CheckConstraint(f"approved_by IN {REFUND_APPROVERS}", name="approved_by"),
        UniqueConstraint("idempotency_key", name=IDEMPOTENCY_KEY_CONSTRAINT),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id"), index=True)
    amount_cents: Mapped[int]
    reason: Mapped[str] = mapped_column(String(500))
    approved_by: Mapped[str] = mapped_column(String(8))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # The caller's key for the request that made this refund. NULL for refunds made without
    # one (human or loaded ones); Postgres lets any number of NULLs past a UNIQUE constraint.
    idempotency_key: Mapped[str | None] = mapped_column(String(64))
