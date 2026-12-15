"""The `memories` table, on the agent's `Base` so one metadata describes the whole database.

Migration 0003 creates this table by hand; the migration tests compare it with this model,
so every name here (constraints, indexes, foreign keys) is the one the migration must use.
`agent/migrations/env.py` imports this module so the table is part of `Base.metadata`.

`customer_id` points at the store, which is reached only over HTTP, so it has no foreign key.
"""

from datetime import datetime

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from agent.memory.embeddings import EMBEDDING_DIMENSIONS
from agent.memory.types import MEMORY_STATUSES, MEMORY_TYPES
from agent.models import Base

MAX_MEMORY_TEXT = 300


class MemoryRow(Base):
    """One saved fact. A superseded row is kept for audit, points at its replacement and is
    never retrieved; deleting a customer's memories removes it too."""

    __tablename__ = "memories"
    __table_args__ = (
        CheckConstraint("customer_id > 0", name="customer_id_positive"),
        CheckConstraint(f"type IN {MEMORY_TYPES}", name="type"),
        CheckConstraint(f"status IN {MEMORY_STATUSES}", name="status"),
        CheckConstraint(f"char_length(text) BETWEEN 1 AND {MAX_MEMORY_TEXT}", name="text_length"),
        # Only a superseded memory may name the memory that replaced it.
        CheckConstraint(
            "status = 'superseded' OR superseded_by IS NULL", name="active_not_replaced"
        ),
        # Every read filters by customer and, for recall, by status.
        Index("ix_memories_customer_id_status", "customer_id", "status"),
        # Approximate nearest neighbours by cosine distance, the `<=>` operator recall uses.
        Index(
            "ix_memories_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int]
    type: Mapped[str] = mapped_column(String(16))
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(VECTOR(EMBEDDING_DIMENSIONS))
    # Kept when the conversation is deleted: the fact outlives its source.
    source_conversation_id: Mapped[int | None] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL")
    )
    status: Mapped[str] = mapped_column(String(16), server_default="active")
    superseded_by: Mapped[int | None] = mapped_column(
        ForeignKey("memories.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
