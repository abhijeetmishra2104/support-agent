"""Memory: the `memories` table, the end of a conversation, and two new model call purposes.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-13

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import VECTOR
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TIMESTAMPTZ = sa.DateTime(timezone=True)
# Fixed here rather than imported, so this migration keeps creating the same table even if
# the memory code later changes its dimension (that change needs a migration of its own).
EMBEDDING_DIMENSIONS = 768
OLD_PURPOSES = "'turn', 'handoff'"
NEW_PURPOSES = f"{OLD_PURPOSES}, 'memory', 'embedding'"
# Every full CHECK name below is wrapped in op.f() so the naming convention, which would add
# "ck_<table>_" again, leaves it alone.
CONVERSATION_CHECKS = {
    "ck_conversations_end_reason": "end_reason IN ('requested', 'idle', 'migrated')",
    "ck_conversations_ended": "(ended_at IS NULL) = (end_reason IS NULL)",
    "ck_conversations_memory_mode": "memory_mode IN ('memories', 'full_history')",
}
CONVERSATION_COLUMNS = (
    "ended_at",
    "end_reason",
    "memory_mode",
    "context_memory_ids",
    "history_conversation_ids",
    "memory_cutoff_at",
)


def upgrade() -> None:
    # pgvector is not a trusted extension: a fresh volume gets it from the superuser init
    # script, so here it usually exists already and IF NOT EXISTS makes this a no-op.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    _add_conversation_end()
    _set_model_call_purposes(NEW_PURPOSES)
    _create_memories()


def downgrade() -> None:
    op.drop_table("memories")
    # The old check would refuse these rows; they only record memory work anyway.
    op.execute("DELETE FROM model_calls WHERE purpose IN ('memory', 'embedding')")
    _set_model_call_purposes(OLD_PURPOSES)
    for name in CONVERSATION_CHECKS:
        op.drop_constraint(op.f(name), "conversations", type_="check")
    for column in CONVERSATION_COLUMNS:
        op.drop_column("conversations", column)
    # The extension stays: other objects in this database may use it, and only a superuser
    # can create it again.


def _add_conversation_end() -> None:
    op.add_column("conversations", sa.Column("ended_at", TIMESTAMPTZ, nullable=True))
    op.add_column("conversations", sa.Column("end_reason", sa.String(16), nullable=True))
    op.add_column(
        "conversations",
        sa.Column("memory_mode", sa.String(16), server_default="memories", nullable=False),
    )
    # NULL means the memory block has not been chosen yet; [] means it was, and was empty.
    op.add_column(
        "conversations",
        sa.Column("context_memory_ids", postgresql.ARRAY(sa.Integer()), nullable=True),
    )
    op.add_column(
        "conversations",
        sa.Column(
            "history_conversation_ids",
            postgresql.ARRAY(sa.Integer()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
    )
    # Set when the customer's memories are forgotten while the conversation is open: only
    # what was said after it is read when memories are extracted at the end.
    op.add_column("conversations", sa.Column("memory_cutoff_at", TIMESTAMPTZ, nullable=True))
    # Conversations from before this feature count as ended, so the idle sweep does not
    # extract memories from every old conversation the first time it runs.
    op.execute("UPDATE conversations SET ended_at = now(), end_reason = 'migrated'")
    for name, condition in CONVERSATION_CHECKS.items():
        op.create_check_constraint(op.f(name), "conversations", condition)


def _set_model_call_purposes(purposes: str) -> None:
    op.drop_constraint(op.f("ck_model_calls_purpose"), "model_calls", type_="check")
    op.create_check_constraint(
        op.f("ck_model_calls_purpose"), "model_calls", f"purpose IN ({purposes})"
    )


def _create_memories() -> None:
    op.create_table(
        "memories",
        sa.Column("id", sa.Integer(), nullable=False),
        # The customer lives in the store database, so there is no foreign key.
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("type", sa.String(16), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("embedding", VECTOR(EMBEDDING_DIMENSIONS), nullable=False),
        sa.Column("source_conversation_id", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(16), server_default="active", nullable=False),
        sa.Column("superseded_by", sa.Integer(), nullable=True),
        sa.Column("created_at", TIMESTAMPTZ, server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("customer_id > 0", name=op.f("ck_memories_customer_id_positive")),
        sa.CheckConstraint(
            "type IN ('preference', 'issue', 'resolution', 'promise')",
            name=op.f("ck_memories_type"),
        ),
        sa.CheckConstraint("status IN ('active', 'superseded')", name=op.f("ck_memories_status")),
        sa.CheckConstraint(
            "char_length(text) BETWEEN 1 AND 300", name=op.f("ck_memories_text_length")
        ),
        sa.CheckConstraint(
            "status = 'superseded' OR superseded_by IS NULL",
            name=op.f("ck_memories_active_not_replaced"),
        ),
        # A memory outlives the conversation it came from, and the memory that replaced it.
        sa.ForeignKeyConstraint(
            ["source_conversation_id"],
            ["conversations.id"],
            name="fk_memories_source_conversation_id_conversations",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["superseded_by"],
            ["memories.id"],
            name="fk_memories_superseded_by_memories",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_memories"),
    )
    op.create_index("ix_memories_customer_id_status", "memories", ["customer_id", "status"])
    op.create_index(
        "ix_memories_embedding",
        "memories",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
