"""Agent schema: conversations, their messages, and one row per model call attempt.

Revision ID: 0001
Revises:
Create Date: 2026-12-11

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TIMESTAMPTZ = sa.DateTime(timezone=True)

# op.create_table applies the models' naming convention, whose CHECK pattern is
# "ck_<table>_<name>". The full CHECK names below are wrapped in op.f() to mark them as
# already final, so the convention is not applied a second time.


def upgrade() -> None:
    _create_conversations()
    _create_messages()
    _create_model_calls()


def downgrade() -> None:
    # Children first, so no foreign key points at a dropped table.
    op.drop_table("model_calls")
    op.drop_table("messages")
    op.drop_table("conversations")


def _create_conversations() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.Integer(), nullable=False),
        # The customer lives in the store database, so there is no foreign key.
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("created_at", TIMESTAMPTZ, server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("customer_id > 0", name=op.f("ck_conversations_customer_id_positive")),
        sa.PrimaryKeyConstraint("id", name="pk_conversations"),
    )
    op.create_index("ix_conversations_customer_id", "conversations", ["customer_id"])


def _create_messages() -> None:
    op.create_table(
        "messages",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("conversation_id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("item", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", TIMESTAMPTZ, server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "kind IN ('user', 'assistant', 'tool_call', 'tool_result', 'reasoning', 'other')",
            name=op.f("ck_messages_kind"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_messages_conversation_id_conversations",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_messages"),
    )
    op.create_index("ix_messages_conversation_id_id", "messages", ["conversation_id", "id"])


def _create_model_calls() -> None:
    op.create_table(
        "model_calls",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("conversation_id", sa.Integer(), nullable=False),
        sa.Column("model", sa.String(100), nullable=False),
        sa.Column("attempt", sa.SmallInteger(), nullable=False),
        sa.Column("status", sa.String(8), nullable=False),
        sa.Column("error_type", sa.String(100), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("cached_input_tokens", sa.Integer(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column(
            "tools_requested",
            postgresql.JSONB(),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("request_id", sa.String(200), nullable=True),
        sa.Column("created_at", TIMESTAMPTZ, server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("attempt > 0", name=op.f("ck_model_calls_attempt_positive")),
        sa.CheckConstraint("status IN ('ok', 'error')", name=op.f("ck_model_calls_status")),
        sa.CheckConstraint(
            "input_tokens >= 0", name=op.f("ck_model_calls_input_tokens_not_negative")
        ),
        sa.CheckConstraint(
            "output_tokens >= 0", name=op.f("ck_model_calls_output_tokens_not_negative")
        ),
        sa.CheckConstraint(
            "cached_input_tokens >= 0",
            name=op.f("ck_model_calls_cached_input_tokens_not_negative"),
        ),
        sa.CheckConstraint("latency_ms >= 0", name=op.f("ck_model_calls_latency_ms_not_negative")),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_model_calls_conversation_id_conversations",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_model_calls"),
    )
    op.create_index("ix_model_calls_conversation_id", "model_calls", ["conversation_id"])
