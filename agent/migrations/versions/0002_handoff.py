"""Handoff: the store tickets each conversation opened, a "handoff" message kind recording
each escalation, and what each model call was for.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TIMESTAMPTZ = sa.DateTime(timezone=True)
OLD_KINDS = "'user', 'assistant', 'tool_call', 'tool_result', 'reasoning', 'other'"
NEW_KINDS = f"{OLD_KINDS}, 'handoff'"


def upgrade() -> None:
    _create_conversation_tickets()
    _set_message_kinds(NEW_KINDS)
    op.add_column(
        "model_calls",
        sa.Column("purpose", sa.String(16), server_default="turn", nullable=False),
    )
    # A full name, so it is wrapped in op.f() and the naming convention is not applied twice.
    op.create_check_constraint(
        op.f("ck_model_calls_purpose"), "model_calls", "purpose IN ('turn', 'handoff')"
    )


def downgrade() -> None:
    op.drop_constraint(op.f("ck_model_calls_purpose"), "model_calls", type_="check")
    op.drop_column("model_calls", "purpose")
    op.drop_table("conversation_tickets")
    # The old check would refuse the handoff rows, which only record tickets anyway.
    op.execute("DELETE FROM messages WHERE kind = 'handoff'")
    _set_message_kinds(OLD_KINDS)


def _set_message_kinds(kinds: str) -> None:
    op.drop_constraint(op.f("ck_messages_kind"), "messages", type_="check")
    op.create_check_constraint(op.f("ck_messages_kind"), "messages", f"kind IN ({kinds})")


def _create_conversation_tickets() -> None:
    op.create_table(
        "conversation_tickets",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("conversation_id", sa.Integer(), nullable=False),
        # The ticket lives in the store database, so there is no foreign key.
        sa.Column("ticket_id", sa.Integer(), nullable=False),
        sa.Column("created_at", TIMESTAMPTZ, server_default=sa.func.now(), nullable=False),
        sa.Column("closed_at", TIMESTAMPTZ, nullable=True),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_conversation_tickets_conversation_id_conversations",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_conversation_tickets"),
        sa.UniqueConstraint("ticket_id", name="uq_conversation_tickets_ticket_id"),
    )
    op.create_index(
        "ix_conversation_tickets_conversation_id", "conversation_tickets", ["conversation_id"]
    )
    # At most one open ticket per conversation, enforced by the database itself, so two
    # escalations racing each other cannot both open one.
    op.create_index(
        "uq_conversation_tickets_one_open",
        "conversation_tickets",
        ["conversation_id"],
        unique=True,
        postgresql_where=sa.text("closed_at IS NULL"),
    )
