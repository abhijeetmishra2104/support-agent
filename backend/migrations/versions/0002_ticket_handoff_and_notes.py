"""Ticket handoff summary and staff notes.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11

`tickets.handoff` holds the structured summary the agent writes when it hands a
conversation to a person; existing tickets keep NULL. `ticket_notes` holds staff-only
notes, such as a second escalation in the same conversation. They are kept apart from
`ticket_replies` because replies reach the customer as a person's words.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TIMESTAMPTZ = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.add_column("tickets", sa.Column("handoff", postgresql.JSONB(), nullable=True))
    op.create_table(
        "ticket_notes",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("ticket_id", sa.Integer(), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("created_at", TIMESTAMPTZ, server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(
            ["ticket_id"], ["tickets.id"], name="fk_ticket_notes_ticket_id_tickets"
        ),
        sa.PrimaryKeyConstraint("id", name="pk_ticket_notes"),
    )
    op.create_index("ix_ticket_notes_ticket_id", "ticket_notes", ["ticket_id"])


def downgrade() -> None:
    # Notes go with the table; tickets stay, losing only their structured summary.
    op.drop_table("ticket_notes")
    op.drop_column("tickets", "handoff")
