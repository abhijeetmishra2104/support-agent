"""The idempotency key of a refund request.

Revision ID: 0004
Revises: 0003
Create Date: 2027-01-02

`refunds.idempotency_key` is NULL for every existing refund. The UNIQUE constraint stops one
key from making two refunds, even for two customers at the same moment, when no row lock is
shared. Downgrading keeps the refunds and loses their keys.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("refunds", sa.Column("idempotency_key", sa.String(64), nullable=True))
    op.create_unique_constraint("uq_refunds_idempotency_key", "refunds", ["idempotency_key"])


def downgrade() -> None:
    op.drop_constraint("uq_refunds_idempotency_key", "refunds", type_="unique")
    op.drop_column("refunds", "idempotency_key")
