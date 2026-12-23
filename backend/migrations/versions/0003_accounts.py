"""Customer passwords and staff accounts.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-23

`customers.password_hash` is NULL for every existing customer, so nobody can sign in until
the seed or a fixture load sets a password. `staff` holds the console's accounts. Both hash
columns accept only an Argon2id PHC string.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TIMESTAMPTZ = sa.DateTime(timezone=True)
# Spelled out rather than imported from the models, so this migration keeps meaning what
# it meant when it was written.
ARGON2ID_HASH = "password_hash LIKE '$argon2id$%'"


def upgrade() -> None:
    op.add_column("customers", sa.Column("password_hash", sa.String(255), nullable=True))
    op.create_check_constraint(
        op.f("ck_customers_password_hash_argon2id"),
        "customers",
        f"password_hash IS NULL OR {ARGON2ID_HASH}",
    )
    op.create_table(
        "staff",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("email", sa.String(320), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("role", sa.String(20), server_default=sa.text("'staff'"), nullable=False),
        sa.Column("created_at", TIMESTAMPTZ, server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(ARGON2ID_HASH, name=op.f("ck_staff_password_hash_argon2id")),
        sa.CheckConstraint("role = 'staff'", name=op.f("ck_staff_role")),
        sa.PrimaryKeyConstraint("id", name="pk_staff"),
        sa.UniqueConstraint("email", name="uq_staff_email"),
    )


def downgrade() -> None:
    # Staff accounts go with their table; customers stay, losing only their password.
    op.drop_table("staff")
    op.drop_constraint(op.f("ck_customers_password_hash_argon2id"), "customers", type_="check")
    op.drop_column("customers", "password_hash")
