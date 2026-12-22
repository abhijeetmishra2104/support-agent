"""Memory mode "off": the eval-only mode with memory switched off (feature 11).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-23

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# The full name, wrapped in op.f() so the naming convention does not add "ck_<table>_" again.
CHECK_NAME = "ck_conversations_memory_mode"
OLD_MODES = "'memories', 'full_history'"
NEW_MODES = f"{OLD_MODES}, 'off'"


def upgrade() -> None:
    _set_memory_modes(NEW_MODES)


def downgrade() -> None:
    # The old check would refuse these rows. Full history is the nearest older mode: like
    # "off", it neither reads nor writes saved memories, and these conversations replay none.
    op.execute("UPDATE conversations SET memory_mode = 'full_history' WHERE memory_mode = 'off'")
    _set_memory_modes(OLD_MODES)


def _set_memory_modes(modes: str) -> None:
    op.drop_constraint(op.f(CHECK_NAME), "conversations", type_="check")
    op.create_check_constraint(op.f(CHECK_NAME), "conversations", f"memory_mode IN ({modes})")
