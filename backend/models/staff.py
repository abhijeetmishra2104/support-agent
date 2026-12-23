"""Staff accounts: the people who answer handed-off tickets in the human console."""

from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, String, func, text
from sqlalchemy.orm import Mapped, mapped_column

from backend.models.base import Base
from backend.models.customer import ARGON2ID_HASH, PASSWORD_HASH_LENGTH

STAFF_ROLE = "staff"


class Staff(Base):
    """A separate table rather than a flag on customers: a customer row can never become a
    staff account, and the console's sign-in never searches customers."""

    __tablename__ = "staff"
    __table_args__ = (
        CheckConstraint(ARGON2ID_HASH, name="password_hash_argon2id"),
        # One role today; the column and its CHECK make a second role an explicit migration.
        CheckConstraint(f"role = '{STAFF_ROLE}'", name="role"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    email: Mapped[str] = mapped_column(String(320), unique=True)
    password_hash: Mapped[str] = mapped_column(String(PASSWORD_HASH_LENGTH))
    role: Mapped[str] = mapped_column(String(20), server_default=text(f"'{STAFF_ROLE}'"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
