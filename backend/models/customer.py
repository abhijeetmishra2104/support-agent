"""Customers and their address book."""

from datetime import datetime

from sqlalchemy import CHAR, CheckConstraint, DateTime, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base

# Only an Argon2id PHC string fits the hash columns, so a bug that wrote a plain password
# (or a weaker hash) fails in the database instead of being stored. LIKE is safe here:
# "$" is not special to it, and the pattern is a fixed constant.
ARGON2ID_HASH = "password_hash LIKE '$argon2id$%'"
# Long enough for any Argon2id PHC string the store's parameters produce (about 100 chars).
PASSWORD_HASH_LENGTH = 255


class Customer(Base):
    __tablename__ = "customers"
    __table_args__ = (
        CheckConstraint(f"password_hash IS NULL OR {ARGON2ID_HASH}", name="password_hash_argon2id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    email: Mapped[str] = mapped_column(String(320), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # NULL means the customer cannot sign in: only the demo customers and eval fixture
    # customers get a password. Never returned by any route.
    password_hash: Mapped[str | None] = mapped_column(String(PASSWORD_HASH_LENGTH))

    addresses: Mapped[list["Address"]] = relationship(lazy="selectin", order_by="Address.id")


class Address(Base):
    """An address-book entry. Orders copy the address they ship to; see `Order`."""

    __tablename__ = "addresses"

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    line1: Mapped[str] = mapped_column(String(200))
    line2: Mapped[str | None] = mapped_column(String(200))
    city: Mapped[str] = mapped_column(String(100))
    region: Mapped[str] = mapped_column(String(100))
    postal_code: Mapped[str] = mapped_column(String(20))
    country: Mapped[str] = mapped_column(CHAR(2))
