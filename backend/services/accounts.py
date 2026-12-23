"""Credential checks for customers and staff.

A wrong email, a wrong password and an account without a password all raise the same
error after exactly one Argon2 verify (see backend.passwords), so neither the response nor
the time taken says which part was wrong.
"""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.errors import Unauthorized
from backend.models import Customer, Staff
from backend.passwords import verify_password
from backend.schemas.auth import AccountRole

INVALID_CREDENTIALS_CODE = "invalid_credentials"
INVALID_CREDENTIALS_MESSAGE = "The email or password is not right."


@dataclass(frozen=True)
class VerifiedAccount:
    id: int
    name: str
    role: AccountRole


def invalid_credentials() -> Unauthorized:
    return Unauthorized(INVALID_CREDENTIALS_CODE, INVALID_CREDENTIALS_MESSAGE)


def verify_customer(session: Session, email: str, password: str) -> VerifiedAccount:
    # Columns only: loading the Customer would also load its address book.
    row = session.execute(
        select(Customer.id, Customer.name, Customer.password_hash).where(Customer.email == email)
    ).one_or_none()
    return _checked(row, password, "customer")


def verify_staff(session: Session, email: str, password: str) -> VerifiedAccount:
    row = session.execute(
        select(Staff.id, Staff.name, Staff.password_hash).where(Staff.email == email)
    ).one_or_none()
    return _checked(row, password, "staff")


def _checked(
    row: tuple[int, str, str | None] | None, password: str, role: AccountRole
) -> VerifiedAccount:
    # The verify runs first, whether or not a row was found (with no hash it checks a dummy
    # and fails), so an unknown email costs the same as a wrong password.
    matched = verify_password(row[2] if row is not None else None, password)
    if row is None or not matched:
        raise invalid_credentials()
    return VerifiedAccount(id=row[0], name=row[1], role=role)
