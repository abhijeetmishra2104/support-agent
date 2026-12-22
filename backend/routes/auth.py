"""Credential checks the agent makes when a customer or a staff member signs in.

The store keeps the accounts; the agent keeps the sessions. Like every data route these
need the service token, so nobody but the agent (and its login rate limit) can use them to
guess passwords.
"""

from fastapi import APIRouter

from backend.routes import SessionDep
from backend.schemas.auth import CredentialsIn, VerifiedAccountOut
from backend.schemas.common import error_responses
from backend.services import accounts

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/customers/verify", responses=error_responses(401, 422, 503))
def verify_customer(body: CredentialsIn, session: SessionDep) -> VerifiedAccountOut:
    """The customer these credentials belong to, or 401 `invalid_credentials`: the same
    response whether the email, the password or both are wrong. 503 `busy` when too many
    passwords are being checked at once."""
    account = accounts.verify_customer(session, body.email, body.password.get_secret_value())
    return VerifiedAccountOut(id=account.id, name=account.name, role=account.role)


@router.post("/staff/verify", responses=error_responses(401, 422, 503))
def verify_staff(body: CredentialsIn, session: SessionDep) -> VerifiedAccountOut:
    """The staff member these credentials belong to, or 401 `invalid_credentials`.
    Customer credentials never pass this check. 503 `busy` as for customers."""
    account = accounts.verify_staff(session, body.email, body.password.get_secret_value())
    return VerifiedAccountOut(id=account.id, name=account.name, role=account.role)
