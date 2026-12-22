"""The credential checks the agent makes when someone signs in."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints

from backend.passwords import MAX_PASSWORD_LENGTH
from backend.schemas.common import NoNul, PasswordText

AccountRole = Literal["customer", "staff"]


class CredentialsIn(BaseModel):
    """An email and password to check. Errors never include the input, so a refused
    password is never repeated in a response or a log."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    # Trimmed, then matched exactly: no case folding, never as a pattern.
    email: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=320), NoNul
    ]
    # Not trimmed: a space is part of the password. The maximum bounds the Argon2 work.
    password: Annotated[
        SecretStr, Field(min_length=1, max_length=MAX_PASSWORD_LENGTH), PasswordText
    ]


class VerifiedAccountOut(BaseModel):
    """Who the credentials belong to. Never a hash or a password."""

    id: int
    name: str
    role: AccountRole
