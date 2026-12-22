"""Shared schema building blocks: base configs, bounded IDs, addresses and the error body."""

from typing import Annotated, Any

from fastapi import Path
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, SecretStr, StrictInt

# Postgres INTEGER upper bound. IDs above it would fail inside the database as a 500,
# so they are rejected as 422 before any query runs.
MAX_DB_INT = 2_147_483_647

DbId = Annotated[int, Path(ge=1, le=MAX_DB_INT)]
# Body IDs are strict: the agent's tool arguments come from a model, and "7" or true
# should not quietly become an integer.
BodyId = Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]


def reject_nul(value: str) -> str:
    """Postgres text columns cannot hold NUL, so it would otherwise fail as a 500."""
    if "\x00" in value:
        raise ValueError("must not contain the NUL character (\\u0000)")
    return value


# Every free-text input field carries this marker, request bodies and fixtures alike.
NoNul = AfterValidator(reject_nul)


def check_password_text(value: SecretStr) -> SecretStr:
    """Refuse what Argon2 cannot hash: NUL (refused like every other text field) and a lone
    UTF-16 surrogate, which has no UTF-8 form and would fail as a 500 while hashing."""
    text = value.get_secret_value()
    reject_nul(text)
    try:
        text.encode()
    except UnicodeEncodeError:
        raise ValueError("must be valid Unicode text") from None
    return value


# Every password input (fixtures, credential checks) carries this marker.
PasswordText = AfterValidator(check_password_text)

Line = Annotated[str, Field(min_length=1, max_length=200), NoNul]
OptionalLine = Annotated[str, Field(max_length=200), NoNul] | None
Locality = Annotated[str, Field(min_length=1, max_length=100), NoNul]
PostalCode = Annotated[str, Field(min_length=1, max_length=20), NoNul]
CountryCode = Annotated[str, Field(pattern=r"^[A-Z]{2}$", description="ISO 3166-1 alpha-2")]


class InputModel(BaseModel):
    """Request bodies: unknown fields are errors and surrounding whitespace is dropped."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class OutputModel(BaseModel):
    """Response bodies, built from ORM objects."""

    model_config = ConfigDict(from_attributes=True)


class ErrorBody(BaseModel):
    """The body of every non-2xx response."""

    code: str = Field(description="Machine-readable error code, e.g. refund_exceeds_remaining.")
    message: str = Field(description="What went wrong and what is allowed, in plain English.")


class AddressIn(InputModel):
    line1: Line
    line2: OptionalLine = None
    city: Locality
    region: Locality
    postal_code: PostalCode
    country: CountryCode


class AddressOut(OutputModel):
    line1: str
    line2: str | None
    city: str
    region: str
    postal_code: str
    country: str


_ERROR_DESCRIPTIONS: dict[int, str] = {
    401: "The store's service token is missing or wrong, or the credentials are not right.",
    404: "The resource does not exist.",
    409: "The request breaks one of the store's rules.",
    422: "The request is not valid.",
    503: "The store is too busy to do this now; the same request may work a moment later.",
}


def error_responses(*status_codes: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI entries so documented errors match the `{"code", "message"}` bodies sent."""
    return {
        code: {"model": ErrorBody, "description": _ERROR_DESCRIPTIONS[code]}
        for code in status_codes
    }
