"""Store errors and the handlers that turn every failure into `{"code", "message"}`.

The agent reads these bodies, so the shape never varies and the message says what went
wrong and what is allowed. Messages never echo request values or internal details.
"""

import logging
from collections.abc import Sequence
from typing import Any, ClassVar

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

INTERNAL_ERROR_MESSAGE = "The store had an internal error."
# Long validation reports are cut so one bad fixture cannot produce a huge error body.
MAX_REPORTED_VALIDATION_ERRORS = 10
MAX_LOCATION_PART_LENGTH = 80
MAX_VALIDATION_MESSAGE_LENGTH = 2000
# Room kept for the "and N more errors" note after the budget is spent.
_MORE_NOTE_ROOM = 40
UNREADABLE_BODY_MESSAGE = (
    "The request body could not be read. Send one JSON object with the documented fields; "
    "deeply nested JSON is not accepted."
)


class StoreError(Exception):
    """A rule the store enforces itself. Subclasses fix the HTTP status."""

    status_code: ClassVar[int] = 400

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# The plan fixes these names and the agent's tools import them, so they keep no Error suffix.
class NotFound(StoreError):  # noqa: N818
    status_code = 404


class Conflict(StoreError):  # noqa: N818
    status_code = 409


class Unauthorized(StoreError):  # noqa: N818
    status_code = 401


class Unavailable(StoreError):  # noqa: N818
    """The store cannot do this right now; the same request may work a moment later."""

    status_code = 503


def error_response(
    status_code: int, code: str, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code, content={"code": code, "message": message}, headers=headers
    )


def _location(loc: Sequence[Any]) -> str:
    return ".".join(str(part)[:MAX_LOCATION_PART_LENGTH] for part in loc)


def _describe(error: Any) -> str:
    """One "<location>: <reason>" line. Pydantic's `msg` never contains the input."""
    loc = tuple(error.get("loc", ()))
    if error.get("type") == "extra_forbidden":
        # The last part of the location is the unexpected key itself, which is caller
        # text (possibly an instruction aimed at the agent), so it is never echoed.
        return f"{_location(loc[:-1])}: unexpected field; only the documented fields are allowed"
    return f"{_location(loc)}: {error.get('msg', 'invalid value')}"


def validation_message(errors: Sequence[Any]) -> str:
    """Join one line per error, within a count and a length budget."""
    parts: list[str] = []
    length = 0
    budget = MAX_VALIDATION_MESSAGE_LENGTH - _MORE_NOTE_ROOM
    for error in errors[:MAX_REPORTED_VALIDATION_ERRORS]:
        part = _describe(error)
        length += len(part) + 2
        if length > budget:
            break
        parts.append(part)
    hidden = len(errors) - len(parts)
    if hidden > 0:
        parts.append(f"and {hidden} more errors")
    return "; ".join(parts) or "The request is not valid."


# Starlette types every handler as taking `Exception`; each one narrows to the class it
# was registered for and re-raises anything else.
async def _store_error(_: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, StoreError):
        raise exc
    return error_response(exc.status_code, exc.code, exc.message)


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, RequestValidationError):
        raise exc
    return error_response(422, "invalid_input", validation_message(exc.errors()))


async def _http_error(_: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, StarletteHTTPException):
        raise exc
    headers = dict(exc.headers) if exc.headers else None
    if exc.status_code == 404:
        return error_response(404, "not_found", "No route matches this path.", headers)
    if exc.status_code == 405:
        message = "This HTTP method is not allowed on this path."
        return error_response(405, "method_not_allowed", message, headers)
    if exc.status_code == 400:
        # FastAPI's only 400 is "There was an error parsing the body", raised when the
        # JSON decoder itself fails (for example RecursionError on very deep nesting).
        # That is invalid input like any other malformed body.
        return error_response(422, "invalid_input", UNREADABLE_BODY_MESSAGE, headers)
    return error_response(exc.status_code, "http_error", str(exc.detail), headers)


async def _unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    # The traceback goes to the log only; the body stays generic so connection strings
    # and internals never reach the caller.
    logger.error("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return error_response(500, "internal_error", INTERNAL_ERROR_MESSAGE)


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(StoreError, _store_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(Exception, _unhandled_error)
