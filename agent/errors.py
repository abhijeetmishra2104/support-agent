"""Turn every agent API failure into `{"code", "message"}`.

The same shape and rules as the store's handlers, copied because the agent must not import
the backend: messages never echo request values, and internals go to the log only.
"""

import logging
from collections.abc import Sequence
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from agent.auth import NOT_SIGNED_IN_MESSAGE, NotSignedIn
from agent.conversations import ConversationEnded, ConversationNotFound
from agent.memory import MemoryUnavailable
from agent.ratelimit import RATE_LIMITED_MESSAGE, RateLimited
from agent.service import (
    CustomerNotFound,
    EvalModeDisabled,
    InvalidCredentials,
    MemoryNotFound,
    TicketClosed,
    TicketFull,
    TicketNotFound,
)
from agent.spending import PAUSED_MESSAGE, DemoPaused
from agent.tools.store_client import StoreUnavailable
from agent.usage import RefusalCounters, RefusalKind

logger = logging.getLogger(__name__)

INTERNAL_ERROR_MESSAGE = "The agent had an internal error."
MAX_REPORTED_VALIDATION_ERRORS = 10
MAX_LOCATION_PART_LENGTH = 80
UNREADABLE_BODY_MESSAGE = "The request body could not be read. Send one JSON object."

# Service exceptions and the response each becomes. Ids are not quoted: the caller knows
# which one it sent.
_SERVICE_ERRORS: dict[type[Exception], tuple[int, str, str]] = {
    ConversationNotFound: (404, "conversation_not_found", "No conversation with that id."),
    # Also for another customer's path, so the answer does not reveal that it exists.
    CustomerNotFound: (404, "customer_not_found", "No customer with that id in the store."),
    # No session cookie, or one that is tampered with, expired or of the other role.
    NotSignedIn: (401, "not_signed_in", NOT_SIGNED_IN_MESSAGE),
    # One answer for a wrong email, a wrong password and an account without a password,
    # so it never tells which emails have accounts.
    InvalidCredentials: (401, "invalid_credentials", "The email or password is not right."),
    ConversationEnded: (
        409,
        "conversation_ended",
        "This conversation has ended. Start a new one to continue.",
    ),
    # Also for another customer's memory, so the answer does not reveal that it exists.
    MemoryNotFound: (404, "memory_not_found", "No memory with that id for this customer."),
    MemoryUnavailable: (
        503,
        "memory_unavailable",
        "Saved memories could not be read right now. Try again in a moment.",
    ),
    # The same code as a malformed body: on this deployment the mode is not a valid value.
    EvalModeDisabled: (
        422,
        "invalid_input",
        "memory_mode: this mode is not available on this server; use memories.",
    ),
    TicketNotFound: (404, "ticket_not_found", "No ticket with that id."),
    TicketClosed: (409, "ticket_closed", "This ticket is closed, so it takes no more replies."),
    # A fixed message: the refused reply's text is never echoed.
    TicketFull: (
        409,
        "reply_limit",
        "This ticket has as many replies as it can hold, so it takes no more. Close it to "
        "hand the conversation back to the agent.",
    ),
    StoreUnavailable: (
        503,
        "store_unavailable",
        "The store could not be reached. Try again in a moment.",
    ),
}


def error_response(
    status_code: int, code: str, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code, content={"code": code, "message": message}, headers=headers
    )


def _retry_after(seconds: int) -> dict[str, str]:
    return {"Retry-After": str(seconds)}


def _describe(error: Any) -> str:
    """One "<location>: <reason>" line. Pydantic's `msg` never contains the input."""
    loc = [str(part)[:MAX_LOCATION_PART_LENGTH] for part in error.get("loc", ())]
    if error.get("type") == "extra_forbidden":
        # The last part of the location is the unexpected key itself: caller text, possibly
        # an instruction aimed at the agent, so it is never echoed.
        return f"{'.'.join(loc[:-1])}: unexpected field; only the documented fields are allowed"
    return f"{'.'.join(loc)}: {error.get('msg', 'invalid value')}"


def validation_message(errors: Sequence[Any]) -> str:
    parts = [_describe(error) for error in errors[:MAX_REPORTED_VALIDATION_ERRORS]]
    hidden = len(errors) - len(parts)
    if hidden > 0:
        parts.append(f"and {hidden} more errors")
    return "; ".join(parts) or "The request is not valid."


# Starlette types every handler as taking `Exception`; each one narrows to the class it
# was registered for and re-raises anything else.
async def _service_error(_: Request, exc: Exception) -> JSONResponse:
    for error_type, (status_code, code, message) in _SERVICE_ERRORS.items():
        if isinstance(exc, error_type):
            return error_response(status_code, code, message)
    raise exc


def _count_refusal(request: Request, kind: RefusalKind) -> None:
    # getattr: an app built without the counters (a test's bare app) still answers.
    counters: RefusalCounters | None = getattr(request.app.state, "refusals", None)
    if counters is not None:
        counters.count(kind)


async def _demo_paused(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, DemoPaused):
        raise exc
    _count_refusal(request, "spending_limit")
    # Plain JSON even when a stream was asked for: it is raised before the stream starts.
    return error_response(503, "demo_paused", PAUSED_MESSAGE, _retry_after(exc.retry_after_seconds))


async def _rate_limited(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, RateLimited):
        raise exc
    _count_refusal(request, "rate_limit")
    return error_response(
        429, "rate_limited", RATE_LIMITED_MESSAGE, _retry_after(exc.retry_after_seconds)
    )


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, RequestValidationError):
        raise exc
    return error_response(422, "invalid_input", validation_message(exc.errors()))


async def _http_error(_: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, StarletteHTTPException):
        raise exc
    if exc.status_code == 404:
        return error_response(404, "not_found", "No route matches this path.")
    if exc.status_code == 405:
        return error_response(405, "method_not_allowed", "This method is not allowed here.")
    if exc.status_code == 400:
        # FastAPI raises 400 only when the JSON decoder itself fails: invalid input.
        return error_response(422, "invalid_input", UNREADABLE_BODY_MESSAGE)
    return error_response(exc.status_code, "http_error", str(exc.detail))


async def _unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    # The route template, like the request log: the path itself holds ids.
    route = getattr(request.scope.get("route"), "path", None)
    logger.error("Unhandled error on %s %s", request.method, route, exc_info=exc)
    return error_response(500, "internal_error", INTERNAL_ERROR_MESSAGE)


def register_error_handlers(app: FastAPI) -> None:
    for error_type in _SERVICE_ERRORS:
        app.add_exception_handler(error_type, _service_error)
    app.add_exception_handler(DemoPaused, _demo_paused)
    app.add_exception_handler(RateLimited, _rate_limited)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(Exception, _unhandled_error)
