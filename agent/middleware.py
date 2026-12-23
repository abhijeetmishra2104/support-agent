"""Guards that run before any route: a cap on request body size, and a refusal of writes
sent by another site's page. Around them all, one structured log line per request.

Written as plain ASGI rather than with BaseHTTPMiddleware: the body cap has to see the body
as it arrives, which BaseHTTPMiddleware hides, and none may get in the way of streamed
replies.
"""

import json
import logging
import time

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agent.errors import error_response

# Its own logger name, so a log collector can pick the request lines out of the rest.
access_logger = logging.getLogger("agent.access")

MAX_BODY_BYTES = 64 * 1024
PAYLOAD_TOO_LARGE_MESSAGE = "The request body is too large."
ORIGIN_NOT_ALLOWED_MESSAGE = "Requests from this page are not allowed."
# Methods that only read. Every other method is a write and gets the origin check, so a
# method a future route adds is covered without a change here.
READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class BodySizeLimit:
    """Answer 413 to any body over `max_bytes`, declared or not.

    A chunked request has no Content-Length, so the bytes are counted as they arrive. The
    body is read before the app runs; at 64 KiB, holding it in memory costs nothing.
    """

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        too_large = self._declared_too_large(scope)
        messages = None if too_large else await self._read_body(receive)
        if messages is None:
            response = error_response(413, "payload_too_large", PAYLOAD_TOO_LARGE_MESSAGE)
            await response(scope, receive, send)
            return
        await self.app(scope, _replay(messages, receive), send)

    def _declared_too_large(self, scope: Scope) -> bool:
        # A malformed Content-Length is left to the server; counting still applies.
        for name, value in scope["headers"]:
            if name == b"content-length":
                return value.isdigit() and int(value) > self.max_bytes
        return False

    async def _read_body(self, receive: Receive) -> list[Message] | None:
        """The body's messages, or None once it passes the limit."""
        messages: list[Message] = []
        size = 0
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] != "http.request":
                return messages  # the client went away; the app sees the disconnect
            size += len(message.get("body", b""))
            if size > self.max_bytes:
                return None
            if not message.get("more_body", False):
                return messages


def _replay(messages: list[Message], receive: Receive) -> Receive:
    """Hand the app the messages already read, then the real channel, so a streamed reply
    still hears about a disconnect."""
    pending = list(messages)

    async def replayed() -> Message:
        if pending:
            return pending.pop(0)
        return await receive()

    return replayed


class OriginCheck:
    """Answer 403 to a write whose Origin header is anything but exactly `web_origin`.

    CORS only stops another site's page from reading a response: a form-style POST, which
    the browser does not preflight, still reaches the route and acts. Browsers send Origin
    on every cross-site write, so refusing a foreign one (the literal "null" of a sandboxed
    page or a file included) closes that gap. A request without Origin comes from no
    browser page (curl, the eval runner, another service) and passes. With `web_origin`
    None no page may write at all. The refusal comes before routing, so a method the path
    does not have is still a 403, not a 405, and the Origin is never echoed.
    """

    def __init__(self, app: ASGIApp, web_origin: str | None) -> None:
        self.app = app
        self.web_origin = web_origin

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and self._refused(scope):
            response = error_response(403, "origin_not_allowed", ORIGIN_NOT_ALLOWED_MESSAGE)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)

    def _refused(self, scope: Scope) -> bool:
        if scope["method"] in READ_METHODS:
            return False
        origins = [value.decode("latin-1") for name, value in scope["headers"] if name == b"origin"]
        # Every Origin header must match, so a second one cannot slip a foreign page past.
        return any(origin != self.web_origin for origin in origins)


class RequestLog:
    """Write one INFO line on `agent.access` per HTTP request, once the app has returned.

    The line is JSON with exactly five fields: the method, the route template the router
    matched (null when none did), the status, the whole milliseconds the request took and
    the connection's address. The template, not the path, so ids and anything a client types
    into a path stay out of the log; the query string, headers (cookies, tokens) and bodies
    are never read. The address is the connection's own: X-Forwarded-For is written by the
    client. Written after the app returns, so a streamed reply is timed to its last byte.
    It is the outermost middleware, so requests the guards refuse are logged too.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status: int | None = None

        async def send_and_note_status(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start" and status is None:
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_and_note_status)
        except Exception:
            # The request failed, whatever was sent first (a stream may have started with
            # 200). The error itself is the error handler's to log, never this line's. A
            # cancellation (the server shutting down) is not a failure and keeps its status.
            status = 500
            raise
        finally:
            access_logger.info(json.dumps(_line(scope, status, started)))


def _line(scope: Scope, status: int | None, started: float) -> dict[str, object]:
    # The router writes the matched route into this same scope dict; it is read only now,
    # after the app ran.
    route = scope.get("route")
    client = scope.get("client")
    return {
        "method": scope["method"],
        "route": getattr(route, "path", None),
        "status": status,
        "duration_ms": round((time.perf_counter() - started) * 1000),
        "client": client[0] if client else None,
    }
