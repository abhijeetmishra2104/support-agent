"""Guards that run before any route: a cap on request body size, and a refusal of writes
sent by another site's page.

Written as plain ASGI rather than with BaseHTTPMiddleware: the body cap has to see the body
as it arrives, which BaseHTTPMiddleware hides, and neither may get in the way of streamed
replies.
"""

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agent.errors import error_response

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
