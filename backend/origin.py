"""A refusal of writes sent by another site's page.

Plain ASGI rather than BaseHTTPMiddleware, like the store's other middleware: it only reads
the request line and headers, and answers before any route or the database is touched.
The agent has its own copy with the same rule: it may not import the backend.
"""

from starlette.types import ASGIApp, Receive, Scope, Send

from backend.errors import error_response

ORIGIN_NOT_ALLOWED_MESSAGE = "Requests from this page are not allowed."
# Methods that only read. Every other method is a write and gets the origin check, so a
# method a future route adds is covered without a change here.
READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class OriginCheck:
    """Answer 403 to a write whose Origin header is anything but exactly `web_origin`.

    CORS only stops another site's page from reading a response: a form-style POST, which
    the browser does not preflight, still reaches the route and acts (a refund, a ticket
    closed). Browsers send Origin on every cross-site write, so refusing a foreign one (the
    literal "null" of a sandboxed page or a file included) closes that gap. A request
    without Origin comes from no browser page (the agent, the eval runner, curl) and
    passes. With `web_origin` None no page may write at all. The refusal comes before
    routing, so a method the path does not have is still a 403, not a 405, and the Origin
    is never echoed.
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
