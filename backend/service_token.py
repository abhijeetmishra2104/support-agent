"""The store answers only the agent: every route needs its service token.

Plain ASGI like the store's other middleware: it reads only the request line and headers
and answers before routing, so a refused request never has its body read or validated and
never touches the database.

It is an allow-list. Health, the API docs (outside production; production serves none) and
the admin routes (which exist only when ENABLE_ADMIN_ROUTES is on, for local use and evals)
are open; everything else, an unknown path included, needs
`Authorization: Bearer <STORE_SERVICE_TOKEN>`. So a route added later is protected without
a change here, and a caller without the token cannot tell which routes exist.
"""

import hmac
import logging

from starlette.types import ASGIApp, Receive, Scope, Send

from backend.errors import error_response

logger = logging.getLogger(__name__)

SERVICE_TOKEN_REQUIRED_CODE = "service_token_required"
SERVICE_TOKEN_REQUIRED_MESSAGE = "This route needs the store's service token."
DOC_PATHS = frozenset({"/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"})
OPEN_PATHS = frozenset({"/health"}) | DOC_PATHS
OPEN_PREFIXES = ("/admin/",)
_BEARER_PREFIX = b"bearer "


def is_open_path(path: str, *, docs_open: bool = True) -> bool:
    if path in DOC_PATHS:
        return docs_open
    return path in OPEN_PATHS or path.startswith(OPEN_PREFIXES)


class ServiceTokenCheck:
    """Answer 401 `service_token_required` unless the request carries the token.

    The token is compared with hmac.compare_digest, so the time taken does not reveal how
    much of a guess was right. A token in the query string is never read: query strings end
    up in access logs.
    """

    def __init__(self, app: ASGIApp, token: str, *, docs_open: bool = True) -> None:
        self.app = app
        self._token = token.encode()
        # False in production, where the docs are not served: their paths then need the
        # token like any unknown path, so a caller without it cannot tell they are gone.
        self._docs_open = docs_open

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or is_open_path(scope["path"], docs_open=self._docs_open)
            or self._authorised(scope)
        ):
            await self.app(scope, receive, send)
            return
        # Method and path only: never the header, which may hold a near-miss of the token.
        logger.warning("Refused %s %r: no valid service token", scope["method"], scope["path"])
        response = error_response(
            401,
            SERVICE_TOKEN_REQUIRED_CODE,
            SERVICE_TOKEN_REQUIRED_MESSAGE,
            headers={"WWW-Authenticate": "Bearer"},
        )
        await response(scope, receive, send)

    def _authorised(self, scope: Scope) -> bool:
        values = [value for name, value in scope["headers"] if name == b"authorization"]
        # Exactly one header: with two, which one a proxy or the app reads is ambiguous.
        if len(values) != 1:
            return False
        value = values[0]
        # The scheme name is case-insensitive (RFC 9110); the token is compared exactly.
        if value[: len(_BEARER_PREFIX)].lower() != _BEARER_PREFIX:
            return False
        return hmac.compare_digest(value[len(_BEARER_PREFIX) :], self._token)
