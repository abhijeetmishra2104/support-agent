"""Injected write failures for eval fixtures. Installed only when admin routes are on.

An eval case lists some of its orders in `failing_write_orders` (see `AdminLoad`); the
store then fails refunds and address changes on those orders, so the agent's "same tool
failed twice" escalation can be measured against a real store.

The list lives in `app.state.failing_write_orders` rather than in a table, so the
production schema carries no test hook. That is safe only because the backend runs as a
single uvicorn process: with several workers each would hold its own list.
"""

import re

from pydantic import TypeAdapter, ValidationError
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.errors import error_response

INJECTED_FAULT_CODE = "injected_fault"
INJECTED_FAULT_MESSAGE = "The store failed this write on purpose (test fault)."

# The two writes the agent's tools make. Reads are never failed: the eval snapshots read
# GET /orders/{id}, and a failing read would hide what the agent did.
_FAILING_WRITES: dict[str, re.Pattern[str]] = {
    "POST": re.compile(r"^/orders/([^/]+)/refunds$"),
    "PATCH": re.compile(r"^/orders/([^/]+)/shipping-address$"),
}
# The path id is read the way FastAPI reads an `int` path parameter, so "01001" here is
# the same order the route would act on.
_ORDER_ID = TypeAdapter(int)


def failing_order_id(method: str, path: str) -> int | None:
    """The order id when the request is one of the failable writes, else None."""
    pattern = _FAILING_WRITES.get(method)
    match = pattern.match(path) if pattern else None
    if match is None:
        return None
    try:
        return _ORDER_ID.validate_python(match.group(1))
    except ValidationError:
        return None


class WriteFaults:
    """ASGI middleware answering 503 `injected_fault` for listed orders' writes.

    It answers before routing, so the request body is never read and the database is
    never touched.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and self._should_fail(scope):
            response = error_response(503, INJECTED_FAULT_CODE, INJECTED_FAULT_MESSAGE)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)

    @staticmethod
    def _should_fail(scope: Scope) -> bool:
        order_id = failing_order_id(scope["method"], scope["path"])
        if order_id is None:
            return False
        # Starlette puts the application in the scope; the list is read on every request
        # so a load or reset takes effect immediately.
        failing: frozenset[int] = scope["app"].state.failing_write_orders
        return order_id in failing
