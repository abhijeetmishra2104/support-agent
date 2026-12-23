"""Dependencies shared by the agent API's routes: the service, the rate limits and who is
signed in, and the helper that documents their error responses.

Kept apart from the routes so the conversation, sign-in and console routers, each in its own
module, use the same ones. A route lists its rate limit in `dependencies=`, which FastAPI
runs before parameter dependencies, so an attempt counts even when the session check then
refuses it.
"""

from collections.abc import Callable
from typing import Annotated, Any, Literal

from fastapi import Depends, Request

from agent.auth import SessionUser, current_customer, current_staff
from agent.ratelimit import FixedWindowLimiter
from agent.schemas import ErrorBody
from agent.service import AgentService

# The routes with a rate limit. Each has its own counts, so using up one leaves the others.
# "login" is shared by the customer and the staff sign-in and has its own setting. "console"
# is the console's replies and closes, which share one allowance between them. The routes
# in LIMITED_ROUTES are sized by MESSAGE_RATE_LIMIT_PER_MINUTE.
LimitedRoute = Literal["start", "message", "end", "login", "console"]
LIMITED_ROUTES: tuple[LimitedRoute, ...] = ("start", "message", "end", "console")


def error_responses(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """A route's `responses=`: each status documented with the {"code", "message"} body
    the error handlers answer with."""
    return {status: {"model": ErrorBody} for status in statuses}


def _service(request: Request) -> AgentService:
    service: AgentService = request.app.state.service
    return service


def rate_limit(route: LimitedRoute) -> Callable[[Request], None]:
    """A route dependency that counts the request against the client's allowance for
    `route`; it raises RateLimited when that is used up.

    Dependencies run before the path and the body are checked against the schema, so a
    request answered 404, or 422 for a bad id or a JSON body of the wrong shape, still
    counts. A body that is not JSON at all is the exception: FastAPI refuses it with 422
    while reading it, before any dependency runs, so it is not counted; it reaches nothing
    and costs nothing. The key is the connection's own address: X-Forwarded-For is written
    by the client, so trusting it would let anyone pick a new address per request.
    """

    def limit(request: Request) -> None:
        limiters: dict[LimitedRoute, FixedWindowLimiter] = request.app.state.rate_limiters
        limiter = limiters.get(route)
        if limiter is None:
            return
        # Behind a proxy every client shares the proxy's address: one allowance for all,
        # which fails safe.
        limiter.hit(request.client.host if request.client else "unknown")

    return limit


ServiceDep = Annotated[AgentService, Depends(_service)]
# The signed-in customer, or 401 not_signed_in. Every route that acts for a customer takes
# its customer from here, never from the path or the body.
CustomerDep = Annotated[SessionUser, Depends(current_customer)]
# The signed-in staff member, or 401 not_signed_in: the console's routes.
StaffDep = Annotated[SessionUser, Depends(current_staff)]
