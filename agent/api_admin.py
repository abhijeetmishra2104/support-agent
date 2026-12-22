"""The staff usage summary: how much the demo is used, what it costs, what it refuses.

Aggregates only: counts and dollars, never message text, ids, names or error details, so
the public staff demo account can see it. It needs a staff session (anything else is 401
not_signed_in) and is served in production too. It is a read, like the ticket list, so it
has no rate limit. Its queries are a few counts by created_at with no index, like the
spending guard's: on a demo's tables that is a short scan.
"""

from fastapi import APIRouter, Request, Response

from agent.deps import ServiceDep, StaffDep, error_responses
from agent.schemas import UsageSummaryOut
from agent.usage import RefusalCounters

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/usage", responses=error_responses(401))
def get_usage(
    _: StaffDep, service: ServiceDep, request: Request, response: Response
) -> UsageSummaryOut:
    """Today and the last 7 days from UTC midnight: conversations, customer messages, model
    calls and errors, cost, refused requests and tickets opened, with the daily cost limit
    when one is set. Refusals are counted in memory since the agent started."""
    # The figures change with every request; no browser or proxy may keep a copy.
    response.headers["Cache-Control"] = "no-store"
    refusals: RefusalCounters = request.app.state.refusals
    return service.usage_summary(refusals)
