"""The human console's routes: staff list, read, answer and close tickets.

The browser never calls the store for these: the store accepts only the agent's service
token, never a cookie. Every route here needs a staff session (a customer session, or a
customer's token under the staff cookie's name, is 401) and is checked before any store
call. The store's ticket JSON is passed through unchanged, so the console sees exactly what
the store holds.

Replying and closing are rate limited per address, counted before the staff session is
checked: the staff demo account is public, so a signed-in flood is possible, and one
without a session is throttled the same way. There is no limit when
MESSAGE_RATE_LIMIT_PER_MINUTE is unset.
"""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query

from agent.deps import ServiceDep, StaffDep, error_responses, rate_limit
from agent.schemas import ConsoleReplyIn, PathId

router = APIRouter(prefix="/console", tags=["console"])


@router.get("/tickets", responses=error_responses(401, 422, 503))
def list_tickets(
    _: StaffDep,
    service: ServiceDep,
    status: Annotated[Literal["open", "closed"] | None, Query()] = None,
) -> list[dict[str, Any]]:
    """Every customer's tickets, newest first, or only the open or the closed ones."""
    return service.staff_tickets(status)


@router.get("/tickets/{ticket_id}", responses=error_responses(401, 404, 422, 503))
def get_ticket(ticket_id: PathId, _: StaffDep, service: ServiceDep) -> dict[str, Any]:
    """One ticket with its handoff summary, transcript, replies and notes."""
    return service.staff_ticket(ticket_id)


@router.post(
    "/tickets/{ticket_id}/replies",
    status_code=201,
    responses=error_responses(401, 404, 409, 422, 429, 503),
    dependencies=[Depends(rate_limit("console"))],
)
def reply_to_ticket(
    ticket_id: PathId, body: ConsoleReplyIn, _: StaffDep, service: ServiceDep
) -> dict[str, Any]:
    """Reply to the customer; they see it in their conversation. 409 ticket_closed when
    the ticket is closed."""
    return service.reply_to_ticket(ticket_id, body.body)


@router.post(
    "/tickets/{ticket_id}/close",
    responses=error_responses(401, 404, 422, 429, 503),
    dependencies=[Depends(rate_limit("console"))],
)
def close_ticket(ticket_id: PathId, _: StaffDep, service: ServiceDep) -> dict[str, Any]:
    """Close the ticket, handing the conversation back to the agent. Closing a closed one
    changes nothing."""
    return service.close_ticket(ticket_id)
