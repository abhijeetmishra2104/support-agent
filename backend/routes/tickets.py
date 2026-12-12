from fastapi import APIRouter

from backend.routes import SessionDep
from backend.schemas.common import DbId, error_responses
from backend.schemas.tickets import (
    NoteCreate,
    ReplyCreate,
    TicketCreate,
    TicketOut,
    TicketStatus,
    TicketSummary,
)
from backend.services import tickets

router = APIRouter(prefix="/tickets", tags=["tickets"])


@router.post("", status_code=201, responses=error_responses(404, 409, 422))
def create_ticket(body: TicketCreate, session: SessionDep) -> TicketOut:
    """Open a ticket for a human. The order, if given, must belong to the customer."""
    ticket = tickets.create_ticket(session, body)
    session.commit()
    return TicketOut.model_validate(ticket)


@router.get("", responses=error_responses(422))
def list_tickets(session: SessionDep, status: TicketStatus | None = None) -> list[TicketSummary]:
    """Tickets, newest first, optionally only open or only closed ones."""
    return [TicketSummary.model_validate(t) for t in tickets.list_tickets(session, status)]


@router.get("/{ticket_id}", responses=error_responses(404, 422))
def get_ticket(ticket_id: DbId, session: SessionDep) -> TicketOut:
    """One ticket with its transcript and replies, oldest reply first."""
    return TicketOut.model_validate(tickets.get_ticket(session, ticket_id))


@router.post("/{ticket_id}/replies", status_code=201, responses=error_responses(404, 409, 422))
def add_reply(ticket_id: DbId, body: ReplyCreate, session: SessionDep) -> TicketOut:
    """Add a human reply. 409 if the ticket is closed."""
    ticket = tickets.add_reply(session, ticket_id, body)
    session.commit()
    return TicketOut.model_validate(ticket)


@router.post("/{ticket_id}/notes", status_code=201, responses=error_responses(404, 409, 422))
def add_note(ticket_id: DbId, body: NoteCreate, session: SessionDep) -> TicketOut:
    """Add a staff-only note, never shown to the customer.

    409 `ticket_closed` if the ticket is closed, 409 `note_limit` if it already has 20 notes.
    """
    ticket = tickets.add_note(session, ticket_id, body)
    session.commit()
    return TicketOut.model_validate(ticket)


@router.post("/{ticket_id}/close", responses=error_responses(404, 422))
def close_ticket(ticket_id: DbId, session: SessionDep) -> TicketOut:
    """Close the ticket. Closing it again changes nothing."""
    ticket = tickets.close_ticket(session, ticket_id)
    session.commit()
    return TicketOut.model_validate(ticket)
