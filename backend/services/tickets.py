"""Tickets: the agent opens and notes them on handoff; humans reply and close them."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.errors import Conflict, NotFound
from backend.models import Ticket, TicketNote, TicketReply
from backend.schemas.tickets import NoteCreate, ReplyCreate, TicketCreate, TicketStatus
from backend.services.customers import require_customer
from backend.services.orders import get_order

# Each repeated escalation adds a note, so without a cap one ticket could grow forever.
MAX_NOTES_PER_TICKET = 20
# The staff demo account is public, and every reply is shown to the customer and sent to
# the agent on each poll, so replies are capped the same way.
MAX_REPLIES_PER_TICKET = 20


def ticket_not_found(ticket_id: int) -> NotFound:
    return NotFound("ticket_not_found", f"Ticket {ticket_id} does not exist.")


def create_ticket(session: Session, data: TicketCreate) -> Ticket:
    require_customer(session, data.customer_id)
    if data.order_id is not None:
        _require_order_of_customer(session, data.order_id, data.customer_id)
    ticket = Ticket(
        customer_id=data.customer_id,
        order_id=data.order_id,
        status="open",
        reason=data.reason,
        summary=data.summary,
        transcript=data.transcript,
        handoff=data.handoff.model_dump() if data.handoff is not None else None,
        replies=[],
        notes=[],
    )
    session.add(ticket)
    session.flush()
    return ticket


def _require_order_of_customer(session: Session, order_id: int, customer_id: int) -> None:
    order = get_order(session, order_id)
    if order.customer_id != customer_id:
        raise Conflict(
            "order_customer_mismatch",
            f"Order {order_id} does not belong to customer {customer_id}, so a ticket for "
            "that customer cannot reference it.",
        )


def list_tickets(session: Session, status: TicketStatus | None) -> list[Ticket]:
    query = select(Ticket).order_by(Ticket.id.desc())
    if status is not None:
        query = query.where(Ticket.status == status)
    return list(session.scalars(query))


def get_ticket(session: Session, ticket_id: int) -> Ticket:
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        raise ticket_not_found(ticket_id)
    return ticket


def _lock_ticket(session: Session, ticket_id: int) -> Ticket:
    # Locking stops a reply and a close on the same ticket from interleaving.
    query = (
        select(Ticket)
        .where(Ticket.id == ticket_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    ticket = session.scalars(query).one_or_none()
    if ticket is None:
        raise ticket_not_found(ticket_id)
    return ticket


def _require_open(ticket: Ticket, what: str) -> None:
    if ticket.status == "closed":
        raise Conflict(
            "ticket_closed", f"Ticket {ticket.id} is closed, so no more {what} can be added."
        )


def add_reply(session: Session, ticket_id: int, data: ReplyCreate) -> Ticket:
    ticket = _lock_ticket(session, ticket_id)
    _require_open(ticket, "replies")
    _require_reply_room(session, ticket)
    ticket.replies.append(TicketReply(body=data.body))
    ticket.updated_at = func.now()
    session.flush()
    # The append put the new reply last, but replies are ordered by created_at and a
    # loaded reply can be dated later than now. Reloading applies the relationship's
    # order_by, so this response matches what a GET returns.
    session.refresh(ticket, ["replies"])
    return ticket


def _count(session: Session, model: type[TicketNote] | type[TicketReply], ticket_id: int) -> int:
    # Counted in SQL after the ticket lock is taken, so two concurrent writes cannot both
    # see 19 and make 21.
    count = session.scalar(
        select(func.count()).select_from(model).where(model.ticket_id == ticket_id)
    )
    return count or 0


def _require_reply_room(session: Session, ticket: Ticket) -> None:
    if _count(session, TicketReply, ticket.id) >= MAX_REPLIES_PER_TICKET:
        raise Conflict(
            "reply_limit",
            f"Ticket {ticket.id} already has the maximum of {MAX_REPLIES_PER_TICKET} replies, "
            "so no more can be added. The ticket can still be closed.",
        )


def _require_note_room(session: Session, ticket: Ticket) -> None:
    if _count(session, TicketNote, ticket.id) >= MAX_NOTES_PER_TICKET:
        raise Conflict(
            "note_limit",
            f"Ticket {ticket.id} already has the maximum of {MAX_NOTES_PER_TICKET} notes, so "
            "no more can be added. The ticket is open and a person already has the case.",
        )


def add_note(session: Session, ticket_id: int, data: NoteCreate) -> Ticket:
    """Add a staff-only note, such as a second escalation in the same conversation."""
    # The lock stops a note and a close from interleaving, so a note never lands on a
    # ticket that was closed after the status check.
    ticket = _lock_ticket(session, ticket_id)
    _require_open(ticket, "notes")
    _require_note_room(session, ticket)
    ticket.notes.append(TicketNote(body=data.body))
    ticket.updated_at = func.now()
    session.flush()
    # Same reason as in add_reply: reload so the notes come back in created_at order.
    session.refresh(ticket, ["notes"])
    return ticket


def close_ticket(session: Session, ticket_id: int) -> Ticket:
    """Close the ticket. Closing a closed ticket is a no-op, so retries are safe."""
    ticket = _lock_ticket(session, ticket_id)
    if ticket.status == "open":
        ticket.status = "closed"
        ticket.closed_at = func.now()
        ticket.updated_at = func.now()
        session.flush()
    return ticket
