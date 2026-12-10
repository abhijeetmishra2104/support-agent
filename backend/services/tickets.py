"""Tickets: the agent opens them on handoff; humans reply and close them."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.errors import Conflict, NotFound
from backend.models import Ticket, TicketReply
from backend.schemas.tickets import ReplyCreate, TicketCreate, TicketStatus
from backend.services.customers import require_customer
from backend.services.orders import get_order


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
        replies=[],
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


def add_reply(session: Session, ticket_id: int, data: ReplyCreate) -> Ticket:
    ticket = _lock_ticket(session, ticket_id)
    if ticket.status == "closed":
        raise Conflict(
            "ticket_closed", f"Ticket {ticket_id} is closed, so no more replies can be added."
        )
    ticket.replies.append(TicketReply(body=data.body))
    ticket.updated_at = func.now()
    session.flush()
    # The append put the new reply last, but replies are ordered by created_at and a
    # loaded reply can be dated later than now. Reloading applies the relationship's
    # order_by, so this response matches what a GET returns.
    session.refresh(ticket, ["replies"])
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
