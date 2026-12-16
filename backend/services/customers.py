"""Customer lookups: the customer list, profile, orders and refunds."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.errors import NotFound
from backend.models import Customer, Order, Refund


def customer_not_found(customer_id: int) -> NotFound:
    return NotFound("customer_not_found", f"Customer {customer_id} does not exist.")


def list_customers(session: Session) -> list[Customer]:
    # Ordered by id so the picker is stable across reloads and reseeds.
    return list(session.scalars(select(Customer).order_by(Customer.id)))


def get_customer(session: Session, customer_id: int) -> Customer:
    customer = session.get(Customer, customer_id)
    if customer is None:
        raise customer_not_found(customer_id)
    return customer


def require_customer(session: Session, customer_id: int) -> None:
    """Raise 404 for an unknown customer, so an empty list always means "has none"."""
    exists = session.scalar(select(Customer.id).where(Customer.id == customer_id))
    if exists is None:
        raise customer_not_found(customer_id)


def list_orders(session: Session, customer_id: int) -> list[Order]:
    require_customer(session, customer_id)
    query = (
        select(Order)
        .where(Order.customer_id == customer_id)
        .order_by(Order.placed_at.desc(), Order.id.desc())
    )
    return list(session.scalars(query))


def list_refunds(session: Session, customer_id: int) -> list[Refund]:
    require_customer(session, customer_id)
    query = (
        select(Refund)
        .join(Order, Refund.order_id == Order.id)
        .where(Order.customer_id == customer_id)
        .order_by(Refund.created_at.desc(), Refund.id.desc())
    )
    return list(session.scalars(query))
