"""Order lookups and the shipping-address change."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.errors import Conflict, NotFound
from backend.models import Customer, Order, PostalAddress
from backend.schemas.common import AddressIn

# An address can change only while the order is still waiting to ship.
SHIPPED_STATUSES = ("shipped", "delivered")


def order_not_found(order_id: int) -> NotFound:
    return NotFound("order_not_found", f"Order {order_id} does not exist.")


def get_order(session: Session, order_id: int) -> Order:
    order = session.get(Order, order_id)
    if order is None:
        raise order_not_found(order_id)
    return order


def lock_customer_of_order(session: Session, order_id: int) -> int:
    """Lock the customer who placed the order until the transaction ends, and return their id.

    The query starts from customers because Postgres takes its table locks in FROM order: a
    fixture load locks customers first too, so the two can only queue, never deadlock.
    """
    query = (
        select(Customer.id)
        .join(Order, Order.customer_id == Customer.id)
        .where(Order.id == order_id)
        .with_for_update(of=Customer, key_share=True)
    )
    customer_id = session.scalars(query).one_or_none()
    if customer_id is None:
        raise order_not_found(order_id)
    return customer_id


def lock_order(session: Session, order_id: int) -> Order:
    """Load the order with a row lock held until the transaction ends.

    populate_existing makes the locked read replace any copy already in the session, so
    the checks that follow see the row as it is now. key_share (FOR NO KEY UPDATE) still
    makes refunds and address changes on the order take turns, but lets a new ticket
    reference the order without waiting.
    """
    query = (
        select(Order)
        .where(Order.id == order_id)
        .with_for_update(key_share=True)
        .execution_options(populate_existing=True)
    )
    order = session.scalars(query).one_or_none()
    if order is None:
        raise order_not_found(order_id)
    return order


def change_shipping_address(session: Session, order_id: int, address: AddressIn) -> Order:
    order = lock_order(session, order_id)
    if order.status == "cancelled":
        raise Conflict(
            "order_cancelled",
            f"Order {order_id} is cancelled, so its shipping address cannot be changed.",
        )
    if order.status in SHIPPED_STATUSES:
        raise Conflict(
            "address_change_after_shipping",
            f"The shipping address of order {order_id} cannot be changed because the order "
            f"is already {order.status}. An address can only be changed before the order ships.",
        )
    order.set_shipping_address(PostalAddress(**address.model_dump()))
    session.flush()
    return order
