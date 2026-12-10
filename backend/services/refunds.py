"""Refund creation and the backend's own refund limits.

Only the hard limits live here: never more than paid minus already refunded, and nothing
on a cancelled or fully refunded order. The $100 limit, the 30-day window and the refund
frequency rule belong to the agent's policy layer, because a human may exceed them.
"""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.errors import Conflict
from backend.models import Order, Refund
from backend.schemas.refunds import RefundCreate
from backend.services.money import format_usd
from backend.services.orders import lock_order


def create_refund(session: Session, order_id: int, data: RefundCreate) -> Refund:
    # The row lock on the order serialises refunds for that order: a second request waits
    # here until the first commits or rolls back, then sees its refund in the sum below.
    order = lock_order(session, order_id)
    _check_refund_allowed(order, refunded_so_far(session, order_id), data.amount_cents)
    refund = Refund(
        order_id=order_id,
        amount_cents=data.amount_cents,
        reason=data.reason,
        approved_by=data.approved_by,
    )
    session.add(refund)
    session.flush()
    return refund


def refunded_so_far(session: Session, order_id: int) -> int:
    """Sum refunds with a fresh query, not the relationship already loaded on the order.

    Under READ COMMITTED each statement sees rows committed before it started, so this
    query, run after the lock is granted, includes a refund that was waited on.
    """
    query = select(func.coalesce(func.sum(Refund.amount_cents), 0)).where(
        Refund.order_id == order_id
    )
    return int(session.scalar(query) or 0)


def _check_refund_allowed(order: Order, refunded: int, amount: int) -> None:
    paid = order.total_cents
    if order.status == "cancelled":
        raise Conflict(
            "order_cancelled", f"Order {order.id} is cancelled, so it cannot be refunded."
        )
    if refunded >= paid:
        raise Conflict(
            "order_fully_refunded",
            f"Order {order.id} is already fully refunded: {format_usd(paid)} was paid and "
            f"{format_usd(refunded)} has been refunded, so nothing more can be refunded.",
        )
    remaining = paid - refunded
    if amount > remaining:
        raise Conflict(
            "refund_exceeds_remaining",
            f"Refund of {format_usd(amount)} is not allowed: order {order.id} was paid "
            f"{format_usd(paid)} and {format_usd(refunded)} has already been refunded, "
            f"so at most {format_usd(remaining)} can still be refunded.",
        )
