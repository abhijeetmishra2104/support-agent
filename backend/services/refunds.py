"""Refund creation, under locks that make competing refunds take turns.

The store has hard limits of its own: never more than paid minus already refunded, and
nothing on a cancelled or fully refunded order. The agent's limits (how much per order, how
many refunds per customer in a window) come with each agent refund and are checked here
under the locks, because the agent's own check reads the refunds before any lock is held.
The store keeps no copy of those numbers, and a human refund is not bound by them. Whether
the order was delivered, and how long ago, is checked only by the agent's policy layer.
"""

from datetime import UTC, datetime, time, timedelta

from sqlalchemy import DateTime, func, select
from sqlalchemy.orm import Session

from backend.errors import Conflict
from backend.models import Order, Refund
from backend.schemas.refunds import AgentLimits, RefundCreate
from backend.services.money import format_usd
from backend.services.orders import lock_customer_of_order, lock_order


def create_refund(session: Session, order_id: int, data: RefundCreate) -> Refund:
    # Always the customer, then the order. The customer's lock makes refunds on different
    # orders of one customer take turns, which the limit per customer needs; the order's
    # makes refunds and address changes take turns. Everything below is read after both are
    # held, so it includes any refund that was waited for.
    customer_id = lock_customer_of_order(session, order_id)
    order = lock_order(session, order_id)
    _check_refund_allowed(order, refunded_so_far(session, order_id), data.amount_cents)
    now = store_now(session)
    if data.agent_limits is not None:
        _check_order_limit(session, order_id, data.amount_cents, data.agent_limits)
        _check_customer_limit(session, customer_id, now, data.agent_limits)
    refund = Refund(
        order_id=order_id,
        amount_cents=data.amount_cents,
        reason=data.reason,
        approved_by=data.approved_by,
        # Not the column's default: now() is when the transaction began, before any wait
        # for a lock, so it could be the day before the one the limits were judged on.
        created_at=now,
    )
    session.add(refund)
    session.flush()
    return refund


def store_now(session: Session) -> datetime:
    """The database's clock at this moment, not at the start of the transaction."""
    return session.execute(select(func.clock_timestamp(type_=DateTime(timezone=True)))).scalar_one()


def window_start(now: datetime, window_days: int) -> datetime:
    """The first instant that counts: midnight UTC, `window_days` calendar days before today.

    Whole days, as the agent's policy counts them, so the last day is inside until it ends.
    """
    first_day = now.astimezone(UTC).date() - timedelta(days=window_days)
    return datetime.combine(first_day, time.min, tzinfo=UTC)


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


def _check_order_limit(session: Session, order_id: int, amount: int, limits: AgentLimits) -> None:
    """Every earlier agent refund on the order counts, whatever its date."""
    query = select(func.coalesce(func.sum(Refund.amount_cents), 0)).where(
        Refund.order_id == order_id, Refund.approved_by == "agent"
    )
    earlier = int(session.scalar(query) or 0)
    if earlier + amount > limits.max_cents_per_order:
        raise Conflict(
            "refund_above_agent_limit",
            f"Refund of {format_usd(amount)} is not allowed without a human: the agent may "
            f"refund at most {format_usd(limits.max_cents_per_order)} on one order, and "
            f"{format_usd(earlier)} of agent refunds were already made on order {order_id}. "
            "A human can approve it.",
        )


def _check_customer_limit(
    session: Session, customer_id: int, now: datetime, limits: AgentLimits
) -> None:
    """There is no upper date: a refund dated in the future counts, as in the agent's policy."""
    query = (
        select(func.count())
        .select_from(Refund)
        .join(Order, Refund.order_id == Order.id)
        .where(
            Order.customer_id == customer_id,
            Refund.approved_by == "agent",
            Refund.created_at >= window_start(now, limits.window_days),
        )
    )
    recent = session.scalar(query) or 0
    if recent >= limits.max_refunds_in_window:
        raise Conflict(
            "agent_refund_limit_reached",
            f"The customer already has {recent} agent-approved refunds in the last "
            f"{limits.window_days} days, and the agent may approve at most "
            f"{limits.max_refunds_in_window} in that time. A human can approve a further refund.",
        )
