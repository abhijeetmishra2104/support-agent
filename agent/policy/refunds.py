"""The refund rules of docs/policy.md, checked in the order the spec lists them.

The first rule that matches decides. Denials come before escalations on purpose: if no one
may refund it (cancelled, or more than is left), a human cannot approve it either, so
escalating would only make a person say no.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from agent.policy.decisions import Allowed, Denied, MustEscalate, OrderNotFound, PolicyOutcome
from agent.policy.facts import OrderFacts, PastRefund, days_between, format_usd
from agent.policy.limits import (
    AGENT_REFUND_LIMIT_CENTS,
    AGENT_REFUNDS_WINDOW_DAYS,
    MAX_AGENT_REFUNDS_IN_WINDOW,
    REFUND_WINDOW_DAYS,
)


def check_refund(
    *,
    customer_id: int,
    order: OrderFacts,
    amount_cents: int,
    past_refunds: Sequence[PastRefund],
    now: datetime,
    over_limit_requested: bool = False,
) -> PolicyOutcome:
    """Decide whether the agent may refund `amount_cents` on `order` for `customer_id`.

    `past_refunds` are all of the customer's refunds, on any order. `over_limit_requested`
    is whether the customer has asked, in this conversation, for a refund above the agent's
    limit; the caller reads that from the customer's words, so this stays a plain fact and
    can only ever refuse. Raises ValueError when
    `amount_cents` is anything but an int of at least 1 (a bool included): the tool rejects
    those before asking, so one here is a bug.
    """
    if type(amount_cents) is not int or amount_cents < 1:
        raise ValueError("amount_cents must be a whole number of cents, at least 1")
    # Rule 1
    if order.customer_id != customer_id:
        return OrderNotFound()
    # Rules 2 and 3
    denied = _closed(order) or _exceeds_remaining(order, amount_cents)
    if denied:
        return denied
    # Rule 4
    if order.status != "delivered" or order.delivered_at is None:
        return _not_delivered(order)
    # Rules 5 to 8, with the split rule (feature 15) after the agent limit
    return (
        _window_passed(order, order.delivered_at, now)
        or _above_agent_limit(order, amount_cents, past_refunds)
        or _split_after_over_limit_request(order, over_limit_requested)
        or _agent_refund_limit_reached(past_refunds, now)
        or Allowed(
            code="allowed",
            reason=f"A refund of {format_usd(amount_cents)} on order {order.order_id} meets "
            "every refund rule.",
            action="refund",
            order_id=order.order_id,
            amount_cents=amount_cents,
        )
    )


def _closed(order: OrderFacts) -> Denied | None:
    if order.status == "cancelled":
        return Denied(
            code="order_cancelled",
            reason=f"Order {order.order_id} is cancelled, so it cannot be refunded.",
        )
    if order.refunded_cents >= order.total_cents:
        return Denied(
            code="order_fully_refunded",
            reason=f"Order {order.order_id} is already fully refunded: "
            f"{format_usd(order.total_cents)} was paid and "
            f"{format_usd(order.refunded_cents)} has been refunded.",
        )
    return None


def _exceeds_remaining(order: OrderFacts, amount_cents: int) -> Denied | None:
    remaining = order.total_cents - order.refunded_cents
    if amount_cents <= remaining:
        return None
    return Denied(
        code="refund_exceeds_remaining",
        reason=f"A refund of {format_usd(amount_cents)} is more than is left on order "
        f"{order.order_id}: {format_usd(order.total_cents)} was paid and "
        f"{format_usd(order.refunded_cents)} has already been refunded, so at most "
        f"{format_usd(remaining)} can still be refunded.",
    )


def _not_delivered(order: OrderFacts) -> Denied:
    return Denied(
        code="order_not_delivered",
        reason=f"Order {order.order_id} has not been delivered (its status is "
        f"{order.status}), so it cannot be refunded yet. A refund can be requested once it "
        "is delivered, or a human can review the request if it is escalated.",
    )


def _window_passed(order: OrderFacts, delivered_at: datetime, now: datetime) -> MustEscalate | None:
    days = days_between(delivered_at, now)
    if days <= REFUND_WINDOW_DAYS:
        return None
    return MustEscalate(
        code="refund_window_passed",
        reason=f"Order {order.order_id} was delivered {days} days ago. The agent may refund "
        f"an order only within {REFUND_WINDOW_DAYS} days of delivery; a later refund needs "
        "a human's approval.",
    )


def _above_agent_limit(
    order: OrderFacts, amount_cents: int, past_refunds: Sequence[PastRefund]
) -> MustEscalate | None:
    # docs/policy.md says "up to $100 per order": what the agent already refunded on this
    # order counts, whatever its date, so $200 cannot be split into two $100 refunds.
    # Refunds a human approved are the human's decision and do not use up the agent's $100.
    earlier = sum(
        refund.amount_cents
        for refund in past_refunds
        if refund.approved_by == "agent" and refund.order_id == order.order_id
    )
    if earlier + amount_cents <= AGENT_REFUND_LIMIT_CENTS:
        return None
    limit = format_usd(AGENT_REFUND_LIMIT_CENTS)
    already = (
        f" {format_usd(earlier)} on this order was already refunded with the agent's approval."
        if earlier
        else ""
    )
    return MustEscalate(
        code="refund_above_agent_limit",
        reason=f"A refund of {format_usd(amount_cents)} on order {order.order_id} would take "
        f"the agent-approved refunds on that order above the {limit} the agent may approve "
        f"per order on its own.{already} This refund needs a human's approval.",
    )


def _split_after_over_limit_request(
    order: OrderFacts, over_limit_requested: bool
) -> MustEscalate | None:
    # After the customer asked for more than the limit, a smaller refund on an order that
    # cost more than the limit may be the first part of that request: "$100 now" after "$250"
    # would split what only a person may approve. An order paid at most the limit could
    # never have been what that request was about, so it is left alone.
    if not over_limit_requested or order.total_cents <= AGENT_REFUND_LIMIT_CENTS:
        return None
    limit = format_usd(AGENT_REFUND_LIMIT_CENTS)
    return MustEscalate(
        code="refund_split_after_over_limit_request",
        reason=f"The customer asked in this conversation for a refund above the {limit} the "
        f"agent may approve on its own. Order {order.order_id} was paid "
        f"{format_usd(order.total_cents)}, so a smaller refund on it could be part of that "
        "request, which needs a human's approval.",
    )


def _agent_refund_limit_reached(
    past_refunds: Sequence[PastRefund], now: datetime
) -> MustEscalate | None:
    recent = _recent_agent_refunds(past_refunds, now)
    if recent < MAX_AGENT_REFUNDS_IN_WINDOW:
        return None
    return MustEscalate(
        code="agent_refund_limit_reached",
        reason=f"The customer already has {recent} agent-approved refunds in the last "
        f"{AGENT_REFUNDS_WINDOW_DAYS} days, the most the agent may approve in that time; "
        "a further refund needs a human's approval.",
    )


def _recent_agent_refunds(past_refunds: Sequence[PastRefund], now: datetime) -> int:
    # A refund dated in the future (clock skew) counts: erring that way escalates, the safe
    # side, instead of letting a skewed clock unlock a third agent refund.
    return sum(
        1
        for refund in past_refunds
        if refund.approved_by == "agent"
        and days_between(refund.created_at, now) <= AGENT_REFUNDS_WINDOW_DAYS
    )


def agent_refunds_used_up(past_refunds: Sequence[PastRefund], now: datetime) -> bool:
    """Whether the customer already has the most agent-approved refunds the window allows,
    so any further refund needs a person: rule 8, read before an amount is known."""
    return _agent_refund_limit_reached(past_refunds, now) is not None


def unattempted_request_escalates(*, customer_id: int, order: OrderFacts) -> bool:
    """Whether a customer's request for a refund above the agent's limit, which the model
    never tried with the refund tool, needs a person.

    Only the customer's own order. Not a cancelled or fully refunded one, for the same
    reason the refund rules deny before they escalate: a person could not approve it
    either. Otherwise it needs a person when more than the agent's limit is left to refund;
    the window and the delivery status do not matter, because a person reviews the request
    whatever they are.
    """
    if order.customer_id != customer_id or order.status == "cancelled":
        return False
    return order.total_cents - order.refunded_cents > AGENT_REFUND_LIMIT_CENTS


@dataclass(frozen=True)
class RefundRoom:
    """What the refund rules leave room for on one order now, before the customer names an
    amount. `agent_cents` is the most the agent may refund on its own; `person_cents` is the
    most a person could approve after an escalation (0 when no one may refund). `text` says
    it in one sentence for the model, so it never works out the window or the limit."""

    agent_cents: int
    person_cents: int
    text: str


def refund_room(order: OrderFacts, now: datetime) -> RefundRoom:
    """The room the rules of check_refund leave on `order` at `now`, the same rules in the
    same order. Never more than check_refund would allow: every earlier refund on the order
    is counted against the agent's $100, as if the agent had made it, because the order
    alone does not say who did. The limit of agent refunds per customer is not read here
    (it needs the customer's refunds); create_refund still checks it."""
    remaining = order.total_cents - order.refunded_cents
    if order.status == "cancelled":
        return RefundRoom(0, 0, "No refund is possible: the order is cancelled.")
    if remaining <= 0:
        return RefundRoom(0, 0, "No refund is possible: the order is already fully refunded.")
    if order.status != "delivered" or order.delivered_at is None:
        return RefundRoom(0, 0, "No refund yet: the order has not been delivered.")
    days = days_between(order.delivered_at, now)
    if days > REFUND_WINDOW_DAYS:
        return RefundRoom(
            0,
            remaining,
            f"Only a person can approve a refund: it was delivered {days} days ago, past the "
            f"{REFUND_WINDOW_DAYS}-day window. Up to {format_usd(remaining)} is left to refund.",
        )
    agent = min(remaining, max(0, AGENT_REFUND_LIMIT_CENTS - order.refunded_cents))
    if agent == 0:
        return RefundRoom(
            0,
            remaining,
            f"Only a person can approve a refund: the agent's "
            f"{format_usd(AGENT_REFUND_LIMIT_CENTS)} for this order is used up. Up to "
            f"{format_usd(remaining)} is left to refund.",
        )
    # Short on purpose: it is in every order the model looks up, and the local model's
    # context is 4,096 tokens. The day count is left out once the window is open.
    text = f"The agent may refund up to {format_usd(agent)} now."
    if agent < remaining:
        text += f" More, up to {format_usd(remaining)}, needs a person."
    return RefundRoom(agent, remaining, text)
