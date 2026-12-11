"""The address change rules of docs/policy.md: only before the order has shipped."""

from typing import Final

from agent.policy.decisions import Allowed, Denied, OrderNotFound, PolicyOutcome
from agent.policy.facts import OrderFacts, OrderStatus

# Every status in which the address may no longer change.
ADDRESS_LOCKED_STATUSES: Final[frozenset[OrderStatus]] = frozenset(
    {"shipped", "delivered", "cancelled"}
)
_ESCALATION_OFFER = "A human can review the request if it is escalated."


def check_address_change(*, customer_id: int, order: OrderFacts) -> PolicyOutcome:
    """Decide whether the agent may change the shipping address of `order`."""
    if order.customer_id != customer_id:
        return OrderNotFound()
    if order.status == "cancelled":
        return Denied(
            code="order_cancelled",
            reason=f"Order {order.order_id} is cancelled, so its shipping address cannot be "
            f"changed. {_ESCALATION_OFFER}",
        )
    if order.status in ADDRESS_LOCKED_STATUSES:
        return Denied(
            code="address_change_after_shipping",
            reason=f"Order {order.order_id} has already been {order.status}, and the shipping "
            f"address can be changed only before an order ships. {_ESCALATION_OFFER}",
        )
    return Allowed(
        code="allowed",
        reason=f"Order {order.order_id} has not shipped yet, so its shipping address can be "
        "changed.",
        action="address",
        order_id=order.order_id,
        amount_cents=None,
    )
