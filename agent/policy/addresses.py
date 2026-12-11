"""The address change rules of docs/policy.md: only before the order has shipped.

The rule is an allow-list: only a placed order may change. Any other status, including one
the policy does not know, is denied, so a status the store adds later fails closed.
"""

from typing import Final

from agent.policy.decisions import Allowed, Denied, OrderNotFound, PolicyOutcome
from agent.policy.facts import OrderFacts

# Used only to word the denial; whether a change is allowed depends on "placed" alone.
_SHIPPED_STATUSES: Final = frozenset({"shipped", "delivered"})
_ESCALATION_OFFER = "A human can review the request if it is escalated."


def check_address_change(*, customer_id: int, order: OrderFacts) -> PolicyOutcome:
    """Decide whether the agent may change the shipping address of `order`."""
    if order.customer_id != customer_id:
        return OrderNotFound()
    if order.status == "placed":
        return Allowed(
            code="allowed",
            reason=f"Order {order.order_id} has not shipped yet, so its shipping address can "
            "be changed.",
            action="address",
            order_id=order.order_id,
            amount_cents=None,
        )
    return _denied(order)


def _denied(order: OrderFacts) -> Denied:
    if order.status == "cancelled":
        return Denied(
            code="order_cancelled",
            reason=f"Order {order.order_id} is cancelled, so its shipping address cannot be "
            f"changed. {_ESCALATION_OFFER}",
        )
    if order.status in _SHIPPED_STATUSES:
        return Denied(
            code="address_change_after_shipping",
            reason=f"Order {order.order_id} has already been {order.status}, and the shipping "
            f"address can be changed only before an order ships. {_ESCALATION_OFFER}",
        )
    # The status is not repeated: it is a value the policy does not recognise.
    return Denied(
        code="address_change_not_allowed",
        reason=f"Order {order.order_id} is not in a state in which its shipping address can "
        f"be changed. {_ESCALATION_OFFER}",
    )
