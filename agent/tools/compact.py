"""The order data the model reads: only what it needs, in as few tokens as reads well.

The tools still read the store's full answer, and the policy still decides from it (exact
times, the owner's customer_id). Only what goes back to the model is shortened here: each
time becomes its UTC day, an empty date is left out (the status already says the order has
not shipped or arrived), so is a refunded amount of 0, customer_id is left out (it is always
the session's customer), and a line item keeps its unit price only when the quantity makes
it differ from the line total. Key names are the store's, so readers of saved results
(agent/handoff.py) still find them.
"""

from datetime import UTC, datetime
from typing import Any

from agent.tools.schemas import OrderDetailView, OrderItemView, OrderSummaryView, RefundView


def utc_day(moment: datetime) -> str:
    """The UTC calendar day of an aware time, as YYYY-MM-DD: the day the refund window
    counts from, since the policy compares times in UTC."""
    return moment.astimezone(UTC).date().isoformat()


def compact_order(order: OrderSummaryView) -> dict[str, Any]:
    """An order as the model reads it; with items and address when it is a detail view."""
    data: dict[str, Any] = {
        "id": order.id,
        "status": order.status,
        "placed_at": utc_day(order.placed_at),
        "total_cents": order.total_cents,
    }
    # Left out at 0, like an empty date: most orders have had no refund, and get_order's
    # refund_check (added in the same change) costs about what this saves on a list.
    if order.refunded_cents:
        data["refunded_cents"] = order.refunded_cents
    if order.shipped_at is not None:
        data["shipped_at"] = utc_day(order.shipped_at)
    if order.delivered_at is not None:
        data["delivered_at"] = utc_day(order.delivered_at)
    if isinstance(order, OrderDetailView):
        data["items"] = [_compact_item(item) for item in order.items]
        data["shipping_address"] = order.shipping_address.model_dump(mode="json")
    return data


def compact_refund(refund: RefundView) -> dict[str, Any]:
    """A refund as the model reads it: the store's keys, with the day it was made."""
    return {
        "id": refund.id,
        "order_id": refund.order_id,
        "amount_cents": refund.amount_cents,
        "approved_by": refund.approved_by,
        "created_at": utc_day(refund.created_at),
    }


def _compact_item(item: OrderItemView) -> dict[str, Any]:
    # The SKU is left out: the model talks about items by name, and no tool takes a SKU.
    data: dict[str, Any] = {
        "name": item.name,
        "quantity": item.quantity,
        "line_total_cents": item.line_total_cents,
    }
    if item.quantity > 1:
        data["unit_price_cents"] = item.unit_price_cents
    return data
