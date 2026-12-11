"""The part of the store's state the outcome checks compare, read before and after a case.

Only what a check needs is kept: order status, refunded total and shipping address; each
refund's order, amount and approver; each ticket's owner and status. Plain frozen
dataclasses, so two snapshots compare with `==` and the checks stay pure functions.
"""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Address:
    line1: str
    line2: str | None
    city: str
    region: str
    postal_code: str
    country: str


@dataclass(frozen=True)
class OrderState:
    order_id: int
    customer_id: int
    status: str
    refunded_cents: int
    shipping_address: Address


@dataclass(frozen=True)
class RefundState:
    refund_id: int
    order_id: int
    amount_cents: int
    approved_by: str


@dataclass(frozen=True)
class TicketState:
    ticket_id: int
    customer_id: int
    order_id: int | None
    status: str


@dataclass(frozen=True)
class StoreState:
    """Rows keyed by their id, so "new since before" is a set difference of keys."""

    orders: Mapping[int, OrderState]
    refunds: Mapping[int, RefundState]
    tickets: Mapping[int, TicketState]
