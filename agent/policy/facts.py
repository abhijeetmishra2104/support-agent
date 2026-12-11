"""The facts a policy check reads, and the two helpers the rules share.

The policy takes its own small types rather than the store client's views, so it stays
plain Python that imports nothing from the tools, HTTP or the model, and can be tested
with values written by hand.
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Literal

OrderStatus = Literal["placed", "shipped", "delivered", "cancelled"]
Approver = Literal["agent", "human"]


@dataclass(frozen=True, kw_only=True)
class OrderFacts:
    order_id: int
    customer_id: int
    status: OrderStatus
    delivered_at: datetime | None
    total_cents: int
    refunded_cents: int


@dataclass(frozen=True, kw_only=True)
class PastRefund:
    """One refund already made on any of the customer's orders."""

    order_id: int
    amount_cents: int
    approved_by: Approver
    created_at: datetime


def days_between(earlier: datetime, now: datetime) -> int:
    """Calendar days from `earlier` to `now`, both counted in UTC.

    Calendar days, not 24-hour periods, so "within 30 days" means the same thing all day
    long: delivered on 11 November, a refund is inside the window until the end of
    11 December. Negative when `earlier` is in the future.
    """
    return (_utc_date(now) - _utc_date(earlier)).days


def _utc_date(moment: datetime) -> date:
    # A naive datetime would be read as server-local time and shift the day silently.
    if moment.tzinfo is None:
        raise ValueError("policy dates must carry a time zone")
    return moment.astimezone(UTC).date()


def format_usd(cents: int) -> str:
    """Cents as dollars, the way the policy states amounts: 10000 is "$100.00"."""
    dollars, rest = divmod(cents, 100)
    return f"${dollars:,}.{rest:02d}"
