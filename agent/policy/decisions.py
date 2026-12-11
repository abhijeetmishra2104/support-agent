"""What a policy check can conclude.

Allowed, Denied and MustEscalate are the three decisions of the spec, each with a code and
a reason. Reasons state facts from the store (ids, amounts, dates), never text the model or
the customer wrote, because the model reads them next.

OrderNotFound is kept apart from the decisions: someone else's order is not "denied", it
does not exist as far as this customer is concerned, and the tools report it exactly like a
missing order.
"""

from dataclasses import dataclass
from typing import Literal

Action = Literal["refund", "address"]


@dataclass(frozen=True, kw_only=True)
class Allowed:
    """Approval for one write: this action, on this order, for this amount.

    The store client checks all three against the write it is asked to make, so an Allowed
    for a $40 refund on one order cannot be reused for another order, amount or action.
    """

    code: str
    reason: str
    action: Action
    order_id: int
    amount_cents: int | None  # None for an address change


@dataclass(frozen=True, kw_only=True)
class Denied:
    """The policy does not allow it. The agent cannot do it, and escalating does not make
    it allowed, though some reasons note that a human can review the request."""

    code: str
    reason: str


@dataclass(frozen=True, kw_only=True)
class MustEscalate:
    """Beyond what the agent may approve; a human may approve it."""

    code: str
    reason: str


@dataclass(frozen=True)
class OrderNotFound:
    """The order is not the session customer's."""


Decision = Allowed | Denied | MustEscalate
PolicyOutcome = Decision | OrderNotFound
