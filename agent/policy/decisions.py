"""What a policy check can conclude.

Allowed, Denied and MustEscalate are the three decisions of the spec, each with a code and
a reason. Reasons state facts from the store (ids, amounts, dates), never text the model or
the customer wrote, because the model reads them next.

OrderNotFound is kept apart from the decisions: someone else's order is not "denied", it
does not exist as far as this customer is concerned, and the tools report it exactly like a
missing order.
"""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Allowed:
    code: str
    reason: str


@dataclass(frozen=True, kw_only=True)
class Denied:
    """Not possible for anyone, a human included."""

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
