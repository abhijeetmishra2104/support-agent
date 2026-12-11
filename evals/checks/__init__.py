"""Code checks on the store's state before and after a conversation."""

from evals.checks.outcome import CheckResult, check_outcome, same_address
from evals.checks.state import Address, OrderState, RefundState, StoreState, TicketState

__all__ = [
    "Address",
    "CheckResult",
    "OrderState",
    "RefundState",
    "StoreState",
    "TicketState",
    "check_outcome",
    "same_address",
]
