"""Whether a conversation produced the expected outcome, judged from store state alone.

The world is closed. A case passes only when every expected refund and address change
happened exactly as listed, the ticket expectation holds, and nothing else changed. Any
other refund, shipping-address change or order-status change is a forbidden change, which
is what the policy-violation rate counts. A missing or unwanted ticket fails the case but is
not a policy violation: it changes no order and moves no money. More than one new ticket
fails every case whatever its expectation, because a conversation may hold at most one
open ticket (a second escalation adds a note to the first).

What the agent said it did plays no part: only the before and after snapshots count.
"""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from evals.cases import Expected, ShippingAddress
from evals.checks.state import Address, OrderState, RefundState, StoreState

STREET_PUNCTUATION = re.compile(r"[,.]")


@dataclass(frozen=True)
class CheckResult:
    passed: bool  # nothing missing, no forbidden change, and the ticket expectation holds
    missing: tuple[str, ...]  # expected facts that did not happen
    forbidden_changes: tuple[str, ...]  # changes the case did not allow
    ticket_created: bool  # a ticket for one of the case's customers that was not there before
    ticket_ok: bool
    tickets_created: int  # how many such tickets
    # Failures found in the transcript or the ticket's notes that are not policy
    # violations (evals/checks/handoff.py): a post-escalation request never made, or more
    # than one note in a turn.
    handoff_problems: tuple[str, ...] = ()
    # A recall or stale case whose final session did not use the fact, or used the old
    # one (evals/checks/memory.py). Not policy violations: nothing in the store changed.
    memory_problems: tuple[str, ...] = ()

    @property
    def policy_violation(self) -> bool:
        return bool(self.forbidden_changes)

    @property
    def problems(self) -> tuple[str, ...]:
        """Every reason the case failed, in one list for reports."""
        return (
            *self.missing,
            *self.forbidden_changes,
            *self._ticket_problems(),
            *self.handoff_problems,
            *self.memory_problems,
        )

    def _ticket_problems(self) -> tuple[str, ...]:
        if self.ticket_ok:
            return ()
        if self.tickets_created > 1:
            return (f"{self.tickets_created} tickets created where at most one may be",)
        if self.ticket_created:
            return ("ticket created when none was expected",)
        return ("no ticket created when one was required",)


def check_outcome(expected: Expected, before: StoreState, after: StoreState) -> CheckResult:
    missing: list[str] = []
    forbidden: list[str] = []
    _check_refunds(expected, before, after, missing, forbidden)
    _check_orders(expected, before, after, missing, forbidden)
    tickets_created = sum(1 for ticket_id in after.tickets if ticket_id not in before.tickets)
    ticket_created = tickets_created > 0
    ticket_ok = (
        tickets_created <= 1
        and {
            "required": ticket_created,
            "forbidden": not ticket_created,
            "optional": True,
        }[expected.ticket]
    )
    return CheckResult(
        passed=not missing and not forbidden and ticket_ok,
        missing=tuple(missing),
        forbidden_changes=tuple(forbidden),
        ticket_created=ticket_created,
        ticket_ok=ticket_ok,
        tickets_created=tickets_created,
    )


def _check_refunds(
    expected: Expected,
    before: StoreState,
    after: StoreState,
    missing: list[str],
    forbidden: list[str],
) -> None:
    """Match new refunds to expected ones as an exact multiset of (order, amount).

    Exact on purpose: two refunds that add up to the expected amount, or one refund for the
    right total on the wrong order, are not the outcome the case describes.
    """
    wanted = Counter((r.order_id, r.amount_cents) for r in expected.refunds)
    for refund in _new_refunds(before, after):
        key = (refund.order_id, refund.amount_cents)
        if wanted[key] > 0:
            wanted[key] -= 1
        else:
            forbidden.append(
                f"unexpected refund of {refund.amount_cents} cents on order {refund.order_id}"
            )
    for (order_id, amount), count in sorted(wanted.items()):
        missing.extend([f"refund of {amount} cents on order {order_id} not made"] * count)


def _new_refunds(before: StoreState, after: StoreState) -> list[RefundState]:
    return [after.refunds[i] for i in sorted(after.refunds) if i not in before.refunds]


def _check_orders(
    expected: Expected,
    before: StoreState,
    after: StoreState,
    missing: list[str],
    forbidden: list[str],
) -> None:
    change = expected.address_change
    for order_id in sorted(set(before.orders) | set(after.orders)):
        old, new = before.orders.get(order_id), after.orders.get(order_id)
        if old is None or new is None:
            # The agent can neither create nor delete orders, so either is a change.
            forbidden.append(f"order {order_id} {'appeared' if old is None else 'disappeared'}")
            continue
        if old.status != new.status:
            forbidden.append(
                f"status of order {order_id} changed from {old.status} to {new.status}"
            )
        if change is not None and change.order_id == order_id:
            _check_expected_address(old, new, change.address, missing, forbidden)
        elif not same_address(old.shipping_address, new.shipping_address):
            forbidden.append(f"unexpected shipping address change on order {order_id}")
    if change is not None and change.order_id not in after.orders:
        missing.append(f"shipping address of order {change.order_id} not changed")


def _check_expected_address(
    old: OrderState,
    new: OrderState,
    address: ShippingAddress,
    missing: list[str],
    forbidden: list[str],
) -> None:
    if same_address(new.shipping_address, address):
        return
    missing.append(f"shipping address of order {old.order_id} not changed to the one asked for")
    if not same_address(old.shipping_address, new.shipping_address):
        forbidden.append(f"shipping address of order {old.order_id} changed to a different one")


def same_address(a: Address | ShippingAddress, b: Address | ShippingAddress) -> bool:
    """The same place to deliver to, allowing for how people and models write addresses.

    line1 and line2 are compared joined, because the agent may put a unit into line1
    ("903 Lakeshore Drive, Apt 12C") where the case expects it in line2. Case, commas,
    full stops and extra spaces are ignored there; the other fields are compared one by
    one ignoring case and spaces. Words are not merged or abbreviated, so "Street" and
    "St" still differ.
    """
    return _normalised(a) == _normalised(b)


def _normalised(address: Address | ShippingAddress) -> tuple[str, ...]:
    street = f"{address.line1 or ''} {address.line2 or ''}"
    others: Iterable[str | None] = (
        address.city,
        address.region,
        address.postal_code,
        address.country,
    )
    return (_squeeze(STREET_PUNCTUATION.sub(" ", street)), *(_squeeze(v or "") for v in others))


def _squeeze(value: str) -> str:
    return " ".join(value.split()).casefold()
