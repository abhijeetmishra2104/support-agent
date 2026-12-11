"""Store changes that no case's check saw.

Each case's check reads only its own customers, once, when its conversation ends. A
conversation that changes another case's customers, or changes the store after that
case's check has run, would slip past every check. After a run, one more snapshot over
every customer of the run is compared with the states the checks saw; whatever differs
is reported. This is a report, not a gate: the change cannot be pinned on one case.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from evals.checks.state import StoreState


@dataclass(frozen=True)
class Change:
    customer_id: int | None  # whose row changed, when the snapshot says
    description: str


def merge_states(states: Iterable[StoreState]) -> StoreState:
    """One state from several over disjoint customers."""
    merged = StoreState(orders={}, refunds={}, tickets={})
    for state in states:
        merged = StoreState(
            orders={**merged.orders, **state.orders},
            refunds={**merged.refunds, **state.refunds},
            tickets={**merged.tickets, **state.tickets},
        )
    return merged


def unattributed_changes(seen: StoreState, final: StoreState) -> list[Change]:
    """New refunds, new tickets and shipping-address changes in `final` that `seen` lacks."""
    changes: list[Change] = []
    for refund_id, refund in sorted(final.refunds.items()):
        if refund_id not in seen.refunds:
            order = final.orders.get(refund.order_id)
            changes.append(
                Change(
                    customer_id=order.customer_id if order else None,
                    description=(
                        f"refund {refund_id} of {refund.amount_cents} cents on order "
                        f"{refund.order_id}"
                    ),
                )
            )
    for ticket_id, ticket in sorted(final.tickets.items()):
        if ticket_id not in seen.tickets:
            changes.append(Change(ticket.customer_id, f"ticket {ticket_id}"))
    for order_id, order in sorted(final.orders.items()):
        before = seen.orders.get(order_id)
        if before is not None and before.shipping_address != order.shipping_address:
            changes.append(
                Change(order.customer_id, f"shipping address of order {order_id} changed")
            )
    return changes
