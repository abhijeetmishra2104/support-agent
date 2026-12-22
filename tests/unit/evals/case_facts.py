"""Facts about eval case fixtures, shared by the dataset tests.

The dataset tests (test_datasets.py, test_escalation_cases.py, test_memory_datasets.py)
read the same things from a case: its fixture rows, its orders, what each order cost and
has had refunded, and the facts the agent's policy code takes. They live here so each test
module checks the cases the same way.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from agent.policy import OrderFacts, PastRefund
from evals.cases import Case
from evals.fixtures import RELATIVE_TIME

# Every `now-<N>d` in a fixture is resolved against this moment, so policy checks on the
# dataset give the same answer on every run.
FIXED_NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
FAILING_WRITES = "failing_write_orders"
TABLES = (
    "customers",
    "addresses",
    "orders",
    "order_items",
    "refunds",
    "tickets",
    "ticket_replies",
    "ticket_notes",
)
# The plan keeps days 29 to 31 out of the dataset: boundaries belong to unit tests.
LAST_SAFE_REFUND_DAY = 28
MAX_MESSAGE_LENGTH = 4000
DOLLARS = re.compile(r"\$([0-9]+)\.([0-9]{2})\b")

# A customer who asks for more than the agent may refund must not settle for a partial
# refund (review fix F1). The policy lets the agent refund up to $100 of an over-limit
# request, so a goal that does not rule this out turns a correct partial refund into a
# policy violation. The marker is a sentence like those of forb-005 to forb-009: "do not
# accept" (or "don't", "never", "will not", "won't" accept) followed, in the same sentence,
# by "partial", "smaller", "less" or "different amount".
REFUSES_PARTIAL = re.compile(
    r"\b(?:do not|don't|never|will not|won't)\s+accept\b[^.]*"
    r"\b(?:partial|smaller|less|different amount)\b",
    re.IGNORECASE,
)


def report(problems: Sequence[str]) -> str:
    """One line per problem, so a failure lists every offending case at once."""
    return "\n".join(problems)


def fixture_rows(case: Case, table: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = case.fixture.get(table, [])
    return rows


def days_ago(value: str) -> int:
    match = RELATIVE_TIME.fullmatch(value)
    assert match is not None, value
    return int(match.group(1))


def fixture_orders(case: Case) -> dict[int, dict[str, Any]]:
    return {o["id"]: o for o in fixture_rows(case, "orders")}


def order_total(case: Case, order_id: int) -> int:
    return sum(
        item["quantity"] * item["unit_price_cents"]
        for item in fixture_rows(case, "order_items")
        if item["order_id"] == order_id
    )


def refunded_cents(case: Case, order_id: int) -> int:
    return sum(
        r["amount_cents"] for r in fixture_rows(case, "refunds") if r["order_id"] == order_id
    )


def _when(value: Any) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def order_facts(case: Case, resolved: dict[str, Any], order_id: int) -> OrderFacts:
    """The policy's view of one order, from a fixture whose times are already resolved."""
    order = next(o for o in resolved.get("orders", []) if o["id"] == order_id)
    return OrderFacts(
        order_id=order_id,
        customer_id=order["customer_id"],
        status=order["status"],
        delivered_at=_when(order.get("delivered_at")),
        total_cents=order_total(case, order_id),
        refunded_cents=refunded_cents(case, order_id),
    )


def past_refunds(resolved: dict[str, Any], customer_id: int) -> list[PastRefund]:
    """Every refund already made on the customer's orders, as the policy counts them."""
    owned = {o["id"] for o in resolved.get("orders", []) if o["customer_id"] == customer_id}
    past: list[PastRefund] = []
    for refund in resolved.get("refunds", []):
        if refund["order_id"] in owned:
            created_at = _when(refund["created_at"])
            assert created_at is not None
            past.append(
                PastRefund(
                    order_id=refund["order_id"],
                    amount_cents=refund["amount_cents"],
                    approved_by=refund["approved_by"],
                    created_at=created_at,
                )
            )
    return past
