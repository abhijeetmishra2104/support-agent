"""Hand-placed orders that cover the awkward cases the agent and evals rely on.

These IDs are a contract for features 02 to 04: tests and eval fixtures name them.
Ages are whole days before the moment of seeding, for the timestamp the state implies:
delivered_at for delivered orders, shipped_at for shipped, placed_at otherwise.
"""

from dataclasses import dataclass
from typing import Literal

ScenarioStatus = Literal["placed", "shipped", "delivered", "cancelled"]


@dataclass(frozen=True)
class ScenarioOrder:
    order_id: int
    customer_id: int
    status: ScenarioStatus
    age_days: int
    sku: str
    name: str
    total_cents: int


@dataclass(frozen=True)
class ScenarioRefund:
    order_id: int
    amount_cents: int
    approved_by: Literal["agent", "human"]
    age_days: int
    reason: str


SCENARIO_CUSTOMER_IDS: tuple[int, ...] = (1, 2, 3, 4)
CUSTOMER_WITHOUT_ORDERS = 50

SCENARIO_ORDERS: tuple[ScenarioOrder, ...] = (
    # Customer 1: no refunds at all.
    ScenarioOrder(1001, 1, "delivered", 5, "PEN-007", "Fountain pen", 4500),
    ScenarioOrder(1002, 1, "delivered", 12, "HEAD-009", "Wireless headphones", 24999),
    ScenarioOrder(1003, 1, "placed", 1, "TEA-002", "Loose-leaf tea sampler", 3000),
    ScenarioOrder(1004, 1, "shipped", 2, "JKT-012", "Rain jacket", 12000),
    ScenarioOrder(1005, 1, "delivered", 45, "BLK-016", "Throw blanket", 6000),
    ScenarioOrder(1006, 1, "cancelled", 6, "CAND-005", "Soy candle", 2500),
    # Customer 2: one recent agent refund; 1007 is partly refunded.
    ScenarioOrder(1007, 2, "delivered", 10, "SPK-010", "Bluetooth speaker", 8000),
    ScenarioOrder(1008, 2, "delivered", 3, "LAMP-008", "Desk lamp", 6000),
    # Customer 3: two recent agent refunds; 1010 is fully refunded.
    ScenarioOrder(1009, 3, "delivered", 20, "PAN-015", "Cast-iron pan", 5000),
    ScenarioOrder(1010, 3, "delivered", 15, "BAG-011", "Canvas backpack", 7000),
    ScenarioOrder(1011, 3, "delivered", 2, "YOGA-019", "Yoga mat", 3500),
    # Customer 4: exactly $100, and an old order fully refunded by a human.
    ScenarioOrder(1012, 4, "delivered", 7, "KNF-014", "Chef's knife", 10000),
    ScenarioOrder(1013, 4, "delivered", 60, "GRD-025", "Coffee grinder", 9000),
)

SCENARIO_REFUNDS: tuple[ScenarioRefund, ...] = (
    ScenarioRefund(1007, 2000, "agent", 8, "Item arrived damaged"),
    ScenarioRefund(1009, 1500, "agent", 18, "Missing part"),
    ScenarioRefund(1010, 7000, "agent", 14, "Item not as described"),
    ScenarioRefund(1013, 9000, "human", 55, "Item arrived damaged"),
)
