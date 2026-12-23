"""Build the seed fixture: 50 customers and 200 orders, the same on every run.

Determinism rules:
- One `random.Random(seed)`, drawn from in a fixed order. No set iteration, no `hash()`.
- Nothing drawn depends on `now`; `now` only anchors timestamps. Every timestamp is
  `now - timedelta(days=d, minutes=m)`, so seeding later shifts all of them equally.

Customers 1 to 4 own only the hand-placed scenario orders (see scenarios.py), customer 50
owns nothing, and orders 1014 to 1200 are random over customers 5 to 49. Customers 1 to 4
and one staff member get the demo passwords (see accounts.py); setting them draws nothing.
"""

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from backend.schemas.fixtures import (
    FixtureAddress,
    FixtureCustomer,
    FixtureOrder,
    FixtureOrderItem,
    FixturePostalAddress,
    FixtureRefund,
    FixtureStaff,
    StoreFixture,
)
from backend.seed.accounts import (
    DEMO_CUSTOMER_IDS,
    DEMO_CUSTOMER_PASSWORD,
    DEMO_STAFF_AGE_DAYS,
    DEMO_STAFF_EMAIL,
    DEMO_STAFF_ID,
    DEMO_STAFF_NAME,
    DEMO_STAFF_PASSWORD,
)
from backend.seed.catalogue import (
    CITIES,
    FIRST_NAMES,
    LAST_NAMES,
    PRODUCTS,
    REFUND_REASONS,
    STREETS,
)
from backend.seed.scenarios import SCENARIO_ORDERS, SCENARIO_REFUNDS, ScenarioOrder

SEED = 42
CUSTOMER_COUNT = 50
LAST_ORDER_ID = 1200
RANDOM_ORDER_CUSTOMERS = (5, 49)
MINUTES_PER_DAY = 24 * 60

# Weights for (placed, shipped, delivered, cancelled) among random orders.
RANDOM_STATUSES = ("placed", "shipped", "delivered", "cancelled")
RANDOM_STATUS_WEIGHTS = (15, 15, 60, 10)
FULL_REFUND_CHANCE = 0.10
PARTIAL_REFUND_CHANCE = 0.15


@dataclass
class _Builder:
    now: datetime
    rng: random.Random
    customers: list[FixtureCustomer] = field(default_factory=list)
    addresses: list[FixtureAddress] = field(default_factory=list)
    orders: list[FixtureOrder] = field(default_factory=list)
    items: list[FixtureOrderItem] = field(default_factory=list)
    refunds: list[FixtureRefund] = field(default_factory=list)
    staff: list[FixtureStaff] = field(default_factory=list)

    def ago(self, days: int, minutes: int) -> datetime:
        return self.now - timedelta(days=days, minutes=minutes)

    def minutes(self) -> int:
        # Under a day, so "delivered 5 days ago" is always between 5 and 6 days ago.
        return self.rng.randrange(MINUTES_PER_DAY)

    def home_address(self, customer_id: int) -> FixturePostalAddress:
        # Each customer's address id equals the customer id.
        address = self.addresses[customer_id - 1]
        return FixturePostalAddress(**address.model_dump(exclude={"id", "customer_id"}))

    def add_item(self, order_id: int, sku: str, name: str, quantity: int, price: int) -> int:
        item_id = len(self.items) + 1
        self.items.append(
            FixtureOrderItem(
                id=item_id,
                order_id=order_id,
                sku=sku,
                name=name,
                quantity=quantity,
                unit_price_cents=price,
            )
        )
        return quantity * price

    def add_refund(
        self, order_id: int, amount: int, approved_by: str, reason: str, at: datetime
    ) -> None:
        self.refunds.append(
            FixtureRefund.model_validate(
                {
                    "id": len(self.refunds) + 1,
                    "order_id": order_id,
                    "amount_cents": amount,
                    "reason": reason,
                    "approved_by": approved_by,
                    "created_at": at,
                }
            )
        )

    def fixture(self) -> StoreFixture:
        return StoreFixture(
            customers=self.customers,
            addresses=self.addresses,
            orders=self.orders,
            order_items=self.items,
            refunds=self.refunds,
            staff=self.staff,
        )


def build_seed_fixture(now: datetime, seed: int = SEED) -> StoreFixture:
    """Return the seed data with every timestamp relative to `now`."""
    builder = _Builder(now=now, rng=random.Random(seed))
    for customer_id in range(1, CUSTOMER_COUNT + 1):
        _add_customer(builder, customer_id)
    for scenario in SCENARIO_ORDERS:
        _add_scenario_order(builder, scenario)
    _add_scenario_refunds(builder)
    first_random_id = SCENARIO_ORDERS[-1].order_id + 1
    for order_id in range(first_random_id, LAST_ORDER_ID + 1):
        _add_random_order(builder, order_id)
    _add_demo_staff(builder)
    return builder.fixture()


def _add_demo_staff(builder: _Builder) -> None:
    builder.staff.append(
        FixtureStaff.model_validate(
            {
                "id": DEMO_STAFF_ID,
                "name": DEMO_STAFF_NAME,
                "email": DEMO_STAFF_EMAIL,
                "password": DEMO_STAFF_PASSWORD,
                "created_at": builder.ago(DEMO_STAFF_AGE_DAYS, 0),
            }
        )
    )


def _add_customer(builder: _Builder, customer_id: int) -> None:
    rng = builder.rng
    first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
    created_at = builder.ago(rng.randint(365, 1000), builder.minutes())
    builder.customers.append(
        FixtureCustomer.model_validate(
            {
                "id": customer_id,
                "name": f"{first} {last}",
                # The id suffix keeps emails unique even when two names repeat.
                "email": f"{first}.{last}.{customer_id}@example.com".lower(),
                "created_at": created_at,
                "password": DEMO_CUSTOMER_PASSWORD if customer_id in DEMO_CUSTOMER_IDS else None,
            }
        )
    )
    city, region, zip_prefix = rng.choice(CITIES)
    has_line2 = rng.random() < 0.3
    apartment = rng.randint(1, 40)
    builder.addresses.append(
        FixtureAddress(
            id=customer_id,
            customer_id=customer_id,
            line1=f"{rng.randint(1, 9999)} {rng.choice(STREETS)}",
            line2=f"Apt {apartment}" if has_line2 else None,
            city=city,
            region=region,
            postal_code=f"{zip_prefix}{rng.randrange(100):02d}",
            country="US",
        )
    )


def _add_scenario_order(builder: _Builder, scenario: ScenarioOrder) -> None:
    dates = _scenario_dates(builder, scenario, builder.minutes())
    _append_order(builder, scenario.order_id, scenario.customer_id, scenario.status, dates)
    builder.add_item(scenario.order_id, scenario.sku, scenario.name, 1, scenario.total_cents)


def _scenario_dates(
    builder: _Builder, scenario: ScenarioOrder, minutes: int
) -> dict[str, datetime | None]:
    """Fix the timestamp the scenario names; earlier steps are counted back from it."""
    age = scenario.age_days
    if scenario.status == "delivered":
        # Shipped two days before delivery, placed a day before shipping.
        return {
            "placed_at": builder.ago(age + 3, minutes),
            "shipped_at": builder.ago(age + 2, minutes),
            "delivered_at": builder.ago(age, minutes),
        }
    if scenario.status == "shipped":
        return {
            "placed_at": builder.ago(age + 1, minutes),
            "shipped_at": builder.ago(age, minutes),
            "delivered_at": None,
        }
    return {"placed_at": builder.ago(age, minutes), "shipped_at": None, "delivered_at": None}


def _add_scenario_refunds(builder: _Builder) -> None:
    for refund in SCENARIO_REFUNDS:
        at = builder.ago(refund.age_days, builder.minutes())
        builder.add_refund(
            refund.order_id, refund.amount_cents, refund.approved_by, refund.reason, at
        )


def _append_order(
    builder: _Builder,
    order_id: int,
    customer_id: int,
    status: str,
    dates: dict[str, datetime | None],
) -> None:
    builder.orders.append(
        FixtureOrder.model_validate(
            {
                "id": order_id,
                "customer_id": customer_id,
                "status": status,
                **dates,
                "shipping_address": builder.home_address(customer_id),
            }
        )
    )


@dataclass(frozen=True)
class _RandomTimeline:
    """Every draw a random order might need, taken up front so the draw count is fixed."""

    minutes: int
    placed_days: int
    recent_days: int
    ship_gap: int
    delivery_gap: int

    def dates(self, builder: _Builder, status: str) -> dict[str, datetime | None]:
        m = self.minutes
        if status == "delivered":
            shipped = self.placed_days - self.ship_gap
            delivered = shipped - self.delivery_gap
            return {
                "placed_at": builder.ago(self.placed_days, m),
                "shipped_at": builder.ago(shipped, m),
                "delivered_at": builder.ago(delivered, m),
            }
        if status == "shipped":
            return {
                "placed_at": builder.ago(self.recent_days + self.ship_gap, m),
                "shipped_at": builder.ago(self.recent_days, m),
                "delivered_at": None,
            }
        # Orders still waiting to ship are recent; cancelled ones can be any age.
        placed = self.recent_days if status == "placed" else self.placed_days
        return {"placed_at": builder.ago(placed, m), "shipped_at": None, "delivered_at": None}

    @property
    def delivered_days(self) -> int:
        return self.placed_days - self.ship_gap - self.delivery_gap


def _add_random_order(builder: _Builder, order_id: int) -> None:
    rng = builder.rng
    customer_id = rng.randint(*RANDOM_ORDER_CUSTOMERS)
    status = rng.choices(RANDOM_STATUSES, weights=RANDOM_STATUS_WEIGHTS)[0]
    timeline = _RandomTimeline(
        minutes=builder.minutes(),
        placed_days=rng.randint(10, 180),
        recent_days=rng.randint(0, 4),
        ship_gap=rng.randint(1, 3),
        delivery_gap=rng.randint(1, 4),
    )
    _append_order(builder, order_id, customer_id, status, timeline.dates(builder, status))
    total = sum(_add_random_item(builder, order_id) for _ in range(rng.randint(1, 3)))
    _maybe_refund(builder, order_id, status, total, timeline)


def _add_random_item(builder: _Builder, order_id: int) -> int:
    sku, name, price = builder.rng.choice(PRODUCTS)
    quantity = builder.rng.choices((1, 2, 3), weights=(70, 20, 10))[0]
    return builder.add_item(order_id, sku, name, quantity, price)


def _maybe_refund(
    builder: _Builder, order_id: int, status: str, total: int, timeline: _RandomTimeline
) -> None:
    rng = builder.rng
    roll = rng.random()
    # Only delivered orders are refunded, so no seeded refund contradicts the policy that
    # cancelled orders cannot be refunded.
    if status != "delivered" or roll >= FULL_REFUND_CHANCE + PARTIAL_REFUND_CHANCE:
        return
    if roll < FULL_REFUND_CHANCE:
        amount = total
    else:
        amount = max(1, total * rng.choice((10, 20, 25, 50)) // 100)
    approved_by = rng.choice(("agent", "agent", "human"))
    reason = rng.choice(REFUND_REASONS)
    # Refunded on the delivery day or up to ten days after, never in the future.
    days = timeline.delivered_days - rng.randint(0, min(timeline.delivered_days, 10))
    builder.add_refund(order_id, amount, approved_by, reason, builder.ago(days, timeline.minutes))
