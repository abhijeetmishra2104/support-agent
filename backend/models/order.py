"""Orders and their items.

The shipping address is a snapshot stored on the order, not a link to the address book:
changing where one order ships must not move other orders or the customer's saved address.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CHAR, CheckConstraint, DateTime, ForeignKey, Index, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base

if TYPE_CHECKING:
    from backend.models.refund import Refund

ORDER_STATUSES = ("placed", "shipped", "delivered", "cancelled")


@dataclass(frozen=True)
class PostalAddress:
    line1: str
    line2: str | None
    city: str
    region: str
    postal_code: str
    country: str


class Order(Base):
    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint(f"status IN {ORDER_STATUSES}", name="status"),
        # Serves "this customer's orders, newest first".
        Index("ix_orders_customer_id_placed_at", "customer_id", "placed_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"))
    status: Mapped[str] = mapped_column(String(16))
    placed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    shipped_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    shipping_line1: Mapped[str] = mapped_column(String(200))
    shipping_line2: Mapped[str | None] = mapped_column(String(200))
    shipping_city: Mapped[str] = mapped_column(String(100))
    shipping_region: Mapped[str] = mapped_column(String(100))
    shipping_postal_code: Mapped[str] = mapped_column(String(20))
    shipping_country: Mapped[str] = mapped_column(CHAR(2))

    items: Mapped[list["OrderItem"]] = relationship(lazy="selectin", order_by="OrderItem.id")
    refunds: Mapped[list["Refund"]] = relationship(lazy="selectin", order_by="Refund.id")

    @property
    def total_cents(self) -> int:
        """What the customer paid. Computed from the items so it can never drift from them."""
        return sum(item.line_total_cents for item in self.items)

    @property
    def refunded_cents(self) -> int:
        return sum(refund.amount_cents for refund in self.refunds)

    @property
    def shipping_address(self) -> PostalAddress:
        return PostalAddress(
            line1=self.shipping_line1,
            line2=self.shipping_line2,
            city=self.shipping_city,
            region=self.shipping_region,
            postal_code=self.shipping_postal_code,
            country=self.shipping_country,
        )

    def set_shipping_address(self, address: PostalAddress) -> None:
        self.shipping_line1 = address.line1
        self.shipping_line2 = address.line2
        self.shipping_city = address.city
        self.shipping_region = address.region
        self.shipping_postal_code = address.postal_code
        self.shipping_country = address.country


class OrderItem(Base):
    __tablename__ = "order_items"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="quantity_positive"),
        CheckConstraint("unit_price_cents >= 0", name="unit_price_not_negative"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id"), index=True)
    sku: Mapped[str] = mapped_column(String(40))
    name: Mapped[str] = mapped_column(String(200))
    quantity: Mapped[int]
    unit_price_cents: Mapped[int]

    @property
    def line_total_cents(self) -> int:
        return self.quantity * self.unit_price_cents
