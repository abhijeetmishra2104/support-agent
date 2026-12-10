from datetime import datetime
from typing import Literal

from backend.schemas.common import AddressOut, OutputModel

OrderStatus = Literal["placed", "shipped", "delivered", "cancelled"]


class OrderItemOut(OutputModel):
    id: int
    sku: str
    name: str
    quantity: int
    unit_price_cents: int
    line_total_cents: int


class OrderSummary(OutputModel):
    id: int
    customer_id: int
    status: OrderStatus
    placed_at: datetime
    shipped_at: datetime | None
    delivered_at: datetime | None
    total_cents: int
    refunded_cents: int


class OrderDetail(OrderSummary):
    items: list[OrderItemOut]
    shipping_address: AddressOut
