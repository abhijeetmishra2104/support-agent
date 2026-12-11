"""What the tools read from the store, and therefore everything the model can see.

The fields mirror the store's response bodies. Unknown fields are dropped, so a field the
store adds later never reaches the model until it is listed here on purpose.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

OrderStatus = Literal["placed", "shipped", "delivered", "cancelled"]


class View(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class AddressView(View):
    line1: str
    line2: str | None
    city: str
    region: str
    postal_code: str
    country: str


class CustomerView(View):
    id: int
    name: str
    email: str
    addresses: list[AddressView]


class OrderItemView(View):
    sku: str
    name: str
    quantity: int
    unit_price_cents: int
    line_total_cents: int


class OrderSummaryView(View):
    id: int
    customer_id: int
    status: OrderStatus
    placed_at: datetime
    shipped_at: datetime | None
    delivered_at: datetime | None
    total_cents: int
    refunded_cents: int


class OrderDetailView(OrderSummaryView):
    items: list[OrderItemView]
    shipping_address: AddressView


class RefundView(View):
    # The refund's reason text is left out: it is free text written in an earlier
    # conversation, and the policy needs only who approved the refund and when.
    id: int
    order_id: int
    amount_cents: int
    approved_by: Literal["agent", "human"]
    created_at: datetime


class TicketView(View):
    id: int
    customer_id: int
    order_id: int | None
    status: Literal["open", "closed"]
    created_at: datetime
