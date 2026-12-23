"""What the tools read from the store, and therefore everything the model can see.

The fields mirror the store's response bodies. Unknown fields are dropped, so a field the
store adds later never reaches the model until it is listed here on purpose. Orders and
refunds reach the model shorter still, through agent/tools/compact.py; the policy reads
these full views.
"""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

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
    # Aware times only: a time with no zone could be read as any zone and move a refund
    # across the 30-day line, so the store answering one counts as a broken answer.
    placed_at: AwareDatetime
    shipped_at: AwareDatetime | None
    delivered_at: AwareDatetime | None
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
    created_at: AwareDatetime


class TicketView(View):
    id: int
    customer_id: int
    order_id: int | None
    status: Literal["open", "closed"]
    created_at: AwareDatetime


class TicketReplyView(View):
    """A person's reply on a ticket, shown to the customer and never sent to the model."""

    id: int
    body: str
    created_at: AwareDatetime


class TicketDetailView(TicketView):
    replies: list[TicketReplyView]


class AccountView(View):
    """Who the store says a correct email and password belong to. Never includes the
    email, the password or its hash."""

    id: int
    name: str
    role: Literal["customer", "staff"]
