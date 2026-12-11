from pydantic import BaseModel


class LoadResult(BaseModel):
    """Rows written per table by a reset or load."""

    customers: int
    addresses: int
    orders: int
    order_items: int
    refunds: int
    tickets: int
    ticket_replies: int
    ticket_notes: int
