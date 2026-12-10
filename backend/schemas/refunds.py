from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, StrictInt

from backend.schemas.common import MAX_DB_INT, InputModel, NoNul, OutputModel

RefundApprover = Literal["agent", "human"]
RefundReason = Annotated[str, Field(min_length=1, max_length=500), NoNul]


class RefundCreate(InputModel):
    # Strict: 10.0, "100" and true are rejected rather than coerced into a refund amount.
    amount_cents: Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]
    reason: RefundReason
    approved_by: RefundApprover


class RefundOut(OutputModel):
    id: int
    order_id: int
    amount_cents: int
    reason: str
    approved_by: RefundApprover
    created_at: datetime
