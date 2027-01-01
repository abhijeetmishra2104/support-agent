from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, model_validator

from backend.schemas.common import MAX_DB_INT, InputModel, NoNul, OutputModel

RefundApprover = Literal["agent", "human"]
RefundReason = Annotated[str, Field(min_length=1, max_length=500), NoNul]

IdempotencyKey = Annotated[str, Field(min_length=16, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]
# Ten years. Bounded so that counting back from today can never leave the calendar.
MAX_WINDOW_DAYS = 3650


class AgentLimits(InputModel):
    """What the agent may refund without a human. The caller sends its own numbers, so the
    store holds no second copy of the policy."""

    max_cents_per_order: Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]
    max_refunds_in_window: Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]
    window_days: Annotated[StrictInt, Field(ge=1, le=MAX_WINDOW_DAYS)]


class RefundCreate(InputModel):
    """Limits and a key are required when approved_by is "agent". A "human" refund must not
    carry limits, and may carry a key."""

    # Strict: 10.0, "100" and true are rejected rather than coerced into a refund amount.
    amount_cents: Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]
    reason: RefundReason
    approved_by: RefundApprover
    agent_limits: AgentLimits | None = None
    idempotency_key: IdempotencyKey | None = None

    @model_validator(mode="after")
    def _check_fields_for_approver(self) -> Self:
        # Fixed messages: they reach the caller, so they never quote what was sent.
        if self.approved_by == "human":
            if self.agent_limits is not None:
                # Ignoring them would let a caller believe a limit had been applied.
                raise ValueError("agent_limits must be left out when approved_by is human")
            return self
        if self.agent_limits is None:
            raise ValueError("agent_limits is required when approved_by is agent")
        if self.idempotency_key is None:
            raise ValueError("idempotency_key is required when approved_by is agent")
        return self


class RefundOut(OutputModel):
    id: int
    order_id: int
    amount_cents: int
    reason: str
    approved_by: RefundApprover
    created_at: datetime
