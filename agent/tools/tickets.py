"""escalate_to_human: open a ticket so a person reviews the customer's request.

The ticket is always for the session customer. An order, when given, must be theirs:
it is read first, and someone else's order is "not found" with no ticket created.
The full handoff (structured summary, transcript, human replies) comes in a later feature.
"""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent.tools.base import (
    CUSTOMER_NOT_FOUND,
    INVALID_ARGUMENTS,
    ORDER_NOT_FOUND,
    STORE_UNAVAILABLE,
    OrderId,
    SafeText,
    Tool,
    ToolContext,
    ToolResult,
)
from agent.tools.store_client import StoreConflict, StoreNotFound, StoreUnavailable


class EscalateArgs(BaseModel):
    # Extra keys (a customer_id, say) are ignored: the ticket is always the session
    # customer's.
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    reason: Annotated[SafeText, Field(min_length=1, max_length=200)]
    # 1,000 characters leave room for every one of them to arrive JSON-escaped (six
    # characters each) inside the 10,000-character argument limit.
    summary: Annotated[SafeText, Field(min_length=1, max_length=1000)]
    order_id: OrderId | None = None


def escalate_to_human(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    try:
        args = EscalateArgs.model_validate(arguments)
    except ValidationError:
        return INVALID_ARGUMENTS
    if args.order_id is not None:
        checked = _check_order(args.order_id, context)
        if checked is not None:
            return checked
    try:
        ticket = context.store.create_ticket(
            customer_id=context.customer_id,
            order_id=args.order_id,
            reason=args.reason,
            summary=args.summary,
        )
    except (StoreNotFound, StoreConflict):
        # The order was just read as this customer's, so either answer means the customer
        # or the order is gone; say not found, as for any order that is not theirs.
        return ORDER_NOT_FOUND if args.order_id is not None else CUSTOMER_NOT_FOUND
    except StoreUnavailable:
        return STORE_UNAVAILABLE
    return ToolResult(ok=True, data={"ticket_id": ticket.id, "status": ticket.status})


def _check_order(order_id: int, context: ToolContext) -> ToolResult | None:
    """None if the order is the session customer's, else the result to return."""
    try:
        context.store.get_order(order_id, owner_id=context.customer_id)
    except StoreNotFound:
        return ORDER_NOT_FOUND
    except StoreUnavailable:
        return STORE_UNAVAILABLE
    return None


ESCALATE_TO_HUMAN = Tool(
    name="escalate_to_human",
    description=(
        "Hand the conversation to a human by opening a support ticket for the signed-in "
        "customer. Returns the ticket id and its status. Returns order_not_found if an order "
        "number is given and the customer has no order with that number."
    ),
    parameters={
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Why a human is needed, in a few words, e.g. the decision code "
                "refund_above_agent_limit or 'customer asked for a human' (at most 200 "
                "characters).",
            },
            "summary": {
                "type": "string",
                "description": "A short summary for the person who picks this up: what the "
                "customer wants, what was checked, what was tried, and why you stopped (at "
                "most 1000 characters).",
            },
            "order_id": {
                "type": ["integer", "null"],
                "description": "The order number this is about, or null if it is not about "
                "one order.",
            },
        },
        "required": ["reason", "summary", "order_id"],
        "additionalProperties": False,
    },
    handler=escalate_to_human,
)
