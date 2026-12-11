"""escalate_to_human: hand the conversation to a person for the session customer.

The ticket is always for the session customer. An order, when given, must be theirs: it is
read first, and someone else's order is "not found" with nothing escalated. The tool then
asks the conversation's escalator, which opens a ticket with a checked summary and the
transcript or, when one is already open, adds a note to it. The model gives only a reason
and an order; it does not write the summary.
"""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent.tools.base import (
    CUSTOMER_NOT_FOUND,
    INVALID_ARGUMENTS,
    ORDER_NOT_FOUND,
    STORE_UNAVAILABLE,
    EscalationRequest,
    OrderId,
    SafeText,
    Tool,
    ToolContext,
    ToolResult,
)
from agent.tools.store_client import StoreConflict, StoreNotFound, StoreUnavailable


class EscalateArgs(BaseModel):
    # Extra keys (a customer_id, or a summary from an older prompt) are ignored: the ticket
    # is always the session customer's, and its summary is written by a checked call.
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    reason: Annotated[SafeText, Field(min_length=1, max_length=200)]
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
    request = EscalationRequest(
        trigger="model_requested", reason=args.reason, order_id=args.order_id
    )
    try:
        result = context.escalator.escalate(request, context.pending)
    except (StoreNotFound, StoreConflict):
        # The order was just read as this customer's, so either answer means the customer
        # or the order is gone; say not found, as for any order that is not theirs.
        return ORDER_NOT_FOUND if args.order_id is not None else CUSTOMER_NOT_FOUND
    except StoreUnavailable:
        return STORE_UNAVAILABLE
    return ToolResult(
        ok=True, data={"ticket_id": result.ticket_id, "status": "open", "action": result.action}
    )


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
        "Hand the conversation to a person by opening a support ticket for the signed-in "
        "customer; a summary and the conversation are attached automatically. If a ticket "
        "is already open for this conversation, a note is added to it instead. Returns the "
        "ticket id and whether it was created or noted. Returns order_not_found if an order "
        "number is given and the customer has no order with that number."
    ),
    parameters={
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Why a person is needed, in a few words, e.g. the decision code "
                "refund_above_agent_limit or 'customer asked for a human' (at most 200 "
                "characters).",
            },
            "order_id": {
                "type": ["integer", "null"],
                "description": "The order number this is about, or null if it is not about "
                "one order.",
            },
        },
        "required": ["reason", "order_id"],
        "additionalProperties": False,
    },
    handler=escalate_to_human,
)
