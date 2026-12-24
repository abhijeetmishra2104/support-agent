"""list_orders and get_order: the signed-in customer's orders, and only theirs."""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from agent.policy.refunds import refund_room
from agent.tools.base import (
    CUSTOMER_NOT_FOUND,
    INVALID_ARGUMENTS,
    ORDER_NOT_FOUND,
    STORE_UNAVAILABLE,
    Tool,
    ToolContext,
    ToolResult,
    no_parameters,
    order_facts,
)
from agent.tools.compact import compact_order
from agent.tools.store_client import MAX_DB_INT, StoreNotFound, StoreUnavailable


class GetOrderArgs(BaseModel):
    # Extra keys (a customer_id, say) are ignored rather than refused: they cannot change
    # whose data is read, and refusing would only make the model retry.
    model_config = ConfigDict(extra="ignore")

    # Strict: "1001", 1001.0 and true are refused instead of quietly becoming an id.
    order_id: Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]


def list_orders(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    # Takes no arguments: the orders listed are always the session customer's.
    try:
        orders = context.store.list_orders(context.customer_id)
    except StoreNotFound:
        return CUSTOMER_NOT_FOUND
    except StoreUnavailable:
        return STORE_UNAVAILABLE
    return ToolResult(ok=True, data=[compact_order(order) for order in orders])


def get_order(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    try:
        order_id = GetOrderArgs.model_validate(arguments).order_id
    except ValidationError:
        return INVALID_ARGUMENTS
    try:
        # The store serves any order by id, so the client checks it belongs to the session
        # customer. Someone else's order is StoreNotFound, the same as a missing one.
        order = context.store.get_order(order_id, owner_id=context.customer_id)
    except StoreNotFound:
        return ORDER_NOT_FOUND
    except StoreUnavailable:
        return STORE_UNAVAILABLE
    data = compact_order(order)
    # The policy's own reading of the refund rules for this order, so the model never works
    # out the 30-day window or the $100 limit itself: a small model got both wrong and
    # refused a refund the policy allows, without ever calling create_refund.
    data["refund_check"] = refund_room(order_facts(order), context.now()).text
    return ToolResult(ok=True, data=data)


LIST_ORDERS = Tool(
    name="list_orders",
    description=(
        "List the signed-in customer's orders, newest first: id, status, dates and totals."
    ),
    parameters=no_parameters(),
    handler=list_orders,
)

GET_ORDER = Tool(
    name="get_order",
    description=(
        "Get one of the signed-in customer's orders by its order number, with its items "
        "and shipping address. Returns order_not_found if the customer has no order with "
        "that number."
    ),
    parameters={
        "type": "object",
        "properties": {
            "order_id": {"type": "integer", "description": "The order number, e.g. 1001."}
        },
        "required": ["order_id"],
        "additionalProperties": False,
    },
    handler=get_order,
)
