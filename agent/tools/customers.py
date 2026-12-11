"""get_customer: the signed-in customer's profile."""

from typing import Any

from agent.tools.base import (
    CUSTOMER_NOT_FOUND,
    STORE_UNAVAILABLE,
    Tool,
    ToolContext,
    ToolResult,
    no_parameters,
)
from agent.tools.store_client import StoreNotFound, StoreUnavailable


def get_customer(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    # The tool takes no arguments; anything the model sent, a customer_id included, is unused.
    try:
        customer = context.store.get_customer(context.customer_id)
    except StoreNotFound:
        return CUSTOMER_NOT_FOUND
    except StoreUnavailable:
        return STORE_UNAVAILABLE
    return ToolResult(ok=True, data=customer.model_dump(mode="json"))


GET_CUSTOMER = Tool(
    name="get_customer",
    description=(
        "Get the profile of the customer you are talking to: name, email and saved "
        "addresses. Takes no arguments; it always returns the signed-in customer."
    ),
    parameters=no_parameters(),
    handler=get_customer,
)
