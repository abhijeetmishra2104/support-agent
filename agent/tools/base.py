"""The pieces every tool shares: its context, its result and its definition.

A tool result is what the model reads next, so failures are short sentences with a code,
never exception text or a stack trace, and they never quote the arguments the model sent.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agent.tools.store_client import StoreClient


@dataclass(frozen=True)
class ToolContext:
    """What a handler may trust. The customer comes from the conversation, never the model."""

    customer_id: int
    store: StoreClient


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    data: Any = None
    error: str | None = None
    message: str | None = None

    def to_output(self) -> str:
        """The JSON string sent back to the model as the function call's output."""
        if self.ok:
            payload: dict[str, Any] = {"ok": True, "data": self.data}
        else:
            payload = {"ok": False, "error": self.error, "message": self.message}
        return json.dumps(payload, sort_keys=True)


Handler = Callable[[dict[str, Any], ToolContext], ToolResult]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler

    def definition(self) -> dict[str, Any]:
        """The Responses API function tool. Strict mode makes the model's arguments follow
        the schema; the handlers still validate them, because strict mode is not a promise."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": True,
        }


def no_parameters() -> dict[str, Any]:
    return {"type": "object", "properties": {}, "required": [], "additionalProperties": False}


def error_result(error: str, message: str) -> ToolResult:
    return ToolResult(ok=False, error=error, message=message)


# One result for "no such order" and "someone else's order", so the model, and through it
# the customer, cannot tell which order numbers exist.
ORDER_NOT_FOUND = error_result(
    "order_not_found", "No order with that number was found on this customer's account."
)
CUSTOMER_NOT_FOUND = error_result(
    "customer_not_found", "The signed-in customer's account could not be found in the store."
)
# Messages state facts only. What to tell the customer is decided by the system prompt,
# not by data the model reads, which is never a source of instructions.
STORE_UNAVAILABLE = error_result("store_unavailable", "The store could not be reached right now.")
INVALID_ARGUMENTS = error_result(
    "invalid_arguments",
    "The arguments were not one JSON object with exactly the parameters this tool defines.",
)
UNKNOWN_TOOL = error_result("unknown_tool", "There is no tool with that name.")
TOOL_FAILED = error_result("tool_failed", "The tool failed unexpectedly.")
# Results the loop gives calls it does not run, so every saved call still has an output.
TOOL_NOT_RUN = error_result("not_run", "The tool call was not run.")
TOO_MANY_TOOL_CALLS = error_result(
    "too_many_tool_calls", "Too many tool calls in one step; this call was not run."
)
