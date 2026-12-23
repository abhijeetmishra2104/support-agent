"""The tools the model may call, and the one entry point that runs them.

run_tool is where model output meets our code, so it trusts nothing: the tool name must be
registered, the arguments must be one JSON object of bounded size, and each handler
validates its own fields. Every outcome, including a crash, becomes a ToolResult.

While a person has the case, tools that change an order are refused here, in code, before
anything else about the call is looked at. A write that is allowed runs holding the lock
escalations take, so the conversation cannot be escalated halfway through it.
"""

import json
import logging
from collections.abc import Collection
from typing import Any

from agent.tools.addresses import CHANGE_SHIPPING_ADDRESS
from agent.tools.base import (
    CASE_WITH_HUMAN,
    INVALID_ARGUMENTS,
    TOOL_FAILED,
    UNKNOWN_TOOL,
    Tool,
    ToolContext,
    ToolResult,
)
from agent.tools.customers import GET_CUSTOMER
from agent.tools.memory import FORGET_MEMORY, SEARCH_MEMORY
from agent.tools.orders import GET_ORDER, LIST_ORDERS
from agent.tools.refunds import CREATE_REFUND
from agent.tools.tickets import ESCALATE_TO_HUMAN

logger = logging.getLogger(__name__)

TOOLS: tuple[Tool, ...] = (
    GET_CUSTOMER,
    LIST_ORDERS,
    GET_ORDER,
    CREATE_REFUND,
    CHANGE_SHIPPING_ADDRESS,
    ESCALATE_TO_HUMAN,
    SEARCH_MEMORY,
    FORGET_MEMORY,
)
# Real arguments are a few dozen characters; the cap keeps a runaway model from making us
# parse megabytes.
MAX_ARGUMENTS_LENGTH = 10_000

_BY_NAME = {tool.name: tool for tool in TOOLS}


def tool_definitions(leave_out: Collection[str] = ()) -> list[dict[str, Any]]:
    """The definitions sent to the model. Leaving a tool out only saves its tokens where it
    is of no use: run_tool still runs every registered tool, so a call to one left out gets
    the tool's own answer (such as memory_unavailable), not unknown_tool."""
    return [tool.definition() for tool in TOOLS if tool.name not in leave_out]


def is_write(name: str) -> bool:
    """Whether the named tool changes an order. An unknown name is not a write."""
    tool = _BY_NAME.get(name)
    return tool is not None and tool.writes


def run_tool(name: str, arguments: str, context: ToolContext) -> ToolResult:
    tool = _BY_NAME.get(name)
    if tool is None:
        return UNKNOWN_TOOL
    try:
        if not tool.writes:
            return _call(tool, arguments, context)
        # Before the arguments are even parsed: an escalated conversation gets the same
        # answer for every write, and the store is never asked. If the state cannot be
        # read, or the escalator has no guard, the exception below makes it TOOL_FAILED, so
        # the write fails closed.
        with context.escalator.write_guard() as escalated:
            if escalated:
                return CASE_WITH_HUMAN
            return _call(tool, arguments, context)
    except Exception:
        # The model gets a fixed message; the traceback goes to the log for us.
        logger.warning("Tool %s failed unexpectedly", tool.name, exc_info=True)
        return TOOL_FAILED


def _call(tool: Tool, arguments: str, context: ToolContext) -> ToolResult:
    parsed = _parse_arguments(arguments)
    if parsed is None:
        return INVALID_ARGUMENTS
    return tool.handler(parsed, context)


def _parse_arguments(arguments: str) -> dict[str, Any] | None:
    if len(arguments) > MAX_ARGUMENTS_LENGTH:
        return None
    try:
        parsed = json.loads(arguments)
    except (ValueError, RecursionError):  # RecursionError: deeply nested arrays
        return None
    return parsed if isinstance(parsed, dict) else None
