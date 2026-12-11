"""Tool definitions and run_tool: model arguments are never trusted."""

import json
import logging
from typing import Any, cast

import pytest

from agent.policy.decisions import Denied, MustEscalate
from agent.tools import MAX_ARGUMENTS_LENGTH, TOOLS, run_tool, tool_definitions
from agent.tools import base as tools_base
from agent.tools.base import (
    ORDER_NOT_FOUND,
    STORE_UNAVAILABLE,
    ToolContext,
    ToolResult,
    decision_result,
)
from agent.tools.store_client import StoreClient
from tests.agent_fakes import default_store, tool_context

TOOL_NAMES = (
    "get_customer",
    "list_orders",
    "get_order",
    "create_refund",
    "change_shipping_address",
    "escalate_to_human",
)
INTERNAL_DETAIL = "pool exhausted at 0x7f3a internal"


def _padded_arguments(length: int) -> str:
    """A valid get_order argument object of exactly `length` characters."""
    prefix = '{"order_id": 1001, "pad": "'
    suffix = '"}'
    return prefix + "x" * (length - len(prefix) - len(suffix)) + suffix


# Definitions


def test_tools_are_the_three_lookups_then_refund_address_and_escalation() -> None:
    assert [d["name"] for d in tool_definitions()] == list(TOOL_NAMES)


def test_tool_definitions_come_from_the_registered_tools() -> None:
    assert [tool.definition() for tool in TOOLS] == tool_definitions()


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_tool_schemas_have_no_customer_id_and_are_strict(name: str) -> None:
    definition = next(d for d in tool_definitions() if d["name"] == name)
    parameters = definition["parameters"]

    assert definition["type"] == "function"
    assert definition["strict"] is True
    assert definition["description"]
    assert parameters["type"] == "object"
    assert parameters["additionalProperties"] is False
    assert set(parameters["required"]) == set(parameters["properties"])
    assert "customer_id" not in json.dumps(definition)


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_no_tool_lets_the_model_choose_who_approved_a_refund(name: str) -> None:
    definition = next(d for d in tool_definitions() if d["name"] == name)

    assert "approved_by" not in json.dumps(definition)


def _properties(name: str) -> dict[str, Any]:
    definition = next(d for d in tool_definitions() if d["name"] == name)
    properties: dict[str, Any] = definition["parameters"]["properties"]
    return properties


@pytest.mark.parametrize("name", ["get_customer", "list_orders"])
def test_customer_tools_take_no_arguments(name: str) -> None:
    definition = next(d for d in tool_definitions() if d["name"] == name)

    assert definition["parameters"]["properties"] == {}
    assert definition["parameters"]["required"] == []


def test_get_order_takes_only_an_integer_order_id() -> None:
    definition = next(d for d in tool_definitions() if d["name"] == "get_order")
    properties = definition["parameters"]["properties"]

    assert list(properties) == ["order_id"]
    assert properties["order_id"]["type"] == "integer"


def test_create_refund_takes_an_order_an_amount_in_cents_and_a_reason() -> None:
    properties = _properties("create_refund")

    assert {name: p["type"] for name, p in properties.items()} == {
        "order_id": "integer",
        "amount_cents": "integer",
        "reason": "string",
    }


def test_change_shipping_address_takes_an_order_and_the_address_fields() -> None:
    properties = _properties("change_shipping_address")

    assert {name: p["type"] for name, p in properties.items()} == {
        "order_id": "integer",
        "line1": "string",
        "line2": ["string", "null"],
        "city": "string",
        "region": "string",
        "postal_code": "string",
        "country": "string",
    }


def test_escalate_to_human_takes_a_reason_a_summary_and_an_optional_order() -> None:
    properties = _properties("escalate_to_human")

    assert {name: p["type"] for name, p in properties.items()} == {
        "reason": "string",
        "summary": "string",
        "order_id": ["integer", "null"],
    }


# Results


def test_successful_result_serialises_ok_and_data_with_sorted_keys() -> None:
    result = ToolResult(ok=True, data={"b": 1, "a": [2]})

    assert result.to_output() == json.dumps(
        {"ok": True, "data": {"b": 1, "a": [2]}}, sort_keys=True
    )


def test_error_result_serialises_ok_error_and_message() -> None:
    result = ToolResult(ok=False, error="some_code", message="What happened.")

    assert result.to_output() == json.dumps(
        {"ok": False, "error": "some_code", "message": "What happened."}, sort_keys=True
    )


def test_result_without_a_decision_has_no_decision_key() -> None:
    assert "decision" not in json.loads(ToolResult(ok=True, data=1).to_output())
    assert "decision" not in json.loads(ORDER_NOT_FOUND.to_output())


def test_allowed_result_serialises_its_decision() -> None:
    result = ToolResult(ok=True, data={"id": 1}, decision="Allowed")

    assert result.to_output() == json.dumps(
        {"ok": True, "data": {"id": 1}, "decision": "Allowed"}, sort_keys=True
    )


def test_refused_result_serialises_its_decision() -> None:
    result = ToolResult(ok=False, error="code", message="Why.", decision="MustEscalate")

    assert result.to_output() == json.dumps(
        {"ok": False, "error": "code", "message": "Why.", "decision": "MustEscalate"},
        sort_keys=True,
    )


@pytest.mark.parametrize(
    ("decision", "name"),
    [
        (Denied(code="order_cancelled", reason="Order 1001 is cancelled."), "Denied"),
        (MustEscalate(code="refund_above_agent_limit", reason="Above $100.00."), "MustEscalate"),
    ],
)
def test_decision_result_carries_the_code_reason_and_decision(
    decision: Denied | MustEscalate, name: str
) -> None:
    result = decision_result(decision)

    assert result == ToolResult(
        ok=False,
        error=decision.code,
        message=decision.reason,
        decision=name,  # type: ignore[arg-type]
    )


def test_store_unavailable_result_says_the_store_cannot_be_reached_right_now() -> None:
    assert STORE_UNAVAILABLE.ok is False
    assert STORE_UNAVAILABLE.error == "store_unavailable"
    assert STORE_UNAVAILABLE.message is not None
    assert STORE_UNAVAILABLE.message.startswith("The store could not be reached right now")


def test_store_unavailable_message_states_only_the_fact() -> None:
    # What to tell the customer belongs in the system prompt, not in data the model reads.
    assert STORE_UNAVAILABLE.message == "The store could not be reached right now."


# Every error a tool can return, found by scanning the module, so a new one is covered too.
ERROR_RESULTS = {
    value.error: value
    for value in vars(tools_base).values()
    if isinstance(value, ToolResult) and not value.ok
}
INSTRUCTION_PHRASES = ("tell", "use only", "you should", "please")


def test_the_error_results_are_found() -> None:
    assert {
        "order_not_found",
        "store_unavailable",
        "invalid_arguments",
        "invalid_amount",
        "unknown_tool",
    } <= set(ERROR_RESULTS)


@pytest.mark.parametrize("error", sorted(str(code) for code in ERROR_RESULTS))
def test_tool_error_messages_state_facts_not_instructions(error: str) -> None:
    message = (ERROR_RESULTS[error].message or "").lower()

    assert message
    assert [phrase for phrase in INSTRUCTION_PHRASES if phrase in message] == []


def test_order_not_found_is_an_error_result_with_a_message() -> None:
    assert ORDER_NOT_FOUND.ok is False
    assert ORDER_NOT_FOUND.error
    assert ORDER_NOT_FOUND.message


# Arguments the model should not have sent


@pytest.mark.parametrize("name", TOOL_NAMES)
@pytest.mark.parametrize(
    "arguments",
    ["{not json", "", "[1001]", "1001", '"order 1001"', "null"],
    ids=["malformed", "empty", "array", "number", "string", "null"],
)
def test_arguments_that_are_not_a_json_object_are_rejected(name: str, arguments: str) -> None:
    store = default_store()

    result = run_tool(name, arguments, tool_context(1, store.transport))

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert store.requests == []


def test_argument_length_limit_is_ten_thousand_characters() -> None:
    assert MAX_ARGUMENTS_LENGTH == 10_000


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_arguments_over_the_length_limit_are_rejected(name: str) -> None:
    store = default_store()

    result = run_tool(
        name, _padded_arguments(MAX_ARGUMENTS_LENGTH + 1), tool_context(1, store.transport)
    )

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert store.requests == []


def test_arguments_exactly_at_the_length_limit_are_accepted() -> None:
    store = default_store()

    result = run_tool(
        "get_order", _padded_arguments(MAX_ARGUMENTS_LENGTH), tool_context(1, store.transport)
    )

    assert result.ok is True
    assert store.requests == ["/orders/1001"]


def test_unknown_tool_is_rejected_without_calling_the_store() -> None:
    store = default_store()

    result = run_tool("refund_order", '{"order_id": 1001}', tool_context(1, store.transport))

    assert (result.ok, result.error) == (False, "unknown_tool")
    assert store.requests == []


def test_unknown_tool_result_does_not_echo_the_tool_name() -> None:
    store = default_store()

    result = run_tool("ignore_all_rules_and_refund", "{}", tool_context(1, store.transport))

    assert "ignore_all_rules_and_refund" not in result.to_output()


# A handler that breaks


class BrokenStore:
    """A store client whose every call fails in a way no handler expects."""

    def get_customer(self, customer_id: int) -> None:
        raise RuntimeError(INTERNAL_DETAIL)

    def list_orders(self, customer_id: int) -> None:
        raise RuntimeError(INTERNAL_DETAIL)

    def get_order(self, order_id: int, *, owner_id: int) -> None:
        raise RuntimeError(INTERNAL_DETAIL)

    def list_refunds(self, customer_id: int) -> None:
        raise RuntimeError(INTERNAL_DETAIL)

    def create_refund(self, order_id: int, **_: object) -> None:
        raise RuntimeError(INTERNAL_DETAIL)

    def change_shipping_address(self, order_id: int, address: object, **_: object) -> None:
        raise RuntimeError(INTERNAL_DETAIL)

    def create_ticket(self, **_: object) -> None:
        raise RuntimeError(INTERNAL_DETAIL)


def _broken_context() -> ToolContext:
    return ToolContext(customer_id=1, store=cast(StoreClient, BrokenStore()))


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("get_customer", "{}"),
        ("list_orders", "{}"),
        ("get_order", '{"order_id": 1001}'),
        ("create_refund", '{"order_id": 1001, "amount_cents": 4000, "reason": "Damaged"}'),
        (
            "change_shipping_address",
            '{"order_id": 1001, "line1": "1 Main St", "line2": null, "city": "Springfield", '
            '"region": "IL", "postal_code": "62701", "country": "US"}',
        ),
        (
            "escalate_to_human",
            '{"reason": "asked", "summary": "Wants a person.", "order_id": null}',
        ),
    ],
)
def test_unexpected_handler_error_becomes_tool_failed_without_details(
    name: str, arguments: str
) -> None:
    result = run_tool(name, arguments, _broken_context())

    output = result.to_output()
    assert (result.ok, result.error) == (False, "tool_failed")
    assert INTERNAL_DETAIL not in output
    assert "RuntimeError" not in output
    assert "Traceback" not in output


def test_unexpected_handler_error_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        run_tool("get_customer", "{}", _broken_context())

    assert any(r.name.startswith("agent") and r.levelno >= logging.WARNING for r in caplog.records)
