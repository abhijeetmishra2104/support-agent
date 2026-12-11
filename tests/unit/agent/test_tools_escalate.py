"""escalate_to_human: hand the conversation to a person for the session customer (AC5).

The model gives a reason and, optionally, an order; it no longer writes the summary, which
a separate, schema-checked call produces (feature 05). An order must be the customer's own:
it is read first, and someone else's order is "not found" with nothing escalated. The
handler then asks the conversation's escalator, which opens a ticket or, if one is already
open, adds a note to it. The escalator is a fake here; the real one is tested against a
database in tests/integration/agent/test_conversation_handoff.py.
"""

import dataclasses
import json
from typing import Any, get_args

import pytest

from agent.tools import MAX_ARGUMENTS_LENGTH, run_tool
from agent.tools.base import CUSTOMER_NOT_FOUND, ORDER_NOT_FOUND, STORE_UNAVAILABLE, ToolResult
from agent.tools.store_client import MAX_DB_INT, StoreNotFound, StoreUnavailable
from tests.agent_fakes import (
    FAKE_NOW,
    TRANSPORT_ERROR_DETAIL,
    FakeEscalator,
    FakeStore,
    UnavailableKind,
    default_store,
    tool_context,
    unavailable_transport,
)

REASON = "refund_above_agent_limit"
MISSING_ORDER_ID = 999_999


def escalate_args(**overrides: Any) -> dict[str, Any]:
    return {"reason": REASON, "order_id": 1001, **overrides}


def run(
    arguments: dict[str, Any] | str,
    fake: FakeStore | None = None,
    customer_id: int = 1,
    escalator: FakeEscalator | None = None,
) -> tuple[ToolResult, FakeStore, FakeEscalator]:
    fake = fake if fake is not None else default_store()
    escalator = escalator if escalator is not None else FakeEscalator()
    encoded = arguments if isinstance(arguments, str) else json.dumps(arguments)
    context = tool_context(customer_id, fake.transport, now=FAKE_NOW, escalator=escalator)
    return run_tool("escalate_to_human", encoded, context), fake, escalator


def _data(result: ToolResult) -> dict[str, Any]:
    decoded = json.loads(result.to_output())
    assert decoded["ok"] is True, decoded
    data: dict[str, Any] = decoded["data"]
    return data


# The escalation


def test_escalation_asks_the_escalator_with_the_reason_and_order() -> None:
    from agent.tools.base import EscalationRequest

    result, _, escalator = run(escalate_args())

    assert result.ok is True
    assert escalator.requests == [
        EscalationRequest(trigger="model_requested", reason=REASON, order_id=1001)
    ]


def test_a_new_escalation_reports_the_ticket_as_created() -> None:
    result, _, _ = run(escalate_args(), escalator=FakeEscalator(ticket_id=12))

    assert _data(result) == {"ticket_id": 12, "status": "open", "action": "created"}


def test_an_escalation_on_an_escalated_conversation_reports_a_note() -> None:
    result, _, _ = run(escalate_args(), escalator=FakeEscalator(escalated=True, ticket_id=12))

    assert _data(result) == {"ticket_id": 12, "status": "open", "action": "noted"}


def test_escalation_checks_the_order_before_escalating() -> None:
    _, fake, escalator = run(escalate_args())

    assert [(c.method, c.path) for c in fake.calls] == [("GET", "/orders/1001")]
    assert len(escalator.requests) == 1


def test_escalation_without_an_order_reads_no_order() -> None:
    result, fake, escalator = run(escalate_args(order_id=None))

    assert result.ok is True
    assert fake.calls == []
    assert [r.order_id for r in escalator.requests] == [None]


def test_the_tool_itself_sends_nothing_to_the_store_but_the_order_check() -> None:
    # Opening the ticket is the escalator's job, so it can add the summary and transcript.
    _, fake, _ = run(escalate_args())

    assert fake.writes == []


def test_the_rounds_unsaved_items_are_passed_to_the_escalator() -> None:
    fake = default_store()
    escalator = FakeEscalator()
    pending = ({"type": "function_call", "call_id": "c9", "name": "escalate_to_human"},)
    context = dataclasses.replace(
        tool_context(1, fake.transport, now=FAKE_NOW, escalator=escalator), pending=pending
    )

    run_tool("escalate_to_human", json.dumps(escalate_args(order_id=None)), context)

    assert escalator.pendings == [list(pending)]


def test_a_customer_id_argument_is_ignored() -> None:
    result, fake, escalator = run(escalate_args(order_id=None, customer_id=2))

    assert result.ok is True
    assert fake.calls == []
    assert len(escalator.requests) == 1


def test_a_summary_argument_is_ignored_and_reaches_nothing() -> None:
    # An older prompt or a confused model may still send one; it is not used anywhere.
    result, fake, escalator = run(escalate_args(summary="SUMMARY-FROM-THE-MODEL"))

    assert result.ok is True
    assert "SUMMARY-FROM-THE-MODEL" not in repr(escalator.requests)
    assert all("SUMMARY-FROM-THE-MODEL" not in json.dumps(c.body) for c in fake.calls)


# Ownership


def test_escalation_about_another_customers_order_is_not_found_and_escalates_nothing() -> None:
    result, fake, escalator = run(escalate_args(order_id=1007))

    assert result == ORDER_NOT_FOUND
    assert escalator.requests == []
    assert fake.writes == []


def test_escalation_about_a_missing_order_is_not_found_and_escalates_nothing() -> None:
    others, _, _ = run(escalate_args(order_id=1007))
    missing, _, escalator = run(escalate_args(order_id=MISSING_ORDER_ID))

    assert missing == ORDER_NOT_FOUND
    assert others.to_output() == missing.to_output()
    assert escalator.requests == []


def test_escalation_about_another_customers_order_ignores_a_customer_id_argument() -> None:
    result, _, escalator = run(escalate_args(order_id=1007, customer_id=2))

    assert result == ORDER_NOT_FOUND
    assert escalator.requests == []


# The escalator fails


def test_store_down_while_escalating_gives_store_unavailable() -> None:
    escalator = FakeEscalator(escalate_error=StoreUnavailable("status 503"))

    result, _, _ = run(escalate_args(), escalator=escalator)

    assert result == STORE_UNAVAILABLE


def test_store_not_found_while_escalating_with_an_order_is_order_not_found() -> None:
    result, _, _ = run(escalate_args(), escalator=FakeEscalator(escalate_error=StoreNotFound()))

    assert result == ORDER_NOT_FOUND


def test_store_not_found_while_escalating_without_an_order_is_customer_not_found() -> None:
    escalator = FakeEscalator(escalate_error=StoreNotFound())

    result, _, _ = run(escalate_args(order_id=None), escalator=escalator)

    assert result == CUSTOMER_NOT_FOUND


def test_an_unexpected_escalator_error_is_tool_failed_without_details() -> None:
    escalator = FakeEscalator(escalate_error=RuntimeError("disk full on 10.0.0.5"))

    result, _, _ = run(escalate_args(), escalator=escalator)

    assert (result.ok, result.error) == (False, "tool_failed")
    assert "10.0.0.5" not in result.to_output()


# Arguments


def test_reason_of_200_characters_is_accepted() -> None:
    result, _, escalator = run(escalate_args(reason="r" * 200))

    assert result.ok is True
    assert [r.reason for r in escalator.requests] == ["r" * 200]


def test_reason_is_passed_on_stripped_of_surrounding_whitespace() -> None:
    _, _, escalator = run(escalate_args(reason="  customer asked for a human \n"))

    assert [r.reason for r in escalator.requests] == ["customer asked for a human"]


BAD_ARGUMENTS: dict[str, dict[str, Any]] = {
    "reason-empty": escalate_args(reason=""),
    "reason-blank": escalate_args(reason="   "),
    "reason-too-long": escalate_args(reason="r" * 201),
    "reason-number": escalate_args(reason=7),
    "reason-null": escalate_args(reason=None),
    "reason-nul": escalate_args(reason="refund\x00"),
    "reason-lone-surrogate": escalate_args(reason="refund \ud800"),
    "order-id-string": escalate_args(order_id="1001"),
    "order-id-zero": escalate_args(order_id=0),
    "order-id-bool": escalate_args(order_id=True),
    "order-id-float": escalate_args(order_id=1001.0),
    "order-id-too-big": escalate_args(order_id=MAX_DB_INT + 1),
}


@pytest.mark.parametrize("arguments", BAD_ARGUMENTS.values(), ids=BAD_ARGUMENTS.keys())
def test_invalid_escalation_is_rejected_without_calling_the_store_or_escalating(
    arguments: dict[str, Any],
) -> None:
    result, fake, escalator = run(arguments)

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert fake.requests == []
    assert escalator.requests == []


def test_escalation_missing_its_reason_is_rejected() -> None:
    arguments = escalate_args()
    del arguments["reason"]

    result, fake, escalator = run(arguments)

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert fake.requests == []
    assert escalator.requests == []


def test_longest_escalation_fits_under_the_argument_limit_even_fully_escaped() -> None:
    reason = "é" * 200
    arguments = json.dumps(escalate_args(reason=reason), ensure_ascii=True)

    assert len(arguments) < MAX_ARGUMENTS_LENGTH
    result, _, escalator = run(arguments)

    assert result.ok is True
    assert [r.reason for r in escalator.requests] == [reason]


# Outages while checking the order


@pytest.mark.parametrize("kind", get_args(UnavailableKind))
def test_store_down_while_checking_the_order_gives_store_unavailable(kind: UnavailableKind) -> None:
    escalator = FakeEscalator()
    context = tool_context(1, unavailable_transport(kind), now=FAKE_NOW, escalator=escalator)

    result = run_tool("escalate_to_human", json.dumps(escalate_args()), context)

    assert result == STORE_UNAVAILABLE
    assert escalator.requests == []
    assert TRANSPORT_ERROR_DETAIL not in result.to_output()
