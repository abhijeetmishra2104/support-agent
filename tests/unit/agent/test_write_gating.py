"""While a conversation is escalated, the write tools refuse in code (AC4).

docs/policy.md: once a conversation is escalated, the agent makes no refunds or address
changes in it until the ticket is closed; it still answers questions. run_tool checks the
escalated state before any write tool runs, so the refusal does not depend on the model.
If the state cannot be read, the write fails closed.
"""

import dataclasses
import json
from typing import Any, cast

import pytest

from agent.tools import TOOLS, run_tool
from agent.tools.base import TOOL_FAILED
from tests.agent_fakes import FAKE_NOW, FakeEscalator, FakeStore, default_store, tool_context

REFUND = {"order_id": 1001, "amount_cents": 1000, "reason": "Arrived damaged"}
ADDRESS_CHANGE = {
    "order_id": 1001,
    "line1": "1 New Street",
    "line2": None,
    "city": "Springfield",
    "region": "IL",
    "postal_code": "62701",
    "country": "US",
}
WRITE_CALLS: dict[str, tuple[str, dict[str, Any]]] = {
    "refund": ("create_refund", REFUND),
    "address": ("change_shipping_address", ADDRESS_CHANGE),
}
READ_CALLS: dict[str, tuple[str, dict[str, Any]]] = {
    "get-order": ("get_order", {"order_id": 1001}),
    "list-orders": ("list_orders", {}),
    "get-customer": ("get_customer", {}),
}


def _run(
    name: str, arguments: dict[str, Any], escalator: FakeEscalator, store: FakeStore | None = None
) -> tuple[Any, FakeStore]:
    store = store if store is not None else default_store()
    context = tool_context(1, store.transport, now=FAKE_NOW, escalator=escalator)
    return run_tool(name, json.dumps(arguments), context), store


def _case_with_human() -> Any:
    from agent.tools.base import CASE_WITH_HUMAN

    return CASE_WITH_HUMAN


# Which tools write


def test_refund_and_address_tools_are_marked_as_writes() -> None:
    writes = {tool.name for tool in TOOLS if tool.writes}

    assert writes == {"create_refund", "change_shipping_address"}


def test_escalate_to_human_is_not_a_write_so_it_can_still_add_a_note() -> None:
    escalate = next(tool for tool in TOOLS if tool.name == "escalate_to_human")

    assert escalate.writes is False


# The "with a human" result


def test_case_with_human_is_an_error_result_with_its_own_code() -> None:
    result = _case_with_human()

    assert result.ok is False
    assert result.error == "case_with_human"
    assert result.decision is None


def test_case_with_human_says_a_person_has_the_case_and_nothing_changed() -> None:
    message = (_case_with_human().message or "").lower()

    assert "person" in message
    assert "nothing was changed" in message


# Escalated: writes refuse, change nothing and send nothing to the store


@pytest.mark.parametrize(("name", "arguments"), WRITE_CALLS.values(), ids=WRITE_CALLS.keys())
def test_write_tools_return_case_with_human_when_escalated(
    name: str, arguments: dict[str, Any]
) -> None:
    result, store = _run(name, arguments, FakeEscalator(escalated=True))

    assert result == _case_with_human()
    assert store.requests == []


def test_refund_while_escalated_leaves_the_order_unrefunded() -> None:
    _, store = _run("create_refund", REFUND, FakeEscalator(escalated=True))

    assert store.orders[1001]["refunded_cents"] == 0
    assert len(store.refunds) == 1  # only the seeded refund on customer 2's order


def test_address_change_while_escalated_leaves_the_address_unchanged() -> None:
    store = default_store()
    before = dict(store.orders[1001]["shipping_address"])

    _run("change_shipping_address", ADDRESS_CHANGE, FakeEscalator(escalated=True), store)

    assert store.orders[1001]["shipping_address"] == before


def test_case_with_human_does_not_echo_the_arguments() -> None:
    arguments = {**REFUND, "reason": "MANAGER-SAID-OK-4242"}

    result, _ = _run("create_refund", arguments, FakeEscalator(escalated=True))

    assert "MANAGER-SAID-OK-4242" not in result.to_output()


# Escalated: reads and escalation still work


@pytest.mark.parametrize(("name", "arguments"), READ_CALLS.values(), ids=READ_CALLS.keys())
def test_read_tools_still_work_when_escalated(name: str, arguments: dict[str, Any]) -> None:
    result, store = _run(name, arguments, FakeEscalator(escalated=True))

    assert result.ok is True
    assert store.requests


def test_escalate_to_human_still_works_when_escalated_and_adds_a_note() -> None:
    escalator = FakeEscalator(escalated=True)

    result, _ = _run(
        "escalate_to_human", {"reason_code": "unresolved", "order_id": None}, escalator
    )

    assert result.ok is True
    assert json.loads(result.to_output())["data"]["action"] == "noted"
    assert len(escalator.requests) == 1


# Not escalated: the writes behave as before


def test_refund_works_when_not_escalated() -> None:
    result, store = _run("create_refund", REFUND, FakeEscalator(escalated=False))

    assert (result.ok, result.decision) == (True, "Allowed")
    assert [w.path for w in store.writes] == ["/orders/1001/refunds"]


def test_the_escalated_state_is_read_on_every_write() -> None:
    escalator = FakeEscalator(escalated=False)
    store = default_store()

    first, _ = _run("create_refund", REFUND, escalator, store)
    escalator.escalated = True
    second, _ = _run("create_refund", REFUND, escalator, store)

    assert first.ok is True
    assert second == _case_with_human()
    assert len(store.writes) == 1


# The escalated state cannot be read: writes fail closed, reads carry on


@pytest.mark.parametrize(("name", "arguments"), WRITE_CALLS.values(), ids=WRITE_CALLS.keys())
def test_write_tools_fail_closed_when_the_escalated_state_cannot_be_read(
    name: str, arguments: dict[str, Any]
) -> None:
    escalator = FakeEscalator(is_escalated_error=RuntimeError("agent database gone"))

    result, store = _run(name, arguments, escalator)

    assert result == TOOL_FAILED
    assert store.writes == []
    assert "agent database gone" not in result.to_output()


@pytest.mark.parametrize(("name", "arguments"), READ_CALLS.values(), ids=READ_CALLS.keys())
def test_read_tools_do_not_need_the_escalated_state(name: str, arguments: dict[str, Any]) -> None:
    escalator = FakeEscalator(is_escalated_error=RuntimeError("agent database gone"))

    result, _ = _run(name, arguments, escalator)

    assert result.ok is True


# write_guard is part of every escalator: no write runs without the conversation lock
# (review fix R9). A fake has no lock to take, so its guard is only the check.


def test_write_guard_is_a_required_member_of_the_escalator_protocol() -> None:
    from agent.tools.base import Escalator

    assert callable(getattr(Escalator, "write_guard", None))


@pytest.mark.parametrize("name, arguments", WRITE_CALLS.values(), ids=WRITE_CALLS.keys())
def test_every_write_tool_runs_inside_the_escalators_write_guard(
    name: str, arguments: dict[str, Any]
) -> None:
    escalator = FakeEscalator()

    result, _ = _run(name, arguments, escalator)

    assert result.error != "tool_failed"
    assert escalator.write_guard_entries == 1


@pytest.mark.parametrize("name, arguments", READ_CALLS.values(), ids=READ_CALLS.keys())
def test_read_tools_take_no_write_guard(name: str, arguments: dict[str, Any]) -> None:
    escalator = FakeEscalator()

    _run(name, arguments, escalator)

    assert escalator.write_guard_entries == 0


class _NoGuardEscalator:
    """An escalator from before R9: it can check and escalate, but has no write_guard."""

    def is_escalated(self) -> bool:
        return False

    def escalate(self, request: Any, pending: Any = ()) -> Any:
        raise AssertionError("not used here")


@pytest.mark.parametrize("name, arguments", WRITE_CALLS.values(), ids=WRITE_CALLS.keys())
def test_a_write_with_an_escalator_lacking_write_guard_fails_closed(
    name: str, arguments: dict[str, Any]
) -> None:
    # No silent unlocked fallback: without the guard the write is not attempted.
    store = default_store()
    context = tool_context(1, store.transport, now=FAKE_NOW, escalator=FakeEscalator())
    unguarded = dataclasses.replace(context, escalator=cast(Any, _NoGuardEscalator()))

    result = run_tool(name, json.dumps(arguments), unguarded)

    assert result == TOOL_FAILED
    assert store.writes == []
