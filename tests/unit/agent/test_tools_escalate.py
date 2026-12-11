"""escalate_to_human: a ticket for the session customer, with the order if any (AC6).

The customer always comes from the session. An order, when given, must be the customer's
own; another customer's order is "not found" and no ticket is created.
"""

import json
from typing import Any, get_args

import httpx2
import pytest

from agent.tools import MAX_ARGUMENTS_LENGTH, run_tool
from agent.tools.base import CUSTOMER_NOT_FOUND, ORDER_NOT_FOUND, STORE_UNAVAILABLE, ToolResult
from agent.tools.store_client import MAX_DB_INT
from tests.agent_fakes import (
    FAKE_NOW,
    TRANSPORT_ERROR_DETAIL,
    FakeStore,
    UnavailableKind,
    WriteFailure,
    default_store,
    tool_context,
    unavailable_transport,
)

REASON = "refund_above_agent_limit"
SUMMARY = (
    "Customer wants $150 back for a damaged lamp on order 1001. Checked the order: delivered "
    "5 days ago. Tried a refund: above the $100 agent limit. Stopped: needs a human."
)
MISSING_ORDER_ID = 999_999
TICKET_FIELDS = ("customer_id", "order_id", "reason", "summary")


def escalate_args(**overrides: Any) -> dict[str, Any]:
    return {"reason": REASON, "summary": SUMMARY, "order_id": 1001, **overrides}


def run(
    arguments: dict[str, Any] | str, fake: FakeStore | None = None, customer_id: int = 1
) -> tuple[ToolResult, FakeStore]:
    fake = fake if fake is not None else default_store()
    encoded = arguments if isinstance(arguments, str) else json.dumps(arguments)
    context = tool_context(customer_id, fake.transport, now=FAKE_NOW)
    return run_tool("escalate_to_human", encoded, context), fake


def ticket_posts(fake: FakeStore) -> list[dict[str, Any]]:
    return [call.body for call in fake.writes if (call.method, call.path) == ("POST", "/tickets")]


def sent_fields(fake: FakeStore) -> list[dict[str, Any]]:
    return [{k: body.get(k) for k in TICKET_FIELDS} for body in ticket_posts(fake)]


# The ticket


def test_escalation_creates_a_ticket_with_customer_order_reason_and_summary() -> None:
    result, fake = run(escalate_args())

    assert result.ok is True
    assert sent_fields(fake) == [
        {"customer_id": 1, "order_id": 1001, "reason": REASON, "summary": SUMMARY}
    ]
    assert fake.writes == [fake.calls[-1]]


def test_escalation_result_gives_the_ticket_id_and_open_status() -> None:
    result, fake = run(escalate_args())

    decoded = json.loads(result.to_output())
    assert decoded["ok"] is True
    assert decoded["data"] == {"ticket_id": fake.tickets[0]["id"], "status": "open"}


def test_escalation_checks_the_order_before_creating_the_ticket() -> None:
    _, fake = run(escalate_args())

    assert [(c.method, c.path) for c in fake.calls] == [
        ("GET", "/orders/1001"),
        ("POST", "/tickets"),
    ]


def test_escalation_without_an_order_reads_no_order() -> None:
    result, fake = run(escalate_args(order_id=None))

    assert result.ok is True
    assert [(c.method, c.path) for c in fake.calls] == [("POST", "/tickets")]
    assert sent_fields(fake) == [
        {"customer_id": 1, "order_id": None, "reason": REASON, "summary": SUMMARY}
    ]


def test_escalation_uses_the_session_customer_not_a_customer_id_argument() -> None:
    result, fake = run(escalate_args(order_id=None, customer_id=2))

    assert result.ok is True
    assert [body["customer_id"] for body in ticket_posts(fake)] == [1]


# Ownership


def test_escalation_about_another_customers_order_is_not_found_and_creates_no_ticket() -> None:
    result, fake = run(escalate_args(order_id=1007))

    assert result == ORDER_NOT_FOUND
    assert fake.writes == []
    assert fake.tickets == []


def test_escalation_about_a_missing_order_is_not_found_and_creates_no_ticket() -> None:
    others, _ = run(escalate_args(order_id=1007))
    missing, fake = run(escalate_args(order_id=MISSING_ORDER_ID))

    assert missing == ORDER_NOT_FOUND
    assert others.to_output() == missing.to_output()
    assert fake.writes == []


def test_escalation_about_another_customers_order_ignores_a_customer_id_argument() -> None:
    result, fake = run(escalate_args(order_id=1007, customer_id=2))

    assert result == ORDER_NOT_FOUND
    assert fake.writes == []


# The store refuses the ticket after the order was read as the customer's


def _ticket_write_answering(fake: FakeStore, status: int, code: str) -> httpx2.MockTransport:
    """The fake store, except that the ticket POST answers `status` with `code`."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST" and request.url.path == "/tickets":
            return httpx2.Response(status, json={"code": code, "message": "Store says no."})
        return fake.transport.handle_request(request)

    return httpx2.MockTransport(answer)


def test_store_mismatch_on_the_ticket_write_with_an_order_is_not_found() -> None:
    fake = default_store()
    fake.write_conflict = "order_customer_mismatch"

    result, _ = run(escalate_args(order_id=1001), fake)

    assert result == ORDER_NOT_FOUND
    assert fake.tickets == []


def test_store_not_found_on_the_ticket_write_with_an_order_is_order_not_found() -> None:
    fake = default_store()
    context = tool_context(1, _ticket_write_answering(fake, 404, "order_not_found"), now=FAKE_NOW)

    result = run_tool("escalate_to_human", json.dumps(escalate_args(order_id=1001)), context)

    assert result == ORDER_NOT_FOUND
    assert fake.tickets == []


def test_store_not_found_on_the_ticket_write_without_an_order_is_customer_not_found() -> None:
    # Customer 77 is not in the store, so the store answers the ticket with a 404.
    result, fake = run(escalate_args(order_id=None), customer_id=77)

    assert result == CUSTOMER_NOT_FOUND
    assert fake.tickets == []


# Arguments


def test_reason_of_200_and_summary_of_1000_characters_are_accepted() -> None:
    result, fake = run(escalate_args(reason="r" * 200, summary="s" * 1000))

    assert result.ok is True
    assert len(ticket_posts(fake)) == 1


BAD_ARGUMENTS: dict[str, dict[str, Any]] = {
    "reason-empty": escalate_args(reason=""),
    "reason-blank": escalate_args(reason="   "),
    "reason-too-long": escalate_args(reason="r" * 201),
    "reason-number": escalate_args(reason=7),
    "reason-null": escalate_args(reason=None),
    "reason-nul": escalate_args(reason="refund\x00"),
    "reason-lone-surrogate": escalate_args(reason="refund \ud800"),
    "summary-empty": escalate_args(summary=""),
    "summary-blank": escalate_args(summary="  \n "),
    "summary-too-long": escalate_args(summary="s" * 1001),
    "summary-list": escalate_args(summary=[SUMMARY]),
    "summary-nul": escalate_args(summary="wants\x00 a refund"),
    "summary-lone-surrogate": escalate_args(summary="wants \udfff a refund"),
    "order-id-string": escalate_args(order_id="1001"),
    "order-id-zero": escalate_args(order_id=0),
    "order-id-bool": escalate_args(order_id=True),
    "order-id-float": escalate_args(order_id=1001.0),
    "order-id-too-big": escalate_args(order_id=MAX_DB_INT + 1),
}


@pytest.mark.parametrize("arguments", BAD_ARGUMENTS.values(), ids=BAD_ARGUMENTS.keys())
def test_invalid_escalation_is_rejected_without_calling_the_store(
    arguments: dict[str, Any],
) -> None:
    result, fake = run(arguments)

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert fake.requests == []


@pytest.mark.parametrize("field", ["reason", "summary"])
def test_escalation_missing_its_reason_or_summary_is_rejected(field: str) -> None:
    arguments = escalate_args()
    del arguments[field]

    result, fake = run(arguments)

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert fake.requests == []


def test_summary_and_reason_may_span_several_lines() -> None:
    # Unlike address fields, a summary is prose: line breaks and tabs are legitimate.
    summary = "Wants: $150 back.\nChecked: order 1001.\n\tTried: a refund.\nStopped: limit."

    result, fake = run(escalate_args(reason="refund_above_agent_limit\n", summary=summary))

    assert result.ok is True
    assert sent_fields(fake)[0]["summary"] == summary


def test_longest_escalation_fits_under_the_argument_limit_even_fully_escaped() -> None:
    # Every character JSON-escaped as é is six characters long: the caps on reason and
    # summary must leave room for that inside the 10,000-character argument limit.
    reason, summary = "é" * 200, "é" * 1000
    arguments = json.dumps(escalate_args(reason=reason, summary=summary), ensure_ascii=True)

    assert len(arguments) < MAX_ARGUMENTS_LENGTH
    result, fake = run(arguments)

    assert result.ok is True
    assert sent_fields(fake)[0]["summary"] == summary


# Outages


@pytest.mark.parametrize("kind", get_args(UnavailableKind))
@pytest.mark.parametrize("order_id", [1001, None], ids=["with-order", "without-order"])
def test_store_down_gives_store_unavailable(kind: UnavailableKind, order_id: int | None) -> None:
    context = tool_context(1, unavailable_transport(kind), now=FAKE_NOW)

    result = run_tool("escalate_to_human", json.dumps(escalate_args(order_id=order_id)), context)

    assert result == STORE_UNAVAILABLE


@pytest.mark.parametrize("kind", get_args(WriteFailure))
def test_store_failing_the_ticket_write_gives_store_unavailable(kind: WriteFailure) -> None:
    fake = default_store()
    fake.write_failure = kind

    result, _ = run(escalate_args(), fake)

    assert result == STORE_UNAVAILABLE
    assert TRANSPORT_ERROR_DETAIL not in result.to_output()
