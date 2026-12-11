"""A store that is down or broken gives the model a short, readable error (AC5)."""

from typing import get_args

import httpx2
import pytest

from agent.tools import run_tool
from agent.tools.base import STORE_UNAVAILABLE
from tests.agent_fakes import (
    STORE_BASE_URL,
    TRANSPORT_ERROR_DETAIL,
    UnavailableKind,
    tool_context,
    unavailable_transport,
)

CALLS = [("get_customer", "{}"), ("list_orders", "{}"), ("get_order", '{"order_id": 1001}')]
# Anything that would show the model a stack trace or how the store is reached.
LEAKS = ("Traceback", "ConnectError", "ReadTimeout", "httpx", TRANSPORT_ERROR_DETAIL, "<html>")


@pytest.mark.parametrize("kind", get_args(UnavailableKind))
@pytest.mark.parametrize(("name", "arguments"), CALLS)
def test_backend_failure_gives_readable_error(
    kind: UnavailableKind, name: str, arguments: str
) -> None:
    result = run_tool(name, arguments, tool_context(1, unavailable_transport(kind)))

    assert result == STORE_UNAVAILABLE


@pytest.mark.parametrize("kind", get_args(UnavailableKind))
def test_backend_failure_result_leaks_no_internals(kind: UnavailableKind) -> None:
    result = run_tool("list_orders", "{}", tool_context(1, unavailable_transport(kind)))

    output = result.to_output()
    assert not [leak for leak in LEAKS if leak in output]
    assert STORE_BASE_URL.removeprefix("http://") not in output


@pytest.mark.parametrize(
    "body",
    [{"id": 1001}, [], {"id": "not a number", "customer_id": 1}],
    ids=["missing-fields", "wrong-type", "bad-values"],
)
def test_store_response_of_the_wrong_shape_counts_as_unavailable(body: object) -> None:
    transport = httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))

    result = run_tool("get_order", '{"order_id": 1001}', tool_context(1, transport))

    assert result == STORE_UNAVAILABLE


@pytest.mark.parametrize("status", [400, 409, 422, 502, 503])
def test_unexpected_store_status_counts_as_unavailable(status: int) -> None:
    transport = httpx2.MockTransport(
        lambda _: httpx2.Response(status, json={"code": "x", "message": "y"})
    )

    result = run_tool("get_order", '{"order_id": 1001}', tool_context(1, transport))

    assert result == STORE_UNAVAILABLE


DEPTH = 100_000
DEEP_BODY = '{"customer_id": 1, "x": ' + "[" * DEPTH + "]" * DEPTH + "}"


@pytest.mark.parametrize(("name", "arguments"), CALLS)
def test_deeply_nested_store_body_counts_as_unavailable(name: str, arguments: str) -> None:
    transport = httpx2.MockTransport(
        lambda _: httpx2.Response(
            200, content=DEEP_BODY.encode(), headers={"content-type": "application/json"}
        )
    )

    result = run_tool(name, arguments, tool_context(1, transport))

    assert result == STORE_UNAVAILABLE
