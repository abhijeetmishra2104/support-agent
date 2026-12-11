"""Turn events become one server-sent event per step."""

import logging
from collections.abc import Iterator

import pytest

from agent.api import sse_stream
from agent.loop import ReplyEvent, ToolCallEvent, ToolResultEvent, TurnEvent
from tests.sse_parsing import parse_sse

INTERNAL_DETAIL = "lost connection to 10.0.0.5 while saving"


def _body(events: Iterator[TurnEvent]) -> str:
    return b"".join(sse_stream(events)).decode()


def test_each_step_becomes_one_event_with_its_json_shape() -> None:
    events: list[TurnEvent] = [
        ToolCallEvent(call_id="c1", name="get_order", arguments='{"order_id": 1001}'),
        ToolResultEvent(call_id="c1", name="get_order", ok=False, error="store_unavailable"),
        ReplyEvent(text="I can't check that right now.", outcome="answered"),
    ]

    assert parse_sse(_body(iter(events))) == [
        ("tool_call", {"call_id": "c1", "name": "get_order", "arguments": '{"order_id": 1001}'}),
        (
            "tool_result",
            {"call_id": "c1", "name": "get_order", "ok": False, "error": "store_unavailable"},
        ),
        ("reply", {"text": "I can't check that right now.", "outcome": "answered"}),
    ]


def _breaks_after_one_step() -> Iterator[TurnEvent]:
    yield ToolCallEvent(call_id="c1", name="list_orders", arguments="{}")
    raise RuntimeError(INTERNAL_DETAIL)


def test_unexpected_failure_ends_the_stream_with_an_error_event() -> None:
    parsed = parse_sse(_body(_breaks_after_one_step()))

    assert parsed[0][0] == "tool_call"
    assert parsed[-1][0] == "error"
    assert parsed[-1][1]["code"] == "internal_error"
    assert parsed[-1][1]["message"]


def test_error_event_does_not_carry_the_exception_text() -> None:
    body = _body(_breaks_after_one_step())

    assert INTERNAL_DETAIL not in body
    assert "RuntimeError" not in body
    assert "Traceback" not in body


def test_unexpected_failure_in_the_stream_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        _body(_breaks_after_one_step())

    assert any(r.name.startswith("agent") and r.levelno >= logging.ERROR for r in caplog.records)
