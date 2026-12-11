"""Model calls are retried with backoff and every attempt is recorded (AC6, AC7)."""

import logging

import pytest

from agent.llm import (
    BACKOFF_SECONDS,
    MAX_ATTEMPTS,
    ModelCallRecord,
    ModelRequest,
    ModelResponse,
    ModelUnavailable,
    complete_with_retries,
)
from tests.agent_fakes import (
    CALL_LATENCY_MS,
    FAKE_MODEL,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    permanent,
    text_reply,
    tool_request,
    transient,
)

CUSTOMER_TEXT = "my secret customer text 7731"
REPLY_TEXT = "a private reply 9942"


def _request() -> ModelRequest:
    return ModelRequest(
        instructions="be helpful",
        input=[{"role": "user", "content": CUSTOMER_TEXT}],
        tools=[],
    )


def _run(
    model: ScriptedModel, sleep: RecordingSleep
) -> tuple[list[ModelCallRecord], ModelResponse]:
    records: list[ModelCallRecord] = []
    result = complete_with_retries(
        model, _request(), on_call=records.append, sleep=sleep, clock=StepClock()
    )
    return records, result


def test_retry_policy_is_three_attempts_with_one_and_two_second_backoff() -> None:
    assert MAX_ATTEMPTS == 3
    assert BACKOFF_SECONDS == (1.0, 2.0)


def test_three_transient_failures_raise_model_unavailable() -> None:
    model = ScriptedModel([transient(), transient(), transient()])

    with pytest.raises(ModelUnavailable):
        complete_with_retries(model, _request(), on_call=lambda _: None, sleep=RecordingSleep())

    assert len(model.requests) == 3


def test_three_transient_failures_back_off_one_then_two_seconds() -> None:
    sleep = RecordingSleep()
    model = ScriptedModel([transient(), transient(), transient()])

    with pytest.raises(ModelUnavailable):
        complete_with_retries(model, _request(), on_call=lambda _: None, sleep=sleep)

    assert sleep.calls == [1.0, 2.0]


def test_three_transient_failures_record_three_error_attempts() -> None:
    records: list[ModelCallRecord] = []
    model = ScriptedModel([transient("RateLimitError"), transient("APITimeoutError"), transient()])

    with pytest.raises(ModelUnavailable):
        complete_with_retries(
            model, _request(), on_call=records.append, sleep=RecordingSleep(), clock=StepClock()
        )

    assert [r.attempt for r in records] == [1, 2, 3]
    assert [r.status for r in records] == ["error", "error", "error"]
    assert [r.error_type for r in records] == [
        "RateLimitError",
        "APITimeoutError",
        "RateLimitError",
    ]
    assert all(r.model == FAKE_MODEL for r in records)
    assert all(r.input_tokens is None and r.output_tokens is None for r in records)
    assert all(r.cached_input_tokens is None for r in records)
    assert all(r.latency_ms == CALL_LATENCY_MS for r in records)
    assert all(r.tools_requested == [] for r in records)


def test_success_on_the_third_attempt_returns_the_response() -> None:
    sleep = RecordingSleep()
    reply = text_reply("Order 1001 was delivered.")
    model = ScriptedModel([transient(), transient(), reply])

    records, result = _run(model, sleep)

    assert result == reply
    assert sleep.calls == [1.0, 2.0]
    assert [r.status for r in records] == ["error", "error", "ok"]
    assert [r.attempt for r in records] == [1, 2, 3]


def test_success_on_the_first_attempt_does_not_sleep() -> None:
    sleep = RecordingSleep()
    model = ScriptedModel([text_reply("Hello.")])

    records, _ = _run(model, sleep)

    assert sleep.calls == []
    assert len(records) == 1


def test_permanent_error_is_not_retried() -> None:
    sleep = RecordingSleep()
    records: list[ModelCallRecord] = []
    model = ScriptedModel([permanent("BadRequestError"), text_reply("never reached")])

    with pytest.raises(ModelUnavailable):
        complete_with_retries(model, _request(), on_call=records.append, sleep=sleep)

    assert len(model.requests) == 1
    assert sleep.calls == []
    assert [(r.status, r.error_type) for r in records] == [("error", "BadRequestError")]


def test_permanent_error_after_a_transient_one_stops_retrying() -> None:
    sleep = RecordingSleep()
    model = ScriptedModel([transient(), permanent(), text_reply("never reached")])

    with pytest.raises(ModelUnavailable):
        complete_with_retries(model, _request(), on_call=lambda _: None, sleep=sleep)

    assert len(model.requests) == 2
    assert sleep.calls == [1.0]


# An exception the model client does not classify (a bug, or an SDK error type we did not
# expect) is not a model outage: it is recorded and logged like any attempt, then raised.


class UnexpectedClientError(Exception):
    pass


def test_unexpected_model_error_is_recorded_as_a_failed_attempt() -> None:
    records: list[ModelCallRecord] = []
    model = ScriptedModel([UnexpectedClientError(CUSTOMER_TEXT), text_reply("never reached")])

    with pytest.raises(UnexpectedClientError):
        complete_with_retries(
            model, _request(), on_call=records.append, sleep=RecordingSleep(), clock=StepClock()
        )

    assert records == [
        ModelCallRecord(
            model=FAKE_MODEL,
            attempt=1,
            status="error",
            error_type="UnexpectedClientError",
            input_tokens=None,
            output_tokens=None,
            cached_input_tokens=None,
            latency_ms=CALL_LATENCY_MS,
            tools_requested=[],
            request_id=None,
        )
    ]


def test_unexpected_model_error_is_raised_unchanged_and_not_retried() -> None:
    sleep = RecordingSleep()
    error = UnexpectedClientError("boom")
    model = ScriptedModel([error, text_reply("never reached")])

    with pytest.raises(UnexpectedClientError) as raised:
        complete_with_retries(model, _request(), on_call=lambda _: None, sleep=sleep)

    assert raised.value is error
    assert len(model.requests) == 1
    assert sleep.calls == []


def test_unexpected_model_error_is_logged_with_its_type(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel([UnexpectedClientError("boom")])

    with caplog.at_level(logging.INFO), pytest.raises(UnexpectedClientError):
        complete_with_retries(model, _request(), on_call=lambda _: None, sleep=RecordingSleep())

    lines = [r.getMessage() for r in caplog.records if r.name.startswith("agent")]
    assert any("UnexpectedClientError" in line and FAKE_MODEL in line for line in lines)


def test_successful_call_record_carries_tokens_latency_tools_and_request_id() -> None:
    model = ScriptedModel(
        [
            tool_request(
                ("get_customer", {}),
                ("get_order", {"order_id": 1001}),
                input_tokens=4321,
                output_tokens=765,
                cached_input_tokens=2048,
                request_id="req_abc123",
            )
        ]
    )

    records, _ = _run(model, RecordingSleep())

    assert records == [
        ModelCallRecord(
            model=FAKE_MODEL,
            attempt=1,
            status="ok",
            error_type=None,
            input_tokens=4321,
            output_tokens=765,
            cached_input_tokens=2048,
            latency_ms=CALL_LATENCY_MS,
            tools_requested=["get_customer", "get_order"],
            request_id="req_abc123",
        )
    ]


def test_missing_usage_is_recorded_as_null_tokens() -> None:
    model = ScriptedModel(
        [text_reply("Hi.", input_tokens=None, output_tokens=None, cached_input_tokens=None)]
    )

    records, _ = _run(model, RecordingSleep())

    assert (records[0].input_tokens, records[0].output_tokens) == (None, None)
    assert records[0].cached_input_tokens is None


def test_every_attempt_logs_one_line_with_model_tokens_and_latency(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel(
        [
            transient(),
            text_reply(REPLY_TEXT, input_tokens=4321, output_tokens=765, cached_input_tokens=2048),
        ]
    )

    with caplog.at_level(logging.INFO):
        _run(model, RecordingSleep())

    lines = [r.getMessage() for r in caplog.records if r.name.startswith("agent")]
    assert len(lines) == 2
    assert all(FAKE_MODEL in line and str(CALL_LATENCY_MS) in line for line in lines)
    assert "4321" in lines[1]
    assert "765" in lines[1]
    assert "2048" in lines[1]


def test_call_logs_never_contain_conversation_content(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel([transient(), text_reply(REPLY_TEXT)])

    with caplog.at_level(logging.DEBUG):
        _run(model, RecordingSleep())

    logged = caplog.text
    assert CUSTOMER_TEXT not in logged
    assert REPLY_TEXT not in logged


# Tool names come from the model, so they are untrusted text. A name outside the tool
# registry is logged as "unknown" so it cannot forge log lines or drive a terminal.
HOSTILE_TOOL_NAME = "get_order\x1b]0;pwned\x07\nINJECTED"


def _call_log_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name.startswith("agent") and r.levelno == logging.INFO
    ]


def test_unregistered_tool_name_is_logged_as_unknown(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel([tool_request((HOSTILE_TOOL_NAME, {"order_id": 1001}))])

    with caplog.at_level(logging.INFO):
        _run(model, RecordingSleep())

    lines = _call_log_lines(caplog)
    assert len(lines) == 1
    line = lines[0]
    assert "unknown" in line
    assert not [c for c in ("\x1b", "\x07", "\n", "\r") if c in line]
    assert "INJECTED" not in line
    assert "pwned" not in line
    assert not [row for row in caplog.text.splitlines() if row.strip() == "INJECTED"]


def test_registered_tool_name_is_logged_as_is_beside_an_unknown_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel(
        [tool_request(("list_orders", {}), (HOSTILE_TOOL_NAME, {"order_id": 1001}))]
    )

    with caplog.at_level(logging.INFO):
        _run(model, RecordingSleep())

    lines = _call_log_lines(caplog)
    assert len(lines) == 1
    assert "list_orders" in lines[0]
    assert "unknown" in lines[0]
    assert "INJECTED" not in lines[0]


def test_registered_tool_name_alone_is_logged_as_is(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel([tool_request(("list_orders", {}))])

    with caplog.at_level(logging.INFO):
        _run(model, RecordingSleep())

    lines = _call_log_lines(caplog)
    assert len(lines) == 1
    assert "list_orders" in lines[0]
    assert "unknown" not in lines[0]
