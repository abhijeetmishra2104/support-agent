"""The handoff summary request fits the model's context too (feature 16, AC7 and AC8).

The summary call reads the conversation as one JSON block: the first customer message and
the newest steps, within its own step and character caps, with `omitted_steps` saying how
many were left out. Long transcripts made that request too large for the 4,096-token local
model as well. With `context_tokens` set, more of the oldest steps are left out until the
estimate plus the handoff answer reserve fits. The first customer message (which usually
states the goal), the newest steps and the steps of the round in progress stay, and
`omitted_steps` stays exact. With 0, the request is exactly today's.

Only the request changes: the ticket's transcript and the checked and tried facts are built
from every step, as before (see tests/integration/agent/test_context_fit_api.py).
"""

import json
import logging
import math
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from agent.handoff import summary_request
from agent.llm import ModelRequest
from agent.schemas import TranscriptEntry
from agent.tools.base import EscalationRequest
from tests.agent_fakes import CUSTOMER_MARKER

CONTEXT = 4096
LOGGER = "agent.context_fit"
AT = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
DATA_PREFIX = "Conversation data (JSON):\n"
FILLER = (
    "The parcel came on a rainy afternoon and the box was soft at one corner. I opened it "
    "slowly, checked every item against the packing slip, and wrote it all down. "
)
FIRST_MESSAGE = "My fountain pen from order 1001 arrived broken and I want my money back."


def _text(length: int, label: str) -> str:
    return (label + " " + FILLER * (length // len(FILLER) + 1))[:length]


def _request() -> EscalationRequest:
    return EscalationRequest(
        trigger="model_requested", reason="policy_requires_escalation", order_id=1001
    )


def _entry(number: int, kind: str, **fields: Any) -> TranscriptEntry:
    return TranscriptEntry.model_validate(
        {"id": number, "kind": kind, "created_at": AT + timedelta(seconds=number), **fields}
    )


def _turn(number: int, text: str) -> list[TranscriptEntry]:
    """A customer message, a get_order call and its result, and the agent's answer."""
    call_id = f"call_{number}"
    return [
        _entry(number * 4, "user", text=text),
        _entry(
            number * 4 + 1,
            "tool_call",
            tool_name="get_order",
            call_id=call_id,
            arguments='{"order_id": 1001}',
        ),
        _entry(
            number * 4 + 2,
            "tool_result",
            tool_name="get_order",
            call_id=call_id,
            output='{"ok": true, "data": {"id": 1001, "status": "delivered"}}',
        ),
        _entry(number * 4 + 3, "assistant", text=f"Answer {number}."),
    ]


def _long_conversation(turns: int = 15, length: int = 2500) -> list[TranscriptEntry]:
    entries = _turn(0, FIRST_MESSAGE)
    for number in range(1, turns + 1):
        entries += _turn(number, _text(length, f"Turn {number}. {CUSTOMER_MARKER}"))
    return entries


def _in_progress() -> list[TranscriptEntry]:
    """The escalate_to_human call of the round still running."""
    return [
        _entry(
            9000,
            "tool_call",
            tool_name="escalate_to_human",
            call_id="call_escalate",
            arguments='{"reason_code": "policy_requires_escalation", "order_id": 1001}',
        )
    ]


def _data(request: ModelRequest) -> dict[str, Any]:
    [item] = request.input
    content: str = item["content"]
    assert content.startswith(DATA_PREFIX)
    data: dict[str, Any] = json.loads(content[len(DATA_PREFIX) :])
    return data


def _key(step: dict[str, Any]) -> tuple[Any, ...]:
    """What tells two steps apart in these tests: kind, then text or call id."""
    return (step["kind"], step.get("text"), step.get("call_id"))


def _entry_key(entry: TranscriptEntry) -> tuple[Any, ...]:
    return (entry.kind, entry.text, entry.call_id)


def _fits(request: ModelRequest) -> bool:
    from agent.context_fit import fits

    return fits(request, CONTEXT, purpose="handoff")


def _fit_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == LOGGER]


def test_a_long_conversation_needs_fitting() -> None:
    # Guards the tests below: without fitting, this summary request is too large.
    request = summary_request(_long_conversation(), _request(), 1, in_progress=_in_progress())

    assert not _fits(request)


def test_a_long_conversation_summary_request_fits_4096_tokens() -> None:
    request = summary_request(
        _long_conversation(), _request(), 1, in_progress=_in_progress(), context_tokens=CONTEXT
    )

    assert _fits(request)


def test_the_first_customer_message_is_kept() -> None:
    request = summary_request(
        _long_conversation(), _request(), 1, in_progress=_in_progress(), context_tokens=CONTEXT
    )

    first = _data(request)["conversation"][0]
    assert (first["kind"], first["text"]) == ("user", FIRST_MESSAGE)


def test_the_kept_steps_are_the_newest_ones_and_the_round_in_progress() -> None:
    entries = _long_conversation()
    request = summary_request(
        entries, _request(), 1, in_progress=_in_progress(), context_tokens=CONTEXT
    )

    steps = _data(request)["conversation"]
    *kept, running = steps[1:]
    assert running.get("in_progress") is True
    assert _key(running) == _entry_key(_in_progress()[0])
    newest = [_entry_key(entry) for entry in entries[len(entries) - len(kept) :]]
    assert [_key(step) for step in kept] == newest
    assert kept, "the newest step should still fit"


def test_omitted_steps_counts_every_step_left_out() -> None:
    entries = _long_conversation()
    request = summary_request(
        entries, _request(), 1, in_progress=_in_progress(), context_tokens=CONTEXT
    )

    data = _data(request)
    total = len(entries) + len(_in_progress())
    assert data["omitted_steps"] == total - len(data["conversation"])
    assert data["omitted_steps"] > 0


def test_the_escalation_and_customer_are_still_sent() -> None:
    plain = _data(summary_request(_long_conversation(), _request(), 1))
    fitted = _data(summary_request(_long_conversation(), _request(), 1, context_tokens=CONTEXT))

    assert fitted["session_customer_id"] == plain["session_customer_id"] == 1
    assert fitted["escalation"] == plain["escalation"]


def test_instructions_and_format_are_unchanged_by_fitting() -> None:
    plain = summary_request(_long_conversation(), _request(), 1)
    fitted = summary_request(_long_conversation(), _request(), 1, context_tokens=CONTEXT)

    assert fitted.instructions == plain.instructions
    assert fitted.text_format == plain.text_format
    assert fitted.tools == plain.tools == []


def test_a_context_size_of_zero_gives_todays_request() -> None:
    entries = _long_conversation()

    fitted = summary_request(entries, _request(), 1, in_progress=_in_progress(), context_tokens=0)

    assert fitted == summary_request(entries, _request(), 1, in_progress=_in_progress())


def test_a_short_conversation_is_sent_unchanged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    entries = _turn(0, FIRST_MESSAGE) + _turn(1, "It is the black one.")

    fitted = summary_request(entries, _request(), 1, context_tokens=CONTEXT)

    assert fitted == summary_request(entries, _request(), 1)
    assert _fit_records(caplog) == []


def test_a_first_message_too_large_on_its_own_is_still_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    huge_first = _text(40_000, "My order 1001.")
    entries = _turn(0, huge_first) + _turn(1, "It is the black one.")

    request = summary_request(entries, _request(), 1, context_tokens=CONTEXT)

    steps = _data(request)["conversation"]
    assert (steps[0]["kind"], steps[0]["text"]) == ("user", huge_first)
    assert any(
        r.levelno == logging.WARNING and "fits=False" in r.getMessage()
        for r in _fit_records(caplog)
    )


# AC8: counts only


def test_fitting_the_summary_logs_counts_and_no_customer_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)

    summary_request(
        _long_conversation(), _request(), 1, in_progress=_in_progress(), context_tokens=CONTEXT
    )

    [record] = _fit_records(caplog)
    message = record.getMessage()
    assert record.levelno == logging.INFO
    assert "purpose=handoff" in message
    assert "fits=True" in message
    assert "left_out=" in message
    assert "estimated_before=" in message
    assert CUSTOMER_MARKER not in message
    assert CUSTOMER_MARKER not in json.dumps(record.args, default=str)


# Review fix: a safety factor for JSON-heavy summary input. The summary request is one block
# of JSON, which the character estimate can undercount by up to about 10%, so the fit
# leaves out steps until the estimate times HANDOFF_ESTIMATE_FACTOR, plus the answer
# reserve, fits.

HANDOFF_ESTIMATE_FACTOR = 1.15


def _estimate(request: ModelRequest) -> int:
    from agent.context_fit import estimate_request_tokens

    return estimate_request_tokens(request)


def _fits_with_factor(request: ModelRequest) -> bool:
    from agent.context_fit import HANDOFF_ANSWER_RESERVE_TOKENS

    factored = math.ceil(_estimate(request) * HANDOFF_ESTIMATE_FACTOR)
    return factored + HANDOFF_ANSWER_RESERVE_TOKENS <= CONTEXT


def _fits_only_without_the_factor() -> list[TranscriptEntry]:
    """The shortest conversation whose summary request fits by the plain estimate but not
    once the estimate is multiplied by the factor."""
    for turns in range(1, 40):
        entries = _long_conversation(turns, 600)
        request = summary_request(entries, _request(), 1, in_progress=_in_progress())
        if _fits(request) and not _fits_with_factor(request):
            return entries
    raise AssertionError("no conversation size falls between the two estimates")


def test_a_summary_that_fits_only_without_the_factor_is_trimmed_further() -> None:
    entries = _fits_only_without_the_factor()
    plain = summary_request(entries, _request(), 1, in_progress=_in_progress())

    fitted = summary_request(
        entries, _request(), 1, in_progress=_in_progress(), context_tokens=CONTEXT
    )

    assert _fits_with_factor(fitted)
    assert _data(fitted)["omitted_steps"] > _data(plain)["omitted_steps"]
    first = _data(fitted)["conversation"][0]
    assert (first["kind"], first["text"]) == ("user", FIRST_MESSAGE)


def test_the_fitted_long_summary_fits_with_the_factor() -> None:
    fitted = summary_request(
        _long_conversation(), _request(), 1, in_progress=_in_progress(), context_tokens=CONTEXT
    )

    assert _fits_with_factor(fitted)


def test_with_context_size_zero_the_factor_changes_nothing() -> None:
    entries = _fits_only_without_the_factor()

    fitted = summary_request(entries, _request(), 1, in_progress=_in_progress(), context_tokens=0)

    assert fitted == summary_request(entries, _request(), 1, in_progress=_in_progress())
