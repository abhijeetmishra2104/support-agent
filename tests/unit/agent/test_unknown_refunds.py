"""A refund that may or may not have gone through is never reported as made or as not made.

When both answers to a refund request are lost (feature 24), the tool's result is
`store_unavailable` with `policy_allowed_cents`. Telling the customer "it was not made, try
again", or telling the person with the ticket "not done", invites a second payout. So the
prompt, the customer's reply and the ticket all say that the outcome is unknown.
"""

import dataclasses
import json
from typing import Any

import httpx2
import pytest

from agent.handoff import render_summary, tool_facts, tool_steps
from agent.llm import ModelResponse
from agent.prompts import build_instructions
from agent.refund_guard import UNCONFIRMED_MESSAGE
from agent.schemas import TranscriptEntry
from agent.tools.base import STORE_UNAVAILABLE, TOOL_FAILED, ToolResult
from agent.tools.store_client import StoreUnavailable
from tests.agent_fakes import (
    FAKE_NOW,
    FakeEscalator,
    FakeStore,
    LostAnswers,
    text_reply,
    tool_request,
)
from tests.unit.agent.loop_harness import (
    LARGE_ORDER,
    SMALL_ORDER,
    Harness,
    handed_off,
    human_handed_off,
    last_reply,
    policy_handed_off,
    policy_store,
    refund,
    results,
)
from tests.unit.agent.test_handoff import _stored

ASK = f"Please refund $20 on order {SMALL_ORDER}."
NOT_MADE = "Sorry, the refund was not made. Please try again later."
PROMISE = "The refund was not made. I will escalate this to a human now."
REFUSAL = f"Order {SMALL_ORDER} is outside the 30-day window, so I cannot approve a refund."
UNKNOWN = dataclasses.replace(STORE_UNAVAILABLE, policy_allowed_cents=2000)


def unanswered_store() -> FakeStore:
    """Reads work, and no refund request ever gets an answer."""
    store = policy_store()
    store.write_failure = "timeout"
    return store


def try_refund(order_id: int = SMALL_ORDER, call_id: str = "c1") -> ModelResponse:
    return tool_request(("create_refund", refund(order_id, 2000)), call_ids=[call_id])


# The prompt


def prompt_line(words: str) -> str:
    prompt = build_instructions(FAKE_NOW.date(), memory_tools=True, with_notes=False)
    [line] = [line for line in prompt.splitlines() if words in line]
    return line


def test_the_prompt_says_such_a_refund_may_or_may_not_have_gone_through() -> None:
    line = prompt_line("policy_allowed_cents")

    assert "may or may not have gone through" in line
    assert "could not be confirmed" in line
    assert "never that it was or was not made" in line
    assert "`tool_failed`" in line
    assert "changed nothing" not in line


def test_the_prompt_suggests_trying_again_only_for_other_failures() -> None:
    assert "any other `store_unavailable`" in prompt_line("trying again later")


# The reply to the customer


def test_a_reply_that_says_the_unanswered_refund_was_not_made_is_not_sent() -> None:
    h = Harness(try_refund(), text_reply(NOT_MADE), store=unanswered_store())

    events = h.run(ASK)

    assert [error for _, _, error in results(events)] == ["store_unavailable"]
    assert len(h.refund_posts()) == 2  # one refund, sent twice by the store client
    assert last_reply(events).text == UNCONFIRMED_MESSAGE
    assert NOT_MADE not in h.recorded_text()


def test_a_wrong_refusal_is_not_sent_after_the_loops_own_refund_got_no_answer() -> None:
    h = Harness(text_reply(REFUSAL), store=unanswered_store())

    events = h.run(ASK)

    assert [(name, error) for _, name, error in results(events)] == [
        ("create_refund", "store_unavailable")
    ]
    assert last_reply(events).text == UNCONFIRMED_MESSAGE


def test_a_reply_about_a_refund_that_could_not_be_read_is_sent_as_written() -> None:
    store = policy_store()
    store.failures["get_order"] = "connect"
    h = Harness(try_refund(), text_reply(NOT_MADE), store=store)

    events = h.run(ASK)

    assert h.refund_posts() == []
    assert last_reply(events).text == NOT_MADE


def test_a_call_that_never_ran_does_not_settle_the_unanswered_refund() -> None:
    bad = tool_request(("create_refund", '{"order_id": "x"}'), call_ids=["c2"])
    h = Harness(try_refund(), bad, text_reply(NOT_MADE), store=unanswered_store())

    events = h.run(ASK)

    assert [error for _, _, error in results(events)] == ["store_unavailable", "invalid_arguments"]
    assert last_reply(events).text == UNCONFIRMED_MESSAGE


def test_a_refund_that_succeeds_afterwards_is_reported_by_the_model() -> None:
    reply = f"Your $20.00 refund on order {SMALL_ORDER} has been made."
    store = policy_store()
    # Both answers to the first call are lost, and the second call is answered.
    lost = LostAnswers(store.transport.handle_request, httpx2.ReadTimeout, httpx2.ReadTimeout)
    store.transport = httpx2.MockTransport(lost.handle_request)
    h = Harness(try_refund(), try_refund(call_id="c2"), text_reply(reply), store=store)

    events = h.run(ASK)

    assert [error for _, _, error in results(events)] == ["store_unavailable", None]
    assert last_reply(events).text == reply


# The tickets a turn must still open


@pytest.mark.parametrize(
    ("asked", "reply", "trigger", "sent"),
    [
        (f"{ASK} I want to talk to a human.", NOT_MADE, "customer_requested_human", "human"),
        (f"{ASK} I did not place this order.", NOT_MADE, "policy_requires_escalation", "policy"),
        (ASK, PROMISE, "model_requested", "failure"),
    ],
    ids=["asks-for-a-person", "reports-fraud", "promised"],
)
def test_a_ticket_the_turn_calls_for_still_opens(
    asked: str, reply: str, trigger: str, sent: str
) -> None:
    h = Harness(try_refund(), text_reply(reply), text_reply(reply), store=unanswered_store())

    events = h.run(asked)

    assert h.triggers() == [trigger]
    messages = {
        "human": human_handed_off(),
        "policy": policy_handed_off(),
        "failure": handed_off(),
    }
    assert last_reply(events).text == messages[sent]


@pytest.mark.parametrize(
    ("asked", "reply"),
    [(f"{ASK} I want to talk to a human.", NOT_MADE), (ASK, PROMISE)],
    ids=["asks-for-a-person", "promised"],
)
def test_when_that_ticket_cannot_be_opened_the_reply_says_the_outcome_is_unknown(
    asked: str, reply: str
) -> None:
    h = Harness(
        try_refund(),
        text_reply(reply),
        text_reply(reply),
        store=unanswered_store(),
        escalator=FakeEscalator(escalate_error=StoreUnavailable("down")),
    )

    events = h.run(asked)

    assert last_reply(events).text == UNCONFIRMED_MESSAGE


# The ticket


def attempt(tool: str, arguments: dict[str, Any], result: ToolResult) -> Any:
    """The ticket's line for one call to a write tool."""
    entries = [
        TranscriptEntry(
            id=1,
            kind="tool_call",
            tool_name=tool,
            call_id="c1",
            arguments=json.dumps(arguments),
            created_at=FAKE_NOW,
        ),
        TranscriptEntry(
            id=2,
            kind="tool_result",
            call_id="c1",
            output=result.to_output(),
            created_at=FAKE_NOW,
        ),
    ]
    [tried] = tool_facts(tool_steps(entries)).tried
    return tried


@pytest.mark.parametrize("result", [UNKNOWN, TOOL_FAILED], ids=["no-answer", "tool-failed"])
def test_the_ticket_says_the_refunds_outcome_is_unknown(result: ToolResult) -> None:
    tried = attempt("create_refund", refund(SMALL_ORDER, 2000), result)

    assert tried.result == (
        f"outcome unknown: {result.error}. It may have gone through: check the order's "
        "refunds before making another."
    )
    assert tried.decision is None
    assert "not done" not in render_summary(_stored(tried=[tried]))


@pytest.mark.parametrize(
    ("tool", "result"),
    [
        ("create_refund", STORE_UNAVAILABLE),
        ("change_shipping_address", STORE_UNAVAILABLE),
        ("change_shipping_address", TOOL_FAILED),
    ],
    ids=["failed-read", "address", "address-tool-failed"],
)
def test_any_other_failed_write_is_still_not_done(tool: str, result: ToolResult) -> None:
    tried = attempt(tool, {"order_id": SMALL_ORDER}, result)

    assert tried.result == f"not done: {result.error}"


def test_a_refused_refund_is_still_not_done() -> None:
    refused = ToolResult(
        ok=False, error="refund_above_agent_limit", message="No.", decision="MustEscalate"
    )

    tried = attempt("create_refund", refund(LARGE_ORDER, 20_000), refused)

    assert tried.result == "not done: refund_above_agent_limit"
