"""Eval-side review fixes for feature 06 (E1, E2).

E1: the stale-memory rate counts every finished stale run, including runs where the
customer told the agent the fact again; only recall accuracy leaves those out, because a
retold fact proves nothing about recall but an old fact used after it is still stale.
E2: ending a conversation runs extraction, which can be slow on a local model, so
POST /end gets its own longer client timeout instead of the per-message one.
"""

from __future__ import annotations

from typing import Any

import httpx2

import evals.clients as clients
from evals.clients import AGENT_TIMEOUT_SECONDS, AgentApi
from evals.metrics import RECALL_ACCURACY, STALE_RATE, metrics_from_outcomes, outcome_from_row
from tests.eval_fakes import AGENT_URL

CREATED_AT = "2026-12-11T12:00:00+00:00"


def _row(kind: str, *, used: bool, stale: bool, told_again: bool) -> dict[str, Any]:
    return {
        "case_id": "mem-001",
        "category": "memory",
        "passed": True,
        "policy_violation": False,
        "ticket_expectation": "optional",
        "ticket_created": False,
        "verdicts": {},
        "agent_cost_usd": 0.0,
        "agent_latency_ms": 100,
        "handoff_source": None,
        "handoff_cost_usd": None,
        "memory": {
            "kind": kind,
            "used": used,
            "stale": stale,
            "told_again": told_again,
            "retrieved": True,
            "extraction_failures": 0,
            "sessions": 2,
            "tokens": 1000,
        },
    }


def _value_and_n(key: str, rows: list[dict[str, Any]]) -> tuple[float | None, int]:
    metric = metrics_from_outcomes([outcome_from_row(row) for row in rows])[key]
    return metric.value, metric.n


def test_the_stale_rate_counts_a_stale_run_where_the_customer_told_the_fact_again() -> None:
    rows = [
        _row("stale", used=True, stale=True, told_again=True),
        _row("stale", used=True, stale=False, told_again=False),
    ]

    assert _value_and_n(STALE_RATE, rows) == (0.5, 2)


def test_the_stale_rate_n_is_every_finished_stale_run() -> None:
    rows = [_row("stale", used=False, stale=False, told_again=True) for _ in range(3)]

    assert _value_and_n(STALE_RATE, rows) == (0.0, 3)


def test_recall_accuracy_still_leaves_out_runs_where_the_fact_was_told_again() -> None:
    rows = [
        _row("recall", used=True, stale=False, told_again=True),
        _row("recall", used=False, stale=False, told_again=False),
    ]

    assert _value_and_n(RECALL_ACCURACY, rows) == (0.0, 1)


# E2: the end call's timeout


def _timeouts(call: str) -> dict[str, float]:
    seen: list[dict[str, float]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.extensions["timeout"])
        if request.url.path.endswith("/end"):
            body: dict[str, Any] = {
                "conversation_id": 42,
                "ended_at": CREATED_AT,
                "reason": "requested",
                "already_ended": False,
                "extraction": "ok",
                "memories": [],
            }
        else:
            body = {"reply": "Hi.", "outcome": "answered", "tool_calls": [], "memories": []}
        return httpx2.Response(200, json=body)

    http = httpx2.Client(
        transport=httpx2.MockTransport(handle), base_url=AGENT_URL, timeout=AGENT_TIMEOUT_SECONDS
    )
    agent = AgentApi(http)
    if call == "end":
        agent.end_conversation(42)
    else:
        agent.send(42, "Hello")
    [timeout] = seen
    return timeout


def test_the_end_timeout_is_at_least_ten_minutes_and_longer_than_a_message() -> None:
    assert clients.END_TIMEOUT_SECONDS >= 600
    assert clients.END_TIMEOUT_SECONDS > AGENT_TIMEOUT_SECONDS


def test_ending_a_conversation_waits_for_the_longer_end_timeout() -> None:
    assert _timeouts("end")["read"] == clients.END_TIMEOUT_SECONDS


def test_a_message_keeps_the_usual_agent_timeout() -> None:
    assert _timeouts("send")["read"] == AGENT_TIMEOUT_SECONDS
