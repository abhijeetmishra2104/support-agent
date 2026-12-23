"""Tool results carry the policy's decision next to the error code, when there is one.

A Denied or MustEscalate decision reaches the model as a failed result whose error is the
decision's code and whose message is its reason; an allowed write says "Allowed". Results
that involve no policy decision serialise exactly as before.
"""

import json

import pytest

from agent.policy.decisions import Denied, MustEscalate
from agent.tools.base import ORDER_NOT_FOUND, ToolResult, decision_result


def test_result_without_a_decision_has_no_decision_key() -> None:
    assert "decision" not in json.loads(ToolResult(ok=True, data=1).to_output())
    assert "decision" not in json.loads(ORDER_NOT_FOUND.to_output())


def test_allowed_result_serialises_its_decision() -> None:
    result = ToolResult(ok=True, data={"id": 1}, decision="Allowed")

    assert result.to_output() == json.dumps(
        {"ok": True, "data": {"id": 1}, "decision": "Allowed"},
        sort_keys=True,
        separators=(",", ":"),
    )


def test_refused_result_serialises_its_decision() -> None:
    result = ToolResult(ok=False, error="code", message="Why.", decision="MustEscalate")

    assert result.to_output() == json.dumps(
        {"ok": False, "error": "code", "message": "Why.", "decision": "MustEscalate"},
        sort_keys=True,
        separators=(",", ":"),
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
