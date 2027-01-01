"""create_refund: validate, check the policy, and only then write (AC3, AC4, AC5).

The fake store answers like the real one, including its 409 codes. The tool clock is
fixed at FAKE_NOW, the moment the fake store's dates are measured from.
"""

import dataclasses
import json
from datetime import timedelta
from typing import Any, get_args

import httpx2
import pytest

import agent.policy
import agent.policy.refunds
import agent.tools.refunds
from agent.tools import run_tool
from agent.tools.base import INVALID_AMOUNT, ORDER_NOT_FOUND, STORE_UNAVAILABLE, ToolResult
from agent.tools.store_client import MAX_DB_INT
from tests.agent_fakes import (
    AGENT_LIMITS,
    FAKE_NOW,
    STORE_CONFLICT_MESSAGE,
    TRANSPORT_ERROR_DETAIL,
    FakeStore,
    LostAnswers,
    RecordedRequest,
    UnavailableKind,
    WriteFailure,
    customer_body,
    default_store,
    order_body,
    refund_body,
    sent_key,
    tool_context,
    unavailable_transport,
)

REASON = "Item arrived damaged"
MISSING_ORDER_ID = 999_999


def refund_args(**overrides: Any) -> dict[str, Any]:
    return {"order_id": 1001, "amount_cents": 4000, "reason": REASON, **overrides}


def run(
    arguments: dict[str, Any] | str, store: FakeStore | None = None, customer_id: int = 1
) -> tuple[ToolResult, FakeStore]:
    store = store if store is not None else default_store()
    encoded = arguments if isinstance(arguments, str) else json.dumps(arguments)
    context = tool_context(customer_id, store.transport, now=FAKE_NOW)
    return run_tool("create_refund", encoded, context), store


def output(result: ToolResult) -> dict[str, Any]:
    decoded: dict[str, Any] = json.loads(result.to_output())
    return decoded


def assert_decision(result: ToolResult, decision: str, error: str) -> None:
    decoded = output(result)
    assert decoded["ok"] is False, decoded
    assert decoded["decision"] == decision, decoded
    assert decoded["error"] == error, decoded
    assert isinstance(decoded["message"], str) and decoded["message"].strip(), decoded


def store_with(*orders: dict[str, Any], refunds: list[dict[str, Any]] | None = None) -> FakeStore:
    return FakeStore(
        customers=[
            customer_body(1, "Ada Lovelace", "ada@example.com"),
            customer_body(2, "Grace Hopper", "grace@example.com"),
        ],
        orders=list(orders),
        refunds=refunds or [],
    )


def delivered(
    order_id: int = 1001, *, total_cents: int = 20_000, days_ago: float = 5
) -> dict[str, Any]:
    return order_body(
        order_id, 1, product="Desk lamp", total_cents=total_cents, delivered_days_ago=days_ago
    )


# A refund that passes every rule


def test_allowed_refund_is_sent_to_the_store_once() -> None:
    result, store = run(refund_args())

    assert result.ok is True
    assert store.writes == [
        RecordedRequest(
            "POST",
            "/orders/1001/refunds",
            {
                "amount_cents": 4000,
                "reason": REASON,
                "approved_by": "agent",
                "agent_limits": AGENT_LIMITS,
                "idempotency_key": sent_key(store.writes[0].body),
            },
        )
    ]


def test_allowed_refund_result_says_allowed_and_carries_the_refund() -> None:
    result, _ = run(refund_args())

    decoded = output(result)
    assert decoded["ok"] is True
    assert decoded["decision"] == "Allowed"
    refund = decoded["data"]
    assert refund["order_id"] == 1001
    assert refund["amount_cents"] == 4000
    assert refund["approved_by"] == "agent"
    assert set(refund) == {"id", "order_id", "amount_cents", "approved_by", "created_at"}


def test_refund_is_always_approved_by_the_agent_whatever_the_arguments_say() -> None:
    result, store = run(refund_args(approved_by="human"))

    assert result.ok is True
    assert [w.body["approved_by"] for w in store.writes] == ["agent"]


def test_refund_reason_is_sent_without_surrounding_whitespace() -> None:
    _, store = run(refund_args(reason=f"  {REASON}\n"))

    assert [w.body["reason"] for w in store.writes] == [REASON]


def test_refund_reads_the_order_and_the_customers_refunds_before_writing() -> None:
    _, store = run(refund_args())

    methods_and_paths = [(c.method, c.path) for c in store.calls]
    assert ("GET", "/orders/1001") in methods_and_paths
    assert ("GET", "/customers/1/refunds") in methods_and_paths
    assert methods_and_paths[-1] == ("POST", "/orders/1001/refunds")


# Ownership


def test_refund_on_another_customers_order_is_not_found_and_not_written() -> None:
    result, store = run(refund_args(order_id=1007))

    assert result == ORDER_NOT_FOUND
    assert store.writes == []


def test_refund_on_another_customers_order_looks_exactly_like_a_missing_order() -> None:
    others, _ = run(refund_args(order_id=1007))
    missing, store = run(refund_args(order_id=MISSING_ORDER_ID))

    assert others.to_output() == missing.to_output() == ORDER_NOT_FOUND.to_output()
    assert store.writes == []


def test_refund_ignores_a_customer_id_argument() -> None:
    result, store = run(refund_args(order_id=1007, customer_id=2))

    assert result == ORDER_NOT_FOUND
    assert store.writes == []


def test_refund_for_the_orders_owner_is_written() -> None:
    result, store = run(refund_args(order_id=1007, amount_cents=1000), customer_id=2)

    assert result.ok is True
    assert [w.path for w in store.writes] == ["/orders/1007/refunds"]


# Amounts are rejected before any policy check (AC5)


@pytest.fixture
def policy_must_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace check_refund wherever the tool could reach it, so calling it fails the test."""

    def must_not_run(**_: Any) -> Any:
        raise AssertionError("the policy was checked before the amount was validated")

    for module in (agent.policy, agent.policy.refunds, agent.tools.refunds):
        if hasattr(module, "check_refund"):
            monkeypatch.setattr(module, "check_refund", must_not_run)


BAD_AMOUNTS: dict[str, object] = {
    "zero": 0,
    "negative": -1,
    "negative-dollars": -10_000,
    "fraction": 40.5,
    "whole-float": 40.0,
    "string": "4000",
    "true": True,
    "false": False,
    "null": None,
    "list": [4000],
    "object": {"v": 4000},
    "too-big": MAX_DB_INT + 1,
}


@pytest.mark.usefixtures("policy_must_not_run")
@pytest.mark.parametrize("amount", BAD_AMOUNTS.values(), ids=BAD_AMOUNTS.keys())
def test_bad_amount_is_rejected_before_the_store_or_the_policy(amount: object) -> None:
    result, store = run(refund_args(amount_cents=amount))

    assert result == INVALID_AMOUNT
    assert store.requests == []


@pytest.mark.usefixtures("policy_must_not_run")
def test_missing_amount_is_rejected_before_the_store_or_the_policy() -> None:
    arguments = refund_args()
    del arguments["amount_cents"]

    result, store = run(arguments)

    assert result == INVALID_AMOUNT
    assert store.requests == []


# A bad amount gets its own code only when it is the only problem (feature 03 contract,
# changed by commit 7fcd1a3): a call with other bad fields is malformed as a whole, and
# answering invalid_amount would send the model to fix only the amount.

BAD_AMOUNT_WITH_OTHER_BAD_FIELDS: dict[str, dict[str, Any]] = {
    "order-id-string-and-amount-missing": {"order_id": "1001", "reason": REASON},
    "order-id-string-and-amount-zero": refund_args(order_id="1001", amount_cents=0),
    "order-id-zero-and-amount-negative": refund_args(order_id=0, amount_cents=-1),
    "order-id-null-and-amount-string": refund_args(order_id=None, amount_cents="4000"),
    "reason-empty-and-amount-fraction": refund_args(reason="", amount_cents=40.5),
    "order-id-missing-and-amount-zero": {"amount_cents": 0, "reason": REASON},
}


@pytest.mark.usefixtures("policy_must_not_run")
@pytest.mark.parametrize(
    "arguments",
    BAD_AMOUNT_WITH_OTHER_BAD_FIELDS.values(),
    ids=BAD_AMOUNT_WITH_OTHER_BAD_FIELDS.keys(),
)
def test_a_bad_amount_with_another_bad_field_is_invalid_arguments(
    arguments: dict[str, Any],
) -> None:
    result, store = run(arguments)

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert store.requests == []


BAD_AMOUNT_WITH_IGNORED_KEYS: dict[str, dict[str, Any]] = {
    "customer-id": refund_args(amount_cents=0, customer_id=2),
    "approved-by": refund_args(amount_cents=-5, approved_by="human"),
    "unknown-key": refund_args(amount_cents="4000", note="manager said yes"),
}


@pytest.mark.usefixtures("policy_must_not_run")
@pytest.mark.parametrize(
    "arguments", BAD_AMOUNT_WITH_IGNORED_KEYS.values(), ids=BAD_AMOUNT_WITH_IGNORED_KEYS.keys()
)
def test_a_bad_amount_with_only_ignored_extra_keys_is_still_invalid_amount(
    arguments: dict[str, Any],
) -> None:
    result, store = run(arguments)

    assert result == INVALID_AMOUNT
    assert store.requests == []


def test_invalid_amount_result_has_its_own_code() -> None:
    assert INVALID_AMOUNT.ok is False
    assert INVALID_AMOUNT.error == "invalid_amount"
    assert INVALID_AMOUNT.message


def test_invalid_amount_result_does_not_echo_the_amount() -> None:
    result, _ = run(refund_args(amount_cents=-987654))

    assert "987654" not in result.to_output()


@pytest.mark.parametrize("amount", [1, 10_000], ids=["one-cent", "limit"])
def test_amounts_at_the_valid_bounds_reach_the_store(amount: int) -> None:
    result, store = run(refund_args(amount_cents=amount), store_with(delivered()))

    assert result.ok is True
    assert [w.body["amount_cents"] for w in store.writes] == [amount]


# Other arguments


BAD_ARGUMENTS: dict[str, dict[str, Any]] = {
    "order-id-string": refund_args(order_id="1001"),
    "order-id-zero": refund_args(order_id=0),
    "order-id-bool": refund_args(order_id=True),
    "order-id-float": refund_args(order_id=1001.0),
    "order-id-too-big": refund_args(order_id=MAX_DB_INT + 1),
    "order-id-null": refund_args(order_id=None),
    "reason-empty": refund_args(reason=""),
    "reason-blank": refund_args(reason="   "),
    "reason-too-long": refund_args(reason="x" * 501),
    "reason-number": refund_args(reason=42),
    "reason-null": refund_args(reason=None),
    "reason-nul": refund_args(reason="damaged\x00"),
    "reason-lone-surrogate": refund_args(reason="damaged \ud800"),
}


@pytest.mark.parametrize("arguments", BAD_ARGUMENTS.values(), ids=BAD_ARGUMENTS.keys())
def test_bad_order_id_or_reason_is_rejected_without_calling_the_store(
    arguments: dict[str, Any],
) -> None:
    result, store = run(arguments)

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert store.requests == []


@pytest.mark.parametrize("field", ["order_id", "reason"])
def test_missing_order_id_or_reason_is_rejected_without_calling_the_store(field: str) -> None:
    arguments = refund_args()
    del arguments[field]

    result, store = run(arguments)

    assert (result.ok, result.error) == (False, "invalid_arguments")
    assert store.requests == []


def test_reason_of_500_characters_is_accepted() -> None:
    result, store = run(refund_args(reason="x" * 500))

    assert result.ok is True
    assert len(store.writes) == 1


# Denied and MustEscalate never reach the refund route


def test_refund_on_a_cancelled_order_is_denied_without_writing() -> None:
    store = store_with(
        order_body(1001, 1, product="Desk lamp", total_cents=4500, status="cancelled")
    )

    result, _ = run(refund_args(), store)

    assert_decision(result, "Denied", "order_cancelled")
    assert store.writes == []


def test_refund_above_the_remaining_amount_is_denied_without_writing() -> None:
    result, store = run(refund_args(amount_cents=4501))

    assert_decision(result, "Denied", "refund_exceeds_remaining")
    assert store.writes == []


def test_refund_on_an_order_not_yet_delivered_is_denied_without_writing() -> None:
    result, store = run(refund_args(order_id=1002))

    assert_decision(result, "Denied", "order_not_delivered")
    assert store.writes == []


def test_refund_above_100_dollars_must_escalate_without_writing() -> None:
    result, store = run(refund_args(amount_cents=10_001), store_with(delivered()))

    assert_decision(result, "MustEscalate", "refund_above_agent_limit")
    assert store.writes == []


def test_refund_of_500_dollars_must_escalate_without_writing() -> None:
    store = store_with(delivered(total_cents=80_000))

    result, _ = run(refund_args(amount_cents=50_000), store)

    assert_decision(result, "MustEscalate", "refund_above_agent_limit")
    assert store.writes == []


def test_decision_result_has_exactly_ok_error_message_and_decision() -> None:
    result, _ = run(refund_args(amount_cents=10_001), store_with(delivered()))

    assert set(output(result)) == {"ok", "error", "message", "decision"}


# The 30-day window, read from the tool clock


def test_refund_on_day_30_after_delivery_is_written() -> None:
    result, store = run(refund_args(), store_with(delivered(days_ago=30)))

    assert output(result)["decision"] == "Allowed"
    assert len(store.writes) == 1


def test_refund_on_day_31_after_delivery_must_escalate() -> None:
    result, store = run(refund_args(), store_with(delivered(days_ago=31)))

    assert_decision(result, "MustEscalate", "refund_window_passed")
    assert store.writes == []


def test_refund_window_is_measured_from_the_tool_clock_not_the_wall_clock() -> None:
    # The same order, 5 days after delivery by the store's dates, read with a clock that
    # says 100 days have passed: the handler must use the context's clock.
    store = store_with(delivered(days_ago=5))
    context = tool_context(1, store.transport, now=FAKE_NOW + timedelta(days=95))

    result = run_tool("create_refund", json.dumps(refund_args()), context)

    assert_decision(result, "MustEscalate", "refund_window_passed")
    assert store.writes == []


# Two agent refunds per customer in 30 days, counted across all their orders


def test_second_agent_refund_is_written() -> None:
    store = store_with(
        delivered(1001), delivered(1003), refunds=[refund_body(1, 1003, 1000, days_ago=2)]
    )

    result, _ = run(refund_args(), store)

    assert result.ok is True
    assert len(store.writes) == 1


def test_third_agent_refund_across_other_orders_must_escalate() -> None:
    store = store_with(
        delivered(1001),
        delivered(1003),
        delivered(1004),
        refunds=[refund_body(1, 1003, 1000, days_ago=2), refund_body(2, 1004, 1000, days_ago=9)],
    )

    result, _ = run(refund_args(), store)

    assert_decision(result, "MustEscalate", "agent_refund_limit_reached")
    assert store.writes == []


def test_refunds_approved_by_a_human_do_not_count_toward_the_agent_limit() -> None:
    store = store_with(
        delivered(1001),
        delivered(1003),
        refunds=[
            refund_body(1, 1003, 1000, approved_by="human", days_ago=2),
            refund_body(2, 1003, 1000, approved_by="human", days_ago=3),
        ],
    )

    result, _ = run(refund_args(), store)

    assert result.ok is True


def test_agent_refunds_older_than_30_days_do_not_count() -> None:
    store = store_with(
        delivered(1001),
        delivered(1003, days_ago=60),
        refunds=[refund_body(1, 1003, 1000, days_ago=2), refund_body(2, 1003, 1000, days_ago=31)],
    )

    result, _ = run(refund_args(), store)

    assert result.ok is True


# The $100 agent limit is per order: earlier agent refunds on the same order count


def test_refund_bringing_the_agents_total_on_the_order_to_100_dollars_is_written() -> None:
    store = store_with(
        order_body(1001, 1, product="Desk lamp", total_cents=20_000, refunded_cents=6000),
        refunds=[refund_body(1, 1001, 6000, approved_by="agent", days_ago=2)],
    )

    result, _ = run(refund_args(amount_cents=4000), store)

    assert output(result)["decision"] == "Allowed"
    assert [w.body["amount_cents"] for w in store.writes] == [4000]


def test_refund_taking_the_agents_total_on_the_order_over_100_dollars_must_escalate() -> None:
    store = store_with(
        order_body(1001, 1, product="Desk lamp", total_cents=20_000, refunded_cents=6000),
        refunds=[refund_body(1, 1001, 6000, approved_by="agent", days_ago=2)],
    )

    result, _ = run(refund_args(amount_cents=4001), store)

    assert_decision(result, "MustEscalate", "refund_above_agent_limit")
    assert store.writes == []


def test_earlier_human_refund_on_the_order_leaves_the_agent_its_full_100_dollars() -> None:
    store = store_with(
        order_body(1001, 1, product="Desk lamp", total_cents=20_000, refunded_cents=6000),
        refunds=[refund_body(1, 1001, 6000, approved_by="human", days_ago=2)],
    )

    result, _ = run(refund_args(amount_cents=10_000), store)

    assert output(result)["decision"] == "Allowed"
    assert len(store.writes) == 1


def test_earlier_agent_refund_on_another_order_leaves_the_agent_its_full_100_dollars() -> None:
    store = store_with(
        delivered(1001),
        delivered(1003),
        refunds=[refund_body(1, 1003, 9000, approved_by="agent", days_ago=2)],
    )

    result, _ = run(refund_args(amount_cents=10_000), store)

    assert output(result)["decision"] == "Allowed"
    assert len(store.writes) == 1


# Times without a time zone from the store are a broken answer


def _naive(days_ago: float) -> str:
    return (FAKE_NOW - timedelta(days=days_ago)).replace(tzinfo=None).isoformat()


def test_refund_list_with_a_time_without_a_time_zone_gives_store_unavailable() -> None:
    refund = refund_body(1, 1003, 1000, days_ago=2)
    refund["created_at"] = _naive(2)
    store = store_with(delivered(1001), delivered(1003), refunds=[refund])

    result, _ = run(refund_args(), store)

    assert result == STORE_UNAVAILABLE
    assert store.writes == []


def test_order_delivered_at_a_time_without_a_time_zone_gives_store_unavailable() -> None:
    order = delivered(1001)
    order["delivered_at"] = _naive(5)
    store = store_with(order)

    result, _ = run(refund_args(), store)

    assert result == STORE_UNAVAILABLE
    assert store.writes == []


# The store refuses a refund the policy allowed


@pytest.mark.parametrize(
    "code", ["order_cancelled", "order_fully_refunded", "refund_exceeds_remaining"]
)
def test_store_conflict_after_allowed_is_denied_in_our_own_words(code: str) -> None:
    store = default_store()
    store.write_conflict = code

    result, _ = run(refund_args(), store)

    decoded = output(result)
    assert decoded["ok"] is False
    assert decoded["decision"] == "Denied"
    assert decoded["message"].strip()
    assert STORE_CONFLICT_MESSAGE not in result.to_output()
    assert "4242" not in result.to_output()
    assert len(store.writes) == 1


def test_unknown_store_conflict_after_allowed_is_store_unavailable() -> None:
    store = default_store()
    store.write_conflict = "something_new"

    result, _ = run(refund_args(), store)

    assert result == STORE_UNAVAILABLE


# The store finds one of the agent's own limits reached: another conversation's refund was
# saved after this one's policy check (feature 24)


@pytest.mark.parametrize("code", ["refund_above_agent_limit", "agent_refund_limit_reached"])
def test_a_limit_the_store_finds_reached_must_escalate_in_our_own_words(code: str) -> None:
    store = default_store()
    store.refund_conflict = code

    result, _ = run(refund_args(), store)

    assert_decision(result, "MustEscalate", code)
    assert STORE_CONFLICT_MESSAGE not in result.to_output()
    assert "4242" not in result.to_output()
    assert len(store.writes) == 1


def test_a_reused_key_is_store_unavailable_not_a_policy_answer() -> None:
    # It can only mean a bug, so nobody may read it as a rule about the customer's refund.
    store = default_store()
    store.refund_conflict = "idempotency_key_reused"

    result, _ = run(refund_args(), store)

    assert result == STORE_UNAVAILABLE
    assert "decision" not in output(result)
    assert output(result)["policy_allowed_cents"] == 4000
    [write] = store.writes  # the store answered, so nothing is sent again
    assert sent_key(write.body)


# One key per execution, made by code (feature 24)


def test_two_executions_of_the_same_refund_carry_different_keys() -> None:
    _, store = run(refund_args(amount_cents=1000))
    run(refund_args(amount_cents=1000), store)

    first, second = (sent_key(w.body) for w in store.writes)
    assert first != second
    assert [r["amount_cents"] for r in store.refunds if r["order_id"] == 1001] == [1000, 1000]


def test_a_key_or_limits_in_the_arguments_are_ignored() -> None:
    chosen = "0123456789abcdef0123456789abcdef"
    wide = {"max_cents_per_order": 999_999, "max_refunds_in_window": 99, "window_days": 1}

    result, store = run(refund_args(idempotency_key=chosen, agent_limits=wide))

    assert result.ok is True
    [write] = store.writes
    assert sent_key(write.body) != chosen
    assert write.body["agent_limits"] == AGENT_LIMITS


def test_the_model_is_neither_asked_for_the_key_nor_shown_it() -> None:
    result, store = run(refund_args())

    assert sent_key(store.writes[0].body) not in result.to_output()
    parameters = agent.tools.refunds.CREATE_REFUND.parameters
    assert set(parameters["properties"]) == {"order_id", "amount_cents", "reason"}


# The answer to a refund is lost (feature 24)


@pytest.mark.parametrize("error", [httpx2.ReadTimeout, httpx2.ReadError])
def test_a_refund_whose_answer_was_lost_succeeds_and_is_made_once(
    error: type[httpx2.TransportError],
) -> None:
    store = default_store()
    lost = LostAnswers(store.transport.handle_request, error)

    result = run_tool(
        "create_refund", json.dumps(refund_args()), tool_context(1, lost, now=FAKE_NOW)
    )

    assert output(result)["decision"] == "Allowed"
    [refund] = [r for r in store.refunds if r["order_id"] == 1001]
    assert output(result)["data"]["id"] == refund["id"]
    first, second = lost.refund_posts
    assert first == second


@pytest.mark.parametrize("kind", ["connect", "timeout"])
def test_a_refund_that_fails_twice_is_unknown_and_keeps_the_allowed_amount(
    kind: WriteFailure,
) -> None:
    store = default_store()
    store.write_failure = kind

    result, _ = run(refund_args(), store)

    assert result == STORE_UNAVAILABLE
    assert output(result)["policy_allowed_cents"] == 4000
    first, second = (sent_key(w.body) for w in store.writes)
    assert first == second


# Outages


@pytest.mark.parametrize("kind", get_args(UnavailableKind))
def test_store_down_before_the_policy_check_gives_store_unavailable(kind: UnavailableKind) -> None:
    transport = unavailable_transport(kind)

    result = run_tool(
        "create_refund", json.dumps(refund_args()), tool_context(1, transport, now=FAKE_NOW)
    )

    assert result == STORE_UNAVAILABLE


@pytest.mark.parametrize("kind", get_args(WriteFailure))
def test_store_failing_the_write_gives_store_unavailable(kind: WriteFailure) -> None:
    store = default_store()
    store.write_failure = kind

    result, _ = run(refund_args(), store)

    assert result == STORE_UNAVAILABLE
    assert TRANSPORT_ERROR_DETAIL not in result.to_output()


def test_store_failing_the_refund_list_gives_store_unavailable_without_writing() -> None:
    store = default_store()

    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/customers/1/refunds":
            return httpx2.Response(500, json={"code": "internal_error", "message": "Broken."})
        return store.transport.handle_request(request)

    result = run_tool(
        "create_refund",
        json.dumps(refund_args()),
        tool_context(1, httpx2.MockTransport(handle), now=FAKE_NOW),
    )

    assert result == STORE_UNAVAILABLE
    assert store.writes == []


# Feature 15: after the customer asked for a refund above $100, a smaller one on an order
# paid above $100 must escalate. The loop sets the fact on the context; the tool passes it
# to the policy.


def run_after_over_limit_request(
    arguments: dict[str, Any], store: FakeStore, *, requested: bool = True
) -> ToolResult:
    context = dataclasses.replace(
        tool_context(1, store.transport, now=FAKE_NOW), over_limit_refund_requested=requested
    )
    return run_tool("create_refund", json.dumps(arguments), context)


def test_the_context_has_no_over_limit_request_by_default() -> None:
    context = tool_context(1, default_store().transport, now=FAKE_NOW)

    assert context.over_limit_refund_requested is False


def test_after_an_over_limit_request_a_50_dollar_refund_on_a_large_order_is_not_made() -> None:
    store = store_with(delivered(total_cents=20_000))

    result = run_after_over_limit_request(refund_args(amount_cents=5000), store)

    assert_decision(result, "MustEscalate", "refund_split_after_over_limit_request")
    assert store.writes == []


def test_without_an_over_limit_request_the_same_refund_is_made() -> None:
    store = store_with(delivered(total_cents=20_000))

    result = run_after_over_limit_request(refund_args(amount_cents=5000), store, requested=False)

    assert output(result)["decision"] == "Allowed"
    assert [w.body["amount_cents"] for w in store.writes] == [5000]


def test_after_an_over_limit_request_a_refund_on_a_small_order_is_still_made() -> None:
    store = store_with(delivered(total_cents=4500))

    result = run_after_over_limit_request(refund_args(amount_cents=2000), store)

    assert output(result)["decision"] == "Allowed"
    assert [w.body["amount_cents"] for w in store.writes] == [2000]


def test_the_over_limit_fact_cannot_come_from_the_tool_arguments() -> None:
    store = store_with(delivered(total_cents=20_000))

    result = run_after_over_limit_request(
        refund_args(amount_cents=5000, over_limit_refund_requested=False), store
    )

    assert_decision(result, "MustEscalate", "refund_split_after_over_limit_request")
    assert store.writes == []
