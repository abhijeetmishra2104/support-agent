"""create_refund: refund part or all of an order, only when the refund policy allows it.

The handler validates the arguments, reads the order and the customer's past refunds, asks
the policy, and writes only on Allowed. Denied and MustEscalate go back to the model as
they are; the store is never asked.

The store checks its own rules and the agent's limits again under its lock, because another
conversation's refund may have been saved since our read. What it refuses then is a decision
too: Denied for the store's rules, MustEscalate for the agent's limits.
"""

import dataclasses
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from agent.policy.decisions import Allowed, Denied, MustEscalate, OrderNotFound
from agent.policy.facts import PastRefund, format_usd
from agent.policy.limits import (
    AGENT_REFUND_LIMIT_CENTS,
    AGENT_REFUNDS_WINDOW_DAYS,
    MAX_AGENT_REFUNDS_IN_WINDOW,
)
from agent.policy.refunds import check_refund
from agent.tools.base import (
    INVALID_AMOUNT,
    INVALID_ARGUMENTS,
    ORDER_NOT_FOUND,
    POLICY_ALLOWED_KEY,
    STORE_UNAVAILABLE,
    TOOL_FAILED,
    OrderId,
    SafeText,
    Tool,
    ToolContext,
    ToolResult,
    decision_result,
    order_facts,
)
from agent.tools.compact import compact_refund
from agent.tools.schemas import OrderDetailView, RefundView
from agent.tools.store_client import (
    MAX_DB_INT,
    StoreConflict,
    StoreNotFound,
    StoreUnavailable,
)

# The store's reasons for refusing a refund the policy allowed (its data changed between
# our read and the write), in our own words: the store's message is never passed on. A limit
# of the agent's is MustEscalate, as in the policy: a person may still approve the refund.
_STORE_REFUSALS: Mapping[str, Denied | MustEscalate] = {
    refusal.code: refusal
    for refusal in (
        Denied(
            code="order_cancelled",
            reason="The store's records show the order is cancelled, so no refund was made.",
        ),
        Denied(
            code="order_fully_refunded",
            reason="The store's records show the order is already fully refunded, so no refund "
            "was made.",
        ),
        Denied(
            code="refund_exceeds_remaining",
            reason="The store's records show the amount is more than is left to refund on the "
            "order, so no refund was made.",
        ),
        MustEscalate(
            code="refund_above_agent_limit",
            reason="The store's records show this refund would take the agent-approved refunds "
            f"on the order above the {format_usd(AGENT_REFUND_LIMIT_CENTS)} the agent may "
            "approve per order on its own, so no refund was made. It needs a human's approval.",
        ),
        MustEscalate(
            code="agent_refund_limit_reached",
            reason="The store's records show the customer already has "
            f"{MAX_AGENT_REFUNDS_IN_WINDOW} agent-approved refunds in the last "
            f"{AGENT_REFUNDS_WINDOW_DAYS} days, the most the agent may approve in that time, "
            "so no refund was made. A further refund needs a human's approval.",
        ),
    )
}


class RefundArgs(BaseModel):
    # Extra keys (customer_id, approved_by) are ignored: they cannot change whose order is
    # refunded or who approved it, and refusing them would only make the model retry.
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    order_id: OrderId
    # Strict: 40.5, 40.0, "4000" and true are refused rather than turned into cents.
    amount_cents: Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]
    reason: Annotated[SafeText, Field(min_length=1, max_length=500)]


def create_refund(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    args = _parse(arguments)
    if isinstance(args, ToolResult):
        return args
    read = _read(args.order_id, context)
    if isinstance(read, ToolResult):
        return read
    order, refunds = read
    outcome = check_refund(
        customer_id=context.customer_id,
        order=order_facts(order),
        amount_cents=args.amount_cents,
        past_refunds=[_past_refund(refund) for refund in refunds],
        now=context.now(),
        over_limit_requested=context.over_limit_refund_requested,
    )
    if isinstance(outcome, OrderNotFound):
        return ORDER_NOT_FOUND
    if not isinstance(outcome, Allowed):
        return decision_result(outcome)
    return _write(args, outcome, context)


def _parse(arguments: dict[str, Any]) -> RefundArgs | ToolResult:
    """The arguments, or the error to return, before the store or the policy sees anything.

    A bad amount on its own gets its own code, so the model works the amount out again.
    When other fields are wrong too, the call as a whole is malformed: invalid_arguments.
    """
    try:
        return RefundArgs.model_validate(arguments)
    except ValidationError as error:
        if all(detail["loc"][:1] == ("amount_cents",) for detail in error.errors()):
            return INVALID_AMOUNT
        return INVALID_ARGUMENTS


def _past_refund(refund: RefundView) -> PastRefund:
    return PastRefund(
        order_id=refund.order_id,
        amount_cents=refund.amount_cents,
        approved_by=refund.approved_by,
        created_at=refund.created_at,
    )


def _read(
    order_id: int, context: ToolContext
) -> tuple[OrderDetailView, list[RefundView]] | ToolResult:
    try:
        # Someone else's order is StoreNotFound here, before the policy is even asked.
        order = context.store.get_order(order_id, owner_id=context.customer_id)
        refunds = context.store.list_refunds(context.customer_id)
    except StoreNotFound:
        return ORDER_NOT_FOUND
    except StoreUnavailable:
        return STORE_UNAVAILABLE
    return order, refunds


def _write(args: RefundArgs, allowed: Allowed, context: ToolContext) -> ToolResult:
    try:
        refund = context.store.create_refund(
            args.order_id, amount_cents=args.amount_cents, reason=args.reason, allowed=allowed
        )
    except StoreNotFound:
        return ORDER_NOT_FOUND
    except StoreConflict as conflict:
        # The keys are exactly the codes the client lets through as StoreConflict (a test
        # checks this), so every conflict has its wording and none needs a fallback.
        return decision_result(_STORE_REFUSALS[conflict.code])
    except StoreUnavailable:
        # Nobody knows whether the refund was made, even after the client's one retry.
        # Still a failure to the model, but the amount the policy allowed is kept, so the
        # handoff summary written after repeated failures can name it.
        return dataclasses.replace(STORE_UNAVAILABLE, policy_allowed_cents=args.amount_cents)
    return ToolResult(ok=True, data=compact_refund(refund), decision="Allowed")


def outcome_unknown(payload: Mapping[str, Any]) -> bool:
    """Whether a create_refund result, as saved, leaves open if the refund was made: the
    store never answered the write, or the tool broke at an unknown point. A failed read
    carries no allowed amount, so there it is certain that nothing was sent."""
    return POLICY_ALLOWED_KEY in payload or payload.get("error") == TOOL_FAILED.error


CREATE_REFUND = Tool(
    name="create_refund",
    description=(
        "Refund part or all of one of the signed-in customer's orders. The store policy is "
        "checked first; the result's decision is Allowed, Denied or MustEscalate, and the "
        "message gives the reason. Returns order_not_found if the customer has no order "
        "with that number."
    ),
    parameters={
        "type": "object",
        "properties": {
            "order_id": {"type": "integer", "description": "The order number, e.g. 1001."},
            "amount_cents": {
                "type": "integer",
                "description": "The amount to refund in US cents, a whole number: $40.00 is 4000.",
            },
            "reason": {
                "type": "string",
                "description": "Why the customer wants the refund, in one short sentence "
                "(at most 500 characters).",
            },
        },
        "required": ["order_id", "amount_cents", "reason"],
        "additionalProperties": False,
    },
    handler=create_refund,
    writes=True,
)
