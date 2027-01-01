"""What the loop does when a refund may have been asked for in words its phrase lists miss.

agent/refund_guard.py reads the customer's request with fixed phrases, and customers keep
finding new ones. When it has no refund to make, and the message mentions a refund and an
amount, one model call answers a narrow question: does the customer ask for this refund now,
on which order, for how much?

The answer is never trusted: the amount must be one the customer typed, and the order one
the message names or, when it names none, the one this turn looked up. Nothing is granted
here: create_refund runs the ownership check, the open-ticket guard and the whole policy,
exactly as for the model's own call. Any doubt means doing nothing.
"""

import json
import logging
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, ValidationError

from agent.customer_requests import (
    amounts_in,
    asks_for_refund_above,
    is_only_a_price,
    may_ask_for_refund,
    may_ask_for_refund_above,
    named_order_ids,
    refund_sentences,
    reports_fraud_or_safety,
    reports_others_words,
    wants_a_person,
)
from agent.llm import ModelRequest, user_item
from agent.prompts import refund_request_prompt
from agent.refund_guard import MakeRefund, only_one, price_is_the_refund, refund_to_make
from agent.refund_replies import names_another_refund, offers_refund
from agent.tools.base import ToolContext
from agent.unattempted_refunds import looked_up_orders

logger = logging.getLogger(__name__)

Items = Sequence[Mapping[str, Any]]

# Each named order costs a store request, so a message that lists many is left alone.
MAX_ORDERS: Final = 5


def refundable_orders(
    *,
    user_text: str,
    turn_items: Items,
    earlier: Items,
    called: Collection[str],
    context: ToolContext,
) -> list[int]:
    """The orders the customer may be asking a refund on; empty when the model need not be
    asked. The words are checked first, then the ticket and the store, so no call is spent on
    a refund that would not be made."""
    if "create_refund" in called or not may_ask_for_refund(user_text):
        return []
    if (
        # Above the agent's limit: agent/unattempted_refunds.py owns it.
        asks_for_refund_above(user_text)
        or wants_a_person(user_text)
        or reports_fraud_or_safety(user_text)
        or reports_others_words(user_text)
    ):
        return []
    # "Order 1 broke and I'd like $26.00 back. Also, where is order 2?" is about order 1.
    asked_on = named_order_ids("\n".join(refund_sentences(user_text)))
    orders = asked_on if len(asked_on) == 1 else named_order_ids(user_text)
    if not orders:
        looked_up = only_one(looked_up_orders(turn_items))
        orders = [] if looked_up is None else [looked_up]
    if not orders or len(orders) > MAX_ORDERS:
        return []
    try:
        if context.escalator.is_escalated():
            return []
    except Exception as error:
        # The class only: the message may name the database's host.
        logger.warning("Checking a refund request failed (%s)", type(error).__name__)
        return []
    amount = max(amounts_in(user_text))
    return [order for order in orders if refund_to_make(order, amount, earlier, context)]


class _Answer(BaseModel):
    # Strict and closed, because a local model does not promise to follow the schema.
    model_config = ConfigDict(extra="forbid", strict=True)

    asks_for_refund_now: bool
    order_id: int | None
    amount: str | None


_PROPERTIES: Final[dict[str, Any]] = {
    "asks_for_refund_now": {"type": "boolean"},
    "order_id": {"type": ["integer", "null"]},
    "amount": {"type": ["string", "null"]},
}
REFUND_FORMAT: Final[dict[str, Any]] = {
    "type": "json_schema",
    "name": "refund_request",
    "strict": True,
    # Strict structured output needs every field required and no others allowed.
    "schema": {
        "type": "object",
        "properties": _PROPERTIES,
        "required": list(_PROPERTIES),
        "additionalProperties": False,
    },
}


def reading_request(text: str) -> ModelRequest:
    """The call that reads the request. The message is sent as JSON data, with no tools."""
    message = json.dumps({"message": text}, ensure_ascii=False)
    return ModelRequest(
        instructions=refund_request_prompt(),
        input=[user_item(message).item],
        tools=[],
        text_format=REFUND_FORMAT,
    )


def checked_refund(
    answer: str, *, user_text: str, reply_text: str, orders: Sequence[int]
) -> MakeRefund | None:
    """The refund in the model's answer, or None unless the customer's own words hold its
    amount and it is on one of `orders`, which refundable_orders found."""
    try:
        read = _Answer.model_validate_json(answer)
    except ValidationError:
        return None
    if not read.asks_for_refund_now or read.amount is None:
        return None
    # A small model may drop the dollar sign; the amount must be the customer's either way.
    amounts = amounts_in(read.amount) or amounts_in(f"${read.amount.strip()}")
    if len(amounts) != 1 or not amounts <= amounts_in(user_text):
        return None
    amount = amounts.pop()
    order_id = read.order_id
    if order_id is None and not named_order_ids(user_text):
        # The message names no order, so the model saw none: it is the one looked up.
        order_id = only_one(orders)
    if order_id is None or order_id not in orders:
        return None
    if is_only_a_price(user_text, amount) and not price_is_the_refund(
        user_text, reply_text, amount
    ):
        return None
    if not _is_asked_for(user_text, amount) or names_another_refund(reply_text, amount):
        return None
    return MakeRefund(order_id, amount, agreed=offers_refund(reply_text))


def _is_asked_for(user_text: str, amount: int) -> bool:
    """Whether the amount, when it is one of several, stands in a sentence that may ask for the
    refund. After a request above the agent's limit it need not: "$100.00 now and the rest
    later" belongs to that request, which the policy gives to a person."""
    return (
        len(amounts_in(user_text)) == 1
        or amount in amounts_in("\n".join(refund_sentences(user_text)))
        or may_ask_for_refund_above(user_text)
    )
