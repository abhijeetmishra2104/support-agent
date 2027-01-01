"""What the loop does when a turn about a refund ends in text without a create_refund call.

The refund rules are code (agent/policy/refunds.py), but they run only when the model calls
create_refund. A small model sometimes works the rules out in its head instead, gets the
arithmetic wrong ("6 days is past the 30-day window", "$45 is above the $100 limit") and
refuses a refund the policy allows. Two checks stop that reaching the customer:

- The model refused, the customer asked for one amount and one order is meant: the loop
  calls create_refund itself, so the policy decides (MakeRefund).
- The model refused, the customer asked about a refund without an amount, one order is
  meant, and the policy lets the agent refund it now: the refusal is replaced with what
  the policy allows (CorrectRefusal).

Both act only on a reply that turns a refund down, and never on a full refund or one above
the agent's limit, which feature 17's check escalates. Any other reply goes out as before.

Only the customer's words and the conversation's own tool calls decide which order and
amount; the model's text is read only to see whether it refused. Nothing is granted here:
create_refund runs the ownership check, the open-ticket guard and the whole policy, exactly
as for the model's own call. Any doubt about the order or the amount means doing nothing.
"""

import json
import logging
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from agent.customer_requests import (
    asks_about_refund,
    asks_for_full_refund,
    asks_for_refund_above,
    named_order_ids,
    requested_refund_cents,
)
from agent.policy.decisions import Allowed
from agent.policy.facts import PastRefund, format_usd
from agent.policy.limits import AGENT_REFUND_LIMIT_CENTS
from agent.policy.refunds import RefundRoom, check_refund, refund_room
from agent.tools.base import ToolContext, order_facts
from agent.tools.schemas import RefundView
from agent.tools.store_client import StoreNotFound, StoreUnavailable
from agent.unattempted_refunds import looked_up_orders

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MakeRefund:
    order_id: int
    amount_cents: int


@dataclass(frozen=True)
class CorrectRefusal:
    order_id: int
    room: RefundRoom


GuardAction = MakeRefund | CorrectRefusal

# A sentence of the model's reply that turns a refund down. Read only together with the
# word "refund" in the same sentence.
_REFUSAL: Final = re.compile(
    r"\b(?:cannot|can't|can not|unable|not able|won't be able|not eligible|ineligible"
    r"|not possible|not allowed|does not allow|doesn't allow|do not allow|don't allow"
    r"|not qualify|doesn't qualify|does not qualify|(?:has|have) (?:expired|passed)"
    r"|exceeds?|outside)\b"
)
_SENTENCE_END: Final = re.compile(r"(?<=[.!?])\s+|\n+")
# Any mention of an order without its number ("my other order", "the order"), after which
# the previous turn's order is no longer certainly the one meant.
_ORDER_WORD: Final = re.compile(r"\border", re.IGNORECASE)


def refund_guard(
    *,
    user_text: str,
    reply_text: str,
    turn_items: Sequence[Mapping[str, Any]],
    earlier: Sequence[Mapping[str, Any]],
    called: Collection[str],
    context: ToolContext,
) -> GuardAction | None:
    """The action for a turn ending in text, or None. Reads the store only after every
    check on the words has passed."""
    if "create_refund" in called or not refuses_refund(reply_text):
        # Either the policy already had its say in this turn, or the model did not turn a
        # refund down: only a refusal is the failure this guards against.
        return None
    if asks_for_refund_above(user_text):
        # Above the agent's limit: feature 17's check (agent/unattempted_refunds.py) owns it.
        return None
    amount = requested_refund_cents(user_text)
    if amount is None and not asks_about_refund(user_text):
        return None
    order_id = order_meant(user_text, turn_items, earlier, amount=amount)
    if order_id is None:
        return None
    if amount is not None:
        return _refund_to_make(order_id, amount, earlier, context)
    return _correction(order_id, context, full=asks_for_full_refund(user_text))


def refuses_refund(text: str) -> bool:
    """Whether a sentence of the reply turns a refund down."""
    normalised = text.replace("\u2019", "'").lower()
    return any(
        "refund" in sentence and _REFUSAL.search(sentence)
        for sentence in _SENTENCE_END.split(normalised)
    )


def order_meant(
    user_text: str,
    turn_items: Sequence[Mapping[str, Any]],
    earlier: Sequence[Mapping[str, Any]],
    *,
    amount: int | None = None,
) -> int | None:
    """The one order the customer means: the one their message names; else the one this
    turn looked up; else the one the previous turn looked up, but only when this turn
    looked nothing up, the message mentions no order, the previous message asked about a
    refund, and, when an amount is asked for, the previous reply named that amount (the
    customer is answering "how much would you like back?"). Two or more at the step that
    finds any, or nothing anywhere, is None."""
    named = named_order_ids(user_text)
    if named:
        return only_one(named)
    this_turn = looked_up_orders(turn_items)
    if this_turn:
        return only_one(this_turn)
    if _ORDER_WORD.search(user_text) or _called(turn_items, "list_orders"):
        return None
    previous = previous_turn(earlier)
    if not asks_about_refund(previous_message(earlier)):
        return None
    if amount is not None and not _names_amount(reply_text_of(previous), amount):
        return None
    return only_one(looked_up_orders(previous))


def _refund_to_make(
    order_id: int, amount: int, earlier: Sequence[Mapping[str, Any]], context: ToolContext
) -> MakeRefund | None:
    """The refund to make, or None when one may already have been made: a refund tried on
    the order earlier in this conversation, or any money already refunded on it (perhaps in
    another conversation, or by a person). Then the customer may be talking about that
    refund, so the model answers."""
    if tried_before(earlier, "create_refund", order_id):
        return None
    try:
        order = context.store.get_order(order_id, owner_id=context.customer_id)
    except (StoreNotFound, StoreUnavailable):
        return None
    return MakeRefund(order_id, amount) if order.refunded_cents == 0 else None


def _correction(order_id: int, context: ToolContext, *, full: bool) -> CorrectRefusal | None:
    """The correction for a refusal on `order_id`, or None unless check_refund would allow
    the most the reply offers: the same rules, the customer's refunds this month and the
    split rule included, so the reply never promises what create_refund would refuse or
    send to a person. A full refund of more than the agent's limit is feature 17's."""
    try:
        if context.escalator.is_escalated():
            # A person has the case: no refund is offered here.
            return None
        order = context.store.get_order(order_id, owner_id=context.customer_id)
        refunds = context.store.list_refunds(context.customer_id)
    except Exception as error:
        # The class only: the message may name the database's host.
        logger.warning("Checking a refund correction failed (%s)", type(error).__name__)
        return None
    now = context.now()
    facts = order_facts(order)
    room = refund_room(facts, now)
    if room.agent_cents == 0 or (full and room.person_cents > AGENT_REFUND_LIMIT_CENTS):
        return None
    decision = check_refund(
        customer_id=context.customer_id,
        order=facts,
        amount_cents=room.agent_cents,
        past_refunds=[_past_refund(refund) for refund in refunds],
        now=now,
        over_limit_requested=context.over_limit_refund_requested,
    )
    return CorrectRefusal(order_id, room) if isinstance(decision, Allowed) else None


def correction_text(action: CorrectRefusal) -> str:
    """The reply in place of a wrong refusal. Fixed wording and the policy's own amounts, so
    no model or customer text is in it."""
    room = action.room
    text = (
        f"Order {action.order_id} can be refunded: I can refund up to "
        f"{format_usd(room.agent_cents)} on it right now."
    )
    if room.person_cents > room.agent_cents:
        text += " A refund above that would need a person from our team to approve."
    return text + " How much would you like back?"


def refund_done_text(order_id: int, amount_cents: int) -> str:
    return f"Done: I've refunded {format_usd(amount_cents)} on order {order_id}."


def refund_arguments(action: MakeRefund) -> str:
    """create_refund's arguments for the loop's own call. The reason is fixed text: the
    customer's words never go into it."""
    return json.dumps(
        {
            "order_id": action.order_id,
            "amount_cents": action.amount_cents,
            "reason": "The customer asked for this refund in the chat.",
        }
    )


def only_one(ids: Sequence[int]) -> int | None:
    return ids[0] if len(ids) == 1 else None


def _called(items: Sequence[Mapping[str, Any]], name: str) -> bool:
    return any(item.get("type") == "function_call" and item.get("name") == name for item in items)


def previous_turn(earlier: Sequence[Mapping[str, Any]]) -> Sequence[Mapping[str, Any]]:
    """The items of the last earlier turn: everything after its customer message."""
    starts = [i for i, item in enumerate(earlier) if item.get("role") == "user"]
    return earlier[starts[-1] + 1 :] if starts else []


def tried_before(earlier: Sequence[Mapping[str, Any]], tool_name: str, order_id: int) -> bool:
    """Whether a saved call of the tool was, or may have been, about the order."""
    for item in earlier:
        if item.get("type") != "function_call" or item.get("name") != tool_name:
            continue
        try:
            arguments = json.loads(str(item.get("arguments")))
        except ValueError:
            # Unreadable: it may have been this order, so assume it was.
            return True
        if not isinstance(arguments, dict) or arguments.get("order_id") in (order_id, None):
            return True
    return False


def _past_refund(refund: RefundView) -> PastRefund:
    return PastRefund(
        order_id=refund.order_id,
        amount_cents=refund.amount_cents,
        approved_by=refund.approved_by,
        created_at=refund.created_at,
    )


def previous_message(earlier: Sequence[Mapping[str, Any]]) -> str:
    """The customer's message that opened the previous turn, or ""."""
    for item in reversed(earlier):
        if item.get("role") == "user":
            content = item.get("content")
            return content if isinstance(content, str) else ""
    return ""


def reply_text_of(items: Sequence[Mapping[str, Any]]) -> str:
    """The text of the assistant replies among `items`: plain ones written by our code, and
    the model's message items."""
    texts: list[str] = []
    for item in items:
        content = item.get("content")
        if item.get("role") != "assistant":
            continue
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(
                part["text"]
                for part in content
                if isinstance(part, Mapping) and isinstance(part.get("text"), str)
            )
    return " ".join(texts)


def last_reply(items: Sequence[Mapping[str, Any]]) -> str:
    replies = [text for item in items if (text := reply_text_of([item]))]
    return replies[-1] if replies else ""


def _names_amount(text: str, cents: int) -> bool:
    """Whether `text` names the amount in dollars: "$45" or "$45.00" for 4500."""
    dollars, rest = divmod(cents, 100)
    forms = [f"${dollars:,}.{rest:02d}"] + ([f"${dollars:,}"] if rest == 0 else [])
    return any(re.search(re.escape(form) + r"(?![\d.]\d)", text) for form in forms)
