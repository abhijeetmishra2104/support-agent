"""Which order an over-limit refund request the model never tried is about.

The refund policy runs only when the model calls create_refund. A model that answers a
request for $249.99 back in words alone ("the 30-day window has passed") skips the $100
rule, so no person ever sees a request only a person may approve. The loop asks this module,
when the turn is about to end in a text reply, whether that happened, and if so for which
order, so it can open the ticket the policy would have asked for.

Only the customer's own words in this turn decide whether a refund above the limit was
asked for. The order is the one the sentence asking for the refund names; if it names
none, the one order this turn looked up; if there is none, the one the message names
elsewhere. Two or more at the first step that finds any is no order. The store is asked
for it as the session customer's order, so another customer's order or one that does not
exist is never escalated, and the policy decides whether it needs a person. The model's
words, memory notes and earlier turns never decide anything here.
"""

import json
import logging
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Literal

from agent.customer_requests import named_order_ids, refund_request_sentences
from agent.policy.refunds import unattempted_request_escalates
from agent.tools.base import ToolContext, order_facts
from agent.tools.store_client import MAX_DB_INT, StoreNotFound, StoreUnavailable

logger = logging.getLogger(__name__)

CheckOutcome = Literal[
    "refund_attempted",
    "no_order",
    "ambiguous_order",
    "ticket_open",
    "ticket_check_failed",
    "not_found",
    "store_unavailable",
    "not_escalated",
    "escalates",
]


def unattempted_refund_order(
    *,
    user_text: str,
    turn_items: Sequence[Mapping[str, Any]],
    called: Collection[str],
    context: ToolContext,
) -> int | None:
    """The order to escalate because this turn's message asked for a refund above the
    agent's limit, or for a full refund, and the turn never called create_refund; None when
    there is none. Reads the store at most once, only when the message asked and no ticket
    is open."""
    requests = refund_request_sentences(user_text)
    if not requests:
        return None
    order_id, outcome = _check(user_text, requests, turn_items, called, context)
    # How the check ended, only: no customer text and no ids.
    logger.info("unattempted refund check outcome=%s", outcome)
    return order_id if outcome == "escalates" else None


def _check(
    user_text: str,
    requests: Sequence[str],
    turn_items: Sequence[Mapping[str, Any]],
    called: Collection[str],
    context: ToolContext,
) -> tuple[int | None, CheckOutcome]:
    if "create_refund" in called:
        # The policy already had its chance: its own decision stands.
        return None, "refund_attempted"
    candidates = _candidates(user_text, requests, turn_items)
    if not candidates:
        return None, "no_order"
    if len(candidates) > 1:
        return None, "ambiguous_order"
    # Before the store: a conversation a person already has needs no second ticket, so
    # nothing is read for it. If the check fails, no ticket could open either.
    try:
        if context.escalator.is_escalated():
            return None, "ticket_open"
    except Exception as error:
        # The class only: the message may name the database's host.
        logger.warning("Checking for an open ticket failed (%s)", type(error).__name__)
        return None, "ticket_check_failed"
    try:
        # Someone else's order is StoreNotFound here, the same as a missing one.
        order = context.store.get_order(candidates[0], owner_id=context.customer_id)
    except StoreNotFound:
        return None, "not_found"
    except StoreUnavailable:
        return None, "store_unavailable"
    facts = order_facts(order)
    if not unattempted_request_escalates(customer_id=context.customer_id, order=facts):
        return None, "not_escalated"
    return facts.order_id, "escalates"


def _candidates(
    user_text: str, requests: Sequence[str], turn_items: Sequence[Mapping[str, Any]]
) -> list[int]:
    """The orders the request may be about, closest first: those named in the sentences
    that ask for the refund, else those this turn looked up, else those named anywhere in
    the message. "I want a full refund on order 1002. Also, where is order 1003?" is about
    1002 whatever the turn looked up; in "I want a full refund for my headphones. Also,
    where is order 1003?" the lookup says which order the headphones are."""
    in_requests: list[int] = []
    for order_id in (found for sentence in requests for found in named_order_ids(sentence)):
        if order_id not in in_requests:
            in_requests.append(order_id)
    return in_requests or looked_up_orders(turn_items) or named_order_ids(user_text)


def looked_up_orders(turn_items: Sequence[Mapping[str, Any]]) -> list[int]:
    """The distinct orders this turn's get_order calls asked for, in order. Only a plain
    int the store could hold counts: anything else is not an order the store would find."""
    found: list[int] = []
    for item in turn_items:
        if item.get("type") != "function_call" or item.get("name") != "get_order":
            continue
        order_id = _order_id_argument(item.get("arguments"))
        if order_id is not None and order_id not in found:
            found.append(order_id)
    return found


def _order_id_argument(arguments: object) -> int | None:
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else None
    except ValueError:
        return None
    value = parsed.get("order_id") if isinstance(parsed, dict) else None
    return value if type(value) is int and 1 <= value <= MAX_DB_INT else None
