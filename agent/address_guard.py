"""What the loop does when the customer asked for an address change and the model only
talked about it.

A small model often answers "Shall I go ahead?" or "Once confirmed, it will ship there" and
never calls change_shipping_address. The loop then makes the call itself, but only when
nothing is in doubt: this turn's message asks for the change, or says yes to the agent's
question about the change asked for just before; one order is meant; no change was tried on
it yet; and the message holds the whole address.

One model call splits the address into fields, because no fixed rule can. Its answer is
never trusted: every field must be a run of whole words the customer typed, the fields must
lie next to each other with nothing left over between them, and anything else means no
change. Nothing is granted here: change_shipping_address runs the ownership check, the
open-ticket guard and the shipping rule, exactly as for the model's own call.
"""

import json
import logging
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, ValidationError

from agent.customer_requests import (
    agrees,
    asks_for_address_change,
    asks_for_human,
    named_order_ids,
)
from agent.llm import ModelRequest, user_item
from agent.policy.addresses import check_address_change
from agent.policy.decisions import Allowed
from agent.prompts import address_fields_prompt
from agent.refund_guard import (
    only_one,
    previous_message,
    previous_turn,
    reply_text_of,
    tried_before,
)
from agent.tools.base import ToolContext, order_facts
from agent.tools.schemas import AddressView
from agent.unattempted_refunds import looked_up_orders

logger = logging.getLogger(__name__)

Items = Sequence[Mapping[str, Any]]


@dataclass(frozen=True)
class AddressRequest:
    order_id: int
    # The customer message that holds the new address.
    text: str


# Whether a change was asked for, on which order


# "Please escalate this, I need the address changed": a person was asked for in words that
# asks_for_human does not count, so the change is left to them.
_WANTS_ESCALATION: Final = re.compile(r"\b(?:escalat\w*|human)\b", re.IGNORECASE)
_DIGITS: Final = re.compile(r"\d+")


def address_request(
    *, user_text: str, turn_items: Items, earlier: Items, called: Collection[str]
) -> AddressRequest | None:
    """The change to make for a turn ending in text, or None. Reads only the conversation;
    the store and the model are asked later."""
    if "change_shipping_address" in called:
        return None
    if agrees(user_text):
        request = _agreed_request(turn_items, earlier)
    elif _asks_for_the_change(user_text):
        request = _request_for(user_text, looked_up_orders(turn_items))
    else:
        return None
    if request is None or tried_before(earlier, "change_shipping_address", request.order_id):
        return None
    return request


def _asks_for_the_change(text: str) -> bool:
    """Whether the message asks for the change and may hold an address: a number besides the
    order's. "Send it to my new address" holds none, so no model call is spent on it."""
    if asks_for_human(text) or _WANTS_ESCALATION.search(text):
        return False
    numbers = {int(digits) for digits in _DIGITS.findall(text) if len(digits) < 10}
    return bool(numbers - set(named_order_ids(text))) and asks_for_address_change(text)


def _agreed_request(turn_items: Items, earlier: Items) -> AddressRequest | None:
    """The change a plain yes agrees to: the one asked for in the customer's message just
    before, when the agent's reply between the two asked about it."""
    asked = previous_message(earlier)
    previous = previous_turn(earlier)
    reply = _last_reply(previous)
    if not _asks_for_the_change(asked) or not asks_to_confirm_change(reply):
        return None
    request = _request_for(asked, looked_up_orders([*previous, *turn_items]))
    if request is None or set(named_order_ids(reply)) - {request.order_id}:
        # The agent asked about another order, so the yes may be about that one.
        return None
    return request


def _request_for(text: str, looked_up: list[int]) -> AddressRequest | None:
    """The request in `text`, for the one order it names, else the one looked up; None when
    there is no single order."""
    order_id = only_one(named_order_ids(text) or looked_up)
    return None if order_id is None else AddressRequest(order_id, text)


def _last_reply(items: Items) -> str:
    replies = [text for item in items if (text := reply_text_of([item]))]
    return replies[-1] if replies else ""


# Whether the agent's last reply asked the customer to confirm the change


_SENTENCE_END: Final = re.compile(r"(?<=[.!?])\s+|\n+")
_ABOUT_THE_CHANGE: Final = re.compile(
    r"\baddress\b(?!\s+you\b)|\b(?:ship|send|deliver|redirect)(?:ped|ping|ed|ing)?\b.{0,80}?"
    r"\b(?:to|there)\b"
)
# "Once you confirm", "once confirmed", "please confirm", "after your confirmation"
_AWAITS_A_YES: Final = re.compile(
    r"\b(?:once|when|after|as\s+soon\s+as)\s+(?:you(?:'ve|\s+have)?\s+|it's\s+|it\s+is\s+|your\s+)?"
    r"confirm(?:ed|ation)?\b|\bplease\s+confirm\b"
)
# A question a yes can answer. "What is the new address?" is not one.
_YES_OR_NO: Final = re.compile(
    r"\b(?:shall|should|may|can)\s+i\b|\bwould\s+you\s+like\b|\bdo\s+you\s+want\b"
    r"|\bis\s+(?:this|that|it|the\s+(?:\w+\s+)?address|everything)\b.*\b(?:correct|right|ok|okay)\b"
    r"|\b(?:proceed|go\s+ahead|confirm)\b"
)
# With any of these in the reply, a yes may be to something else than the change asked for.
_ANOTHER_OFFER: Final = re.compile(
    r"\b(?:refund|cancel|return|replac|escalat)"
    r"|\b(?:person|human|agent|representative|ticket)\b"
    r"|\b(?:different|another|other)\s+address\b"
)
# "I can check the status of your order. Would you like me to do that?" points back to a
# lookup, and "Would you like help with anything else?" to nothing at all.
_A_LOOKUP: Final = re.compile(r"\b(?:check|look|verify|review|status|report|whether)\b")
_SOMETHING_ELSE: Final = re.compile(r"\b(?:(?:any|some)thing\s+else|any\s+other)\b")


def asks_to_confirm_change(reply: str) -> bool:
    """Whether the agent's reply asks the customer to confirm an address change, as a
    question ("Shall I change it?") or in words ("Once you confirm, I'll update it"), and
    offers nothing else a yes could be meant for."""
    text = reply.replace("\u2019", "'").lower()
    if not _ABOUT_THE_CHANGE.search(text) or _ANOTHER_OFFER.search(text):
        return False
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    return any(
        _asks_to_confirm(sentence, before)
        for before, sentence in zip(["", *sentences], sentences, strict=False)
    )


def _asks_to_confirm(sentence: str, before: str) -> bool:
    if _AWAITS_A_YES.search(sentence):
        return True
    if not sentence.endswith("?") or not _YES_OR_NO.search(sentence):
        return False
    if _SOMETHING_ELSE.search(sentence):
        return False
    # A question that does not name the change is about the sentence before it.
    return bool(_ABOUT_THE_CHANGE.search(sentence)) or not _A_LOOKUP.search(before + sentence)


# The order's current address


def changeable_address(order_id: int, context: ToolContext) -> AddressView | None:
    """The order's address now, or None when it may not change: a ticket is open, the order
    is not this customer's, or the policy refuses. Asked before the model call, so none is
    spent on a change the tool would refuse; the tool checks all of it again."""
    try:
        if context.escalator.is_escalated():
            return None
        order = context.store.get_order(order_id, owner_id=context.customer_id)
    except Exception as error:
        # The class only: the message may name the database's host.
        logger.warning("Checking an address change failed (%s)", type(error).__name__)
        return None
    decision = check_address_change(customer_id=context.customer_id, order=order_facts(order))
    return order.shipping_address if isinstance(decision, Allowed) else None


# Splitting the address into fields


class _Fields(BaseModel):
    # Strict and closed, because a local model does not promise to follow the schema.
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    line1: str
    line2: str | None
    city: str
    region: str
    postal_code: str
    country: str | None


_TEXT: Final = {"type": "string"}
_TEXT_OR_NULL: Final = {"type": ["string", "null"]}
_PROPERTIES: Final[dict[str, Any]] = {
    "line1": _TEXT,
    "line2": _TEXT_OR_NULL,
    "city": _TEXT,
    "region": _TEXT,
    "postal_code": _TEXT,
    "country": _TEXT_OR_NULL,
}
ADDRESS_FORMAT: Final[dict[str, Any]] = {
    "type": "json_schema",
    "name": "shipping_address",
    "strict": True,
    # Strict structured output needs every field required and no others allowed.
    "schema": {
        "type": "object",
        "properties": _PROPERTIES,
        "required": list(_PROPERTIES),
        "additionalProperties": False,
    },
}


def extraction_request(text: str) -> ModelRequest:
    """The call that splits the address. The message is sent as JSON data, with no tools."""
    message = json.dumps({"message": text}, ensure_ascii=False)
    return ModelRequest(
        instructions=address_fields_prompt(),
        input=[user_item(message).item],
        tools=[],
        text_format=ADDRESS_FORMAT,
    )


# Checking the fields against the customer's words


# Letters and digits only, so spacing and punctuation never matter.
_WORD: Final = re.compile(r"[^\W_]+")
_COUNTRY_CODE: Final = re.compile(r"[A-Z]{2}")
# Words that may stand between the parts of an address without being part of it.
_LABELS: Final = frozenset(
    {"zip", "zipcode", "code", "postal", "postcode", "state", "region", "city", "country"}
    | {"address", "line", "in", "the", "and", "is"}
)
_UNIT_WORDS: Final = frozenset({"apt", "apartment", "unit", "suite", "ste", "floor", "flat"})
# Right before the address, these mean that it is not the new one, or not the only one.
_NOT_THE_NEW_ONE: Final = frozenset({"from", "not", "or"})

# Where a field stands in the message: its first word and the word after its last.
_Run = tuple[int, int]


def checked_arguments(answer: str, request: AddressRequest, current: AddressView) -> str | None:
    """change_shipping_address's arguments from the model's split, or None unless the whole
    address is in the customer's words and differs from the order's current one."""
    try:
        fields = _Fields.model_validate_json(answer)
    except ValidationError:
        return None
    if not _stands_in(request, fields, current.country):
        return None
    address = {
        **fields.model_dump(),
        "line2": fields.line2 or None,
        # A country the customer left out is the order's own.
        "country": fields.country or current.country,
    }
    if _same_address(address, current):
        return None
    return json.dumps({"order_id": request.order_id, **address})


def _stands_in(request: AddressRequest, fields: _Fields, current_country: str) -> bool:
    """Whether the message holds the fields as one address."""
    typed = _WORD.findall(request.text)
    words = [word.lower() for word in typed]
    line1 = _runs(fields.line1, words)
    parts = [fields.city, fields.region, fields.postal_code]
    # The country the order has already needs no proof; a new one must be a code they typed.
    if fields.country and fields.country != current_country:
        if not _COUNTRY_CODE.fullmatch(fields.country):
            return False
        parts.append(fields.country)
    line2 = _runs(fields.line2, words) if fields.line2 else []
    if fields.line2 and not line2:
        return False
    others = [_runs(part, words) for part in parts]
    known = {
        i for runs in [line1, line2, *others] for start, end in runs for i in range(start, end)
    }
    known |= {i for i, word in enumerate(words) if i and words[i - 1] == "line" and word.isdigit()}
    if not fields.line2 and any(w in _UNIT_WORDS and i not in known for i, w in enumerate(words)):
        # The customer gave a unit and the split lost it.
        return False
    for start in line1:
        span = _span(start, line2, others)
        if span is not None and _nothing_lost(
            typed, span, known, request.order_id, current_country
        ):
            return True
    return False


def _runs(field: str, words: list[str]) -> list[_Run]:
    """Every run of whole words that reads the same as the field: "Apt 12-C" stands in "apt
    12c", but "IL" does not stand in "will"."""
    target = "".join(_WORD.findall(field)).lower()
    runs: list[_Run] = []
    for start in range(len(words) if target else 0):
        joined, end = "", start
        while end < len(words) and len(joined) < len(target):
            joined += words[end]
            end += 1
        if joined == target:
            runs.append((start, end))
    return runs


def _span(line1: _Run, line2: list[_Run], others: list[list[_Run]]) -> _Run | None:
    """The stretch of the message from this first line to the last part after it, or None
    when a part does not follow it. A second line may also stand right before the first
    ("Flat 3, 10 High Street")."""
    start, line1_end = line1
    wanted = list(others)
    if line2:
        before = [run for run in line2 if run[1] == start]
        if before:
            start = before[0][0]
        else:
            wanted.append(line2)
    ends = [next((end for first, end in runs if first >= line1_end), None) for runs in wanted]
    known_ends = [end for end in ends if end is not None]
    return (start, max(known_ends)) if len(known_ends) == len(ends) else None


def _nothing_lost(
    typed: list[str], span: _Run, known: set[int], order_id: int, current_country: str
) -> bool:
    """Whether the address is whole: no word between its parts is left over, no number
    touches either end ("212" before "Elm Street"), and no other country follows it. A lost
    house number or a mix of two addresses fails here, though each field was typed."""
    start, end = span
    if any(i not in known and typed[i].lower() not in _LABELS for i in range(start, end)):
        return False
    if start > 0 and start - 1 not in known:
        before = typed[start - 1]
        if before.lower() in _NOT_THE_NEW_ONE or (
            any(c.isdigit() for c in before) and before != str(order_id)
        ):
            return False
    if end == len(typed):
        return True
    after = typed[end]
    other_country = _COUNTRY_CODE.fullmatch(after) is not None and after != current_country
    lost = after.lower() == "or" or any(c.isdigit() for c in after) or other_country
    return end in known or not lost


def _same_address(address: Mapping[str, str | None], current: AddressView) -> bool:
    now = current.model_dump()
    return all(_plain(value) == _plain(now[name]) for name, value in address.items())


def _plain(value: str | None) -> str:
    return "".join(_WORD.findall(value or "")).lower()


# The reply once the change is made


def address_done_text(order_id: int, stored: Mapping[str, str | None]) -> str:
    """The reply that confirms the change, with the address as the store saved it."""
    place = f"{stored['region']} {stored['postal_code']}"
    parts = [stored["line1"], stored["line2"], stored["city"], place, stored["country"]]
    return f"Done: order {order_id} will now ship to {', '.join(part for part in parts if part)}."
