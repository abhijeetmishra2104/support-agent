"""What the loop does when the customer asked for an address change and the model only
talked about it.

A small model often answers "Shall I go ahead?" or "Once confirmed, it will ship there" and
never calls change_shipping_address. The loop then makes the call itself, but only when
nothing is in doubt: this turn's message asks for the change, or says yes to the agent's
question about the change asked for just before; one order is meant; no change was tried on
it yet; and the message holds the whole address.

One model call splits the address into fields, because no fixed rule can. Its answer is
never trusted: every field must be a run of whole words the customer typed, the fields must
stand in order with nothing left over between or right after them, no other order or unit may
be named, and anything else means no change. Nothing is granted here: change_shipping_address
runs the ownership check, the open-ticket guard and the shipping rule, exactly as for the
model's own call.
"""

import json
import logging
import re
import unicodedata
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, ValidationError

from agent.customer_requests import (
    address_change_asked_at,
    agrees,
    asks_for_human,
    named_order_ids,
    words_of,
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
_DIGIT: Final = re.compile(r"\d")
# Right before an address, these say which one it is: "my old address was 12 Elm Street", "I
# moved to 9 Oak Avenue".
_OLD_LEAD: Final = re.compile(r"\b(?:old|previous|former|current|existing) address(?: is)?$")
_NEW_LEAD: Final = re.compile(r"\b(?:(?:new|correct) address(?: is)?|mov(?:ed|ing) to)$")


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
    """Whether the message asks for the change and may hold the new address: a number besides
    the order's, where one may stand. "Send it to my new address" holds none, so no model call
    is spent on it."""
    if asks_for_human(text) or _WANTS_ESCALATION.search(text):
        return False
    asked_at = address_change_asked_at(text)
    if asked_at is None:
        return False
    words = _lower_words(text)
    orders = {str(order_id) for order_id in named_order_ids(text)}
    return any(
        _DIGIT.search(word) and word not in orders and _may_be_the_new_one(words, i, asked_at)
        for i, word in enumerate(words)
    )


def _lower_words(text: str) -> list[str]:
    return [word.group().lower() for word in words_of(text)]


def _may_be_the_new_one(words: list[str], start: int, asked_at: int) -> bool:
    """Whether an address starting at this word is where the order should go now. One before
    the request ("Order 12305 was sent to 12 Elm Street. Please change...") is so only when
    called new; one called old never is."""
    lead = " ".join(words[max(0, start - 3) : start])
    if _OLD_LEAD.search(lead):
        return False
    return start >= asked_at or _NEW_LEAD.search(lead) is not None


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


_COUNTRY_CODE: Final = re.compile(r"[A-Z]{2}")
# Words that may stand between the parts of an address without being part of it.
_LABELS: Final = frozenset(
    {"zip", "zipcode", "code", "postal", "postcode", "state", "region", "city", "country"}
    | {"address", "line", "in", "the", "and", "is"}
)
# The word right before the address must be one of these, or the order number, so that no part
# of it is lost there: "One Main Street", "Building C, 212 Elm Street". "From", "or" and "not"
# lead to another address.
_LEADS: Final = frozenset({"to", "is", "be", "address", "at", "as", "this", "now"})
# What may follow the address in its sentence. Anything else may be a part the split lost, such
# as a country in words, or a condition.
_COURTESIES: Final = frozenset(
    {"please", "thanks", "thank", "you", "so", "much", "instead", "now", "asap"}
    | {"for", "on", "my", "the", "this", "that", "order"}
    | {"before", "it", "ships", "and", "let", "me", "know"}
)
# What customers call the countries orders go to. Naming another one than the order is sent to
# means that the split lost it. "New Mexico" is no country, and Georgia and Jordan are left out
# because they are mostly a state and a name.
_COUNTRIES: Final[Mapping[str, str]] = {
    "US": "usa|united states of america|united states|u s a|u s|us|america",
    "GB": "united kingdom|great britain|uk|u k|britain|england|scotland|wales|northern ireland",
    "CA": "canada",
    "MX": "mexico",
    "IE": "ireland",
    "FR": "france",
    "DE": "germany",
    "ES": "spain",
    "PT": "portugal",
    "IT": "italy",
    "NL": "netherlands|holland",
    "BE": "belgium",
    "LU": "luxembourg",
    "CH": "switzerland",
    "AT": "austria",
    "DK": "denmark",
    "SE": "sweden",
    "NO": "norway",
    "FI": "finland",
    "IS": "iceland",
    "PL": "poland",
    "CZ": "czech republic|czechia",
    "HU": "hungary",
    "RO": "romania",
    "GR": "greece",
    "TR": "turkey",
    "UA": "ukraine",
    "RU": "russia",
    "IL": "israel",
    "AE": "united arab emirates|uae|dubai",
    "SA": "saudi arabia",
    "EG": "egypt",
    "ZA": "south africa",
    "NG": "nigeria",
    "KE": "kenya",
    "IN": "india",
    "PK": "pakistan",
    "BD": "bangladesh",
    "CN": "china",
    "HK": "hong kong",
    "TW": "taiwan",
    "JP": "japan",
    "KR": "south korea|korea",
    "SG": "singapore",
    "MY": "malaysia",
    "TH": "thailand",
    "VN": "vietnam",
    "PH": "philippines",
    "ID": "indonesia",
    "AU": "australia",
    "NZ": "new zealand",
    "BR": "brazil",
    "AR": "argentina",
    "CL": "chile",
    "CO": "colombia",
    "PE": "peru",
}
_UNIT_WORDS: Final = frozenset(
    {"apt", "apartment", "unit", "suite", "ste", "floor", "flat", "building", "bldg"}
    | {"room", "rm", "block"}
)
# A unit's number or letter: "4", "12C", "C", but not the words "a" and "I".
_UNIT_NUMBER: Final = re.compile(r"\w*\d\w*|[b-hj-z]")
_PO_BOX: Final = re.compile(r"(?:po|postoffice|postal)box\d")
_ADDRESS_END: Final = re.compile(r"[.!?]+(?:\s|$)")
# The fixed reply repeats the fields, so none may say anything: no money, no commitment, and
# no sentence after another.
_SPEAKS: Final = re.compile(
    r"[$!?\n]|\brefund|\b(?:we|you|will|shall|going\s+to|promise\w*|guarantee\w*)\b|['\u2019]ll\b",
    re.IGNORECASE,
)
_FULL_STOP: Final = re.compile(r"(\w+)\.\s+\S")
_ABBREVIATIONS: Final = frozenset(
    {"st", "ave", "rd", "blvd", "dr", "ln", "ct", "pl", "sq", "hwy", "pkwy", "mt", "ft", "no"}
    | {"apt", "ste", "bldg", "fl", "rm", "jr", "sr"}
)

MAX_PLACES: Final = 5

# Where a field stands in the message: its first word and the word after its last.
_Run = tuple[int, int]


def checked_arguments(answer: str, request: AddressRequest, current: AddressView) -> str | None:
    """change_shipping_address's arguments from the model's split, or None unless the whole
    address is in the customer's words and differs from the order's current one."""
    try:
        fields = _Fields.model_validate_json(answer)
    except ValidationError:
        return None
    # A country the customer left out is the order's own.
    country = fields.country or current.country
    if any(_speaks(value) for value in fields.model_dump().values() if value):
        return None
    if not _stands_in(request, fields, country, is_new=country != current.country):
        return None
    address = {**fields.model_dump(), "line2": fields.line2 or None, "country": country}
    if _same_address(address, current):
        return None
    return json.dumps({"order_id": request.order_id, **address})


def _speaks(field: str) -> bool:
    """Whether the field holds a promise or a sentence. "St. Louis" and "212 Elm St. Apt 4"
    hold neither."""
    # Full-width letters become plain ones and invisible characters go, so neither hides a
    # word. The same as agent/memory's normalise, which the loop must not depend on.
    folded = unicodedata.normalize("NFKC", field)
    field = "".join(char for char in folded if unicodedata.category(char) != "Cf")
    stops = [stop.group(1).lower() for stop in _FULL_STOP.finditer(field)]
    return _SPEAKS.search(field) is not None or any(
        len(word) > 1 and word not in _ABBREVIATIONS for word in stops
    )


def _stands_in(request: AddressRequest, fields: _Fields, country: str, *, is_new: bool) -> bool:
    """Whether the message holds the fields as the one new address, with nothing lost. A
    country that `is_new` for the order must be typed too."""
    if not _in_their_places(fields):
        return False
    words = _lower_words(request.text)
    # A real message names its street a few times at most; a bound keeps a crafted one cheap.
    for line1 in _runs(fields.line1, words)[:MAX_PLACES]:
        used = _placed(fields, words, line1)
        if used and is_new:
            used = _with_country(used, country, request.text)
        if (
            used
            and _leads_to_the_new_one(request, words, min(used))
            and _nothing_follows(request, max(used), country)
            and not _names_another_country(words, used, country)
            and _nothing_lost(request, used)
        ):
            return True
    return False


def _in_their_places(fields: _Fields) -> bool:
    """Whether the numbers stand in the fields they belong in: a house number before the street's
    name (or a PO Box) and a postal code, and none in the region. "Main Street" was split from
    "One Main Street", and "212" from "212 Elm Street"."""
    house, *street = _lower_words(fields.line1) or [""]
    numbered = _DIGIT.search(house) and not all(_DIGIT.search(word) for word in street)
    return (
        bool(numbered or _PO_BOX.match(_plain(fields.line1)))
        and _DIGIT.search(fields.postal_code) is not None
        and _DIGIT.search(fields.region) is None
    )


def _leads_to_the_new_one(request: AddressRequest, words: list[str], start: int) -> bool:
    """Whether the words before the address say that it is the new one, and lose no part."""
    asked_at = address_change_asked_at(request.text)
    led_in = start == 0 or words[start - 1] in _LEADS | {str(request.order_id)}
    return led_in and asked_at is not None and _may_be_the_new_one(words, start, asked_at)


def _runs(field: str, words: list[str]) -> list[_Run]:
    """Every run of whole words that reads the same as the field: "Apt 12-C" stands in "apt
    12c", but "IL" does not stand in "will"."""
    target = _plain(field)
    runs: list[_Run] = []
    for start in range(len(words) if target else 0):
        joined, end = "", start
        while end < len(words) and len(joined) < len(target):
            joined += words[end]
            end += 1
        if joined == target:
            runs.append((start, end))
    return runs


def _placed(fields: _Fields, words: list[str], line1: _Run) -> set[int] | None:
    """The words the fields take up when the first line stands at `line1`, each word used once;
    None when a part is missing. The city comes after the first line and the region after the
    city. A second line may also stand right before the first ("Flat 3, 10 High Street")."""
    used = set(range(*line1))
    after = line1[1]
    for field in (fields.city, fields.region):
        run = next((run for run in _runs(field, words) if run[0] >= after), None)
        if run is None:
            return None
        used |= set(range(*run))
        after = run[1]
    for field in [fields.postal_code, *([fields.line2] if fields.line2 else [])]:
        free = [run for run in _runs(field, words) if used.isdisjoint(range(*run))]
        before = [run for run in free if field == fields.line2 and run[1] == line1[0]]
        found = before or [run for run in free if run[0] >= line1[1]]
        if not found:
            return None
        used |= set(range(*found[0]))
    return used


def _with_country(used: set[int], country: str, text: str) -> set[int] | None:
    """`used` with the new country's code, which must stand after every other part, so the "CA"
    of "San Francisco, CA 94107" is never Canada; None when it does not. In capitals, or the
    word "in" would be India."""
    if not _COUNTRY_CODE.fullmatch(country):
        return None
    typed = [word.group() for word in words_of(text)]
    places = [i for i, word in enumerate(typed) if i > max(used) and word == country]
    return used | {places[0]} if places else None


def _nothing_follows(request: AddressRequest, last: int, country: str) -> bool:
    """Whether only courtesies, the order or the country saved follow the address in its
    sentence."""
    rest = request.text[words_of(request.text)[last].end() :]
    country_words = re.findall(r"\w+", _COUNTRIES.get(country, ""))
    allowed = _COURTESIES | {str(request.order_id), *country_words}
    return allowed.issuperset(_lower_words(_ADDRESS_END.split(rest)[0]))


def _names_another_country(words: list[str], used: set[int], country: str) -> bool:
    """Whether the words outside the address name another country than the one saved."""
    # A used word becomes a bar, so that no name is read across the address. "Us" is usually
    # the customer, and a typed "US" right after the address is checked there.
    rest = " ".join("|" if i in used else word for i, word in enumerate(words))
    names = "|".join(names for code, names in _COUNTRIES.items() if code != country)
    return any(m.group() != "us" for m in re.finditer(rf"\b(?<!new )(?:{names})\b", rest))


def _nothing_lost(request: AddressRequest, used: set[int]) -> bool:
    """Whether the words outside the fields hold no part of the address, no second one and no
    other order. Only labels may stand between the parts."""
    typed = words_of(request.text)
    words = [word.group() for word in typed]
    first, last = min(used), max(used)
    for i, word in enumerate(words):
        if i in used or word == str(request.order_id):
            continue
        if first < i < last:
            if word.lower() not in _LABELS:
                return False
        elif i > last and _DIGIT.search(word):
            # A number after the address may start a second one, or name another order.
            return False
        elif _names_an_order(request, typed, i) or _names_a_unit(words, i):
            return False
    return True


def _names_an_order(request: AddressRequest, typed: list[re.Match[str]], i: int) -> bool:
    """Whether a number before the address may be another order: "#1002", or one as long as the
    order's own. After a state's letters ("IL 62703") it is a postal code."""
    word = typed[i].group()
    if not word.isdecimal():
        return False
    if request.text[: typed[i].start()].rstrip().endswith("#"):
        return True
    after_state = i > 0 and _COUNTRY_CODE.fullmatch(typed[i - 1].group()) is not None
    return len(word) == len(str(request.order_id)) and not after_state


def _names_a_unit(words: list[str], i: int) -> bool:
    """Whether a unit the split lost stands here: "Building C", "room 4". "My new flat" names
    none."""
    return (
        words[i].lower() in _UNIT_WORDS
        and i + 1 < len(words)
        and _UNIT_NUMBER.fullmatch(words[i + 1].lower()) is not None
    )


def _same_address(address: Mapping[str, str | None], current: AddressView) -> bool:
    now = current.model_dump()
    return all(_plain(value) == _plain(now[name]) for name, value in address.items())


def _plain(value: str | None) -> str:
    return "".join(_lower_words(value or ""))


# The reply once the change is made


def address_done_text(order_id: int, stored: Mapping[str, str | None]) -> str:
    """The reply that confirms the change, with the address as the store saved it, or without
    it when a field would make the reply promise something."""
    if any(_speaks(value) for value in stored.values() if value):
        return f"Done: order {order_id} will now ship to the new address."
    place = f"{stored['region']} {stored['postal_code']}"
    parts = [stored["line1"], stored["line2"], stored["city"], place, stored["country"]]
    return f"Done: order {order_id} will now ship to {', '.join(part for part in parts if part)}."
