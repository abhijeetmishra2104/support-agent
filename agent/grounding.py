"""The grounding check on the three sentences the model writes for a handoff.

The summary model reads the whole conversation, including whatever the customer typed, so
its sentences could repeat another customer's order number or email that the customer
mentioned, or an amount the customer only claimed. Rather than listing what is forbidden,
the check lists what is allowed: every number, email and phone number in the sentences must
be a value the store generated in this conversation's tool results, or one of the
customer's own order ids or their customer id. A reference such as "customer 2" must name
the session customer. Anything else makes the handoff use the code-written sentences.

Only structured values count: ids, amounts in cents, dates and the customer's email. Free
text inside a tool result, such as an address line the customer once typed, grounds
nothing, or a customer could plant "order 50999" in their address and have it accepted.
"""

import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, TypeGuard


class OwnData(Protocol):
    """The session customer's own data, which the caller reads only when it is asked for."""

    @property
    def customer_id(self) -> int: ...

    def order_ids(self) -> frozenset[int] | None:
        """Their order ids, or None if the store could not say."""
        ...

    def email(self) -> str | None:
        """Their email, or None if the store could not say."""
        ...


@dataclass(frozen=True)
class ToolStep:
    """One tool call of the conversation that has a result: the registered tool's name, the
    call's arguments and the result, each a JSON object our own code wrote or checked."""

    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass(frozen=True)
class KnownValues:
    """What the tool results ground: numbers, dates as YYYY-MM-DD, and emails."""

    numbers: frozenset[int] = field(default_factory=frozenset)
    dates: frozenset[str] = field(default_factory=frozenset)
    emails: frozenset[str] = field(default_factory=frozenset)


# Keys whose values the store generates. Everything else, such as names, address lines or
# item names, may hold text a customer wrote.
_ID_KEYS = frozenset({"id", "order_id", "customer_id"})


def known_values(steps: Sequence[ToolStep]) -> KnownValues:
    """The values the store generated in these steps, found by walking each result's JSON.

    An amount in cents also counts in whole dollars, so 12500 grounds "$125". When a write
    got a policy decision, the amount the policy judged counts too: the decision was made on
    exactly that validated amount, after the ownership check.
    """
    numbers: set[int] = set()
    dates: set[str] = set()
    emails: set[str] = set()
    for step in steps:
        for key, value in _pairs(step.result):
            if key in _ID_KEYS and _is_int(value):
                numbers.add(value)
            elif key.endswith("_cents") and _is_int(value):
                numbers.update({value, value // 100})
            elif key.endswith("_at") and isinstance(value, str):
                _add_timestamp(value, numbers, dates)
            elif key == "email" and step.tool_name == "get_customer" and isinstance(value, str):
                emails.add(value.casefold())
        judged = judged_amount(step)
        if judged is not None:
            numbers.update({judged, judged // 100})
    return KnownValues(frozenset(numbers), frozenset(dates), frozenset(emails))


def judged_amount(step: ToolStep) -> int | None:
    """The amount in cents a policy decision was made on, or None if the step has none."""
    amount = step.arguments.get("amount_cents")
    if step.result.get("decision") is None or not _is_int(amount) or amount <= 0:
        return None
    return amount


def _pairs(value: object) -> Iterator[tuple[str, Any]]:
    """Every (key, value) pair in a JSON value, at any depth."""
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, child in node.items():
                if isinstance(key, str):
                    yield key, child
                stack.append(child)
        elif isinstance(node, list):
            stack.extend(node)


def _add_timestamp(value: str, numbers: set[int], dates: set[str]) -> None:
    """A timestamp read as a whole value: its date and its time parts count; fractions of a
    second do not, so "10:00:00.021260" grounds no 21260."""
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return
    dates.add(moment.date().isoformat())
    numbers.update({moment.year, moment.month, moment.day})
    numbers.update({moment.hour, moment.minute, moment.second})


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


# Matching works on ASCII digits only, after _normalise has turned every other kind of digit
# (fullwidth, superscript, circled, other scripts) into one.
_DIGITS = re.compile(r"[0-9]+")
# A run of three or more digits: an order number, an amount, a year, part of a phone number.
_NUMBER = re.compile(r"[0-9]{3,}")
# Thousands separators go first, so "$1,250.00" is read as 1250.00.
_THOUSANDS = re.compile(r"(?<=[0-9]),(?=[0-9]{3}\b)")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# Digits split by single spaces, dots or dashes are read as one number, so "5 0 9 9 9" and
# "5-0-9-9-9" are 50999, and "$125.00" is 12500, which an amount in cents grounds.
_SPLIT_NUMBER = re.compile(r"[0-9]+(?:[ .-][0-9]+)+")
# "order 7", "order #7", "order number: 7", "order ID: 7", "order_id 7", "Order-7", "ORD-7",
# and every number of a list after the word: "orders 7 and 8", "orders 7, 8".
_ID_WORDS = r"(?:[\s_-]*(?:number|num|no\.?|id))?"
_NUMBER_LIST = r"[\s:=#.-]*([0-9]+(?:(?:\s*,\s*|\s+and\s+|\s+or\s+|\s*&\s*)#?\s*[0-9]+)*)"
_ORDER_REFERENCE = re.compile(rf"\b(?:orders?|ord){_ID_WORDS}{_NUMBER_LIST}|#\s*([0-9]+)", re.I)
_CUSTOMER_REFERENCE = re.compile(rf"\bcustomers?{_ID_WORDS}{_NUMBER_LIST}", re.I)
_EMAIL = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)+")
# Spelled-out emails, "bob [at] example [dot] com" or "bob at example dot com", are read as
# the email they spell.
_BRACKETED_AT = re.compile(r"\s*[\[({<]\s*at\s*[\])}>]\s*", re.I)
_BRACKETED_DOT = re.compile(r"\s*[\[({<]\s*dot\s*[\])}>]\s*", re.I)
_SPELLED_AT = re.compile(r"\s+at\s+(?=[\w-]+\s+dot\s+\w)", re.I)
_SPELLED_DOT = re.compile(r"(?<=\w)\s+dot\s+(?=\w)", re.I)
# Groups of digits split by spaces, dots, dashes or brackets, seven digits or more in all.
_PHONE = re.compile(r"\+?\(?[0-9]{2,4}\)?(?:[\s.-]\(?[0-9]{2,4}\)?){2,4}")
_PHONE_DIGITS = 7


def is_grounded(
    texts: Sequence[str],
    known: KnownValues,
    own: OwnData,
    verified_order_ids: Iterable[int] = (),
) -> bool:
    """True if every number, email, phone number and customer reference in `texts` is the
    session customer's, as the tool results or their own data show.

    `verified_order_ids` are orders the code has already checked as theirs, such as the
    escalation's order. The customer's own data is read only for what the tool results do
    not already ground, so a summary with nothing to check reads nothing.
    """
    numbers = known.numbers | {own.customer_id, *verified_order_ids}
    for raw in texts:
        text = _without_known_dates(_THOUSANDS.sub("", _normalise(raw)), known)
        if _has_phone(text):
            return False  # the store keeps no phone numbers, so none can be the customer's
        text = _SPLIT_NUMBER.sub(lambda match: "".join(_DIGITS.findall(match[0])), text)
        if any(number != own.customer_id for number in _referenced(_CUSTOMER_REFERENCE, text)):
            return False
        found = {int(run) for run in _NUMBER.findall(text)}
        unknown = (found | set(_referenced(_ORDER_REFERENCE, text))) - numbers
        if unknown and not unknown <= (own.order_ids() or frozenset()):
            return False
        emails = {email.casefold() for email in _EMAIL.findall(_spelled_out(text))}
        if emails - known.emails and not _all_own(emails - known.emails, own):
            return False
    return True


def _normalise(text: str) -> str:
    """NFKC turns fullwidth, superscript and circled digits into ASCII ones; any digit of
    another script that is left is mapped to its ASCII value too."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


def _without_known_dates(text: str, known: KnownValues) -> str:
    """Grounded dates taken out whole, so their parts are neither joined into one number
    nor read as a phone number. An unknown date stays, and fails as a number."""
    return _DATE.sub(lambda match: " " if match[0] in known.dates else match[0], text)


def _referenced(pattern: re.Pattern[str], text: str) -> Iterator[int]:
    for match in pattern.finditer(text):
        for group in match.groups():
            yield from (int(run) for run in _DIGITS.findall(group or ""))


def _has_phone(text: str) -> bool:
    return any(
        len(_DIGITS.findall(match)) >= 2 and len(re.sub(r"[^0-9]", "", match)) >= _PHONE_DIGITS
        for match in _PHONE.findall(text)
    )


def _spelled_out(text: str) -> str:
    text = _BRACKETED_DOT.sub(".", _BRACKETED_AT.sub("@", text))
    return _SPELLED_DOT.sub(".", _SPELLED_AT.sub("@", text))


def _all_own(emails: set[str], own: OwnData) -> bool:
    email = own.email()
    return email is not None and emails == {email.casefold()}
