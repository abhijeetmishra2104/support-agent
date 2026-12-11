"""The grounding check on the three sentences the model writes for a handoff.

The summary model reads the whole conversation, including whatever the customer typed, so
its sentences could repeat another customer's order number or email that the customer
mentioned, or an amount the customer only claimed. Rather than listing what is forbidden,
the check lists what is allowed: every number, email and phone number in the sentences must
come from this conversation's tool results, which only ever hold the session customer's own
data, or be one of the customer's own order ids or their customer id. A reference such as
"customer 2" must name the session customer. Anything else makes the handoff use the
code-written sentences instead.
"""

import json
import re
from collections.abc import Iterable, Iterator, Sequence
from typing import Protocol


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


# A run of three or more digits: an order number, an amount, a year, part of a phone number.
_NUMBER = re.compile(r"\d{3,}")
_DIGITS = re.compile(r"\d+")
# Thousands separators go first, so "$1,250.00" is read as 1250 and not as 1 and 250.
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
# "order 7", "order #7", "order number: 7", "order ID: 7", "order_id 7", "Order-7", "ORD-7",
# and every number of a list after the word: "orders 7 and 8", "orders 7, 8".
_ID_WORDS = r"(?:[\s_-]*(?:number|num|no\.?|id))?"
_NUMBER_LIST = r"[\s:=#.-]*(\d+(?:(?:\s*,\s*|\s+and\s+|\s+or\s+|\s*&\s*)#?\s*\d+)*)"
_ORDER_REFERENCE = re.compile(rf"\b(?:orders?|ord){_ID_WORDS}{_NUMBER_LIST}|#\s*(\d+)", re.I)
_CUSTOMER_REFERENCE = re.compile(rf"\bcustomers?{_ID_WORDS}{_NUMBER_LIST}", re.I)
_EMAIL = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)+")
# Spelled-out emails, "bob [at] example [dot] com" or "bob at example dot com", are read as
# the email they spell.
_BRACKETED_AT = re.compile(r"\s*[\[({<]\s*at\s*[\])}>]\s*", re.I)
_BRACKETED_DOT = re.compile(r"\s*[\[({<]\s*dot\s*[\])}>]\s*", re.I)
_SPELLED_AT = re.compile(r"\s+at\s+(?=[\w-]+\s+dot\s+\w)", re.I)
_SPELLED_DOT = re.compile(r"(?<=\w)\s+dot\s+(?=\w)", re.I)
# Groups of digits split by spaces, dots, dashes or brackets, seven digits or more in all.
_PHONE = re.compile(r"\+?\(?\d{2,4}\)?(?:[\s.-]\(?\d{2,4}\)?){2,4}")
_PHONE_DIGITS = 7
# Dates and times look like phone numbers to the pattern above, so they are taken out first.
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?")


def is_grounded(
    texts: Sequence[str],
    tool_outputs: Sequence[str],
    own: OwnData,
    verified_order_ids: Iterable[int] = (),
) -> bool:
    """True if every number, email, phone number and customer reference in `texts` is the
    session customer's, as the tool outputs or their own data show.

    `verified_order_ids` are orders the code has already checked as theirs, such as the
    escalation's order. The customer's own data is read only for what the tool outputs do
    not already ground, so a summary with nothing to check reads nothing.
    """
    known = known_numbers(tool_outputs) | {own.customer_id, *verified_order_ids}
    known_emails = {email.casefold() for email in _EMAIL.findall(" ".join(tool_outputs))}
    for text in texts:
        text = _THOUSANDS.sub("", text)
        if _has_phone(text):
            return False  # the store keeps no phone numbers, so none can be the customer's
        if any(number != own.customer_id for number in _referenced(_CUSTOMER_REFERENCE, text)):
            return False
        numbers = {int(run) for run in _NUMBER.findall(text)}
        unknown = (numbers | set(_referenced(_ORDER_REFERENCE, text))) - known
        if unknown and not unknown <= (own.order_ids() or frozenset()):
            return False
        emails = {email.casefold() for email in _EMAIL.findall(_spelled_out(text))}
        if emails - known_emails and not _all_own(emails - known_emails, own):
            return False
    return True


def known_numbers(tool_outputs: Sequence[str]) -> set[int]:
    """Every number in the tool outputs, plus each amount in cents read as whole dollars, so
    that 12500 cents grounds "$125" and "$125.00"."""
    numbers: set[int] = set()
    for output in tool_outputs:
        numbers.update(int(run) for run in _DIGITS.findall(output))
        numbers.update(cents // 100 for cents in _amounts_in_cents(output))
    return numbers


def _amounts_in_cents(output: str) -> Iterator[int]:
    try:
        value: object = json.loads(output)
    except ValueError:
        return
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, child in node.items():
                if isinstance(key, str) and key.endswith("_cents") and type(child) is int:
                    yield child
                stack.append(child)
        elif isinstance(node, list):
            stack.extend(node)


def _referenced(pattern: re.Pattern[str], text: str) -> Iterator[int]:
    for match in pattern.finditer(text):
        for group in match.groups():
            yield from (int(run) for run in _DIGITS.findall(group or ""))


def _has_phone(text: str) -> bool:
    without_dates = _DATE.sub(" ", text)
    return any(
        len(_DIGITS.findall(match)) >= 2 and len(re.sub(r"\D", "", match)) >= _PHONE_DIGITS
        for match in _PHONE.findall(without_dates)
    )


def _spelled_out(text: str) -> str:
    text = _BRACKETED_DOT.sub(".", _BRACKETED_AT.sub("@", text))
    return _SPELLED_DOT.sub(".", _SPELLED_AT.sub("@", text))


def _all_own(emails: set[str], own: OwnData) -> bool:
    email = own.email()
    return email is not None and emails == {email.casefold()}
