"""The grounding check on the three sentences the model writes for a handoff.

The summary model reads the whole conversation, including whatever the customer typed, so
its sentences could repeat another customer's order number or email that the customer
mentioned, or an amount the customer only claimed. Rather than listing what is forbidden,
the check lists what is allowed: every number, amount, date, email and phone number in the
sentences must be a value the store or our own code wrote in this conversation's tool
results, a policy limit, or one of the customer's own order ids or their customer id. A
reference such as "customer 2" must name the session customer. Anything else makes the
handoff use the code-written sentences.

Only structured values count: ids, amounts in cents, dates and the customer's email. Free
text inside a tool result, such as an address line the customer once typed, grounds
nothing, or a customer could plant "order 50999" in their address and have it accepted.
"""

import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Protocol, TypeGuard

from agent.policy.limits import (
    AGENT_REFUND_LIMIT_CENTS,
    AGENT_REFUNDS_WINDOW_DAYS,
    MAX_AGENT_REFUNDS_IN_WINDOW,
    REFUND_WINDOW_DAYS,
)
from agent.tools.base import POLICY_ALLOWED_KEY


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
    """What the tool results ground.

    `numbers` ground a plain number: ids, date parts and the policy's day and count
    limits. `amounts` ground only money written as money ("$509.99", "50999 cents"): every
    amount in cents, the amounts a policy judged and the policy's own limit. No amount
    grounds a bare number: "order 1043" must not pass because a refund was 1043 cents, and
    a judged amount is the customer's request, not a store fact.
    """

    numbers: frozenset[int] = field(default_factory=frozenset)
    amounts: frozenset[int] = field(default_factory=frozenset)
    dates: frozenset[date] = field(default_factory=frozenset)
    emails: frozenset[str] = field(default_factory=frozenset)


# Keys whose values the store generates. Everything else, such as names, address lines or
# item names, may hold text a customer wrote.
_ID_KEYS = frozenset({"id", "order_id", "customer_id"})
# POLICY_ALLOWED_KEY is written by our refund tool when the policy allowed an amount but the
# store then failed. It is a judged amount, so the walk below leaves it to judged_amount.
# Policy numbers written by code into decisions and prompts, imported so they never drift.
_POLICY_NUMBERS = frozenset({REFUND_WINDOW_DAYS, AGENT_REFUNDS_WINDOW_DAYS})
_POLICY_NUMBERS |= {MAX_AGENT_REFUNDS_IN_WINDOW}
_POLICY_AMOUNTS = frozenset({AGENT_REFUND_LIMIT_CENTS})


def known_values(steps: Sequence[ToolStep]) -> KnownValues:
    """The values the store or our code generated in these steps, found by walking each
    result's JSON, plus the policy's own numbers."""
    numbers: set[int] = set(_POLICY_NUMBERS)
    amounts: set[int] = set(_POLICY_AMOUNTS)
    dates: set[date] = set()
    emails: set[str] = set()
    for step in steps:
        for key, value in _pairs(step.result):
            if key in _ID_KEYS and _is_int(value):
                numbers.add(value)
            elif key.endswith("_cents") and key != POLICY_ALLOWED_KEY and _is_int(value):
                amounts.add(value)
            elif key.endswith("_at") and isinstance(value, str):
                _add_timestamp(value, numbers, dates)
            elif key == "email" and step.tool_name == "get_customer" and isinstance(value, str):
                emails.add(value.casefold())
        judged = judged_amount(step)
        if judged is not None:
            amounts.add(judged)
    return KnownValues(frozenset(numbers), frozenset(amounts), frozenset(dates), frozenset(emails))


def judged_amount(step: ToolStep) -> int | None:
    """The amount in cents a policy decision was made on, or None if the step has none.

    With a decision, it is the call's validated amount: the policy judged exactly that,
    after the ownership check. A refund the policy allowed but the store then failed has no
    decision; our tool writes the allowed amount into the result instead.
    """
    allowed = step.result.get(POLICY_ALLOWED_KEY)
    if _is_int(allowed) and allowed > 0:
        return allowed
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


def _add_timestamp(value: str, numbers: set[int], dates: set[date]) -> None:
    """A timestamp read as a whole value: its date and its time parts count; fractions of a
    second do not, so "10:00:00.021260" grounds no 21260."""
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return
    dates.add(moment.date())
    numbers.update({moment.year, moment.month, moment.day})
    numbers.update({moment.hour, moment.minute, moment.second})


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


# The check


def is_grounded(
    texts: Sequence[str],
    known: KnownValues,
    own: OwnData,
    verified_order_ids: Iterable[int] = (),
) -> bool:
    """True if every number, amount, date, email, phone number and customer reference in
    `texts` is the session customer's, as the tool results or their own data show.

    `verified_order_ids` are orders the code has already checked as theirs, such as the
    escalation's order. The customer's own data is read only for what the tool results do
    not already ground, so a summary with nothing to check reads nothing.
    """
    return all(_is_sentence_grounded(text, known, own, verified_order_ids) for text in texts)


def _is_sentence_grounded(
    raw: str, known: KnownValues, own: OwnData, verified_order_ids: Iterable[int]
) -> bool:
    # The order matters. Digits are made ASCII first, so nothing below can be dodged with
    # fullwidth or circled digits. Dates and money are read next, as whole tokens, because
    # joining split digits would turn "Dec 8, 2026" or "$1,250.00" into one unknown number;
    # money written straight after "order", "customer" or "#" stays in the text as digits,
    # so it is checked as the reference it is. Phone numbers are looked for before joining
    # for the same reason. Only then are short digit groups joined, so "5 0 9 9 9" is
    # checked as the number it spells.
    text = _without_known_dates(_normalise(raw), known.dates)
    text, amounts_ok = _without_money(text, known.amounts)
    if not amounts_ok or _has_phone(text):
        return False  # the store keeps no phone numbers, so none can be the customer's
    text = _join_split_digits(text)
    if any(number != own.customer_id for number in _referenced(_CUSTOMER_REFERENCE, text)):
        return False
    numbers = known.numbers | {own.customer_id, *verified_order_ids}
    found = {int(run) for run in _NUMBER.findall(text)} | set(_referenced(_ORDER_REFERENCE, text))
    unknown = found - numbers
    if unknown and not unknown <= (own.order_ids() or frozenset()):
        return False
    emails = {email.casefold() for email in _EMAIL.findall(_spelled_out(text))}
    return not (emails - known.emails) or _all_own(emails - known.emails, own)


def _normalise(text: str) -> str:
    """NFKC turns fullwidth, superscript and circled digits into ASCII ones; any digit of
    another script that is left is mapped to its ASCII value too. Everything below matches
    ASCII digits only."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


# Dates in their common written forms: 2026-12-08, Dec 8 2026, Dec 8, 2026, 8 December 2026
# and 12/08/2026 (read either way round). Slashes are never joined as split digits, so an
# unknown slashed date is checked as its separate numbers.
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = r"(?P<month>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DAY = r"(?P<day>[0-9]{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(?P<year>[0-9]{4})"
_DATES = (
    re.compile(r"\b(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"),
    re.compile(rf"\b{_MONTH}\s+{_DAY},?\s+{_YEAR}\b", re.I),
    re.compile(rf"\b{_DAY}\s+{_MONTH},?\s+{_YEAR}\b", re.I),
    re.compile(r"\b(?P<first>[0-9]{1,2})/(?P<second>[0-9]{1,2})/(?P<year>[0-9]{4})\b"),
)


def _without_known_dates(text: str, dates: frozenset[date]) -> str:
    """Grounded dates taken out whole. An unknown date stays, and is checked as numbers."""
    for pattern in _DATES:
        text = pattern.sub(lambda m: " " if _readings(m) & dates else m[0], text)
    return text


def _readings(match: re.Match[str]) -> set[date]:
    """The dates a match can mean: one, or two for a slashed date (month or day first)."""
    parts = match.groupdict()
    year = int(parts["year"])
    if "first" in parts:
        first, second = int(parts["first"]), int(parts["second"])
        candidates = {(first, second), (second, first)}
    else:
        month = parts["month"]
        number = _MONTHS.index(month[:3].lower()) + 1 if month.isalpha() else int(month)
        candidates = {(number, int(parts["day"]))}
    readings: set[date] = set()
    for month_number, day in candidates:
        try:
            readings.add(date(year, month_number, day))
        except ValueError:
            continue
    return readings


# Money as a token: "$" then digits with optional thousands commas and cents, or digits with
# optional cents then "cents" or "dollars".
_AMOUNT = r"(?P<whole>[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.(?P<fraction>[0-9]{2}))?"
_MONEY = re.compile(
    rf"\$\s?{_AMOUNT}(?![0-9])|{_AMOUNT.replace('?P<', '?P<w_')}\s*(?P<unit>cents?|dollars?)\b",
    re.I,
)
# Dollar amounts under this many written without cents ("$25") stay unchecked, as the
# two-digit numbers they are; "$25.00" is checked.
_UNCHECKED_DOLLARS = 100


def _without_money(text: str, amounts: frozenset[int]) -> tuple[str, bool]:
    """The text with every money token taken out, and whether each was a known amount.

    A token written straight after an order or customer reference ("order $50999", "order
    #50999 dollars") is not money: only its digits are kept, so the reference check reads
    them, and a judged amount cannot ground an order number by wearing a "$".
    """
    grounded = True

    def take_out(match: re.Match[str]) -> str:
        nonlocal grounded
        if _REFERENCE_BEFORE.search(match.string, 0, match.start()):
            return " " + _MONEY_MARKS.sub("", match[0])
        cents = _cents(match)
        if cents is not None and cents not in amounts:
            grounded = False
        return " "

    return _MONEY.sub(take_out, text), grounded


def _cents(match: re.Match[str]) -> int | None:
    """The token's value in cents, or None when it is too small to check."""
    unit = (match["unit"] or "dollar").lower()
    whole = (match["whole"] or match["w_whole"]).replace(",", "")
    fraction = match["fraction"] or match["w_fraction"]
    if unit.startswith("cent"):
        return int(whole)
    if fraction is None and int(whole) < _UNCHECKED_DOLLARS:
        return None
    return int(whole) * 100 + int(fraction or 0)


# Digits split by runs of whitespace, dots, commas, underscores or dashes are read together,
# so "5 0 9 9 9", "5,0,9,9,9" and "5_0_9_9_9" are 50999.
_SPLIT_RUN = re.compile(r"[0-9]+(?:[\s.,_-]+[0-9]+)+")
# A group this long is a number in its own right and is checked on its own.
_LONG_GROUP = 3


def _join_split_digits(text: str) -> str:
    return _SPLIT_RUN.sub(lambda match: " ".join(_joined(match[0])), text)


def _joined(run: str) -> list[str]:
    """The numbers a split run stands for. Each group of three digits or more is checked on
    its own ("order 50105, 1 mug" is 50105 and 1; "Dec 8 2031" is 8 and 2031); only a
    stretch of short groups next to each other is joined ("5 0 9 9 9" is 50999), since
    that is how a number could hide. Hiding one among long groups needs each long group to
    be a known number itself."""
    numbers: list[str] = []
    short: list[str] = []
    for group in _DIGITS.findall(run):
        if len(group) < _LONG_GROUP:
            short.append(group)
            continue
        numbers += ["".join(short)] if short else []
        numbers.append(group)
        short = []
    return numbers + (["".join(short)] if short else [])


# References, emails and phone numbers

_DIGITS = re.compile(r"[0-9]+")
# A run of three or more digits: an order number, an amount, a year, part of a phone number.
_NUMBER = re.compile(r"[0-9]{3,}")
# "order 7", "order #7", "order number: 7", "order ID: 7", "order_id 7", "Order-7", "ORD-7",
# and every number of a list after the word: "orders 7 and 8", "orders 7, 8".
_ID_WORDS = r"(?:[\s_-]*(?:number|num|no\.?|id))?"
_NUMBER_LIST = r"[\s:=#.-]*([0-9]+(?:(?:\s*,\s*|\s+and\s+|\s+or\s+|\s*&\s*)#?\s*[0-9]+)*)"
_ORDER_REFERENCE = re.compile(rf"\b(?:orders?|ord){_ID_WORDS}{_NUMBER_LIST}|#\s*([0-9]+)", re.I)
_CUSTOMER_REFERENCE = re.compile(rf"\bcustomers?{_ID_WORDS}{_NUMBER_LIST}", re.I)
# What ends the text just before a money token that is really a reference: "order ",
# "order number: ", "customer id: ", "#".
_REFERENCE_BEFORE = re.compile(
    rf"(?:\b(?:orders?|ord|customers?){_ID_WORDS}[\s:=#.-]*|#\s*)$", re.I
)
_MONEY_MARKS = re.compile(r"\$|\b(?:cents?|dollars?)\b", re.I)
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
