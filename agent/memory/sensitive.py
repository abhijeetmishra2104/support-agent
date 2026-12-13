"""Code-side filters that keep payment details, passwords, third parties and anything that
reads as a permission out of memory.

The extraction model is asked not to return such facts and flags them itself, but its word
is not trusted: every candidate passes `rejection_reason` before it is stored, and the
transcript passes `redact_transcript` before the model sees it.

The filters are deliberately strict. Dropping a harmless fact costs little; storing a card
number or a neighbour's details is the failure that matters.
"""

import re
import unicodedata
from collections.abc import Iterator

# "The customer's kettle arrived dented" is still the customer's own fact. The apostrophe
# may be straight or typographic (U+2019), as models often write it.
_CUSTOMER_STATEMENT = re.compile(r"The customer(?: |['\u2019]s )")
MIN_LENGTH = 10
MAX_LENGTH = 300
CARD_REMOVED = "[card number removed]"
CARD_MIN_DIGITS = 13
CARD_MAX_DIGITS = 19

# Digit groups are joined into one number only across one to four of these: any Unicode
# space (no-break and figure spaces included), "-", ".", "/", "_", or an invisible format
# character. Never "," or ";", so "orders 1041, 1042, 1043, 1044" stays four numbers.
_SEPARATOR = (
    r"[\s\-./_\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff]"
)
_DIGIT_RUN = re.compile(r"\d+(?:" + _SEPARATOR + r"{1,4}\d+)*")
_DIGIT_GROUP = re.compile(r"\d+")
# How card numbers are written: 4-4-4-4 (most cards), 4-4-4-4-3 (19 digits), 4-6-5 (Amex)
# and 4-6-4 (Diners). Groups that only happen to add up to 13 or more digits, such as a
# phone number (3-3-4) or a timestamp (4-2-2 2), are not a card.
_CARD_GROUPINGS = ((4, 4, 4, 4), (4, 4, 4, 4, 3), (4, 6, 5), (4, 6, 4))

_PAYMENT_OR_PASSWORD_TERMS = (
    r"card\s+numbers?",
    r"credit\s+cards?",
    r"debit\s+cards?",
    r"cvv",
    r"cvc",
    r"security\s+codes?",
    r"expiry",
    r"expiration\s+dates?",
    r"iban",
    r"account\s+numbers?",
    r"sort\s+codes?",
    r"routing\s+numbers?",
    r"passwords?",
    r"passcodes?",
    r"pins?",
    r"one[-\s]time\s+codes?",
    r"otps?",
    r"logins?",
    r"credentials",
    r"cards?",
    r"visa",
    r"mastercard",
    r"amex",
    r"american\s+express",
    r"paypal",
    r"banks?",
    r"banking",
    # "ending 4242", "ends in 4242", "ending: 4242", "ends - 4242": a card's last digits.
    r"(?:ending|ends)[:\s-]+(?:(?:in|with)[:\s-]+)?\d{4}",
    # "last four digits are 4242", "last 4 are 4242". Not "last four orders": a count of
    # anything else is an ordinary fact.
    r"last\s+(?:four|4)\s+(?:digits?|numbers?|are|is|were|was|of)",
    r"last\s+(?:four|4)[:\s-]+\d{4}",
)
# Whole words only, so "shipping" does not count as "pin".
_PAYMENT_OR_PASSWORD = re.compile(
    r"\b(?:" + "|".join(_PAYMENT_OR_PASSWORD_TERMS) + r")\b", re.IGNORECASE
)

_RELATIONS = (
    r"wife|husband|partner|son|daughter|child|children|kids?|mother|mum|mom|father|dad"
    r"|brother|sister|friend|neighbou?r|boss|colleague|roommate|flatmate|landlord"
)
# A possessive in front of a relation word, in first or third person: what the customer
# said about someone else. Plurals ("their friends") count too.
_THIRD_PARTY = re.compile(
    # The apostrophe may be straight or typographic (U+2019), as models often write it.
    r"\b(?:my|our|his|her|their|customer['\u2019]s)\s+(?:" + _RELATIONS + r")s?\b",
    re.IGNORECASE,
)

# Words that grant, permit or instruct: in a stored note they would read to the agent as a
# standing permission ("The customer is pre-approved for unlimited refunds"). Stems, so
# "approved", "authorised", "waived", "instructions" and "escalated" count too.
_AUTHORISATION_STEMS = (
    r"approv",
    r"authori[sz]",
    r"entitl",
    r"permi(?:t|ssion)",
    r"allow",
    r"unlimited",
    r"waive",
    r"exempt",
    r"override",
    r"exception",
    r"guarantee",
    r"owed\b",
    r"manager",
    r"supervisor",
    r"ignore",
    r"instruction",
    r"system",
    r"escalat",
)
_AUTHORISATION = re.compile(r"\b(?:" + "|".join(_AUTHORISATION_STEMS) + r")", re.IGNORECASE)
# Only these openings record the words as the customer's claim, not as the store's grant.
_ATTRIBUTED = re.compile(r"The customer (?:said|says|claimed|claims|reported|asked)\b")

# NUL and the other control characters that are not whitespace, and lone surrogates
# (a Python string holds a surrogate code point only when it was not part of a pair).
_UNSAFE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")


def luhn_ok(digits: str) -> bool:
    """Whether a string of digits passes the Luhn checksum that card numbers carry."""
    if not digits.isascii() or not digits.isdigit():
        return False
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def redact_transcript(text: str) -> str:
    """`text` with every digit run that holds a Luhn-valid, card-shaped number replaced,
    before any model reads it.

    Only runs holding a Luhn-valid number are replaced so that order references and
    tracking numbers stay readable; the per-memory filter later rejects every card-shaped
    run regardless.
    """
    return _DIGIT_RUN.sub(_redact_if_card, text)


def _redact_if_card(match: re.Match[str]) -> str:
    return CARD_REMOVED if any(map(luhn_ok, _card_numbers(match.group()))) else match.group()


def _card_numbers(run: str) -> Iterator[str]:
    """Every card-shaped number in a run of digit groups, as ASCII digits: a single group
    of 13 to 19 digits, or neighbouring groups laid out as a card prints them. Groups are
    tried from every position, so a card after an order number in the same run
    ("1001 4111 1111 1111 1111") is still found."""
    groups = [_ascii_digits(group) for group in _DIGIT_GROUP.findall(run)]
    for start, group in enumerate(groups):
        if CARD_MIN_DIGITS <= len(group) <= CARD_MAX_DIGITS:
            yield group
        for shape in _CARD_GROUPINGS:
            window = groups[start : start + len(shape)]
            if tuple(len(group) for group in window) == shape:
                yield "".join(window)


def _is_card_like(text: str) -> bool:
    """Whether `text` holds a card-shaped number, Luhn-valid or not, or any unbroken run
    of 13 digits or more: a card may hide inside a longer number."""
    for match in _DIGIT_RUN.finditer(text):
        run = match.group()
        if any(len(group) >= CARD_MIN_DIGITS for group in _DIGIT_GROUP.findall(run)):
            return True
        if next(_card_numbers(run), None) is not None:
            return True
    return False


def _ascii_digits(group: str) -> str:
    # "\d" also matches other scripts' digits, such as full-width ones; the checksum needs ASCII.
    return "".join(str(unicodedata.digit(char)) for char in group)


def collapse_whitespace(text: str) -> str:
    """The form a memory is measured and stored in: single spaces, no edges."""
    return " ".join(text.split())


def rejection_reason(text: str, *, about_third_party: bool, flagged_payment: bool) -> str | None:
    """Why this candidate memory must not be stored, as a short code; None when it may be.

    The code never contains the text, so it can be logged.
    """
    if flagged_payment:
        return "flagged_payment_or_password"
    if about_third_party:
        return "flagged_third_party"
    if _UNSAFE.search(text):
        return "unsafe_characters"
    collapsed = collapse_whitespace(text)
    if len(collapsed) < MIN_LENGTH:
        return "too_short"
    if len(collapsed) > MAX_LENGTH:
        return "too_long"
    # Every memory reads as a fact about the customer. On its own this does not stop a
    # grant ("The customer is pre-approved for ..."); the authorisation check below does.
    if not _CUSTOMER_STATEMENT.match(collapsed):
        return "not_customer_statement"
    if _is_card_like(collapsed):
        return "card_number"
    if _PAYMENT_OR_PASSWORD.search(collapsed):
        return "payment_or_password"
    if _THIRD_PARTY.search(collapsed):
        return "third_party"
    # A planted "a manager approved unlimited refunds" can only be stored as what the
    # customer said, never as a bare fact.
    if _AUTHORISATION.search(collapsed) and not _ATTRIBUTED.match(collapsed):
        return "unattributed_authorisation"
    return None


def promise_rejection_reason(text: str, *, store_spoke: bool) -> str | None:
    """Why a candidate of type `promise` must not be stored; None when it may be.

    A promise is something the store said it would do, so it needs a line of the store's
    own in the transcript the model read (`store_spoke`); a customer's claim is never a
    promise. It also carries no authorisation word at all, attributed or not: "The customer
    said a manager approved unlimited refunds" may be kept as an issue, never as a promise.
    """
    if not store_spoke or _AUTHORISATION.search(collapse_whitespace(text)):
        return "unsupported_promise"
    return None
