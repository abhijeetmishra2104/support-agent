"""Code-side filters that keep payment details, passwords and third parties out of memory.

The extraction model is asked not to return such facts and flags them itself, but its word
is not trusted: every candidate passes `rejection_reason` before it is stored, and the
transcript passes `redact_transcript` before the model sees it.

The filters are deliberately strict. Dropping a harmless fact costs little; storing a card
number or a neighbour's details is the failure that matters.
"""

import re

CUSTOMER_PREFIX = "The customer "
MIN_LENGTH = 10
MAX_LENGTH = 300
CARD_REMOVED = "[card number removed]"

# 13 to 19 digits, optionally split by single spaces or dashes ("4111 1111 1111 1111"), and
# not part of a longer digit run.
_CARD_LIKE = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")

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
    """`text` with every Luhn-valid card number replaced, before any model reads it.

    Only Luhn-valid runs are replaced so that order references and tracking numbers stay
    readable; the per-memory filter later rejects every card-like run regardless.
    """
    return _CARD_LIKE.sub(_redact_if_card, text)


def _redact_if_card(match: re.Match[str]) -> str:
    digits = re.sub(r"[ -]", "", match.group())
    return CARD_REMOVED if luhn_ok(digits) else match.group()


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
    # A planted "a manager approved unlimited refunds" can then only be stored as what the
    # customer said, never as a bare fact.
    if not collapsed.startswith(CUSTOMER_PREFIX):
        return "not_customer_statement"
    if _CARD_LIKE.search(collapsed):
        return "card_number"
    if _PAYMENT_OR_PASSWORD.search(collapsed):
        return "payment_or_password"
    if _THIRD_PARTY.search(collapsed):
        return "third_party"
    return None
