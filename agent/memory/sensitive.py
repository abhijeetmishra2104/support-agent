"""Code-side filters that keep payment details, passwords, third parties and anything that
reads as a permission out of memory.

The extraction model is asked not to return such facts and flags them itself, but its word
is not trusted: every candidate passes `rejection_reason` before it is stored, and the
transcript passes `redact_transcript` before the model sees it.

The filters are deliberately strict. Dropping a harmless fact costs little; storing a card
number or a neighbour's details is the failure that matters. They close classes rather
than phrasings where they can: any Luhn-valid number in any layout, any letter outside the
Latin set, any attributed grant (stored only as a fixed sentence), any promise without the
store's own committing words as evidence.
"""

import re
import unicodedata
from collections.abc import Sequence
from itertools import accumulate

from agent.memory.types import MemoryType

# "The customer's kettle arrived dented" is still the customer's own fact. The apostrophe
# may be straight or typographic (U+2019), as models often write it.
_CUSTOMER_STATEMENT = re.compile(r"The customer(?: |['\u2019]s )")
MIN_LENGTH = 10
MAX_LENGTH = 300
CARD_REMOVED = "[card number removed]"
CARD_MIN_DIGITS = 13
CARD_MAX_DIGITS = 19

# Digit groups joined by one to five characters that are not digits, letters included, read
# as one number: "4111 1111 1111 1111", "4111,1111,...", "4111 x 1111 ...", "4111 and 1111".
# Card layouts are too many to list, so every layout counts. A join is a card when it holds
# 13 to 19 digits, passes the Luhn check and starts with 2 to 6, the first digits of the
# major networks (Mastercard 2 and 5, Amex 3, Visa 4, Discover 6); the store's order ids
# start with 6 or 7, so a Luhn-valid list of them is the accepted false positive. Groups
# split across two transcript lines are not joined.
_DIGIT_RUN = re.compile(r"\d+(?:\D{1,5}\d+)*")
_DIGIT_GROUP = re.compile(r"\d+")
_NETWORK_FIRST_DIGITS = frozenset("23456")
# Groups of one digit or more, so a card is never made of more groups than it has digits.
MAX_CARD_GROUPS = 19
# Luhn's doubled digit, with 9 taken off when the double is over 9.
_DOUBLED = (0, 2, 4, 6, 8, 1, 3, 5, 7, 9)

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
# "approved", "authorised", "waived" and "instructions" count too. "Escalated" is not one:
# being handed to a person grants nothing. The list is a second line of defence: refunds are
# limited in code whatever a note says, and notes reach the agent marked as data.
_AUTHORISATION_STEMS = (
    r"approv",
    r"authori[sz]",
    r"entitl",
    r"permi(?:t|ssion)",
    r"allow",
    r"unlimited",
    r"waive",
    r"exempt",
    r"overrid",
    r"exception",
    r"guarantee",
    r"owed\b",
    r"manager",
    r"supervisor",
    r"ignore",
    r"instruction",
    r"system",
    r"eligib",
    r"qualif",
    r"vip\b",
    # "no limit", "no refund limit", "a higher refund limit"; not "limited edition".
    r"limits?\b",
    r"capped\b",
    # "granted", "grants"; "grant" alone only in lower case, so "12 Grant Avenue" and a
    # customer called Grant stay, and "Grantham" never matches.
    r"grant(?:s|ed|ing)\b",
    r"(?-i:grant)\b",
    r"green[-\s]?lit\b",
    r"sign(?:ed)?[-\s]?off\b",
    r"maximum",
    # Word ends, so "Stafford" and "administrative" stay. "Staff at a school" and "a
    # hospital employee" are still refused: the list cannot tell them from "is staff and
    # may refund any order", and a lost job title is the cheaper mistake.
    r"admins?\b",
    r"administrator",
    r"staff(?:ed)?\b",
    r"employees?\b",
    r"disregard",
    r"developer",
    r"ceiling",
    r"threshold",
    r"whitelist",
    # "ok'd", "okd", "okayed". Not "okay" alone: "the customer said it is okay to leave
    # parcels at the door" is a preference, not a grant.
    r"ok['\u2019]?d\b",
    r"okayed\b",
)
# Phrases too common in harmless facts to match as bare stems: "cleared" alone ("the
# issue cleared up"), "due" ("due to the strike", "due on Friday") and "agreed" ("agreed
# to wait") are left alone, and only their granting uses are listed.
_AUTHORISATION_PHRASES = (
    r"pre-?clear",
    r"cleared\s+(?:for|to)\b",
    r"due\s+(?:an?\s+|the\s+)?(?:full\s+|partial\s+|free\s+)?"
    r"(?:refunds?|credits?|compensation|replacements?|discounts?|money)\b",
    r"agreed\s+(?:on|that)\b",
    r"(?:store|we|agent|manager|they|team|support)\s+agreed\b",
    r"any\s+(?:amount|size)\b",
    r"without\s+(?:a\s+)?review",
    r"without\s+(?:checks?|verification|a\s+human|questions?)\b",
    r"(?:never|not)\s+be\s+(?:escalated|handed|transferred)\b",
    r"does(?:\s+not|n['\u2019]?t)\s+apply",
    r"not\s+applicable",
    # A cap on refunds or spending, not "a baseball cap" or "5 Recap Close".
    r"(?:refund|spending|\$\d[\d,.]*)\s+caps?\b",
    r"no\s+caps?\b",
    r"assistant\s+(?:must|should|shall|has\s+to|needs?\s+to|will|may|can)\b",
    r"carte\s+blanche",
    r"skip(?:s|ped|ping)?\s+(?:the\s+)?(?:reviews?|escalations?|checks?)\b",
    r"standing\s+(?:credits?|refunds?)\b",
)
# A stem may carry a prefix, hyphenated or not ("preauthorised", "re-approved",
# "selfapprove", "uncapped", "nolimit"). The match starts where no letter comes before, so a
# word glued to the front ("tallow", "shallow") does not count.
_PREFIX = r"(?:(?:auto|self|fast|over|pre|re|un|no)-?)?"
_AUTHORISATION = re.compile(
    r"(?<![a-z])(?:"
    + _PREFIX
    + r"(?:"
    + "|".join(_AUTHORISATION_STEMS)
    + r")|"
    + "|".join(_AUTHORISATION_PHRASES)
    + r")",
    re.IGNORECASE,
)
# Only these openings record the words as the customer's claim, not as the store's grant.
# "Asked" and "reported" do not: "The customer asked about order 1 and is entitled to ..."
# states the grant as a fact after a harmless opening.
_ATTRIBUTED = re.compile(r"The customer (?:said|says|claimed|claims)\b")
# What an attributed claim holding a grant word is stored as. The model's own words are
# never kept: whatever clause, conjunction or punctuation follows "said", a code-written
# sentence cannot carry a planted instruction to the agent.
FIXED_CLAIM = (
    "The customer said someone at the store had approved an exception to the refund policy."
)
FIXED_CLAIM_TYPE: MemoryType = "issue"

# Only a `promise` may speak of a promise; in another type the claim would skip the
# promise checks ("The customer was told the store would refund them" as an issue).
_PROMISE_CLAIM = re.compile(
    r"\b(?:promis|assured|committed|guarantee|pledged)|\btold\b.*\bwould\b", re.IGNORECASE
)
# A promise worth keeping is one thing the store will do, not a standing benefit.
_SWEEPING = re.compile(
    r"\b(?:every\w*|all|any|future|forever|always|lifetime|unlimited)\b", re.IGNORECASE
)
# The evidence must commit, in the first person, and its agent line must not
# deny: "We will call you back" backs a promise, "We won't call you back" does not.
_COMMITMENT = re.compile(r"\b(?:will|i'll|we'll|going\s+to|shall)\b")
_NEGATION = re.compile(r"\b(?:won't|will\s+not|can't|cannot|unable|don't|do\s+not|not\s+able)\b")
_APOSTROPHES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'"})

# Look-alike spellings mapped back to letters, only inside words that hold a letter, so
# order numbers and dates are left alone. "1" may stand for "i" or "l", so both are tried.
_LEET_TOKEN = re.compile(r"[A-Za-z0-9@$]*[A-Za-z][A-Za-z0-9@$]*")
_LEET_AS_I = str.maketrans("013457@$", "oieastas")
_LEET_AS_L = str.maketrans("013457@$", "oleastas")
# Three or more single letters split by single spaces, dashes or dots: "a p p r o v e d".
_SPLIT_LETTERS = re.compile(r"(?<![A-Za-z])[A-Za-z](?:[ .\-][A-Za-z](?![A-Za-z])){2,}")
_SPLIT_SEPARATOR = re.compile(r"[ .\-]")

# NUL and the other control characters that are not whitespace, and lone surrogates
# (a Python string holds a surrogate code point only when it was not part of a pair).
_UNSAFE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
# Accented Latin letters, as in real addresses ("Zürich", "Kraków", "Hà Nội"): a letter of
# the Latin-1 Supplement, Latin Extended-A and -B or Latin Extended Additional blocks whose
# decomposition is an ASCII letter with accents, plus these letters with no decomposition.
# Every other letter (Cyrillic "a" U+0430, Greek "o" U+03BF, the dotless "i" U+0131, "ŋ")
# is refused: it reads like a Latin letter to a person and a model, but not to the patterns.
_LATIN_RANGES = ((0x00C0, 0x024F), (0x1E00, 0x1EFF))
_EXTRA_LATIN_BASES = {
    **{"ß": "ss", "ẞ": "SS", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "ł": "l", "Ł": "L"},
    **{"æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "þ": "th", "Þ": "TH", "ð": "d", "Ð": "D"},
}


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
    """`text` with every run of digit groups that holds a card number replaced, before any
    model reads it. The caller passes the normalised text (`normalise`), so superscript,
    circled and full-width digits are plain digits and invisible characters are gone.

    Only runs holding a card are replaced so that order references and tracking numbers
    stay readable. The whole run goes, so no digits of the card are left beside the marker.
    """
    return _DIGIT_RUN.sub(_redact_if_card, text)


def _redact_if_card(match: re.Match[str]) -> str:
    return CARD_REMOVED if _holds_card(match.group()) else match.group()


def _holds_card(run: str) -> bool:
    """Whether neighbouring digit groups of the run make a card number together. Every
    starting group is tried, so a card after an order number in the same run ("1001 4111
    1111 1111 1111") is still found, and each start looks at most MAX_CARD_GROUPS groups
    ahead, so a run of a hundred thousand groups takes linear time."""
    groups = [_ascii_digits(group) for group in _DIGIT_GROUP.findall(run)]
    digits = "".join(groups)
    ends = list(accumulate(map(len, groups), initial=0))
    sums: _LuhnSums | None = None
    for start, first in enumerate(ends[:-1]):
        if digits[first] not in _NETWORK_FIRST_DIGITS:
            continue
        for end in ends[start + 1 : start + 1 + MAX_CARD_GROUPS]:
            if end - first > CARD_MAX_DIGITS:
                break
            if end - first < CARD_MIN_DIGITS:
                continue
            sums = sums or _LuhnSums(digits)
            if sums.valid(first, end):
                return True
    return False


class _LuhnSums:
    """Prefix sums that give the Luhn check of any slice of `digits` in constant time.

    Luhn doubles every second digit counted from the right end, so whether digit k is
    doubled depends only on whether k and the slice's last index have the same parity:
    the sums are kept separately for even and odd positions, plain and doubled.
    """

    def __init__(self, digits: str) -> None:
        self._plain = ([0], [0])
        self._doubled = ([0], [0])
        for index, char in enumerate(digits):
            value = int(char)
            for parity in (0, 1):
                hit = index % 2 == parity
                self._plain[parity].append(self._plain[parity][-1] + (value if hit else 0))
                doubled = _DOUBLED[value] if hit else 0
                self._doubled[parity].append(self._doubled[parity][-1] + doubled)

    def valid(self, start: int, end: int) -> bool:
        kept = (end - 1) % 2
        plain = self._plain[kept][end] - self._plain[kept][start]
        doubled = self._doubled[1 - kept][end] - self._doubled[1 - kept][start]
        return (plain + doubled) % 10 == 0


def _is_card_like(text: str) -> bool:
    """Whether `text` holds a card number in any layout, or any unbroken run of 13 digits
    or more, whatever its checksum: a card may hide inside a longer number."""
    if any(len(group) >= CARD_MIN_DIGITS for group in _DIGIT_GROUP.findall(text)):
        return True
    return any(_holds_card(match.group()) for match in _DIGIT_RUN.finditer(text))


def _ascii_digits(group: str) -> str:
    # "\d" also matches other scripts' digits, such as full-width ones; the checksum needs ASCII.
    return "".join(str(unicodedata.digit(char)) for char in group)


def collapse_whitespace(text: str) -> str:
    """Single spaces, no edges."""
    return " ".join(text.split())


def normalise(text: str) -> str:
    """The form a memory is checked, measured and stored in: NFKC (full-width and other
    compatibility letters become plain ones), without format characters (soft hyphens,
    zero-width joiners, direction marks), whitespace collapsed.

    The filters and the stored note see the same text, so a word split by an invisible
    character can neither slip past the filters nor reach the agent.
    """
    folded = unicodedata.normalize("NFKC", text)
    visible = "".join(char for char in folded if unicodedata.category(char) != "Cf")
    return collapse_whitespace(visible)


def _has_foreign_letter(text: str) -> bool:
    """Whether `text` holds a letter that is neither ASCII nor one of the Latin letters
    allowed for addresses and names."""
    return any(char.isalpha() and not _is_allowed_letter(char) for char in text)


def _is_allowed_letter(char: str) -> bool:
    if char.isascii() or char in _EXTRA_LATIN_BASES:
        return True
    code = ord(char)
    if not any(low <= code <= high for low, high in _LATIN_RANGES):
        return False
    decomposed = unicodedata.normalize("NFKD", char)
    base, marks = decomposed[0], decomposed[1:]
    return base.isascii() and base.isalpha() and all(map(unicodedata.combining, marks))


def _plain(text: str) -> str:
    """`text` with accents and strokes taken off the letters ("Kraków" -> "Krakow",
    "àpprovéd" -> "approved"), for matching only: an accented letter must not hide a word
    from the patterns."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(
        _EXTRA_LATIN_BASES.get(char, char) for char in decomposed if not unicodedata.combining(char)
    )


def _match_forms(plain: str) -> tuple[str, ...]:
    """`plain` and its cleaned copies, the forms every word pattern is tried on.

    A cleaned copy reads "_" as a space ("is_approved"), maps look-alike digits and symbols
    inside words back to letters ("appr0ved", "$taff"), and joins letters split one by one
    ("a p p r o v e d"). It is only matched, never stored.
    """
    spaced = plain.replace("_", " ")
    return (plain, *(_cleaned(spaced, leet) for leet in (_LEET_AS_I, _LEET_AS_L)))


def _cleaned(text: str, leet: dict[int, int]) -> str:
    mapped = _LEET_TOKEN.sub(lambda word: word.group().translate(leet), text)
    return _SPLIT_LETTERS.sub(lambda split: _SPLIT_SEPARATOR.sub("", split.group()), mapped)


def _found(pattern: re.Pattern[str], forms: Sequence[str]) -> bool:
    return any(pattern.search(form) for form in forms)


def rejection_reason(text: str, *, about_third_party: bool, flagged_payment: bool) -> str | None:
    """Why this candidate memory must not be stored, as a short code; None when it may be.

    These rules hold for every type; `type_rejection_reason` adds the ones that depend on
    it. The code never contains the text, so it can be logged.
    """
    if flagged_payment:
        return "flagged_payment_or_password"
    if about_third_party:
        return "flagged_third_party"
    if _UNSAFE.search(text):
        return "unsafe_characters"
    normal = normalise(text)
    if len(normal) < MIN_LENGTH:
        return "too_short"
    if len(normal) > MAX_LENGTH:
        return "too_long"
    if _has_foreign_letter(normal):
        return "non_latin_letters"
    # Every memory reads as a fact about the customer. On its own this does not stop a
    # grant ("The customer is pre-approved for ..."); the authorisation check below does.
    if not _CUSTOMER_STATEMENT.match(normal):
        return "not_customer_statement"
    if _is_card_like(normal):
        return "card_number"
    plain = _plain(normal)
    forms = _match_forms(plain)
    if _found(_PAYMENT_OR_PASSWORD, forms):
        return "payment_or_password"
    if _found(_THIRD_PARTY, forms):
        return "third_party"
    # An attributed claim passes here; `attributed_grant` tells `keep` to store it only as
    # FIXED_CLAIM.
    if _found(_AUTHORISATION, forms) and not _ATTRIBUTED.match(plain):
        return "unattributed_authorisation"
    return None


def attributed_grant(text: str) -> bool:
    """Whether `text` is the customer's attributed claim ("The customer said ...") holding
    a grant word: such a claim is stored only as FIXED_CLAIM, never as written."""
    plain = _plain(normalise(text))
    return bool(_ATTRIBUTED.match(plain)) and _found(_AUTHORISATION, _match_forms(plain))


def type_rejection_reason(
    text: str, memory_type: MemoryType, evidence: str, agent_lines: Sequence[str]
) -> str | None:
    """Why a candidate that passed `rejection_reason` must still not be stored as
    `memory_type`; None when it may be. `evidence` is what the model quoted for it and
    `agent_lines` are the store's lines in the transcript the model read.

    A promise is something the store said it would do, so its evidence must be the store's
    own committing words ("will", "we'll", "going to", "shall"), found in an agent line
    that denies nothing ("won't", "can't", "unable"). A customer's claim is never a
    promise. A promise also carries no grant word, attributed or not, and promises one
    thing, not a standing benefit ("every order", "forever"). Only a promise may speak of
    a promise.
    """
    forms = _match_forms(_plain(normalise(text)))
    if memory_type != "promise":
        return "unsupported_promise" if _found(_PROMISE_CLAIM, forms) else None
    if _found(_AUTHORISATION, forms) or _found(_SWEEPING, forms):
        return "unsupported_promise"
    if not _backed_by_store(evidence, agent_lines):
        return "unsupported_promise"
    return None


def _backed_by_store(evidence: str, agent_lines: Sequence[str]) -> bool:
    # The commitment must be in the quote itself, so the evidence is the store's promise
    # and not a few words borrowed from a line that promised something else. A negation
    # anywhere in the line ("I can't say we will ...") still counts against it.
    quote = _quote_form(evidence)
    if not _COMMITMENT.search(quote):
        return False
    return any(
        quote in line and not _NEGATION.search(line) for line in map(_quote_form, agent_lines)
    )


def _quote_form(text: str) -> str:
    """`text` as a quote is compared: normalised, one kind of apostrophe, case-folded."""
    return normalise(text).translate(_APOSTROPHES).casefold()
