"""What the model's reply says about a refund: that it will make the one the customer asked
for (offers, announces or asks to confirm it), or that one was already made.

Fixed phrase lists, like agent/announcements.py, so each wording can be tested. They are
read by agent/refund_guard.py, which decides what to do. A reply that asks for anything
else, sets a condition or names another amount agrees to nothing.
"""

import re
from typing import Final, Literal

from agent.announcements import is_asserted
from agent.customer_requests import amounts_in

_SENTENCE_END: Final = re.compile(r"(?<=[.!?])\s+|\n+")
_AMOUNT: Final = r"\$\s?\d[\d,]*(?:\.\d{1,2})?"


def _sentences(text: str) -> list[str]:
    normalised = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    return [s.strip(" *_-") for s in _SENTENCE_END.split(normalised) if s.strip(" *_-")]


# Agreeing to a refund


_ADVERBS: Final = (
    r"(?:(?:now|also|just|then|gladly|certainly|definitely|immediately|happily|go\s+ahead\s+and"
    r"|proceed\s+to)\s+){0,2}"
)
_DO: Final = (
    r"(?:process|issue|proceed|refund|approve|make|initiate|submit|offer|provide|give|arrange"
    r"|complete|create|apply|go\s+ahead)"
)
_DOING: Final = (
    r"(?:processing|issuing|proceeding|refunding|approving|making|initiating|submitting"
    r"|completing|creating|applying|going\s+ahead)"
)
# "I can process it", "I'll issue the refund", "your refund is being processed".
_OFFER: Final = re.compile(
    r"\b(?:i|we)(?:\s+can|\s+could|'ll|\s+will|(?:'m|'re|\s+am|\s+are|'d\s+be|\s+would\s+be)\s+"
    rf"(?:able|happy|glad|ready|going)\s+to)\s+{_ADVERBS}{_DO}\b"
    rf"|\blet\s+me\s+{_ADVERBS}{_DO}\b"
    rf"|\b(?:i|we)(?:'m|'re|\s+am|\s+are|'ll\s+be|\s+will\s+be)\s+{_ADVERBS}{_DOING}\b"
    r"|\brefund\b[^,;]{0,60}?\s(?:will\s+(?:now\s+)?be|is\s+(?:now\s+)?being)\s+"
    r"(?:processed|issued|made|completed|initiated)\b"
)
# A question that a yes answers. Anything else the reply asks is something it still needs.
_CONFIRMS: Final = re.compile(
    r"(?:(?:so|and|just\s+to\s+confirm),?\s+)?(?:"
    r"(?:is|does)\s+(?:this|that|it|everything)\s+(?:all\s+)?(?:sound\s+|look\s+)?"
    r"(?:correct|right|ok|okay|fine|good)(?:\s+(?:with|to|for)\s+you)?"
    rf"|(?:(?:would\s+you\s+like|do\s+you\s+want)\s+(?:me\s+)?to|(?:shall|should|may|can)\s+i)\s+"
    rf"{_ADVERBS}{_DO}\b(?P<what>[^,;]*)"
    r"|(?:would\s+you\s+like|do\s+you\s+want)\s+(?:me\s+to\s+do\s+(?:that|this|it)|(?P<it>[^,;]*))"
    r")\?"
)
_PLEASE_CONFIRM: Final = re.compile(
    r"\bplease\s+confirm\s+(?:that\s+|if\s+)?(?:you(?:'d|\s+would)?\s+(?:like|want)|this|to\s+proceed)"
    r"|\b(?:once|when|after|as\s+soon\s+as)\s+(?:you(?:'ve|\s+have)?\s+|your\s+)?confirm(?:ed|ation)?\b"
)
_CLOSING_QUESTION: Final = re.compile(r"[^,;]*\b(?:any|some)thing\s+else\b[^,;]*\?")
# Conditions that only wait for the customer's yes: "if you'd like", "once you confirm".
_CONSENT: Final = re.compile(
    r"\b(?:if|once|when|after|as\s+soon\s+as)\s+(?:your\s+confirmation|confirmed"
    r"|you(?:'d|'ve|\s+would|\s+have)?\s+(?:like|want|wish|agree[d]?|confirm(?:ed)?|approve))\b"
)
_CONDITION: Final = re.compile(
    r"\b(?:if|once|when|whenever|before|after(?!\s+(?:the\s+)?deliver)|as\s+soon\s+as|unless"
    r"|until|provided|no|not|cannot)\b|n't"
)
# The reply still needs something, offers a choice, or sends the case to a person.
_SOMETHING_ELSE: Final = re.compile(
    # "A grey one instead of the navy one" tells what went wrong, and offers nothing.
    r"\b(?:replacements?|replace|exchange|store\s+credit|instead(?!\s+of\b(?!\s+(?:\S+\s+){0,2}refund))"
    r"|escalat\w*|ticket|human|manager"
    r"|supervisor|specialist|representative|photos?|pictures?)\b"
    r"|\breturn\s+(?:it|the|your|them)\b|\bsend\s+[^.?!]{0,30}\bback\b"
    r"|\bplease\s+(?:provide|share|specify|clarify|reply|send|tell)\b"
    r"|\b(?:confirm|know|tell\s+me)\s+(?:which|what|whether|how|your|the\s+(?:order|item|amount"
    r"|reason|exact))\b|\b(?:i|we)(?:'ll|\s+will)?\s+(?:just\s+)?need\b|\bor\b[^?]*\?"
)
# Amounts that are a limit or a price, not the refund: "up to $34.00", "the $100 limit", "a
# total of $52.00", "your $45.00 order".
_NOT_THE_REFUND: Final = re.compile(
    r"\b(?:up\s+to|limit(?:\s+(?:of|is))?|maximum(?:\s+(?:of|is))?|above|below|over|under|than"
    r"|total(?:\s+(?:of|is|was))?|paid|costs?|price(?:\s+(?:of|is|was))?)\s+(?:the\s+)?"
    rf"{_AMOUNT}|{_AMOUNT}\s+(?:\w+\s+)?(?:limit|total|order|purchase|per)\b"
)


def agrees_to_refund(reply: str, amount_cents: int) -> bool:
    """Whether the reply offers, announces, asks to confirm or claims a refund, without a
    condition, asking for nothing else and naming no other amount than `amount_cents`."""
    if asks_for_something_else(reply) or names_another_amount(reply, amount_cents):
        return False
    if any(_OFFER.search(s) and _is_conditional(s) for s in _sentences(reply)):
        return False
    return offers_refund(reply)


def offers_refund(reply: str) -> bool:
    """Whether the reply offers or announces a refund without a condition, asks to confirm or
    claims one, whatever else it says."""
    return (
        any(
            "refund" in s and _OFFER.search(s) and not _is_conditional(s) for s in _sentences(reply)
        )
        or asks_to_confirm_refund(reply)
        or claims_refund_now(reply)
    )


def _is_conditional(sentence: str) -> bool:
    """Whether an offer waits for anything but the customer's yes."""
    return _CONDITION.search(_CONSENT.sub("", sentence)) is not None


def asks_to_confirm_refund(reply: str) -> bool:
    """Whether the reply asks the customer to say yes to a refund, naming it in the question
    or in the sentence before."""
    before = ""
    for sentence in _sentences(reply):
        asks = _CONFIRMS.fullmatch(sentence) or _PLEASE_CONFIRM.search(sentence)
        if asks and "refund" in before + sentence:
            return True
        before = sentence
    return False


def asks_for_something_else(reply: str) -> bool:
    """Whether the reply asks a question a yes does not answer, needs something first, or
    offers another way out."""
    return any(
        _SOMETHING_ELSE.search(sentence)
        or (
            sentence.endswith("?")
            and not _CONFIRMS.fullmatch(sentence)
            and not _CLOSING_QUESTION.fullmatch(sentence)
            and not _PLEASE_CONFIRM.search(sentence)
        )
        for sentence in _sentences(reply)
    )


def names_another_amount(reply: str, amount_cents: int) -> bool:
    """Whether the reply names an amount, other than a limit or a price, that is not
    `amount_cents`."""
    return bool(amounts_in(_NOT_THE_REFUND.sub(" ", reply.lower())) - {amount_cents})


def names_refund_of(reply: str, amount_cents: int) -> bool:
    """Whether the reply names the amount as the refund: "a refund of $26.00"."""
    return any(amounts_in(m.group()) == {amount_cents} for m in _REFUND_OF.finditer(reply.lower()))


def names_another_refund(reply: str, amount_cents: int) -> bool:
    """Whether the reply names another amount as the refund. Prices and limits do not count."""
    text = _NOT_THE_REFUND.sub(" ", reply.lower())
    return any(amounts_in(m.group()) != {amount_cents} for m in _REFUND_OF.finditer(text))


_REFUND_OF: Final = re.compile(
    rf"\brefund\s+(?:(?:of|for|you|the)\s+){{0,2}}{_AMOUNT}"
    rf"|{_AMOUNT}\s+(?:(?:full|partial)\s+)?refund\b"
)


# Saying that a refund was made


_DONE_ADVERBS: Final = r"(?:(?:already|now|just|also|successfully|fully)\s+){0,3}"
# "Submitted" and "sent" are left out: a request may be, before any refund is made.
_MADE: Final = r"(?:processed|issued|made|approved|completed|initiated|granted|credited)"
# The words of one noun phrase, as a closed list, so "I've made a note of your refund" is not
# read as a refund made.
_THE: Final = (
    r"(?:(?:a|an|the|your|this|that|full|partial|requested|entire|whole|total|remaining|amount"
    rf"|of|{_AMOUNT})\s+){{0,6}}"
)
# "of $14.00 for order 11105", between the refund and its verb.
_DETAILS: Final = (
    r"(?:\s+request)?(?:\s+\([^()]{1,40}\))?"
    r"(?:\s+(?:of|for|on|to|from)(?:\s+[^\s;:]*[^\s;:,]){1,16}?)?"
    rf"(?:,\s+totall?ing\s+{_AMOUNT},)?"
)
_BY_SOMEONE: Final = r"(?!\s+(?:and\s+\w+\s+)?by\b(?!\s+me\b))"
_OWN_CLAIM: Final = re.compile(
    rf"\b(?:i|we)(?:'ve|\s+have)?\s+{_DONE_ADVERBS}(?:(?:gone\s+ahead|confirmed)\s+and\s+)?"
    rf"(?:(?P<verb>{_MADE})\s+{_THE}refund\b|refunded\b|credited\s+{_AMOUNT})"
)
_PASSIVE_CLAIM: Final = re.compile(
    rf"\brefund{_DETAILS}\s+(?:(?:has|have)\s+{_DONE_ADVERBS}been|was|were)\s+{_DONE_ADVERBS}"
    rf"(?P<verb>{_MADE})\b{_BY_SOMEONE}"
    rf"|\brefund{_DETAILS}\s+is\s+(?:(?:now|already)\s+(?:processed|issued|made)"
    r"|(?:(?:now|already)\s+)?(?:complete|done))\b"
    # Not "orders that have been refunded" or "how much was refunded".
    r"|(?<!\bthat\s)(?<!\bmuch\s)"
    rf"\b(?:(?:has|have)\s+{_DONE_ADVERBS}been|was|were)\s+{_DONE_ADVERBS}refunded\b{_BY_SOMEONE}"
)
# Money said to be coming, which is as false when no refund was made.
_COMING_CLAIM: Final = re.compile(
    rf"\byou(?:'ll|\s+will|\s+should)\s+(?:receive|see|get)\s+{_THE}refund\b"
    rf"|\brefund{_DETAILS}\s+(?:is\s+on\s+its\s+way|will\s+be\s+credited)\b"
)
# What somebody said about a refund is no claim of the agent's, nor is a general rule.
_REPORTED: Final = re.compile(
    r"\b(?:you|note|customer|they|someone)\s+(?:\w+\s+)?(?:said|says?|mentioned|told|states?|asked)\b"
    r"|\bany(?:thing|\s)|\bverify\b"
)


# "Has already been processed or is not allowed in this case" claims neither.
_OR_NOT: Final = re.compile(r"\s+or\b")


Claim = Literal["made", "approved", "coming"]


def refund_claims(reply: str) -> list[tuple[str, Claim]]:
    """Each sentence that says a refund was made, was approved or is on its way. A plan, a
    question, a denial, a condition and a rule ("refunds are processed within 5 days") are
    not claims, nor is a refund somebody else is said to have approved."""
    return [(s, claim) for s in _sentences(reply) if (claim := _claim_in(s)) is not None]


def _claim_in(sentence: str) -> Claim | None:
    for pattern, own in ((_OWN_CLAIM, True), (_PASSIVE_CLAIM, False)):
        match = pattern.search(sentence)
        if match and _stands(sentence, match, own=own) and not _OR_NOT.match(sentence, match.end()):
            return "approved" if match.group("verb") == "approved" else "made"
    coming = _COMING_CLAIM.search(sentence)
    # A condition after it counts too: "you will receive the refund once it is approved".
    if coming and _stands(sentence, coming, own=False) and not _CONDITION.search(sentence):
        return "coming"
    return None


def _stands(sentence: str, match: re.Match[str], *, own: bool) -> bool:
    return is_asserted(sentence, match, own=own) and not _REPORTED.search(
        sentence, 0, match.start()
    )


_IN_THE_PAST: Final = re.compile(
    r"\blast\s+(?:week|month|year|spring|summer|autumn|fall|winter)\b|\bago\b"
    r"|\bi\s+(?:remember|recall)\b"
)


def is_about_the_past(claim: str) -> bool:
    """Whether the sentence tells of an earlier refund: "last month you were refunded"."""
    return _IN_THE_PAST.search(claim) is not None


def claims_refund_now(reply: str) -> bool:
    """Whether the reply claims a refund and does not only tell of an earlier one."""
    return any(not is_about_the_past(sentence) for sentence, _ in refund_claims(reply))
