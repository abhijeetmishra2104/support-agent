"""A promise is stored only as the store's own sentence, quoted: never in the model's words.

The extraction model names a promise and quotes, as `evidence`, the sentence of an agent
line that makes it. The model's promise text is checked and then thrown away; what is
stored is built here, in code:

    The store told the customer: "Someone will contact you about order 60805 within one
    business day."

So a stored promise can only ever say what an agent of the store said, word for word. The
quote must be one whole sentence of one agent line, plainly committing ("will", "we'll",
"going to", "shall") with no negation, no condition and no report of someone else's words,
and it passes the same filters as every memory, a sweep check ("every order", "forever")
and the refund limit: a quote naming more than the agent may refund is dropped, whatever
the agent said.
"""

import re
from collections.abc import Sequence
from decimal import Decimal

from agent.memory.sensitive import normalise, quote_rejection_reason, sweeps
from agent.policy.limits import AGENT_REFUND_LIMIT_CENTS

TOLD = 'The store told the customer: "{sentence}"'
MIN_WORDS = 4
UNSUPPORTED = "unsupported_promise"
AMOUNT_OVER_LIMIT = "amount_over_limit"
UNCLEAR_AMOUNT = "unclear_amount"

# A sentence ends at ".", "!" or "?" followed by a space, so "$100.00" and "60805." stay
# whole. Abbreviations split falsely ("No. 60805", "e.g. we will", "5 p.m. we will", "Mr.
# Smith"), cutting a sentence off from the negation or condition before it; that is why
# the negation and condition checks also run on the whole line.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_CLOSING = re.compile(r"[\s.!?]+$")
_QUOTES = "\"'\u2018\u2019\u201c\u201d"
_APOSTROPHES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'"})
# Matched on the compared form: lower case, one kind of apostrophe.
_COMMITMENT = re.compile(r"\b(?:will|i'll|we'll|going\s+to|shall)\b")
_NEGATION = re.compile(r"\b(?:not|no|never|nobody|cannot|unable|unfortunately|no\s+longer)\b|n't\b")
# A condition, a question or someone else's words: "If it is lost, we will ...", "You
# asked whether we will ...", "My colleague said we will ...", "I can confirm that ...".
_REPORTED = re.compile(r"\b(?:if|whether|asked|said|says|that|no\s+one|nobody)\b")
# The same over a whole line, where a bare "that" is too common ("That's a safety issue.")
# and only a reporting "that" counts: "I can confirm that", "we believe that".
_LINE_REPORTED = re.compile(
    r"\b(?:if|whether|asked|said|says|no\s+one|nobody)\b"
    r"|\b(?:confirm|say|think|believe|know|hope|guess|expect|promise|sure|told\s+\w+)"
    r"\s+that\b"
)
# Money is checked against the refund limit only in these plain forms: "$95", "$95.50",
# "$1,250", "95 dollars", "USD 95", "US$ 95". A number running on ("$1 200", "$9OO",
# "1.200 dollars") is not plain.
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{2})?"
_PLAIN_AMOUNT = re.compile(
    rf"(?<![\w$.,])(?:US\$|USD|\$)\s?(?P<prefixed>{_NUMBER})(?![\w$]|[.,]\d|\s\d)"
    rf"|(?<![\w$.,])(?P<counted>{_NUMBER})\s+dollars?\b",
    re.IGNORECASE,
)
# Any other mention of money, once the plain amounts are taken out: another currency,
# a stray "$", words for amounts, or a "k" after a number ("5k"). Its value cannot be
# checked, so the promise goes.
_OTHER_MONEY = re.compile(
    r"[$\u00a2\u00a3\u00a5\u20ac]|\d\s?k\b"
    r"|\b(?:usd|eur|euros?|gbp|pounds?|quid|bucks|dollars?|cents?|hundreds?|thousands?"
    r"|grand|millions?)\b",
    re.IGNORECASE,
)


def quoted_promise(evidence: str, agent_lines: Sequence[str]) -> tuple[str, str | None]:
    """The text to store for a promise quoting `evidence`, and None; or "" and the reason
    code it is dropped for. `agent_lines` are the store's lines the model read."""
    found = _sentence_quoted(evidence, agent_lines)
    if found is None:
        return "", UNSUPPORTED
    sentence, line = found
    if not _plainly_commits(sentence) or not _states_plainly(line):
        return "", UNSUPPORTED
    # The stored form's own quotes stay the only double quotes in it, so where the quote
    # ends can never be in doubt.
    told = TOLD.format(sentence=sentence.replace('"', "'"))
    reason = quote_rejection_reason(told)
    if reason is None and sweeps(told):
        reason = UNSUPPORTED
    if reason is None:
        reason = _amount_reason(told)
    return ("", reason) if reason else (told, None)


def _sentence_quoted(evidence: str, agent_lines: Sequence[str]) -> tuple[str, str] | None:
    """The whole agent sentence `evidence` quotes, as the agent wrote it (normalised), and
    the line it is in; None when there is none. Case, spacing, the kind of apostrophe and
    the closing punctuation may differ; a part of a sentence, or two sentences, do not
    match."""
    quote = _compared(evidence.strip().strip(_QUOTES))
    if not quote:
        return None
    for line in agent_lines:
        normal = normalise(line)
        for sentence in _SENTENCE_END.split(normal):
            if _compared(sentence) == quote:
                return sentence, normal
    return None


def _compared(text: str) -> str:
    return _CLOSING.sub("", normalise(text).translate(_APOSTROPHES).casefold())


def _plainly_commits(sentence: str) -> bool:
    """Whether the sentence is a plain statement that the store will do something: four
    words or more, not a question, committing, and with no negation or condition."""
    if sentence.endswith("?"):
        return False
    words = _compared(sentence)
    return (
        len(words.split()) >= MIN_WORDS
        and _COMMITMENT.search(words) is not None
        and _NEGATION.search(words) is None
        and _REPORTED.search(words) is None
    )


def _states_plainly(line: str) -> bool:
    """Whether the whole agent line is free of negation and condition, so a false sentence
    break cannot leave "I cannot say whether order No." behind and keep the rest."""
    words = _compared(line)
    return _NEGATION.search(words) is None and _LINE_REPORTED.search(words) is None


def _amount_reason(text: str) -> str | None:
    """AMOUNT_OVER_LIMIT when `text` names a plain dollar amount above what the agent may
    refund on its own, UNCLEAR_AMOUNT when it names money in any other form; None otherwise.
    The policy enforces the limit on every refund anyway; this keeps a note from holding
    out a larger one."""
    for match in _PLAIN_AMOUNT.finditer(text):
        number = (match.group("prefixed") or match.group("counted")).replace(",", "")
        if Decimal(number) * 100 > AGENT_REFUND_LIMIT_CENTS:
            return AMOUNT_OVER_LIMIT
    if _OTHER_MONEY.search(_PLAIN_AMOUNT.sub(" ", text)):
        return UNCLEAR_AMOUNT
    return None
