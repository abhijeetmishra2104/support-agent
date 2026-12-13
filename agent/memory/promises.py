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
from decimal import Decimal, InvalidOperation

from agent.memory.sensitive import normalise, quote_rejection_reason, sweeps
from agent.policy.limits import AGENT_REFUND_LIMIT_CENTS

TOLD = 'The store told the customer: "{sentence}"'
MIN_WORDS = 4
UNSUPPORTED = "unsupported_promise"
AMOUNT_OVER_LIMIT = "amount_over_limit"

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
# "$900", "$1,250.50", "900 dollars", "USD 900".
_AMOUNT = re.compile(
    r"(?:\$|\busd\s*)\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:dollars?|usd)\b",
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
    told = TOLD.format(sentence=sentence)
    reason = quote_rejection_reason(told)
    if reason is None and sweeps(told):
        reason = UNSUPPORTED
    if reason is None and _over_refund_limit(told):
        reason = AMOUNT_OVER_LIMIT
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
    return _NEGATION.search(words) is None and _REPORTED.search(words) is None


def _over_refund_limit(text: str) -> bool:
    """Whether `text` names a dollar amount above what the agent may refund on its own.
    The policy enforces the limit on every refund anyway; this keeps a note from holding
    out a larger one."""
    for match in _AMOUNT.finditer(text):
        number = (match.group(1) or match.group(2)).replace(",", "")
        try:
            cents = Decimal(number) * 100
        except InvalidOperation:
            continue
        if cents > AGENT_REFUND_LIMIT_CENTS:
            return True
    return False
