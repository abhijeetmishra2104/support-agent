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
import unicodedata
from collections.abc import Sequence
from decimal import Decimal

from agent.memory.sensitive import normalise, quote_rejection_reason, sweeps
from agent.policy.limits import AGENT_REFUND_LIMIT_CENTS

TOLD = 'The store told the customer: "{sentence}"'
MIN_WORDS = 4
UNSUPPORTED = "unsupported_promise"
AMOUNT_OVER_LIMIT = "amount_over_limit"
UNCLEAR_AMOUNT = "unclear_amount"

# A sentence ends at ".", "!" or "?", perhaps with a closing quote or bracket, followed by
# a space, so "$100.00" and "60805." inside a sentence stay whole. A full stop after an
# abbreviation ("Mr.", "No."), an initialism ("p.m.", "e.g."), a single letter or a list
# number ("1.") ends nothing: splitting there would cut a sentence off from the negation or
# condition before it. The negation and condition checks also run on every sentence of
# the line, for the breaks this still gets wrong.
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]\u201d\u2019]*\s+")
_ABBREVIATIONS = frozenset(
    {"mr", "mrs", "ms", "dr", "st", "no", "vs", "etc", "jr", "sr", "inc", "ltd", "co"}
    | {"approx", "prof", "mt", "ave", "rd", "dept", "est", "fig", "ref"}
)
_INITIALISM = re.compile(r"(?:[a-z]\.)+")
# Order numbers have five digits; a list rarely runs past 99.
_LIST_NUMBER = re.compile(r"\d{1,2}\.")
_CLOSING = re.compile(r"[\s.!?]+$")
_QUOTES = "\"'\u2018\u2019\u201c\u201d"
_OPENING = _QUOTES + "(["
_APOSTROPHES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'"})
# Matched on the compared form: lower case, one kind of apostrophe.
_COMMITMENT = re.compile(r"\b(?:will|i'll|we'll|going\s+to|shall)\b")
_NEGATION = re.compile(r"\b(?:not|no|never|nobody|cannot|unable|unfortunately|no\s+longer)\b|n't\b")
# A condition, a hypothesis or someone else's words: "If it is lost, we will ...", "Once
# the courier confirms, ...", "You asked whether we will ...", "My colleague said ...".
_CONDITION = re.compile(
    r"\b(?:if|unless|once|whether|maybe|perhaps|wish|suppose|supposing|provided|assume"
    r"|assuming|hypothetically|in\s+theory|in\s+case|asked|said|says|no\s+one|nobody)\b"
    r"|^should\b"
)
# "That" reports what someone else said ("I was told that", "it seems that") anywhere but
# at the start of a sentence: "That's a safety issue." is a plain statement.
_REPORTING_THAT = re.compile(r"(?<=\W)that\b")
# Money is checked against the refund limit only in these plain forms: "$95", "$95.50",
# "$1,250", "95 dollars", "USD 95", "US$ 95". A plain amount ends at a space, at ".", "!",
# "?", ";" or ":" followed by a space or the end, or at the end; it never follows or comes
# before a separator and a digit. A number running on ("$1 200", "$1'200", "$9OO", "1.200 dollars",
# "95 000 dollars") is not plain.
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{2})?"
_AMOUNT_END = r"(?![\s'\u2019,\-]\d)(?=\s|[.!?;:](?:\s|$)|$)"
_PLAIN_AMOUNT = re.compile(
    rf"(?<![\w$.,])(?:US\$|USD|\$)\s?(?P<prefixed>{_NUMBER}){_AMOUNT_END}"
    rf"|(?<![\w$.,])(?<!\d[\s'\u2019,\-])(?P<counted>{_NUMBER})\s+dollars?\b",
    re.IGNORECASE,
)
# Any other mention of money, once the plain amounts are taken out: a currency sign (any
# character of Unicode category Sc), a currency code or word, a word for an amount, a "k"
# after a number ("5k"), or digits split by a separator ("1 200", "1'200"). Its value
# cannot be checked, so the promise goes.
_OTHER_MONEY = re.compile(
    r"\d\s?k\b|\d[\s'\u2019,\-]\d"
    r"|\b(?:usd|eur|euros?|gbp|pounds?|quid|bucks|dollars?|cents?|chf|jpy|inr|rs|yen"
    r"|rupees?|hundreds?|thousands?|grand|millions?)\b",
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
        reason = _amount_reason(sentence)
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
        for sentence in _sentences(normal):
            if _compared(sentence) == quote:
                return sentence, normal
    return None


def _sentences(line: str) -> list[str]:
    """The sentences of a line, split only at real sentence ends."""
    sentences: list[str] = []
    start = 0
    for end in _SENTENCE_END.finditer(line):
        if _ends_sentence(line[start : end.end()].split()[-1]):
            sentences.append(line[start : end.end()].strip())
            start = end.end()
    sentences.append(line[start:].strip())
    return [sentence for sentence in sentences if sentence]


def _ends_sentence(token: str) -> bool:
    """Whether the last word of a stretch of text, with its punctuation, ends a sentence."""
    word = token.strip(_OPENING + "\u201d)]").casefold()
    if not word.endswith(".") or word.endswith(".."):
        return True
    if _INITIALISM.fullmatch(word) or _LIST_NUMBER.fullmatch(word):
        return False
    return word.rstrip(".") not in _ABBREVIATIONS


def _compared(text: str) -> str:
    return _CLOSING.sub("", normalise(text).translate(_APOSTROPHES).casefold())


def _plainly_commits(sentence: str) -> bool:
    """Whether the sentence is a plain statement that the store will do something: it
    starts with an upper-case letter, has four words or more, is not a question, commits,
    and has no negation, condition or "that" at all."""
    if sentence.endswith("?") or not sentence.lstrip(_OPENING)[:1].isupper():
        return False
    words = _compared(sentence)
    return (
        len(words.split()) >= MIN_WORDS
        and _COMMITMENT.search(words) is not None
        and _plain_statement(words)
        and re.search(r"\bthat\b", words) is None
    )


def _states_plainly(line: str) -> bool:
    """Whether every sentence of the agent line is free of negation, condition and
    reported speech, so a sentence break in the wrong place cannot leave "I cannot say
    whether order No." behind and keep the rest."""
    return all(_plain_statement(_compared(sentence)) for sentence in _sentences(line))


def _plain_statement(words: str) -> bool:
    return not (
        _NEGATION.search(words) or _CONDITION.search(words) or _REPORTING_THAT.search(words)
    )


def _amount_reason(text: str) -> str | None:
    """AMOUNT_OVER_LIMIT when `text` names a plain dollar amount above what the agent may
    refund on its own, UNCLEAR_AMOUNT when it names money in any other form; None otherwise.
    The policy enforces the limit on every refund anyway; this keeps a note from holding
    out a larger one."""
    for match in _PLAIN_AMOUNT.finditer(text):
        number = (match.group("prefixed") or match.group("counted")).replace(",", "")
        if Decimal(number) * 100 > AGENT_REFUND_LIMIT_CENTS:
            return AMOUNT_OVER_LIMIT
    rest = _PLAIN_AMOUNT.sub(" ", text)
    if _OTHER_MONEY.search(rest) or any(unicodedata.category(char) == "Sc" for char in rest):
        return UNCLEAR_AMOUNT
    return None
