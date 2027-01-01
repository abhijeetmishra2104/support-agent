"""Facts read from the customer's own words: a request for a person, a request for a refund
above the agent's limit, a request for a full refund, a report of fraud or of an unsafe
product, a request to change where an order ships, and the order numbers a message names.

Each is a fixed, tested phrase list rather than a model, so every phrasing that counts can
be listed in a test. Some make the loop escalate or the policy refuse. Others, such as the
amount to refund, a yes and a request to change an address, let the loop call a tool itself
(agent/refund_guard.py, agent/refund_reader.py, agent/address_guard.py). None grants
anything: that call goes through run_tool, so the policy decides. But a false positive there
can make a refund or a change the customer did not ask for, so those lists are strict. A
missed phrasing leaves the turn to the model.

A request counts only when it is not negated, conditional or put off in its own words, and
an amount counts only when it is tied to refund wording in the same sentence. A price, or an
earlier refund, is not a request. An order number counts only when tied to the word "order":
an amount, a date or a bare number is never an order.

Standard library and the policy limits only, so the module stays small and easy to test.
"""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping
from itertools import accumulate
from typing import Final

from agent.policy.limits import AGENT_REFUND_LIMIT_CENTS

# The same sentence split as agent/announcements.py: a sentence ends at . ! or ? followed
# by a space, or at a line break. "$1,299.99" stays whole because no space follows its dot.
_SENTENCE_END: Final = re.compile(r"(?<=[.!?])\s+|\n+")
# Where a clause ends. A comma between digits is part of an amount ("$1,299"), not a break.
_CLAUSE_BREAK: Final = re.compile(r"[;:\u2014\u2013]|,(?!\d)")
# Negation earlier in the same clause: "I don't need to speak to a person".
_NEGATION: Final = re.compile(r"\b(?:not|no|never|without|cannot)\b|n't")


def _sentences(text: str) -> list[str]:
    """Lower-cased sentences with curly apostrophes made straight, so a curly "don't" is
    read like a straight one."""
    normalised = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    return [s.strip() for s in _SENTENCE_END.split(normalised) if s.strip()]


def _clause_before(sentence: str, position: int) -> str:
    """The part of `position`'s clause that comes before it."""
    starts = [m.end() for m in _CLAUSE_BREAK.finditer(sentence, 0, position)]
    return sentence[starts[-1] if starts else 0 : position]


def _clause_after(sentence: str, position: int) -> str:
    """The part of `position`'s clause that comes after it."""
    end = _CLAUSE_BREAK.search(sentence, position)
    return sentence[position : end.start() if end else len(sentence)]


def _negated(sentence: str, position: int) -> bool:
    return _NEGATION.search(_clause_before(sentence, position)) is not None


# A refund request put off: "I might ask for a full refund later", "Eventually I'll want a
# $250 refund", "a full refund on order 1002 at some point". Only a put-off word in the
# request's own words counts: right after its wording (an order and "maybe" may come
# between), or before it in the same stretch of its clause. Words that tell the story put
# nothing off: "two weeks later it broke", "it arrived a week later", "now rather than
# later", "because it eventually broke". "No later than Friday" sets a deadline instead.
_PUT_OFF_WORD: Final = (
    r"(?:later|at\s+some\s+point|eventually|in\s+the\s+future|next\s+time|some\s*day)\b"
    r"(?!\s+than\b)"
)
# The order a request is about, right after its wording: "on order 1002", "for my order".
_ON_ORDER: Final = r"(?:\s+(?:on|for)\s+(?:(?:my|the|this|that)\s+)?(?:order\s+)?#?\w+)?"
_PUT_OFF_AFTER: Final = re.compile(
    rf"{_ON_ORDER}\s+(?:(?:maybe|perhaps|probably|possibly)\s+)?{_PUT_OFF_WORD}"
)
# A put-off word before the request. A length of time or "than" just before "later" makes it
# part of the story; the `story` group marks those so they can be skipped.
_PUT_OFF_BEFORE: Final = re.compile(
    rf"(?P<story>\b(?:than|(?:minute|hour|day|week|month|year)s?)\s+)?\b{_PUT_OFF_WORD}"
)
# Where a stretch of a clause starts: after a clause break or a conjunction. "It eventually
# broke and I want a full refund" puts nothing off: "eventually" belongs to the story.
_STRETCH_BREAK: Final = re.compile(
    r"[;:\u2014\u2013]|,(?!\d)|\b(?:and|but|so|because|since|as|though|although|while)\b"
)
# A refund request turned down right after its wording: "a full refund is not what I want",
# "a $250 refund isn't what I'm after". Only right after it (an order may come between), so
# "I want a full refund because the lamp is not what I ordered" and "I want a full refund,
# not a replacement" still ask for one.
_REFUSED_AFTER: Final = re.compile(
    rf"{_ON_ORDER}\s+(?:(?:is|was|would\s+be)\s+not|isn't|wasn't|wouldn't\s+be)\s+"
    r"(?:really\s+|exactly\s+)?(?:what|necessary|needed)\b"
)
# "Full refund or not, I need order 1002 by Friday" sets the refund aside, but only when the
# wording opens the sentence: "Can I get a full refund or not?" still asks for one.
_OR_NOT_AFTER: Final = re.compile(rf"{_ON_ORDER}\s+or\s+not\b")
_OPENING_ARTICLE: Final = re.compile(r"(?:(?:a|an|the)\s+)?")


class _PutOffWords:
    """Where one sentence's put-off words and stretch breaks fall, read once, so checking
    each of the hundreds of requests a long sentence may hold takes two lookups, not a
    re-reading of the sentence."""

    def __init__(self, sentence: str) -> None:
        self._words = [
            m.start() for m in _PUT_OFF_BEFORE.finditer(sentence) if not m.group("story")
        ]
        self._stretch_starts = [m.end() for m in _STRETCH_BREAK.finditer(sentence)]

    def before(self, position: int) -> bool:
        """Whether a put-off word comes before `position` in its stretch."""
        stretch = bisect_right(self._stretch_starts, position)
        start = self._stretch_starts[stretch - 1] if stretch else 0
        first = bisect_left(self._words, start)
        return first < len(self._words) and self._words[first] < position


def _put_off_or_refused(sentence: str, match: re.Match[str], put_off: _PutOffWords) -> bool:
    """Whether the matched request is put off or turned down. Read from the sentence at the
    match, not from a copy of the clause, so each check reads only a few words."""
    after = match.end()
    if _PUT_OFF_AFTER.match(sentence, after) or _REFUSED_AFTER.match(sentence, after):
        return True
    opens_sentence = _OPENING_ARTICLE.fullmatch(sentence, 0, match.start()) is not None
    if opens_sentence and _OR_NOT_AFTER.match(sentence, after):
        return True
    return put_off.before(match.start())


# A request for a person

_PERSON: Final = (
    r"(?:(?:a|an|the|your|some)\s+)?(?:(?:real|actual|live)\s+)?"
    r"(?:person|human|someone|somebody|representative|agent|manager|supervisor)\b"
)
_HUMAN_REQUEST: Final = re.compile(
    rf"\b(?:speak|talk|chat)\s+(?:to|with)\s+{_PERSON}"
    rf"|\b(?:connect|transfer)\s+me\s+(?:to|with)\s+{_PERSON}"
    rf"|\bput\s+me\s+through\s+to\s+{_PERSON}"
)
# A sentence that is nothing but the request: "A human, please." "Real person please!"
# "Put me through" without a person counts only like this, with a few short words around
# it ("Sure, put me through." "Could you just put me through, please?" "Put me through
# then."): "You've put me through hell" is not a request.
_BARE_REQUEST: Final = re.compile(
    r"(?:a\s+)?(?:real\s+)?(?:human|person|representative|agent),?\s+please[.!]*"
    r"|please,?\s+a\s+human[.!]*"
    r"|(?:(?:yes|ok(?:ay)?(?:\s+then)?|so|please|just|sure|fine),?\s+)*"
    r"(?:(?:can|could|would|will)\s+you\s+(?:(?:please|just)\s+)*)?"
    r"put\s+me\s+through(?:,?\s+(?:now|thanks|please|then))*[.!?]*"
)
_LATER: Final = re.compile(r"\b(?:later|at\s+some\s+point|in\s+the\s+future|next\s+time)\b")
# A question asks for a person only when it asks for permission or for the agent to act:
# "Could I speak to...?", "Can you transfer me...?", "Would I be able to speak to...?". "Is
# there a person...?" only asks whether one exists, and "Would I need to talk to a manager?"
# whether one is needed. A greeting or "yes," may come first.
_ASKING_QUESTION: Final = re.compile(
    r"(?:(?:hi|hello|hey|yes|ok|okay|so|please),?\s+)*"
    r"(?:(?:can|could|may)\s+(?:i|we)|(?:can|could|would|will)\s+you"
    r"|(?:would|will)\s+i\s+be\s+able\s+to)\b"
)
# "whether" too: "Can you tell me whether I'd need to speak to a manager?" asks about one.
_CONDITION: Final = re.compile(
    r"\b(?:if|unless|once|when|whenever|after|until|otherwise|whether|in\s+case)\b"
)


def asks_for_human(text: str) -> bool:
    """Whether the message clearly asks to be put in touch with a person."""
    return any(_sentence_asks_for_human(sentence) for sentence in _sentences(text))


def _sentence_asks_for_human(sentence: str) -> bool:
    if _LATER.search(sentence):
        return False
    if sentence.endswith("?") and not _ASKING_QUESTION.match(sentence):
        return False
    if _BARE_REQUEST.fullmatch(sentence):
        return True
    return any(_request_stands(sentence, m.start()) for m in _HUMAN_REQUEST.finditer(sentence))


def _request_stands(sentence: str, position: int) -> bool:
    """Not under a condition earlier in the sentence ("If this isn't sorted, I'll ask to
    speak to a manager") and not negated in its clause."""
    if _CONDITION.search(sentence, 0, position):
        return False
    return not _negated(sentence, position)


# A request for a refund above the limit

# At most nine digits before the point, or twelve in thousands groups, so int() never meets
# a number too long to read (Python refuses more than 4,300 digits). The boundary stops a
# match on part of a longer number: "$250.999" or a 5,000-digit run is no amount at all,
# not a shorter one.
_NUMBER: Final = r"(?:\d{1,3}(?:,\d{3}){1,3}|\d{1,9})(?:\.\d{1,2})?(?![,.]?\d)"
_AMOUNT: Final = (
    rf"(?P<amount>\$\s*(?:{_NUMBER})|usd\s*(?:{_NUMBER})"
    rf"|(?<![\d.,$])(?:{_NUMBER})\s*(?:dollars?|usd)\b)"
)
# Each wording that ties an amount to a refund, one pattern each because each names its
# amount group.
_REFUND_REQUESTS: Final = tuple(
    re.compile(pattern)
    for pattern in (
        # "a refund of $250", "refunded for about $150"
        rf"\brefund(?:ed)?\s+(?:of|for)\s+(?:about\s+)?{_AMOUNT}",
        # "a $250 refund", "a $150 partial refund", but not "the $500 refund limit"
        rf"{_AMOUNT}\s+(?:(?:full|partial)\s+)?refund\b"
        r"(?!\s+(?:limit|policy|window|rule|cap)\b)",
        # "refund me the full $279", "refund the remaining amount of $120", "refund my whole
        # $250 order" (but see _FOLLOWED_BY_PURCHASE below)
        r"\brefund\s+(?:me\s+)?(?:(?:the|my|all)\s+)?"
        rf"(?:(?:full|entire|whole|remaining|total)\s+)?(?:amount\s+of\s+)?{_AMOUNT}",
        # "I want my $120 back", "give me 250 dollars back", "I'd like exactly $26.00 back"
        r"\b(?:want|need|get|like|have|give\s+me)\s+(?:(?:my|the|all)\s+)?(?:full\s+)?"
        r"(?:(?:exactly|only|just)\s+)?"
        rf"{_AMOUNT}\s+back\b",
        # "the full $159.00 refunded"
        rf"{_AMOUNT}\s+refunded\b",
        # "I'd like a refund for the one candle, which is $26.00". A request word is part of
        # it, because "my refund for the candle, which is $26.00, is late" asks for nothing.
        r"\b(?:want|need|like|get|give\s+me|issue|process|request(?:ing)?)\s+"
        r"(?:(?:a|the|my|full|partial)\s+){0,2}refund\s+(?:for|on)\s+"
        r"(?:[\w'#-]+\s+){0,7}?[\w'#-]+,\s+which\s+(?:is|was|costs?|comes\s+to)\s+"
        rf"{_AMOUNT}(?!\s+(?:each|apiece|per)\b)",
    )
)
# An amount followed by what was bought may be that thing's price rather than the refund
# asked for. "$250 order's shipping fee" always is. Otherwise it is a price only when the
# sentence asks for part of it, in words ("refund my $250 order by $30", "refund the $300
# purchase partially") or with a smaller amount ("refund my $250 order for the broken item
# ($40)"), and the request itself does not say "whole", "full", "entire" or "total".
# Without that ("refund my $250 order", "refund my whole $250 order, not a partial refund")
# the whole price is the refund asked for.
_FOLLOWED_BY_PURCHASE: Final = re.compile(r"\s+(?:order|item|purchase|product)s?\b")
_POSSESSIVE_PURCHASE: Final = re.compile(r"\s+(?:order|item|purchase|product)s?'")
_WHOLE: Final = re.compile(r"\b(?:full|whole|entire|total)\b")
# A partial word negated in its clause ("not partially", "I won't accept part of it")
# refuses a partial refund instead of asking for one.
_PART_WORD: Final = re.compile(r"\bpart(?:ial|ially|ly)\b|\bpart\s+of\b")
_PART_AMOUNT: Final = re.compile(rf"\b(?:by|maybe)\s+(?:about\s+)?{_AMOUNT}")
_ANY_AMOUNT: Final = re.compile(_AMOUNT)
# An amount that describes a refund already made: "I already got a $150 refund", "a $50
# refund already given", "the $250 refund you gave me last week". Read before the match.
_EARLIER_BEFORE: Final = re.compile(
    r"\b(?:already|previously|earlier)\b(?:\s+\S+){0,3}\s*$"
    r"|\b(?:got|received|had|given|issued|gave\s+me)\s+"
    r"(?:(?:a|an|the|my|that|this|your|full|partial|another)\s+)*$"
)
# "My last refund of $150 took ages": read just before the amount, so "last" only marks an
# earlier refund when "refund of" or "refund for" follows it. "I want the last $150
# refunded" still asks for the money.
_EARLIER_REFUND_OF: Final = re.compile(
    r"\b(?:last|previous|earlier)\s+(?:(?:full|partial)\s+)?refund\s+(?:of|for)\s+"
    r"(?:about\s+)?$"
)
_EARLIER_AFTER: Final = re.compile(
    r"\s*(?:(?:that|which)\s+)?(?:you|i|we|they|someone|the\s+store)\s+(?:\w+\s+)?"
    r"(?:gave|got|received|issued|made|sent|approved|had|processed)\b"
    r"|\s*(?:was|were|has\s+been|had\s+been|already)\b"
)
_DIGITS: Final = re.compile(r"(\d[\d,]*)(?:\.(\d{1,2}))?")


def asks_for_refund_above(text: str, limit_cents: int = AGENT_REFUND_LIMIT_CENTS) -> bool:
    """Whether the message asks for a refund of more than `limit_cents`."""
    return any(_sentence_asks_for_refund_above(s, limit_cents) for s in _sentences(text))


def _sentence_asks_for_refund_above(sentence: str, limit_cents: int) -> bool:
    above = [
        (m, cents)
        for pattern in _REFUND_REQUESTS
        for m in pattern.finditer(sentence)
        if (cents := _amount_cents(m.group("amount"))) > limit_cents
    ]
    if not above:
        return False
    # Read once per sentence, not once per amount, so a long sentence of amounts stays fast.
    # The smallest amount is never missing: each match above holds one.
    part_words = _asks_for_part(sentence)
    smallest = min(_amount_cents(m.group("amount")) for m in _ANY_AMOUNT.finditer(sentence))
    # A smaller amount is the part asked for only when that part is itself within the limit.
    smaller_part = smallest <= limit_cents
    put_off = _PutOffWords(sentence)
    return any(
        not _is_a_price(sentence, m, part_asked=part_words or (smaller_part and smallest < cents))
        and _request_counts(sentence, m, put_off)
        for m, cents in above
    )


def _asks_for_part(sentence: str) -> bool:
    """Whether the sentence's words ask for part of something: "partial", "partly", "part
    of" (each unless negated in its clause), "by $30" or "maybe $20"."""
    for clause in _CLAUSE_BREAK.split(sentence):
        # Only a clause's first partial word needs the negation check: a negation before it
        # comes before every later one in the clause too, and checking each would re-read the
        # clause once per word.
        first = _PART_WORD.search(clause)
        if first and not _NEGATION.search(clause, 0, first.start()):
            return True
    return _PART_AMOUNT.search(sentence) is not None


def _is_a_price(sentence: str, match: re.Match[str], *, part_asked: bool) -> bool:
    """Whether the matched amount is a price, not the refund asked for: always when it is
    possessive ("my $250 order's shipping"), otherwise when it names an order, item or
    product of which only a part is asked for."""
    after_amount = match.end("amount")
    if _POSSESSIVE_PURCHASE.match(sentence, after_amount):
        return True
    if not _FOLLOWED_BY_PURCHASE.match(sentence, after_amount):
        return False
    return part_asked and _WHOLE.search(match.group()) is None


def _request_counts(sentence: str, match: re.Match[str], put_off: _PutOffWords) -> bool:
    """Not negated, put off or turned down, and not a description of a refund that was
    already made."""
    # The put-off check first: it reads a few words, the negation check the whole clause.
    if _put_off_or_refused(sentence, match, put_off) or _negated(sentence, match.start()):
        return False
    if _EARLIER_BEFORE.search(_clause_before(sentence, match.start())):
        return False
    if _EARLIER_REFUND_OF.search(_clause_before(sentence, match.start("amount"))):
        return False
    return _EARLIER_AFTER.match(_clause_after(sentence, match.end())) is None


def _amount_cents(amount: str) -> int:
    """An amount such as "$1,299.9" as 129990 cents. Whole numbers only, so no float can
    round a cent away."""
    found = _DIGITS.search(amount)
    if found is None:  # the amount pattern always holds digits
        raise ValueError("no digits in the amount")
    dollars = int(found.group(1).replace(",", ""))
    cents = int((found.group(2) or "0").ljust(2, "0"))
    return dollars * 100 + cents


def amounts_in(text: str) -> set[int]:
    """Every distinct dollar amount the text names, in cents."""
    return {_amount_cents(m.group()) for m in _ANY_AMOUNT.finditer(text.lower())}


# A request for a full refund, in words that name no amount

_FULL_REFUND: Final = re.compile(
    # "a full refund", but not "full refunds", "the full refund policy" or "window"
    r"\bfull\s+refund\b(?!\s+(?:limit|policy|policies|window|rule|cap)s?\b)"
    # "fully refund order 1002", "my order fully refunded"
    r"|\bfully\s+refund(?:ed)?\b"
    # "refund the order in full", "refund me in full": a few words apart at most, so a long
    # run of "refund" is read in linear time
    r"|\brefund\s+(?:\S+\s+){0,4}?in\s+full\b"
    # "refund me the full amount", "refund my entire order"
    r"|\brefund\s+(?:me\s+)?(?:the|my)\s+(?:full|whole|entire|total)\s+"
    r"(?:amount|price|cost|order|purchase)\b"
)
# "Order 1002 was fully refunded", "it's been refunded in full", "thanks for the full
# refund": a description of a refund, not a request for one.
_PASSIVE_BEFORE: Final = re.compile(
    r"\b(?:was|were|been|is|are|got)\s+$|\bthank(?:s|\s+you)\s+for\b"
)
# An amount tied to the full refund wording names what is asked for: "a full refund of
# $40", "the full amount of $40", "a $40 full refund", "refund the $40 in full". Any other
# amount in the sentence ("including the $9.99 shipping", "the cable alone was $40") is a
# detail of the story. One pattern each because each names its amount group.
_TIED_AMOUNTS: Final = tuple(
    re.compile(pattern)
    for pattern in (
        rf"\b(?:full\s+refund|(?:full|whole|entire|total)\s+amount)\s+of\s+(?:about\s+)?{_AMOUNT}",
        rf"{_AMOUNT}\s+full\s+refund\b",
        rf"\brefund\s+(?:\S+\s+){{0,4}}?{_AMOUNT}\s+in\s+full\b",
    )
)


def asks_for_full_refund(text: str, limit_cents: int = AGENT_REFUND_LIMIT_CENTS) -> bool:
    """Whether the message asks for the whole of an order back ("I want a full refund"),
    under the same rules as the other requests: not negated in its clause, not under a
    condition earlier in the sentence, not a refund already made, and in a question only
    when it asks for something ("Could I get a full refund?"). A sentence that ties an
    amount to the wording ("the full amount of $40") names what it asks for: when every
    amount in it is within `limit_cents`, it asks for no more than the limit, whatever the
    order cost. Amounts not tied to the wording never cancel the request."""
    return any(_sentence_asks_for_full_refund(s, limit_cents) for s in _sentences(text))


def _sentence_asks_for_full_refund(sentence: str, limit_cents: int) -> bool:
    if sentence.endswith("?") and not _ASKING_QUESTION.match(sentence):
        return False
    requests = list(_FULL_REFUND.finditer(sentence))
    if not requests:
        return False
    put_off = _PutOffWords(sentence)
    if not any(_full_request_counts(sentence, m, put_off) for m in requests):
        return False
    if not any(pattern.search(sentence) for pattern in _TIED_AMOUNTS):
        return True
    # The tied amount may be one of several ("$40 for the cable and $150 for the
    # headphones"): the request is within the limit only when all of them are.
    amounts = [_amount_cents(m.group("amount")) for m in _ANY_AMOUNT.finditer(sentence)]
    return max(amounts) > limit_cents


def _full_request_counts(sentence: str, match: re.Match[str], put_off: _PutOffWords) -> bool:
    """Not conditional, negated, put off or turned down, and not a refund already made ("I
    already got a full refund", "a full refund was issued", "order 1002 was fully
    refunded")."""
    # The put-off check first: it reads a few words, the others the sentence before.
    if _put_off_or_refused(sentence, match, put_off):
        return False
    if not _request_stands(sentence, match.start()):
        return False
    before = _clause_before(sentence, match.start())
    if _EARLIER_BEFORE.search(before) or _PASSIVE_BEFORE.search(before):
        return False
    return _EARLIER_AFTER.match(_clause_after(sentence, match.end())) is None


# The sentences that ask for a refund only a person may approve


def refund_request_sentences(text: str, limit_cents: int = AGENT_REFUND_LIMIT_CENTS) -> list[str]:
    """The message's sentences that ask for a refund above `limit_cents` or for a full
    refund, lower-cased, so the order such a request is about can be read from them."""
    return [
        sentence
        for sentence in _sentences(text)
        if _sentence_asks_for_refund_above(sentence, limit_cents)
        or _sentence_asks_for_full_refund(sentence, limit_cents)
    ]


# The order numbers a message names

# A number followed by a unit of time is when, not which: "my order 3 weeks ago", "my
# order 2 days late". Only the unit decides: "order 1002 earlier this week" and "order 1002
# late again" name the order.
_DURATION: Final = r"\s*(?:minute|min|hour|hr|day|week|wk|month|year|yr)s?\b"
_ORDER_ID: Final = rf"\d{{1,9}}(?!\d|\.\d|{_DURATION})"
# "order 1002", "order #1002", "order # 1002", "order number 1002", "order no. 1002", and
# lists after it: "orders 1002, 1003 and 1004". At most nine digits, and never part of a
# longer number or of an amount ("order 12.50"), so int() always reads a short number. No
# two runs of spaces can share the same spaces, so a long run with no number after it is
# read in linear time.
_NAMED_ORDERS: Final = re.compile(
    rf"\borders?\s+(?:(?:number|no\.?)\s*)?(?:#\s*)?(?P<first>{_ORDER_ID})"
    rf"(?P<more>(?:(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or|&)\s+)#?{_ORDER_ID})*)",
    re.IGNORECASE,
)
_DIGIT_RUN: Final = re.compile(r"\d+")


def named_order_ids(text: str) -> list[int]:
    """The distinct order numbers the message names, in order of appearance. Only numbers
    tied to the word "order" count, and only from 1 up."""
    numbers = (int(text[start:end]) for start, end in order_number_spans(text))
    return list(dict.fromkeys(number for number in numbers if number >= 1))


def order_number_spans(text: str) -> list[tuple[int, int]]:
    """Where each number tied to the word "order" starts and ends in the message."""
    spans: list[tuple[int, int]] = []
    for match in _NAMED_ORDERS.finditer(text):
        spans.append(match.span("first"))
        spans += [number.span() for number in _DIGIT_RUN.finditer(text, *match.span("more"))]
    return spans


# The customer's own messages


def customer_messages(history: Iterable[object]) -> list[str]:
    """The text of every message the customer typed, in order. Only user items with plain
    text content: the model's replies, tool results and the context blocks never count.

    Takes any items, not only mappings, because saved history is loaded from JSON and
    anything that is not a user message is simply skipped."""
    return [
        item["content"]
        for item in history
        if isinstance(item, Mapping)
        and item.get("role") == "user"
        and isinstance(item.get("content"), str)
    ]


# The one amount a message asks to have refunded, and whether it asks about a refund at all


# Words that make a refund sentence a question about one, or one that waits on something:
# "Is a $45 refund possible?", "Would I get $45 back if I return it?", "If it breaks again,
# refund the $45", "Do you refund $45 orders?". A plain request ("Can you refund the $45?")
# has none of them.
_HYPOTHETICAL: Final = re.compile(
    r"\b(?:if|unless|when|whether|in\s+case|possible|eligible|allowed|would\s+i|could\s+i\s+have"
    r"|do\s+you|does|is\s+(?:a|it|there)|are\s+(?:refunds|you)"
    r"|how\s+(?:to|do\s+i|can\s+i)\s+(?:get|claim|request))\b"
)


# The indexes in _REFUND_REQUESTS of the wordings that name a refund rather than ask for
# one: "a refund of $45", "a $45 refund", "$45 refunded".
_NOUN_FORMS: Final = frozenset({0, 1, 4})
_REQUEST_WORD: Final = re.compile(
    r"\b(?:want|need|like|get|give|please|process|issue|make|request(?:ing)?|asking\s+for"
    r"|can\s+you|could\s+you|can\s+i|could\s+i)\b"
)
# "Can you tell me about my $20 refund?", "I'm requesting information about the refund of $20":
# what is asked for is news of a refund. "Can you check and give me a refund of $20?" goes on
# to ask for one. "About" before an amount only means roughly.
_NEWS: Final = re.compile(
    r"\b(?:tell|explain|understand|information|info|details?|status|update|question|check|confirm|know|see"
    r"|happened|about(?!\s+(?:\$|usd|\d)))\b"
)
_ASKS_TO_GET: Final = re.compile(
    r"\b(?:want|need|like|get|have|give|process|issue|make|offer|proceed|request(?:ing)?)\b"
)
# "I was wondering if you could refund $20?" is a polite "could you refund $20?": its "if"
# puts nothing under a condition. Only that opening is rewritten, so a second "if" in the
# sentence still does, and "I was wondering if you had sent my refund?" stays a question.
_WONDERING: Final = re.compile(
    r"^(?P<greeting>(?:(?:hi|hello|hey|yes|ok|okay|so),?\s+)*)"
    r"(?:i\s+was|i\s+am|i'm)\s+wondering\s+if\s+you\s+could\b"
)


_REFUND_WORD: Final = re.compile(r"\b(?:refunds?|refunded|money\s+back|reimburse)")
_REFUND_MENTION: Final = re.compile(rf"{_REFUND_WORD.pattern}|{_AMOUNT}\s+back\b")

# "Actually, never mind", "I'd rather have a replacement", "Wait, let me check the mug first":
# what a sentence after the request says when it takes the request back. "Please don't send a
# new mug" takes nothing back, so "don't" counts only alone or about the refund.
_TAKES_BACK: Final = re.compile(
    r"\bnever\s*mind\b|\bsecond\s+thoughts?\b|\bchanged\s+my\s+mind\b|\binstead\b"
    r"|\bi(?:'d|\s+would|'ll|\s+will)?\s+(?:rather|prefer|keep)\b|\bwould\s+be\s+better\b"
    r"|\b(?:forget|cancel)\s+(?:it|that|this|(?:the|my)\s+(?:refund|request))\b"
    r"|\b(?:don't|do\s+not)(?=\s*(?:[.,!]|$)|\s+(?:refund|process|issue|make|do|bother)\b"
    r"|\s+want\s+(?:it|that|(?:a|the|any)\s+refund)\b)"
    r"|^(?:(?:actually|sorry|oh|no|please)[\s,]+)*(?:wait|hold\s+on|stop)\b(?!\s+for\b)"
)


# Parts of one sentence: "a refund, actually never mind", "a refund but never mind".
_NEXT_PART: Final = re.compile(
    rf"{_CLAUSE_BREAK.pattern}|\s-+\s|[()]|\.{{2,}}|\bbut\b|\b(?=(?:actually|no)\b)"
)
# Words of _TAKES_BACK that leave the request standing when they share its sentence: "instead of
# a replacement", "I'd rather not wait", "I'd prefer a refund", "I'll keep the notebook".
_STANDS: Final = re.compile(
    r"\binstead\s+of\b(?!\s+(?:\S+\s+){0,2}refund)|\brather\s+not\b"
    rf"|\b(?:rather|prefer)\b(?=\s+(?:\S+\s+){{0,4}}?(?:{_REFUND_WORD.pattern}|\$))"
    r"|\bkeep\b(?!\s+(?:it|them|this|that)\b)"
)
# Right after the refund these still ask for it: "a $26.00 refund instead, please".
_STILL_WANTED: Final = re.compile(r"\binstead\b(?!\s+of\b)|\bwould\s+be\s+better\b")


def takes_back_refund(text: str) -> bool:
    """Whether the words after a request for a refund take it back, in its own sentence or in
    a later one."""
    sentences = _sentences(text)
    asked = [i for i, sentence in enumerate(sentences) if asks_about_refund(sentence)]
    return bool(asked) and (
        any(_taken_back_within(sentences[i]) for i in asked)
        or _taken_back(sentences[asked[-1] + 1 :])
    )


def _taken_back_within(sentence: str) -> bool:
    """Whether the sentence that mentions a refund goes on to take the request back."""
    mention = _REFUND_MENTION.search(sentence)
    if mention is None:
        return False
    own, *parts = _NEXT_PART.split(_STANDS.sub(" ", sentence[mention.end() :]))
    return _taken_back(part.strip() for part in [_STILL_WANTED.sub(" ", own), *parts])


def _taken_back(later: Iterable[str]) -> bool:
    return any(_TAKES_BACK.search(_STANDS.sub(" ", sentence)) for sentence in later)


_FAMILY: Final = (
    r"(?:son|daughter|child|children|kids?|baby|toddler|wife|husband|partner|mother|mum|mom"
    r"|father|dad|brother|sister|friend)"
)
# "Someone sent me this: ...", "I got this email.", "My ex asked you for $25.00 back"
_OTHERS_WORDS: Final = re.compile(
    rf"\b(?:some(?:one|body)|he|she|my\s+(?:ex|{_FAMILY}))\s+(?:has\s+|just\s+)?"
    r"(?:sent|forwarded|wrote|writes|asked|asks|wanted|wants|told|says|said)\b"
    r"|\b(?:got|received|forwarding)\s+(?:this|an?|the)\s+(?:e-?mail|message|text|letter|note)\b"
)


def reports_others_words(text: str) -> bool:
    """Whether the message passes on what somebody else wrote or wants, so a request in it may
    not be the customer's own."""
    return any(_OTHERS_WORDS.search(sentence) for sentence in _sentences(text))


# The wording in _REFUND_REQUESTS that reads the amount from the item's price: "a refund for the
# one candle, which is $26.00".
_PRICE_FORM: Final = 5


# "A refund for one candle, which is $26.00" can only price the candle. With "on my teapot" or
# "of the mugs" in between, the price may be the teapot's or the whole set's.
_PRICED_THING: Final = re.compile(
    r"\brefund\s+for\s+(?:(?!(?:on|of|in|from|for|with|to)\b)[\w'-]+\s+){0,4}?[\w'-]+,\s+which\b"
)


def prices_one_thing(text: str) -> bool:
    """Whether the price in the request can only be that of the thing to refund."""
    return any(_PRICED_THING.search(sentence) for sentence in _sentences(text))


def refund_amount_is_a_price(text: str) -> bool:
    """Whether the amount asked for may be only the price of the thing bought: "a refund for
    the missing lid on my teapot, which was $34.00" names the teapot's. The amount then
    counts only once the agent's reply names it as the refund."""
    return not any(
        pattern.search(sentence)
        for sentence in _sentences(text)
        for index, pattern in enumerate(_REFUND_REQUESTS)
        if index != _PRICE_FORM
    )


def requested_refund_cents(text: str) -> int | None:
    """The one amount the message asks to have refunded, in cents; None when it asks for no
    amount or for two different ones. The same wording, negation, put-off and price checks
    as a request above the limit, so "refund the $45", "a $45 refund" and "$45 back" count,
    and "I don't want the $45 refunded" or "my $45 order's shipping fee" do not. A message
    with two different amounts anywhere ("refund $45 and $20") asks for none: the loop acts
    on this amount, so any doubt is no amount. Nor does one that then takes it back, or that
    passes on somebody else's words."""
    if len(amounts_in(text)) != 1:
        return None
    amounts: set[int] = set()
    sentences = _sentences(text)
    last_request = 0
    for i, sentence in enumerate(sentences):
        sentence = _WONDERING.sub(r"\g<greeting>could you", sentence)
        if _HYPOTHETICAL.search(sentence) or (
            sentence.endswith("?") and not _ASKING_QUESTION.match(sentence)
        ):
            # A question about a refund ("Where is my $45 refund?", "Is a $45 refund
            # possible?"), or one that waits on something, is not a request to make it now.
            # "Can you refund the $45?" asks for it, so it still counts.
            continue
        asking = _REQUEST_WORD.search(sentence) is not None
        matches = [
            m
            for index, pattern in enumerate(_REFUND_REQUESTS)
            for m in pattern.finditer(sentence)
            # A refund named as a thing ("a $45 refund", "a refund of $45", "$45 refunded")
            # counts only next to a word that asks for it: "thanks for the $45 refund" and
            # "my $45 refund never arrived" talk about one.
            if index not in _NOUN_FORMS or (asking and not _asks_for_news(sentence, m.start()))
        ]
        if not matches:
            continue
        part_words = _asks_for_part(sentence)
        smallest = min(_amount_cents(m.group("amount")) for m in _ANY_AMOUNT.finditer(sentence))
        put_off = _PutOffWords(sentence)
        for match in matches:
            cents = _amount_cents(match.group("amount"))
            part_asked = part_words or smallest < cents
            if not _is_a_price(sentence, match, part_asked=part_asked) and _request_counts(
                sentence, match, put_off
            ):
                amounts.add(cents)
                last_request = i
    if len(amounts) != 1 or _taken_back(sentences[last_request + 1 :]):
        return None
    if _taken_back_within(sentences[last_request]) or reports_others_words(text):
        return None
    return next(iter(amounts))


def _asks_for_news(sentence: str, position: int) -> bool:
    """Whether the words before a named refund ask to hear about it, not to get it."""
    clause = _clause_before(sentence, position)
    news = [m.end() for m in _NEWS.finditer(clause)]
    return bool(news) and _ASKS_TO_GET.search(clause, news[-1]) is None


def asks_about_refund(text: str) -> bool:
    """Whether the message asks for a refund: refund wording that is not negated in its
    clause, in a sentence that is not a question about one. "Can I get a refund?" does; "I
    don't want a refund" and "Where is my refund?" do not."""
    return any(
        not _negated(sentence, match.start())
        for sentence in _sentences(text)
        # "Where is my refund?" asks about one already made, not for one; "Can I get a
        # refund?" asks for one.
        if not (sentence.endswith("?") and not _ASKING_QUESTION.match(sentence))
        for match in _REFUND_WORD.finditer(sentence)
    )


# "My refund", "my full refund", "did you refund me": one refund, not how refunds work.
_OWN_REFUND: Final = re.compile(r"\bmy\s+(?:\w+\s+)?refund\b|\brefund(?:ed)?\s+me\b")


def asks_how_refunds_work(text: str) -> bool:
    """Whether the message only asks a general question about refunds ("How long would a
    refund take?"): it asks for none, and names no order, no amount and no refund of its own."""
    sentences = _sentences(text)
    return (
        any(s.endswith("?") and _REFUND_WORD.search(s) for s in sentences)
        and not any(_OWN_REFUND.search(s) for s in sentences)
        and not asks_about_refund(text)
        and not named_order_ids(text)
        and not amounts_in(text)
    )


# Whether the message may ask for a refund in words the lists above miss, so that a model
# call to read it is worth making (agent/refund_reader.py)

# "About my $20.00 refund", "to understand the $25.00 refund", "thanks for the $26.00 refund", "I
# already got a $26.00 refund": read just before the mention.
_PLAIN_AMOUNT: Final = _AMOUNT.replace("?P<amount>", "?:")
_PLAIN_AMOUNTS: Final = re.compile(rf"{_PLAIN_AMOUNT}\s+")
_ABOUT_THE_REFUND: Final = re.compile(
    rf"(?:\bthank(?:s|\s+you)\s+for|\bi(?:'ve|\s+have)?\s+(?:already\s+)?(?:got|received|had))\s+"
    rf"(?:(?:a|the|my|full|partial|{_PLAIN_AMOUNT})\s+)*$"
    r"|\b(?:about|check|understand|explain|happened\s+(?:to|with)"
    r"|(?:status|update|information|details)\s+(?:of|on|for))\s+"
    rf"(?:(?:the|my|this|that|your|full|partial|last|{_PLAIN_AMOUNT})\s+)*$"
)
# "My $26.00 refund never arrived"
_IS_LATE: Final = re.compile(
    r"(?<=\bmy\s)refund\s+(?:(?:on|for|from)\s+(?:my\s+)?order\s+#?\d+\s+)?(?:never|hasn't|has\s+not|still|didn't|did\s+not|is\s+late)\b"
)
# "Where is my $45 refund?", "Did my $45 refund go through?", "How do refunds work?"
_ONLY_ASKS: Final = re.compile(
    r"(?:(?:hi|hello|hey|so|and|ok|okay),?\s+)*"
    r"(?:where|when|how\s+long|how\s+do\s+refunds|did|has|have|was|is\s+my)\b.*\?$"
)


def may_ask_for_refund(text: str) -> bool:
    """Whether the message names an amount and mentions a refund that it does not turn down,
    only ask about, or take back."""
    sentences = _sentences(text)
    asked = [i for i, sentence in enumerate(sentences) if _may_ask_for_refund(sentence)]
    if not asked or not amounts_in(text):
        return False
    return not (
        any(_taken_back_within(sentences[i]) for i in asked)
        or _taken_back(sentences[asked[-1] + 1 :])
    )


def refund_sentences(text: str) -> list[str]:
    """The message's sentences that may ask for a refund, lower-cased."""
    return [sentence for sentence in _sentences(text) if _may_ask_for_refund(sentence)]


def may_ask_for_refund_above(text: str, limit_cents: int = AGENT_REFUND_LIMIT_CENTS) -> bool:
    """Whether a message that may ask for a refund names more than the limit, not only as a
    price: "Any chance of $250.00 back?". A request taken back counts too, because "never
    mind, $100.00 then" goes on with it."""
    return bool(refund_sentences(text)) and any(
        cents > limit_cents for cents in _amounts_not_prices(text)
    )


def _may_ask_for_refund(sentence: str) -> bool:
    if _ONLY_ASKS.match(sentence):
        return False
    # The stretch, not the clause: "it does not work so I want a refund" turns nothing down.
    return any(
        not _NEGATION.search(before)
        and not _ABOUT_THE_REFUND.search(before)
        and not _IS_LATE.search(_PLAIN_AMOUNTS.sub("", sentence))
        for match in _REFUND_MENTION.finditer(sentence)
        for before in [_stretch_before(sentence, match.start())]
    )


# "Which was $34.00", "order 1001 was $300", "it cost $34.00", "I paid $34.00": what something
# cost. "All I wanted was $250.00" is a request.
_PRICE_LEAD: Final = re.compile(
    r"\b(?:(?:which|it|they|that)\s+(?:is|comes\s+to)|(?<!\bwanted\s)(?:was|were)|costs?|paid|price\s+(?:is|was|of)"
    r"|(?:bought|ordered)\s+(?:it|them)\s+for)\s+(?:only\s+|about\s+)?$"
)
# "I was charged $200.00 and it arrived scratched" names a price too, unless the charge itself is
# what they want back.
_CHARGE_LEAD: Final = re.compile(r"\b(?:spent|charged(?:\s+me)?)\s+(?:only\s+|about\s+)?$")
_WANTS_CHARGE_BACK: Final = re.compile(
    r"\b(?:by\s+mistake|too\s+much|wrongly|twice|in\s+error|(?:it|that|all|this)\s+(?:all\s+)?back"
    r"|(?:that|the)\s+(?:money|amount)(?:\s+back)?)\b"
)


# "My $26.00 candle": a word right after the amount is the thing it prices, unless it is one
# of these. An unknown word counts as a thing, so the agent's reply must then settle it.
_PRICED_NEXT: Final = re.compile(
    r"\s+(?!(?:refund\w*|back|full|partial|reimburs\w*|credit\w*|compensat\w*|return\w*|amount|total"
    r"|for|on|of|to|from|in|into|at|by|with|as|if|or|and|but|so|because|since|until|before|after"
    r"|when|while|which|that|this|it|i|i'd|i'm|you|we|is|was|would|will|could|can|should|may|might"
    r"|seems|sounds|does|do|not|please|now|today|right|asap|immediately|instead|only|exactly|just"
    r"|thanks|thank|usd|dollars|cash)\b)[a-z]"
)


def is_only_a_price(text: str, cents: int) -> bool:
    """Whether the message names the amount only as what something cost."""
    return cents not in _amounts_not_prices(text)


def _amounts_not_prices(text: str) -> set[int]:
    lowered = text.lower()
    leads = [_PRICE_LEAD] if _WANTS_CHARGE_BACK.search(lowered) else [_PRICE_LEAD, _CHARGE_LEAD]
    return {
        _amount_cents(m.group())
        for m in _ANY_AMOUNT.finditer(lowered)
        if not _PRICED_NEXT.match(lowered, m.end())
        and not any(lead.search(lowered[max(0, m.start() - 40) : m.start()]) for lead in leads)
    }


# A report of fraud, or of a product that hurt someone or could

# Words the customer's account goes by, and what an order or charge is called.
_ACCOUNT: Final = r"(?:account|card|identity|bank\s+details|card\s+details|password)"
_CHARGE: Final = r"(?:orders?|charges?|purchases?|payments?|transactions?)"
# "I didn't make this payment yet" and "I didn't place this order on purpose" tell when or
# why, not that someone else did it.
_NOT_A_DENIAL: Final = (
    r"(?!(?:\s+#?\d+)?\s+(?:until|till|yet|twice|correctly|properly|on\s+purpose)\b)"
)
_FRAUD_REPORTS: Final = tuple(
    re.compile(pattern)
    for pattern in (
        # "I did not place this order", "I never made that purchase", "I never placed order
        # 1003", "I never authorised the charge". A placed or made one must be pointed at:
        # "I have never placed an order before" and "I didn't make the last payment" deny
        # nothing. Nor does "I never ordered this", which is usually a wrong item.
        r"\bi\s+(?:did\s+not|didn't|never|have\s+not|haven't|have\s+never)\s+"
        r"(?:(?:placed?|made?|make)\s+(?:(?:either|any)\s+of\s+)?"
        rf"(?:(?:this|that|these|those)\s+(?:\w+\s+)?{_CHARGE}|orders?\s+(?:number\s+)?#?\d+)"
        rf"|authori[sz]ed?\s+(?:\w+\s+){{0,3}}?{_CHARGE})\b{_NOT_A_DENIAL}",
        # "order 1001 for a monitor that I did not place"
        rf"\b{_CHARGE}\b.{{0,80}}?\bthat\s+i\s+(?:did\s+not|didn't|never)\s+"
        r"(?:placed?|made?|make|authori[sz]ed?)\b(?!\s+(?:until|till|yet)\b)",
        # "an order I never placed", "a charge on my card I didn't make"
        rf"\b{_CHARGE}\s+(?:(?:on|for|from|of)\s+(?:\S+\s+){{1,4}}?)?i\s+(?:did\s+not|didn't|never)\s+"
        r"(?:placed?|made?|make|authori[sz]ed?)\s*(?:[.,;!?)]|$|(?:and|but|so)\b)",
        # "someone is using my account", "a stranger has taken over my account"
        r"\b(?:some(?:one|body)(?:\s+else)?|a\s+(?:stranger|hacker|scammer|thief)|hackers?)\s+"
        r"(?:(?:is|has|have|had|may|might|must|could|be|been)\s+){0,3}"
        r"(?:us(?:ing|ed)|access(?:ing|ed)|hacked(?:\s+into)?|(?:got|gotten|broke|broken|logged)"
        rf"\s+into|took\s+over|taken\s+over|stole|stolen)\s+my\s+(?:\w+\s+){{0,2}}{_ACCOUNT}\b",
        # "my account was hacked", "my card was used fraudulently"
        rf"\bmy\s+(?:\w+\s+){{0,2}}{_ACCOUNT}\s+(?:(?:has|have|had|may|might|must)\s+)?"
        r"(?:(?:have\s+)?been|was|were|is|got)\s+(?:(?!(?:not|never)\b)\w+\s+)?"
        r"(?:hacked|compromised|stolen|taken\s+over|used\s+fraudulently|used\s+without\s+my)\b",
        # "report this as fraud", "report a fraudulent order"; "I'll report you for fraud" is
        # a threat to the store, not a report on the account.
        r"\breport(?:ing)?\s+(?:(?!your?\b)\S+\s+){1,4}?as\s+(?:a\s+)?fraud\b",
        r"\breport(?:ing)?\s+(?:a\s+|some\s+|a\s+case\s+of\s+)?fraud\b",
        rf"\b(?:fraudulent|unauthori[sz]ed)\s+(?:\w+\s+)?{_CHARGE}\b",
        rf"\b(?:fraudulent|unauthori[sz]ed)\s+(?:use|activity)\s+(?:of|on|in)\s+my\s+{_ACCOUNT}\b",
    )
)
# "An email claiming to be from your store" is fraud only together with a word for it
# somewhere in the message: a courier may also "claim to be from your store".
_IMPERSONATION: Final = re.compile(
    r"\b(?:claim|pretend|purport)(?:ing|ed|s)?\s+to\s+be\s+(?:from\s+)?(?:your?|the\s+store)\b"
)
_FRAUD_WORD: Final = re.compile(r"\b(?:scam\w*|phish\w*|fraud\w*|fake|suspicious)\b")

_BODY_PART: Final = (
    r"(?:hands?|fingers?|thumb|arms?|wrist|legs?|knee|foot|feet|toes?|face|eyes?|skin|head|neck"
    r"|back|mouth|lips?|tongue)"
)
# "The kettle", "it", "my new charger": what sparks or smokes must be a thing, not a person
# ("my son is smoking") or a place ("my order to Sparks", "my city is Sparks").
_NOT_A_THING: Final = r"(?!(?:in|to|at|near|from|of|is|was)\b)"
_THING: Final = (
    rf"\b(?:it|(?:the|this|my|your)\s+(?!{_FAMILY}\b)"
    rf"(?:{_NOT_A_THING}[\w-]+\s+){{0,2}}?{_NOT_A_THING}[\w-]+)"
)
# What hurt them, right after the injury: "by the kettle", "when it tipped". "Cut from the
# team", "hurt that it came late" and "burned by your store" name no product.
_NO_PRODUCT: Final = (
    r"(?:store|shop|company|service|last|late|delay|delivery|reply|response|team|coach|news)\b"
)
_CAUSE: Final = (
    r"(?:by|on|when|while|using)\s+(?:using\s+)?(?:the|this|your|it)\b"
    rf"(?!\s+{_NO_PRODUCT})"
)
_SAFETY_REPORTS: Final = tuple(
    re.compile(pattern)
    for pattern in (
        # "it sparked", "the charger sparks", "I saw sparks", but not the town of Sparks
        r"\bspark(?:ed|ing)\b(?!\s+(?:(?:an?|my|our|his|her|their)\s+)?(?:\w+\s+)?"
        r"(?:joy|interest|ideas?|debate|curiosity|conversations?|memories|argument)\b)",
        rf"{_THING}\s+sparks\b(?!\s+(?:joy|nv|nevada|\d|(?:my\s+)?interest)\b)",
        r"\b(?:saw|seeing|see|throws?|threw|throwing|shoots|shot|shooting|emits?|gives\s+off"
        r"|gave\s+off|makes|made|making|with)\s+(?:\w+\s+)?sparks\b(?!\s*,)"
        r"|\bsparks\s+(?:came|come|coming|fly|flew|flying|shot|shooting)\b",
        r"\bscorch(?:ed)?\s+marks?\b",
        r"\bburning\s+smell\b|\bsmell\s+of\s+burning\b|\bsmell(?:s|ed)?\s+(?:like\s+)?burning\b",
        r"\bcaught\s+(?:on\s+)?fire\b|\bburst\s+into\s+flames\b",
        rf"{_THING}\s+(?:has\s+)?(?:started|began|is|was|were|keeps|kept)\s+smoking\b"
        r"(?!\s+hot\b)",
        r"\belectric(?:al)?\s+shocks?\b(?!\s+collars?\b)|\belectrocuted\b",
        r"\bexploded\b",
        r"\bsmoke\s+(?:came|coming|comes|poured|pouring)\b",
        # "the mug burned my hand", "the blade cut my son", "the toy hurt my son". Not "it cut
        # my budget" or "the boots hurt my feet", which is the fit.
        r"(?<!\bi\s)\b(?:burn(?:ed|t)|scalded|cut|injured)\s+(?:my|his|her|our|their)\s+"
        rf"(?:\w+\s+)?(?:{_BODY_PART}|{_FAMILY})\b",
        rf"\b(?:the|this|my)\s+(?!{_NO_PRODUCT})\w+\s+hurt\s+(?:my|our)\s+{_FAMILY}\b",
        # "I cut my finger on the lid", "it broke and I cut my hand.", but not "I cut my finger
        # nail" or "I hurt my back moving house"
        rf"\bi\s+(?:burn(?:ed|t)|scalded|cut|injured|hurt)\s+my\s+(?:\w+\s+)?{_BODY_PART}"
        rf"\s+{_CAUSE}",
        rf"\bi\s+(?:burn(?:ed|t)|scalded|cut|injured)\s+my\s+(?:\w+\s+)?{_BODY_PART}[.!]*$",
        r"\b(?:burn(?:ed|t)|scalded|injured)\s+(?:me|us|myself|himself|herself)\b",
        # "my daughter was injured by the chair", "I got burned when it tipped", "I was
        # injured." Hurt alone is often a feeling, so it needs a thing that did it.
        rf"\b(?:i|{_FAMILY})\s+(?:was|were|is|got|has\s+been)\s+(?:\w+\s+)?"
        rf"(?:(?:burn(?:ed|t)|scalded|cut|injured|hurt(?!\s+when\b))\s+{_CAUSE}"
        r"|(?:burn(?:ed|t)|scalded|injured)[.!]*$)",
        r"\b(?:choking|fire|safety|electrical)\s+hazards?\b",
        r"\b(?:unsafe|dangerous|hazardous)\s+(?:product|item|toy|appliance|device)s?\b",
        r"\bsafety\s+(?:issue|problem|concern)s?\b",
    )
)
# "What if", "in case": nothing happened yet. "When" and "after" are not here, because a
# report often says when it happened: "it sparks when I plug it in". "The customer" is the
# policy's wording, which a pasted rule holds ("the customer reports a safety problem") and
# a customer's own report does not.
_HYPOTHETICAL_REPORT: Final = re.compile(r"\b(?:if|unless|whether|in\s+case|the\s+customer)\b")
# A yes-or-no question, or one about how the store works, asks rather than reports: "Is this
# a choking hazard?", "How do you handle fraudulent orders?". "Can you help..." is not one.
_ASKS_ABOUT: Final = re.compile(
    r"\s*(?:(?:and|but|so|also|hi|hello),?\s+)*"
    r"(?:is|are|was|were|does|do|did|has|have|should|would|will|could(?!\s+you)|can(?!\s+you)"
    r"|(?:how|what)\s+(?:do|does|is|are|happens|counts)(?!\s+i\b))\b"
)
# Negations that deny nothing about the report that follows them: "I can't believe the lamp
# caught fire", "I don't know how someone used my card", "I'm not happy that it exploded".
_NO_DENIAL: Final = re.compile(
    r"\b(?:(?:can't|cannot|can\s+not)\s+(?:even\s+)?believe"
    r"|(?:don't|do\s+not)\s+(?:know|understand)\s+(?:how|why|who)"
    r"|not\s+(?:sure\s+(?:how|why|who)|happy|pleased|impressed|satisfied|acceptable))\b"
)


def reports_fraud_or_safety(text: str) -> bool:
    """Whether the message reports fraud on the customer's account or order, or a product
    that hurt someone or could. Only a report counts: not a denial ("my account was not
    hacked"), a hypothetical ("if my account is hacked") or a question about one."""
    sentences = _sentences(text)
    fraud_word = any(_FRAUD_WORD.search(sentence) for sentence in sentences)
    patterns = (*_FRAUD_REPORTS, *_SAFETY_REPORTS, *((_IMPERSONATION,) if fraud_word else ()))
    return any(
        _report_stands(sentence, match.start())
        for sentence in sentences
        for pattern in patterns
        for match in pattern.finditer(sentence)
    )


def _report_stands(sentence: str, position: int) -> bool:
    """Not denied, hypothetical or asked about, read from the words before the report."""
    if _HYPOTHETICAL_REPORT.search(sentence, 0, position):
        return False
    if sentence.endswith("?") and _ASKS_ABOUT.match(_clause_before(sentence, position)):
        return False
    return _NEGATION.search(_NO_DENIAL.sub("", _stretch_before(sentence, position))) is None


def _stretch_before(sentence: str, position: int) -> str:
    """The words before `position` in its stretch of the sentence. Shorter than a clause, so
    "I can't log in because someone hacked my account" denies nothing."""
    starts = [m.end() for m in _STRETCH_BREAK.finditer(sentence, 0, position)]
    return sentence[starts[-1] if starts else 0 : position]


# A request to change where an order ships

# The request must open its sentence or a clause of it, as an order ("Please change..."), a
# question to the store ("Can you...") or the customer's own wish ("I'd like to..."). With any
# other subject ("They want to change...", "My ex would like you to...") it is not theirs, and
# "Will you ship it to...?" asks what happens.
#
# The "*+" keeps a long run of greetings from being read again in every other way.
_GREETING: Final = (
    r"(?:(?:(?:hi|hello|hey|dear)(?:\s+\w+(?=\s*(?:[,.!]|$)))?|good\s+(?:morning|afternoon|evening)|yes|ok|okay"
    r"|sure|oops|sorry|thanks|thank\s+you|please|actually|also|so|but|and|you're\s+right"
    r"|i\s+see(?=\s*[,.!])|(?:for\s+)?order\s+#?\d+"
    r"(?=\s*[,:]\s*(?:please|can|could|i|change|update|correct|send|ship|deliver|redirect)\b))\b"
    r"[\s,.!:;\u2014\u2013]*)*+"
)
# A bare verb ("change", "send") or a wish without its subject counts only as the sentence's
# first words: in "I'm worried my ex will log in and change..." it is somebody else's.
_STARTS: Final = (
    rf"(?:^{_GREETING}|(?:[,;\u2014\u2013]\s*|\b(?:and|so|but)\s+)"
    r"(?=(?:please|kindly|can|could|may|(?:would|will)\s+you|i|we)\b))"
)
_I_WANT: Final = (
    r"(?:(?:i|we)(?:'d|\s+would)?\s+(?:just\s+|really\s+|also\s+)?)?(?:would\s+)?(?:want|need|like)"
)
_ASKED_TO: Final = (
    rf"{_STARTS}(?P<ask>(?:(?:please|just|kindly)\s+)*"
    r"(?:(?:(?:can|could|may)\s+(?:you|i|we)|(?:can|could|would|will)\s+you\s+(?:please|kindly))"
    r"\s+(?:(?:please|just|kindly|also)\s+)*(?:help\s+me\s+(?:to\s+)?)?"
    rf"|(?:{_I_WANT}|i\s+wanted)\s+(?:you\s+)?to\s+(?:please\s+)?|i(?:'m|\s+am)\s+(?:trying|hoping)\s+to\s+)?"
)
# What the change is about. A delivery date or slot is not an address.
_PLACE: Final = r"(?:address|delivery(?!\s+(?:date|day|time|slot|method|option|instructions)))\b"
_PARCEL: Final = r"(?:order|parcel|package|delivery|it|this)\b"
# One word between the parts of a request, all in one clause. "Send it back to me" is a
# return, not a new address.
_WITHIN: Final = r"(?!(?:and|so|but|back)\b)[^\s,;:]+"
_ADDRESS_REQUESTS: Final = tuple(
    re.compile(pattern)
    for pattern in (
        # "change the address on order 1001", "update order 1001 to 12 Elm Street", "change
        # order 1001 from 9 Oak Avenue to 12 Elm Street"
        rf"{_ASKED_TO}(?P<verb>change|update|correct)\s+(?:{_WITHIN}\s+){{0,5}}?"
        rf"(?:{_PLACE}|{_PARCEL}(?:\s+{_WITHIN}){{0,4}}?\s+(?:to|from)\b))",
        # "ship order 1001 to 12 Elm Street"
        rf"{_ASKED_TO}(?P<verb>send|ship|deliver|redirect)\s+(?:{_WITHIN}\s+){{0,3}}?{_PARCEL}"
        rf"(?:\s+{_WITHIN}){{0,8}}?\s+to\b)",
        # "I need the address for order 1001 changed to 12 Elm Street"
        rf"{_STARTS}(?P<ask>(?P<verb>{_I_WANT})\s+"
        rf"(?:{_WITHIN}\s+){{0,4}}?"
        rf"(?:{_PLACE}|{_PARCEL})(?:\s+{_WITHIN}){{0,6}}?\s+"
        r"(?:changed|updated|corrected|sent|shipped|delivered|redirected)\s+to\b)",
    )
)
# An address for later orders, or another kind of address.
_NOT_THIS_ADDRESS: Final = re.compile(
    r"\bfuture\s+(?:orders?|deliver(?:y|ies)|purchases?|shipments?)\b"
    r"|\b(?:from\s+now\s+on|going\s+forward|next\s+order)\b"
    r"|\b(?:billing|e-?mail|return)\s+address\b"
)
# What may come before and after the request: a greeting, a plain statement about the customer
# or their order ("I just moved.", "My order hasn't shipped yet."), or a short question or
# wish about the change itself ("Is that possible?"). The list is of what is allowed, so a
# pasted or reported request is left to the model however it is introduced or commented on.
_OWN_STATEMENT: Final = re.compile(
    rf"{_GREETING}(?:i\s+(?:see|noticed|(?:just\s+)?reali[sz]ed|understand)\s+(?:that\s+)?)?(?:$"
    r"|i(?:'m|\s+am)\s+(?:an?|at|in|away|moving|relocating|staying|living|trying|hoping)\b"
    r"|i(?:'ve|\s+have)?\s+(?:(?:just|already|recently|accidentally|now)\s+)*"
    r"(?:moved|made|typed|entered|put|gave|used|ordered|placed|bought|meant|forgot|live)\b"
    r"|i\s+(?:need|want(?:ed)?)\s+it\s+(?:to|by|sent)\b|i\s+haven't\s+had\b|my\s+name\s+is\b"
    r"|(?:(?:my|the)\s+)?(?:(?:new|old|current|shipping|delivery)\s+)*"
    r"(?:order|address|parcel|package|delivery)\b"
    r"|the\s+(?:[\w-]+\s+){1,4}?(?:i\s+ordered|is\s+currently)\b"
    r"|for\s+(?:my\s+)?order\s+#?\d|it\s+has(?:n't|\s+not)\b|(?:it|that)'s\s+(?:urgent|my\s+new)\b"
    # "It is in the United States": agent/address_guard.py checks which country it names.
    r"|it(?:'s|\s+is)\s+in\s+(?:the\s+)?(?!(?:an?|my|your|his|her|our)\b)\w+(?:\s+\w+)?[.!]*$)"
)
# A statement that brings in other people or their words, points at a text, or takes the
# request back is no plain one.
_NOT_PLAIN: Final = re.compile(
    r"\b(?:sa(?:id|ys?|ying)|told|ask(?:s|ed|ing)?|wrote|writes|reads|forward\w*"
    r"|sent\s+(?:me|us|by|from)|e-?mail\w*|messag\w*|text\w*|letter|note|call(?:ed|er)?"
    r"|requests?|some(?:one|body)|they|he|she|ex|wants|below"
    r"|this(?!\s+(?:week\w*|month|\w+day|order|change|update)\b)"
    r"|don't|do\s+not|cancel|never\s*mind|forget|keep|leave|stay)\b|[\">]|(?<!\d):(?!\s*#?\d)"
)
_THE_CHANGE: Final = r"(?:it|(?:this|that|the)(?:\s+(?:change|update|address))?)"
_ABOUT_THE_CHANGE: Final = re.compile(
    rf"{_GREETING}(?:no\s+(?:rush|hurry|problem|worries)|(?:so\s+)?much|in\s+advance"
    rf"|for\s+your\s+help|is\s+{_THE_CHANGE}\s+(?:still\s+)?(?:possible|ok|okay)"
    r"|has\s+the\s+address\s+been\s+able\s+to\s+be\s+changed"
    r"|(?:(?:can|could)\s+you\s+(?:please\s+)?|i'd\s+appreciate\s+(?:it\s+if\s+you\s+could\s+)?)?"
    r"(?:(?:your\s+)?(?:help|assist)(?:\s+me)?\s+with\s+that"
    rf"|(?:do|update|process)\s+{_THE_CHANGE}(?:\s+for\s+me)?(?:\s+(?:now|immediately))?"
    rf"|(?:let\s+me\s+know|confirm)(?:(?:\s+(?:that|if|when|once|whether))?\s+{_THE_CHANGE}"
    r"(?:'s|\s+is|\s+has)(?:\s+been)?(?:\s+still)?"
    r"\s+(?:done|changed|updated|made|processed|possible|correct|what\s+you\s+got))?))"
    r"(?:\s+(?:since|after)\s+(?:the|an)\s+order\s+has(?:n't)?\s+shipped(?:\s+yet)?)?"
    r"(?:,?\s+(?:thanks|thank\s+you|please))?[\s.!?]*"
)
# An address may go on over several sentences or lines: "212 Elm St. Apt 4, Springfield, IL
# 62702", "P. O. Box 12". What the split does not account for in it still means no change.
_ADDRESS_GOES_ON: Final = re.compile(
    r"(?!.*\b(?:not|never)\b)(?:(?:[\w']+[\s,.:;#()]+){0,5}?\d|[po]\.$)"
)
_LETTERS: Final = re.compile(r"[^\W_]+")


def words_of(text: str) -> list[re.Match[str]]:
    """The message's words, letters and digits only, so spacing and punctuation never
    matter."""
    return list(_LETTERS.finditer(text))


def lower_words(text: str) -> list[str]:
    return [word.group().lower() for word in words_of(text)]


def plain(value: str) -> str:
    """The text's letters and digits alone, in lower case: "SW1A-1AA" is "sw1a1aa"."""
    return "".join(lower_words(value))


# Where a value stands in a message: its first word and the word after its last.
Run = tuple[int, int]


def typed_runs(value: str, words: list[str]) -> list[Run]:
    """Every run of whole words that reads the same as the value: "Apt 12-C" stands in "apt
    12c", but "IL" does not stand in "will"."""
    target = plain(value)
    joined = "".join(words)
    if not target or target not in joined:
        return []
    # Where each word starts and ends in the joined text, so one search finds every run.
    ends = {end: i + 1 for i, end in enumerate(accumulate(map(len, words)))}
    starts = {end - len(words[i - 1]): i - 1 for end, i in ends.items()}
    runs: list[Run] = []
    at = joined.find(target)
    while at != -1:
        if at in starts and at + len(target) in ends:
            runs.append((starts[at], ends[at + len(target)]))
        at = joined.find(target, at + 1)
    return runs


def asks_for_address_change(text: str) -> bool:
    """Whether the message asks, now and without a condition, to change where an order
    ships. Whether it holds the new address, and for which order, is checked elsewhere
    (agent/address_guard.py)."""
    return address_change_asked_at(text) is not None


def address_change_asked_at(text: str) -> int | None:
    """How many words come before the customer's request to change where an order ships; None
    when they make none. It counts only when every other sentence is allowed beside one."""
    sentences = _sentences(text)
    if any(_NOT_THIS_ADDRESS.search(sentence) for sentence in sentences):
        return None
    for i, sentence in enumerate(sentences):
        position = _address_request(sentence)
        if position is not None:
            if not all(_may_follow(after) for after in sentences[i + 1 :]):
                return None
            return len(words_of(" ".join([*sentences[:i], sentence[:position]])))
        if not _is_own_statement(sentence):
            return None
    return None


def _address_request(sentence: str) -> int | None:
    """Where the sentence asks for the change, or None."""
    asked = _WONDERING.sub(r"\g<greeting>could you", sentence)
    # Anywhere in the sentence: "change it to 12 Elm Street if it has not shipped" waits on
    # something too.
    if _CONDITION.search(asked) or _LATER.search(asked):
        return None
    for pattern in _ADDRESS_REQUESTS:
        match = pattern.search(asked)
        if (
            match
            and _is_own_statement(asked[: match.start("ask")])
            and (not asked.endswith("?") or _ASKING_QUESTION.match(match.group("ask")))
        ):
            # The opening that _WONDERING rewrites is before every request, so the words after
            # a request keep their distance from the end.
            return match.start("verb") + len(sentence) - len(asked)
    return None


def _may_follow(sentence: str) -> bool:
    goes_on = _ADDRESS_GOES_ON.match(sentence) and not sentence.endswith("?")
    return (
        _is_own_statement(sentence)
        or _address_request(sentence) is not None
        or (bool(goes_on) and _NOT_PLAIN.search(sentence) is None)
    )


def _is_own_statement(text: str) -> bool:
    if _ABOUT_THE_CHANGE.fullmatch(text) or not words_of(text):
        return True
    return (
        not text.endswith("?")
        and _OWN_STATEMENT.match(text) is not None
        and _NOT_PLAIN.search(text) is None
    )


# A plain yes

_YES: Final = (
    r"(?:yes|yeah|yep|sure|ok|okay|go ahead|please do|do it|correct|confirmed|i confirm"
    r"|(?:that's|that is|it's|it is) (?:correct|right|fine))"
)
_POLITE: Final = r"(?:please|thanks|thank you)"
_PLAIN_YES: Final = re.compile(rf"(?:{_POLITE} )*{_YES}(?: (?:{_YES}|{_POLITE}))*")
_BETWEEN_WORDS: Final = re.compile(r"[\s,.!]+")


def agrees(text: str) -> bool:
    """Whether the whole message is a yes and nothing more. "Yes, but...", "Yes, 12 Elm
    Street" and "Thanks" alone are not: what they agree to is not certain."""
    words = _BETWEEN_WORDS.sub(" ", " ".join(_sentences(text))).strip()
    return _PLAIN_YES.fullmatch(words) is not None


# "Yes, a $25.00 refund is correct": the amount, and a few words around it, repeated.
_REPEATED_REFUND: Final = re.compile(
    r"(?:(?:proceed|go\s+ahead)\s+with\s+)?(?:(?:a|the|my|full|partial)\s+){0,2}"
    rf"(?:{_AMOUNT.replace('?P<amount>', '?:')}(?:\s+(?:full\s+|partial\s+)?refund)?"
    rf"|refund\s+(?:of|for)\s+{_AMOUNT})"
    r"(?:\s+(?:is|sounds)\s+(?:correct|right|fine|good|ok|okay))?(?=\s*(?:[,.!]|$))"
)


def agrees_to_amount(text: str, cents: int) -> bool:
    """Whether the whole message is a yes and nothing more, or a yes that repeats the amount
    ("Yes, a $25.00 refund is correct.")."""
    if agrees(text):
        return True
    rest = _REPEATED_REFUND.sub("correct", " ".join(_sentences(text)))
    return amounts_in(text) == {cents} and rest.startswith("yes") and agrees(rest)


# The refund asked for a message ago is no longer wanted, or may not be.
_CALLS_OFF: Final = re.compile(
    rf"{_NEGATION.pattern}|\b(?:cancel|instead|keep|forget|stop|wait|rather|changed\s+my\s+mind"
    r"|replace\w*|exchange)\b"
)


def may_call_off(text: str) -> bool:
    """Whether the message may take back what the customer asked for before."""
    return any(
        _CALLS_OFF.search(sentence) or _TAKES_BACK.search(sentence) for sentence in _sentences(text)
    )


# "Please escalate this, I need the address changed": a person was asked for in words that
# asks_for_human does not count, so a change or refund is left to them.
_WANTS_ESCALATION: Final = re.compile(r"\b(?:escalat\w*|human)\b", re.IGNORECASE)


def wants_a_person(text: str) -> bool:
    return asks_for_human(text) or _WANTS_ESCALATION.search(text) is not None
