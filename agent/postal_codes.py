"""Whether the customer typed a postal code, read from their own messages.

Given "42 Elm Street, Springfield", a model often fills in a postal code of its own. The
address tool (agent/tools/addresses.py) saves one only when it stands in the customer's
words, in this conversation or an earlier one of their own, compared as whole words without
case, spaces or hyphens. A number that only names the order, or is part of a longer number,
is not a postal code.

When in doubt the answer is no: the agent then asks, while a wrong yes ships a parcel to an
address nobody gave.
"""

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from agent.customer_requests import (
    Run,
    lower_words,
    named_order_ids,
    order_number_spans,
    plain,
    typed_runs,
    words_of,
)

# What may stand inside a postal code: spaces on one line, hyphens and invisible joiners. With
# anything else, such as a comma, the words are two things: "Flat 6, 2704 Elm Street" holds no
# 62704.
_INSIDE_A_CODE: Final = re.compile(r"(?:[^\S\n]|[-\u2010-\u2015\u200c\u200d])*")
# A digit joined on by a hyphen or a dot makes the number a longer one: "800-62704-11".
_JOINED_BEFORE: Final = re.compile(r"\d[-.\u2010-\u2015]$")
_JOINED_AFTER: Final = re.compile(r"[-.\u2010-\u2015]\d")
# ZIP+4: a typed "62704-1234" also gives the plain ZIP code 62704.
_FIVE_DIGITS: Final = re.compile(r"\d{5}")
_PLUS_FOUR: Final = re.compile(r"[-\u2010-\u2015]\d{4}(?![-.]?\w)")

# What marks a number as a postal code when it is also the order's number.
_LABEL: Final = re.compile(r"\b(?:zip|zip ?code|post ?code|postal code)(?: is)?$")
_STATE: Final = re.compile(r"[A-Z]{2}")
# "Order ID 12305", "PO 12305" and "NO 12305" name the order.
_ORDER_LETTERS: Final = frozenset({"ID", "PO", "NO"})
# "It's 12305" says no more than "12305".
_FILLERS: Final = frozenset({"it", "s", "its", "is"})


@dataclass(frozen=True)
class _Message:
    """One customer message, split once: a crafted one can hold the code very many times."""

    text: str
    typed: list[re.Match[str]]
    words: list[str]
    order_spans: list[tuple[int, int]]
    # Where the new city and region stand.
    cities: list[Run]
    regions: list[Run]


def _read(text: str, city: str, region: str) -> _Message:
    words = lower_words(text)
    return _Message(
        text=text,
        typed=words_of(text),
        words=words,
        order_spans=order_number_spans(text),
        cities=typed_runs(city, words),
        regions=typed_runs(region, words),
    )


def typed_postal_code(
    code: str,
    customer_texts: Sequence[str],
    *,
    order_id: int,
    city: str,
    region: str,
    with_city: bool = False,
) -> bool:
    """Whether one of the customer's messages (oldest first) holds `code` as a postal code.
    `city` and `region` are those of the new address; `with_city` asks for that city in the
    same message, so an old message's code is never paired with another city. Each message is
    read on its own, so no code is put together from two."""
    is_order_number = plain(code) == str(order_id)
    order_named = False
    for text in customer_texts:
        message = _read(text, city, region)
        if with_city and not message.cities:
            continue
        runs = [
            run
            for run in typed_runs(code, message.words)
            if _stands_alone(code, message, run) and not _names_an_order(message, run)
        ]
        if not is_order_number:
            if runs:
                return True
            continue
        # The order is known already, so its number alone answers another question.
        only_the_number = _FILLERS.issuperset(set(message.words) - {plain(code)})
        if runs and order_named and only_the_number:
            return True
        if any(_marked(message, run) for run in runs):
            return True
        order_named = order_named or order_id in named_order_ids(text)
    return False


def _span(message: _Message, run: Run) -> tuple[int, int]:
    """Where the run's characters start and end in the text."""
    return message.typed[run[0]].start(), message.typed[run[1] - 1].end()


def _stands_alone(code: str, message: _Message, run: Run) -> bool:
    """Whether the run is one value and no part of a longer number."""
    text = message.text
    for left, right in itertools.pairwise(message.typed[slice(*run)]):
        if not _INSIDE_A_CODE.fullmatch(text, left.end(), right.start()):
            return False
    start, end = _span(message, run)
    if _JOINED_BEFORE.search(text[max(0, start - 2) : start]):
        return False
    if _JOINED_AFTER.match(text, end):
        return bool(_FIVE_DIGITS.fullmatch(plain(code)) and _PLUS_FOUR.match(text, end))
    return True


def _names_an_order(message: _Message, run: Run) -> bool:
    """Whether the run is a number tied to the word "order"."""
    start, end = _span(message, run)
    return any(start < stop and first < end for first, stop in message.order_spans)


def _marked(message: _Message, run: Run) -> bool:
    """Whether the words next to the run say that it is a postal code: a label ("ZIP 12305"),
    the new city or region ("Schenectady 12305", "12305 Berlin") or a state's letters."""
    start, end = run
    if _LABEL.search(" ".join(message.words[max(0, start - 3) : start])):
        return True
    if any(place[1] == start for place in [*message.cities, *message.regions]):
        return True
    if any(place[0] == end for place in message.cities):
        return True
    # In a message all in capitals, any two-letter word would look like a state.
    if start == 0 or message.text.isupper():
        return False
    before = message.typed[start - 1].group()
    return _STATE.fullmatch(before) is not None and before not in _ORDER_LETTERS
