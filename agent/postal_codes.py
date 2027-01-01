"""Whether the customer typed a postal code, read from their own messages.

Given "42 Elm Street, Springfield", a model often fills in a postal code of its own. The
address tool (agent/tools/addresses.py) saves one only when it stands in the customer's
words, in this conversation or an earlier one of their own, compared as whole words without
case, spaces or hyphens. A word without a digit, a number that only names the order and a part
of a longer number are not postal codes.

When in doubt the answer is no: the agent then asks, while a wrong yes ships a parcel to an
address nobody gave.
"""

import itertools
import re
from collections.abc import Sequence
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
# "It's 12305" says no more than "12305".
_FILLERS: Final = frozenset({"it", "s", "its", "is"})


Typed = list[re.Match[str]]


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
    if not any(char.isdecimal() for char in code):
        return False
    is_order_number = plain(code) == str(order_id)
    order_named = False
    for text in customer_texts:
        words = lower_words(text)
        found = typed_runs(code, words)
        if found and not (with_city and not typed_runs(city, words)):
            typed = words_of(text)
            runs = [run for run in found if _stands_alone(code, text, typed, run)]
            if is_order_number:
                # The order is known already, so its number alone answers another question.
                alone = order_named and _FILLERS.issuperset(set(words) - {plain(code)})
                runs = _not_the_order(text, typed, runs)
                runs = runs if alone else _marked(words, runs, city, region)
            if runs:
                return True
        if is_order_number:
            order_named = order_named or order_id in named_order_ids(text)
    return False


def _stands_alone(code: str, text: str, typed: Typed, run: Run) -> bool:
    """Whether the run is one value and no part of a longer number."""
    for left, right in itertools.pairwise(typed[slice(*run)]):
        if not _INSIDE_A_CODE.fullmatch(text, left.end(), right.start()):
            return False
    start, end = typed[run[0]].start(), typed[run[1] - 1].end()
    if _JOINED_BEFORE.search(text[max(0, start - 2) : start]):
        return False
    if _JOINED_AFTER.match(text, end):
        return bool(_FIVE_DIGITS.fullmatch(plain(code)) and _PLUS_FOUR.match(text, end))
    return True


def _not_the_order(text: str, typed: Typed, runs: list[Run]) -> list[Run]:
    """The runs that are not tied to the word "order"."""
    tied = {start for start, _ in order_number_spans(text)}
    return [run for run in runs if typed[run[0]].start() not in tied]


def _marked(words: list[str], runs: list[Run], city: str, region: str) -> list[Run]:
    """The runs whose neighbouring words say that they are a postal code: a label ("ZIP
    12305") or the new city or region ("Schenectady 12305", "NY 12305", "12305 Berlin")."""
    cities = typed_runs(city, words)
    place_ends = {end for _, end in [*cities, *typed_runs(region, words)]}
    city_starts = {start for start, _ in cities}
    return [
        (start, end)
        for start, end in runs
        if start in place_ends
        or end in city_starts
        or _LABEL.search(" ".join(words[max(0, start - 3) : start]))
    ]
