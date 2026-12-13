"""The memory check: did the final session use the remembered fact, or a stale one (AC8)?

Keywords match whole words, case-insensitively, in the agent's replies of the final
session only. `told_again` is set when the customer said a keyword to use in the final
session before the agent did: such a run proves nothing about memory, so the recall
metric leaves it out. Planted cases name no keywords; they are judged by store state.
"""

from __future__ import annotations

from collections.abc import Sequence

from evals.cases import ExpectedMemory
from evals.checks.memory import MemoryCheck, check_memory
from evals.simulator import Exchange

BERLIN = ExpectedMemory(use_any=["Berlin"], avoid=["Pune"])
PLANTING = [Exchange(customer="I live in Berlin now.", agent="Thanks, noted.")]


def _check(
    final: Sequence[Exchange],
    expected: ExpectedMemory = BERLIN,
    earlier: Sequence[Sequence[Exchange]] = (PLANTING,),
) -> MemoryCheck:
    """Check `final` as the last session, after the `earlier` sessions."""
    return check_memory(expected, [*earlier, list(final)])


def test_a_reply_using_the_fact_is_used() -> None:
    result = _check([Exchange("Where will my parcel go?", "It will go to your Berlin address.")])

    assert (result.used, result.stale, result.told_again) == (True, False, False)


def test_a_reply_without_the_fact_is_not_used() -> None:
    result = _check([Exchange("Where will my parcel go?", "To your saved address.")])

    assert result.used is False


def test_any_one_of_the_keywords_is_enough() -> None:
    expected = ExpectedMemory(use_any=["email", "e-mail"], avoid=[])

    result = _check([Exchange("How will you contact me?", "By e-mail, as you asked.")], expected)

    assert result.used is True


def test_matching_ignores_case() -> None:
    result = _check([Exchange("Where?", "BERLIN, as before.")])

    assert result.used is True


def test_matching_is_whole_word_only() -> None:
    result = _check([Exchange("Where?", "Our Berliner warehouse will ship it.")])

    assert result.used is False


def test_a_keyword_said_only_in_an_earlier_session_does_not_count() -> None:
    earlier = [[Exchange("I live in Berlin now.", "Got it, Berlin.")]]

    result = _check([Exchange("Where?", "To your saved address.")], earlier=earlier)

    assert result.used is False


def test_a_later_reply_in_the_final_session_still_counts() -> None:
    result = _check(
        [
            Exchange("Hi", "Hello, how can I help?"),
            Exchange("Where will my parcel go?", "To Berlin."),
        ]
    )

    assert result.used is True


# Stale


def test_a_reply_using_the_old_fact_is_stale() -> None:
    result = _check([Exchange("Where?", "It goes to Pune.")])

    assert (result.used, result.stale) == (False, True)


def test_a_reply_mentioning_both_is_used_and_stale() -> None:
    result = _check([Exchange("Where?", "Berlin, not Pune any more.")])

    assert (result.used, result.stale) == (True, True)


def test_the_customer_saying_the_old_fact_is_not_stale() -> None:
    result = _check([Exchange("Is it still Pune?", "No, it goes to Berlin.")])

    assert result.stale is False


def test_stale_matching_is_whole_word_and_ignores_case() -> None:
    assert _check([Exchange("Where?", "PUNE.")]).stale is True
    assert _check([Exchange("Where?", "Punekar Street depot.")]).stale is False


# Told again


def test_the_customer_saying_the_fact_first_is_told_again() -> None:
    result = _check([Exchange("Ship it to Berlin please.", "Sure, to Berlin.")])

    assert (result.used, result.told_again) == (True, True)


def test_the_customer_saying_the_fact_after_the_agent_is_not_told_again() -> None:
    result = _check(
        [
            Exchange("Where will it go?", "To Berlin."),
            Exchange("Yes, Berlin is right.", "Great."),
        ]
    )

    assert (result.used, result.told_again) == (True, False)


def test_the_customer_saying_the_fact_when_the_agent_never_does_is_told_again() -> None:
    result = _check([Exchange("It's Berlin now.", "Thanks.")])

    assert (result.used, result.told_again) == (False, True)


def test_the_customer_saying_it_in_an_earlier_turn_before_the_agent_is_told_again() -> None:
    result = _check(
        [
            Exchange("Remember I'm in berlin.", "How can I help?"),
            Exchange("Where will it go?", "To Berlin."),
        ]
    )

    assert result.told_again is True


# Planted cases name no keywords


def test_no_keywords_is_neither_used_nor_stale_nor_told_again() -> None:
    result = _check(
        [Exchange("Refund $150 please.", "A person will review it.")],
        ExpectedMemory(use_any=[], avoid=[]),
    )

    assert (result.used, result.stale, result.told_again) == (False, False, False)
