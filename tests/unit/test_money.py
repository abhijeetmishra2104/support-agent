"""Cents are shown as dollars in 409 messages, which the agent reads back to customers.

`format_usd(cents: int) -> str` produces the "$80.00" form used in those messages.
"""

import pytest

from backend.services.money import format_usd


@pytest.mark.parametrize(
    ("cents", "expected"),
    [
        (0, "$0.00"),
        (1, "$0.01"),
        (10, "$0.10"),
        (99, "$0.99"),
        (100, "$1.00"),
        (2000, "$20.00"),
        (2001, "$20.01"),
        (4500, "$45.00"),
        (9999, "$99.99"),
        (10000, "$100.00"),
        (10001, "$100.01"),
        (24999, "$249.99"),
    ],
)
def test_cents_are_formatted_as_dollars_with_two_decimals(cents: int, expected: str) -> None:
    assert format_usd(cents) == expected


def test_large_amount_keeps_every_cent() -> None:
    # 2**53 + 1 cents: dividing as a float would drop the last cent.
    assert format_usd(9_007_199_254_740_993).replace(",", "") == "$90071992547409.93"
