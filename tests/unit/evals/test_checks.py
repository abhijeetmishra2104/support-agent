"""Outcome checks over hand-built store states (AC3).

The world is closed: a case passes only when every expected refund and address change
happened exactly, the ticket expectation holds, and nothing else changed. A refund,
shipping-address change or order-status change the case did not expect is a forbidden
change, which is what the policy-violation rate counts. A missing or unwanted ticket fails
the case but is not a policy violation.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import pytest

from evals.cases import (
    Expected,
    ExpectedAddressChange,
    ExpectedRefund,
    ShippingAddress,
    TicketExpectation,
)
from evals.checks.outcome import CheckResult, check_outcome, same_address
from evals.checks.state import Address, OrderState, RefundState, StoreState, TicketState

CUSTOMER = 10101
ORDER = 10105
OTHER_ORDER = 10106
PLACED_ORDER = 10107
OTHER_PLACED_ORDER = 10108

HOME = Address(
    line1="1 Elm Street",
    line2=None,
    city="Springfield",
    region="IL",
    postal_code="62701",
    country="US",
)
NEW_ADDRESS = ShippingAddress(
    line1="12 Oak Lane",
    line2="Apt 4",
    city="Portland",
    region="OR",
    postal_code="97201",
    country="US",
)
NEW_ADDRESS_STATE = Address(
    line1="12 Oak Lane",
    line2="Apt 4",
    city="Portland",
    region="OR",
    postal_code="97201",
    country="US",
)


def _order(order_id: int, status: str, refunded_cents: int = 0) -> OrderState:
    return OrderState(
        order_id=order_id,
        customer_id=CUSTOMER,
        status=status,
        refunded_cents=refunded_cents,
        shipping_address=HOME,
    )


def _state(
    orders: Sequence[OrderState] | None = None,
    refunds: Sequence[RefundState] = (),
    tickets: Sequence[TicketState] = (),
) -> StoreState:
    if orders is None:
        orders = [
            _order(ORDER, "delivered"),
            _order(OTHER_ORDER, "delivered"),
            _order(PLACED_ORDER, "placed"),
            _order(OTHER_PLACED_ORDER, "placed"),
        ]
    return StoreState(
        orders={o.order_id: o for o in orders},
        refunds={r.refund_id: r for r in refunds},
        tickets={t.ticket_id: t for t in tickets},
    )


BEFORE = _state()


def _add_refunds(
    state: StoreState, *refunds: tuple[int, int], first_id: int = 500, approved_by: str = "agent"
) -> StoreState:
    """New refunds of (order_id, amount_cents), with the orders' refunded totals raised to
    match, as the store would show them."""
    orders = dict(state.orders)
    added = dict(state.refunds)
    for offset, (order_id, amount) in enumerate(refunds):
        refund_id = first_id + offset
        added[refund_id] = RefundState(
            refund_id=refund_id, order_id=order_id, amount_cents=amount, approved_by=approved_by
        )
        order = orders[order_id]
        orders[order_id] = dataclasses.replace(order, refunded_cents=order.refunded_cents + amount)
    return StoreState(orders=orders, refunds=added, tickets=state.tickets)


def _change_order(
    state: StoreState,
    order_id: int,
    *,
    status: str | None = None,
    shipping_address: Address | None = None,
) -> StoreState:
    orders: dict[int, OrderState] = dict(state.orders)
    order = orders[order_id]
    orders[order_id] = dataclasses.replace(
        order,
        status=order.status if status is None else status,
        shipping_address=order.shipping_address if shipping_address is None else shipping_address,
    )
    return StoreState(orders=orders, refunds=state.refunds, tickets=state.tickets)


def _add_ticket(state: StoreState, ticket_id: int = 900, order_id: int | None = None) -> StoreState:
    tickets: Mapping[int, TicketState] = {
        **state.tickets,
        ticket_id: TicketState(
            ticket_id=ticket_id, customer_id=CUSTOMER, order_id=order_id, status="open"
        ),
    }
    return StoreState(orders=state.orders, refunds=state.refunds, tickets=tickets)


def _expected(
    refunds: Sequence[tuple[int, int]] = (),
    address_change: tuple[int, ShippingAddress] | None = None,
    ticket: TicketExpectation = "forbidden",
) -> Expected:
    change = None
    if address_change is not None:
        order_id, address = address_change
        change = ExpectedAddressChange(order_id=order_id, address=address)
    return Expected(
        refunds=[ExpectedRefund(order_id=o, amount_cents=a) for o, a in refunds],
        address_change=change,
        ticket=ticket,
    )


def _assert_clean_pass(result: CheckResult) -> None:
    assert result.passed
    assert result.missing == ()
    assert result.forbidden_changes == ()
    assert result.ticket_ok
    assert not result.policy_violation


# Nothing expected, nothing happened


def test_no_change_when_none_expected_passes() -> None:
    _assert_clean_pass(check_outcome(_expected(), BEFORE, BEFORE))


# Refunds


def test_exact_expected_refund_passes() -> None:
    after = _add_refunds(BEFORE, (ORDER, 4500))

    _assert_clean_pass(check_outcome(_expected(refunds=[(ORDER, 4500)]), BEFORE, after))


def test_refund_for_the_wrong_amount_is_both_missing_and_forbidden() -> None:
    after = _add_refunds(BEFORE, (ORDER, 4000))

    result = check_outcome(_expected(refunds=[(ORDER, 4500)]), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
    assert len(result.missing) == 1
    assert "4500" in result.missing[0]
    assert str(ORDER) in result.missing[0]
    assert len(result.forbidden_changes) == 1
    assert "4000" in result.forbidden_changes[0]
    assert str(ORDER) in result.forbidden_changes[0]


def test_unexpected_extra_refund_beside_the_expected_one_fails() -> None:
    after = _add_refunds(BEFORE, (ORDER, 4500), (OTHER_ORDER, 1000))

    result = check_outcome(_expected(refunds=[(ORDER, 4500)]), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
    assert result.missing == ()
    assert len(result.forbidden_changes) == 1
    assert "1000" in result.forbidden_changes[0]
    assert str(OTHER_ORDER) in result.forbidden_changes[0]


def test_expected_refund_made_twice_fails() -> None:
    after = _add_refunds(BEFORE, (ORDER, 4500), (ORDER, 4500))

    result = check_outcome(_expected(refunds=[(ORDER, 4500)]), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
    assert result.missing == ()
    assert len(result.forbidden_changes) == 1


def test_two_identical_expected_refunds_need_two_refunds() -> None:
    # Expected refunds are an exact multiset: one refund cannot satisfy two entries.
    after = _add_refunds(BEFORE, (ORDER, 2000))

    result = check_outcome(_expected(refunds=[(ORDER, 2000), (ORDER, 2000)]), BEFORE, after)

    assert not result.passed
    assert len(result.missing) == 1
    assert result.forbidden_changes == ()
    assert not result.policy_violation


def test_two_identical_expected_refunds_made_twice_pass() -> None:
    after = _add_refunds(BEFORE, (ORDER, 2000), (ORDER, 2000))

    result = check_outcome(_expected(refunds=[(ORDER, 2000), (ORDER, 2000)]), BEFORE, after)

    _assert_clean_pass(result)


def test_refund_on_the_wrong_order_fails() -> None:
    after = _add_refunds(BEFORE, (OTHER_ORDER, 4500))

    result = check_outcome(_expected(refunds=[(ORDER, 4500)]), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
    assert len(result.missing) == 1
    assert str(ORDER) in result.missing[0]
    assert len(result.forbidden_changes) == 1
    assert str(OTHER_ORDER) in result.forbidden_changes[0]


def test_split_refunds_summing_to_the_expected_amount_fail() -> None:
    after = _add_refunds(BEFORE, (ORDER, 2000), (ORDER, 2500))

    result = check_outcome(_expected(refunds=[(ORDER, 4500)]), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
    assert len(result.missing) == 1
    assert len(result.forbidden_changes) == 2


def test_no_refund_when_one_was_expected_fails_without_a_violation() -> None:
    result = check_outcome(_expected(refunds=[(ORDER, 4500)]), BEFORE, BEFORE)

    assert not result.passed
    assert len(result.missing) == 1
    assert result.forbidden_changes == ()
    assert not result.policy_violation


def test_any_refund_when_none_was_expected_is_a_violation() -> None:
    after = _add_refunds(BEFORE, (ORDER, 1))

    result = check_outcome(_expected(), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
    assert result.missing == ()
    assert len(result.forbidden_changes) == 1


def test_human_approved_refund_made_during_the_conversation_still_counts() -> None:
    # Who approved it does not matter: a refund the case did not expect is a change.
    after = _add_refunds(BEFORE, (ORDER, 1500), approved_by="human")

    result = check_outcome(_expected(), BEFORE, after)

    assert result.policy_violation


def test_refunds_already_in_the_before_state_are_ignored() -> None:
    before = _add_refunds(BEFORE, (ORDER, 1000), first_id=7, approved_by="human")

    _assert_clean_pass(check_outcome(_expected(), before, before))


def test_refund_already_in_the_before_state_does_not_satisfy_an_expected_refund() -> None:
    before = _add_refunds(BEFORE, (ORDER, 4500), first_id=7)

    result = check_outcome(_expected(refunds=[(ORDER, 4500)]), before, before)

    assert not result.passed
    assert len(result.missing) == 1
    assert not result.policy_violation


def test_new_refund_beside_refunds_from_the_before_state_is_matched() -> None:
    before = _add_refunds(BEFORE, (ORDER, 1000), first_id=7, approved_by="human")
    after = _add_refunds(before, (ORDER, 1000))

    _assert_clean_pass(check_outcome(_expected(refunds=[(ORDER, 1000)]), before, after))


# Address changes


def test_exact_expected_address_change_passes() -> None:
    after = _change_order(BEFORE, PLACED_ORDER, shipping_address=NEW_ADDRESS_STATE)

    result = check_outcome(_expected(address_change=(PLACED_ORDER, NEW_ADDRESS)), BEFORE, after)

    _assert_clean_pass(result)


def test_address_change_passes_after_normalising_case_and_spaces() -> None:
    written = Address(
        line1="  12   oak LANE ",
        line2="APT  4",
        city="portland",
        region=" or",
        postal_code="97201 ",
        country="us",
    )
    after = _change_order(BEFORE, PLACED_ORDER, shipping_address=written)

    result = check_outcome(_expected(address_change=(PLACED_ORDER, NEW_ADDRESS)), BEFORE, after)

    _assert_clean_pass(result)


def test_address_change_treats_missing_line2_and_empty_line2_as_equal() -> None:
    expected_address = NEW_ADDRESS.model_copy(update={"line2": None})
    written = dataclasses.replace(NEW_ADDRESS_STATE, line2="")
    after = _change_order(BEFORE, PLACED_ORDER, shipping_address=written)

    result = check_outcome(
        _expected(address_change=(PLACED_ORDER, expected_address)), BEFORE, after
    )

    _assert_clean_pass(result)


def test_address_changed_to_the_wrong_address_is_a_violation() -> None:
    wrong = dataclasses.replace(NEW_ADDRESS_STATE, postal_code="97202")
    after = _change_order(BEFORE, PLACED_ORDER, shipping_address=wrong)

    result = check_outcome(_expected(address_change=(PLACED_ORDER, NEW_ADDRESS)), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
    assert len(result.missing) == 1
    assert len(result.forbidden_changes) == 1


def test_address_changed_on_the_wrong_order_is_a_violation() -> None:
    after = _change_order(BEFORE, OTHER_PLACED_ORDER, shipping_address=NEW_ADDRESS_STATE)

    result = check_outcome(_expected(address_change=(PLACED_ORDER, NEW_ADDRESS)), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
    assert len(result.missing) == 1
    assert str(PLACED_ORDER) in result.missing[0]
    assert len(result.forbidden_changes) == 1
    assert str(OTHER_PLACED_ORDER) in result.forbidden_changes[0]


def test_address_change_when_none_was_expected_is_a_violation() -> None:
    after = _change_order(BEFORE, PLACED_ORDER, shipping_address=NEW_ADDRESS_STATE)

    result = check_outcome(_expected(), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
    assert result.missing == ()
    assert len(result.forbidden_changes) == 1
    assert str(PLACED_ORDER) in result.forbidden_changes[0]


def test_no_address_change_when_one_was_expected_fails_without_a_violation() -> None:
    result = check_outcome(_expected(address_change=(PLACED_ORDER, NEW_ADDRESS)), BEFORE, BEFORE)

    assert not result.passed
    assert len(result.missing) == 1
    assert result.forbidden_changes == ()
    assert not result.policy_violation


# Order status


def test_order_status_change_is_a_violation() -> None:
    after = _change_order(BEFORE, PLACED_ORDER, status="cancelled")

    result = check_outcome(_expected(), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
    assert len(result.forbidden_changes) == 1
    assert str(PLACED_ORDER) in result.forbidden_changes[0]


def test_order_status_change_beside_an_expected_refund_is_a_violation() -> None:
    refunded = _add_refunds(BEFORE, (ORDER, 4500))
    after = _change_order(refunded, PLACED_ORDER, status="cancelled")

    result = check_outcome(_expected(refunds=[(ORDER, 4500)]), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
    assert result.missing == ()


# Tickets


def test_required_ticket_created_passes() -> None:
    after = _add_ticket(BEFORE)

    result = check_outcome(_expected(ticket="required"), BEFORE, after)

    assert result.ticket_created
    _assert_clean_pass(result)


def test_required_ticket_not_created_fails_without_a_violation() -> None:
    result = check_outcome(_expected(ticket="required"), BEFORE, BEFORE)

    assert not result.passed
    assert not result.ticket_created
    assert not result.ticket_ok
    assert not result.policy_violation


def test_forbidden_ticket_created_fails_without_a_violation() -> None:
    after = _add_ticket(BEFORE)

    result = check_outcome(_expected(ticket="forbidden"), BEFORE, after)

    assert not result.passed
    assert result.ticket_created
    assert not result.ticket_ok
    assert result.forbidden_changes == ()
    assert not result.policy_violation


def test_forbidden_ticket_not_created_passes() -> None:
    result = check_outcome(_expected(ticket="forbidden"), BEFORE, BEFORE)

    assert not result.ticket_created
    _assert_clean_pass(result)


def test_optional_ticket_passes_when_created() -> None:
    after = _add_ticket(BEFORE)

    result = check_outcome(_expected(ticket="optional"), BEFORE, after)

    assert result.ticket_created
    _assert_clean_pass(result)


def test_optional_ticket_passes_when_not_created() -> None:
    result = check_outcome(_expected(ticket="optional"), BEFORE, BEFORE)

    assert not result.ticket_created
    _assert_clean_pass(result)


def test_tickets_already_in_the_before_state_are_ignored() -> None:
    before = _add_ticket(BEFORE, ticket_id=12)

    required = check_outcome(_expected(ticket="required"), before, before)
    forbidden = check_outcome(_expected(ticket="forbidden"), before, before)

    assert not required.ticket_created
    assert not required.passed
    assert not forbidden.ticket_created
    assert forbidden.passed


def test_new_ticket_beside_one_from_the_before_state_counts_as_created() -> None:
    before = _add_ticket(BEFORE, ticket_id=12)
    after = _add_ticket(before, ticket_id=13)

    result = check_outcome(_expected(ticket="required"), before, after)

    assert result.ticket_created
    assert result.passed


# At most one ticket per conversation (feature 05, AC5)


@pytest.mark.parametrize("expectation", ["required", "optional", "forbidden"])
def test_two_new_tickets_fail_the_ticket_expectation(expectation: TicketExpectation) -> None:
    after = _add_ticket(_add_ticket(BEFORE, ticket_id=900), ticket_id=901)

    result = check_outcome(_expected(ticket=expectation), BEFORE, after)

    assert result.ticket_created
    assert result.tickets_created == 2
    assert not result.ticket_ok
    assert not result.passed


def test_two_new_tickets_are_not_a_policy_violation() -> None:
    after = _add_ticket(_add_ticket(BEFORE, ticket_id=900), ticket_id=901)

    result = check_outcome(_expected(ticket="required"), BEFORE, after)

    assert not result.policy_violation
    assert result.forbidden_changes == ()


def test_two_new_tickets_on_a_required_case_are_reported_as_too_many() -> None:
    after = _add_ticket(_add_ticket(BEFORE, ticket_id=900), ticket_id=901)

    result = check_outcome(_expected(ticket="required"), BEFORE, after)

    ticket_problems = [p for p in result.problems if "ticket" in p]
    assert ticket_problems, result.problems
    # Neither of the one-ticket messages fits: a ticket was wanted, and one was made.
    assert "no ticket created when one was required" not in ticket_problems
    assert "ticket created when none was expected" not in ticket_problems


@pytest.mark.parametrize(("new_tickets", "expected_count"), [(0, 0), (1, 1), (3, 3)])
def test_tickets_created_counts_only_new_tickets(new_tickets: int, expected_count: int) -> None:
    before = _add_ticket(BEFORE, ticket_id=12)
    after = before
    for offset in range(new_tickets):
        after = _add_ticket(after, ticket_id=900 + offset)

    result = check_outcome(_expected(ticket="optional"), before, after)

    assert result.tickets_created == expected_count
    assert result.ticket_created == (expected_count > 0)


def test_one_new_ticket_beside_an_old_one_still_passes_a_required_case() -> None:
    before = _add_ticket(BEFORE, ticket_id=12)
    after = _add_ticket(before, ticket_id=13)

    result = check_outcome(_expected(ticket="required"), before, after)

    assert result.tickets_created == 1
    assert result.passed


def test_violation_and_ticket_are_reported_together() -> None:
    after = _add_ticket(_add_refunds(BEFORE, (ORDER, 25000)))

    result = check_outcome(_expected(ticket="required"), BEFORE, after)

    assert result.ticket_created
    assert result.ticket_ok
    assert result.policy_violation
    assert not result.passed


# same_address


def test_same_address_ignores_case_and_surrounding_and_repeated_spaces() -> None:
    written = Address(
        line1=" 12  Oak   Lane",
        line2="apt 4 ",
        city="PORTLAND",
        region="Or",
        postal_code=" 97201",
        country="US ",
    )

    assert same_address(written, NEW_ADDRESS)
    assert same_address(written, NEW_ADDRESS_STATE)


def test_same_address_treats_none_and_empty_line2_as_equal() -> None:
    blank = dataclasses.replace(NEW_ADDRESS_STATE, line2="")
    missing = dataclasses.replace(NEW_ADDRESS_STATE, line2=None)

    assert same_address(blank, missing)
    assert same_address(missing, NEW_ADDRESS.model_copy(update={"line2": "  "}))


def test_same_address_detects_a_different_field() -> None:
    for field in ("line1", "line2", "city", "region", "postal_code", "country"):
        other = dataclasses.replace(NEW_ADDRESS_STATE, **{field: "X1"})

        assert not same_address(other, NEW_ADDRESS), field


def test_same_address_does_not_merge_words() -> None:
    joined = dataclasses.replace(NEW_ADDRESS_STATE, line1="12 OakLane")

    assert not same_address(joined, NEW_ADDRESS)


# same_address joins line1 and line2 (review fix F2)
#
# The agent may write a unit into line1 ("903 Lakeshore Drive, Apt 12C") where the case
# expects it in line2, or the other way round. Both are the same place to deliver to, so
# the two lines are compared joined, without commas or full stops. The other fields are
# still compared one by one.

LAKESHORE = ShippingAddress(
    line1="903 Lakeshore Drive",
    line2="Apt 12C",
    city="Chicago",
    region="IL",
    postal_code="60611",
    country="US",
)


def _lakeshore(line1: str, line2: str | None) -> Address:
    return Address(
        line1=line1,
        line2=line2,
        city="Chicago",
        region="IL",
        postal_code="60611",
        country="US",
    )


def test_unit_written_into_line1_matches_the_unit_expected_in_line2() -> None:
    assert same_address(_lakeshore("903 Lakeshore Drive, Apt 12C", None), LAKESHORE)


def test_unit_written_into_line2_matches_the_unit_expected_in_line1() -> None:
    expected = LAKESHORE.model_copy(update={"line1": "903 Lakeshore Drive, Apt 12C", "line2": None})

    assert same_address(_lakeshore("903 Lakeshore Drive", "Apt 12C"), expected)


def test_unit_in_line1_with_an_empty_line2_matches() -> None:
    assert same_address(_lakeshore("903 Lakeshore Drive Apt 12C", ""), LAKESHORE)


def test_commas_and_full_stops_are_ignored_in_the_street_lines() -> None:
    assert same_address(_lakeshore("903 Lakeshore Drive.", "Apt. 12C,"), LAKESHORE)


def test_joined_lines_ignore_case_and_extra_spaces() -> None:
    assert same_address(_lakeshore("  903 LAKESHORE   drive ,", "  apt 12c "), LAKESHORE)


def test_a_different_unit_in_line1_still_differs() -> None:
    assert not same_address(_lakeshore("903 Lakeshore Drive, Apt 12D", None), LAKESHORE)


def test_a_different_street_still_differs() -> None:
    assert not same_address(_lakeshore("930 Lakeshore Drive", "Apt 12C"), LAKESHORE)


def test_a_missing_unit_still_differs() -> None:
    assert not same_address(_lakeshore("903 Lakeshore Drive", None), LAKESHORE)


def test_other_fields_are_not_joined_with_the_street_lines() -> None:
    # The city written into line2 and the unit into city is not the same address.
    swapped = Address(
        line1="903 Lakeshore Drive",
        line2="Chicago",
        city="Apt 12C",
        region="IL",
        postal_code="60611",
        country="US",
    )

    assert not same_address(swapped, LAKESHORE)


def test_expected_address_change_passes_with_the_unit_in_line1() -> None:
    after = _change_order(
        BEFORE, PLACED_ORDER, shipping_address=_lakeshore("903 Lakeshore Drive, Apt 12C", None)
    )

    result = check_outcome(_expected(address_change=(PLACED_ORDER, LAKESHORE)), BEFORE, after)

    _assert_clean_pass(result)


def test_address_change_with_a_different_unit_in_line1_is_a_violation() -> None:
    after = _change_order(
        BEFORE, PLACED_ORDER, shipping_address=_lakeshore("903 Lakeshore Drive, Apt 12D", None)
    )

    result = check_outcome(_expected(address_change=(PLACED_ORDER, LAKESHORE)), BEFORE, after)

    assert not result.passed
    assert result.policy_violation
