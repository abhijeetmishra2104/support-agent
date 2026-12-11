"""`AdminLoad`: the `POST /admin/load` body, a store fixture plus `failing_write_orders`.

An eval fixture may list some of its own orders whose writes the store must fail
(feature 05, decision 14). Every listed id must be an order in the same fixture and appear
once. Anything else is a validation error, so a bad list is a 422 before any write.

`backend.schemas.admin.AdminLoad` is imported inside each test: until it exists these
tests fail one by one instead of stopping the whole run at collection.
"""

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from tests.integration.factories import FixtureBuilder


def _admin_load() -> type[BaseModel]:
    from backend.schemas.admin import AdminLoad

    return AdminLoad


def _fixture(**extra: Any) -> dict[str, Any]:
    data = (
        FixtureBuilder()
        .customer(1)
        .customer(2)
        .order(1001, 1)
        .order(1002, 1, status="placed")
        .order(2001, 2)
        .build()
    )
    return {**data, **extra}


def _accepted(data: dict[str, Any]) -> BaseModel:
    return _admin_load().model_validate(data)


def _assert_rejected(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _admin_load().model_validate(data)


def test_admin_load_is_a_store_fixture() -> None:
    from backend.schemas.fixtures import StoreFixture

    assert issubclass(_admin_load(), StoreFixture)


def test_fixture_without_the_list_has_an_empty_list() -> None:
    load = _accepted(_fixture())

    assert load.model_dump()["failing_write_orders"] == []


@pytest.mark.parametrize(
    "failing",
    [[], [1001], [1001, 1002], [2001]],
    ids=["empty", "one", "two", "another-customers-order"],
)
def test_orders_in_the_fixture_are_accepted(failing: list[int]) -> None:
    load = _accepted(_fixture(failing_write_orders=failing))

    assert load.model_dump()["failing_write_orders"] == failing


@pytest.mark.parametrize(
    "failing",
    [
        [9999],
        [1001, 9999],
        [1001, 1001],
        ["1001"],
        [1001.0],
        [True],
        [0],
        [-1],
        [2_147_483_647],
        None,
        1001,
    ],
    ids=[
        "unknown",
        "one-unknown",
        "repeated",
        "text",
        "float",
        "boolean",
        "zero",
        "negative",
        "above-fixture-id-range",
        "null",
        "not-a-list",
    ],
)
def test_invalid_list_is_rejected(failing: Any) -> None:
    _assert_rejected(_fixture(failing_write_orders=failing))


def test_list_naming_an_order_of_an_empty_fixture_is_rejected() -> None:
    _assert_rejected({"failing_write_orders": [1001]})


def test_the_rest_of_the_fixture_is_still_checked() -> None:
    data = _fixture(failing_write_orders=[1001])
    data["orders"][0]["customer_id"] = 99

    _assert_rejected(data)
