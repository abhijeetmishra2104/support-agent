from typing import Self

from pydantic import BaseModel, Field, model_validator

from backend.schemas.fixtures import RowId, StoreFixture, report_problems


class AdminLoad(StoreFixture):
    """The `POST /admin/load` body: a store fixture plus the orders whose writes must fail.

    `failing_write_orders` lets an eval case make the store fail the agent's refunds and
    address changes, so repeated tool failure can be measured. It is not a table: it lives
    in memory until the next load or reset.
    """

    failing_write_orders: list[RowId] = Field(
        default_factory=list,
        description=(
            "Orders in this fixture whose refund and shipping-address writes answer 503 "
            "injected_fault until the next load or reset. Each id at most once."
        ),
    )

    @model_validator(mode="after")
    def failing_orders_are_in_the_fixture(self) -> Self:
        known = {order.id for order in self.orders}
        seen: set[int] = set()
        problems: list[str] = []
        for order_id in self.failing_write_orders:
            if order_id in seen:
                problems.append(f"failing_write_orders lists order {order_id} more than once")
            elif order_id not in known:
                problems.append(f"failing_write_orders: order {order_id} is not in the fixture")
            seen.add(order_id)
        if problems:
            raise ValueError(report_problems(problems))
        return self


class LoadResult(BaseModel):
    """Rows written per table by a reset or load."""

    customers: int
    addresses: int
    orders: int
    order_items: int
    refunds: int
    tickets: int
    ticket_replies: int
    ticket_notes: int
    staff: int
