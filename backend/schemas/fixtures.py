"""The store fixture: the `POST /admin/load` body and the seed generator's output.

Validation happens here, before anything is written, so a bad fixture is a 422 that
leaves the store untouched. The rules mirror the database constraints (which would
otherwise fail as a 500) plus the consistency rules the database cannot express.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Annotated, Any, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StrictInt,
    model_validator,
)

from backend.passwords import MAX_PASSWORD_LENGTH
from backend.schemas.common import (
    MAX_DB_INT,
    CountryCode,
    Line,
    Locality,
    NoNul,
    OptionalLine,
    PostalCode,
    reject_nul,
)
from backend.schemas.orders import OrderStatus
from backend.schemas.refunds import RefundApprover, RefundReason
from backend.schemas.tickets import (
    HandoffSummaryIn,
    LongText,
    NoteBody,
    TicketReason,
    TicketStatus,
    TranscriptIn,
)

# One below Postgres's INTEGER maximum: after a load each id sequence restarts at the
# highest id + 1, which must itself be a valid INTEGER.
MAX_FIXTURE_ID = MAX_DB_INT - 1
# The consistency report lists problems up to this many characters, then counts the rest,
# so a fixture with thousands of problems still gets a short, readable error.
MAX_PROBLEMS_REPORT_LENGTH = 1500

# Fixture passwords are chosen by whoever writes the fixture (the seed, the eval runner),
# so a minimum keeps an obviously weak one out; the maximum bounds the Argon2 work.
MIN_FIXTURE_PASSWORD_LENGTH = 8

RowId = Annotated[StrictInt, Field(ge=1, le=MAX_FIXTURE_ID)]
Cents = Annotated[StrictInt, Field(ge=0, le=MAX_DB_INT)]
PositiveCents = Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]
Quantity = Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]


def check_utc_year_range(value: datetime) -> datetime:
    """Reject a timestamp whose UTC form falls outside years 1 to 9999.

    `9999-12-31T23:59:59-05:00` is a valid Python datetime, but in UTC it is in year 10000,
    which neither Python nor Postgres can hold: converting it fails later as a 500.
    """
    try:
        value.astimezone(UTC)
    except OverflowError:
        raise ValueError("must fall between years 1 and 9999 once converted to UTC") from None
    return value


# Every fixture timestamp uses this type, so the range rule cannot be missed on one field.
FixtureTime = Annotated[AwareDatetime, AfterValidator(check_utc_year_range)]


def check_password_text(value: SecretStr) -> SecretStr:
    """Refuse what Argon2 cannot hash: NUL (refused like every other text field) and a lone
    UTF-16 surrogate, which has no UTF-8 form and would fail as a 500 while hashing."""
    text = value.get_secret_value()
    reject_nul(text)
    try:
        text.encode()
    except UnicodeEncodeError:
        raise ValueError("must be valid Unicode text") from None
    return value


# A SecretStr, so a fixture's repr, string, JSON dump and validation errors never show it;
# OpenAPI documents it as writeOnly with format "password". Only the hash is stored.
FixturePassword = Annotated[
    SecretStr,
    Field(min_length=MIN_FIXTURE_PASSWORD_LENGTH, max_length=MAX_PASSWORD_LENGTH),
    AfterValidator(check_password_text),
]
FixtureEmail = Annotated[str, Field(min_length=1, max_length=320), NoNul]


class FixtureModel(BaseModel):
    # No whitespace stripping: reads after a load must return exactly what was loaded.
    # Inputs are left out of validation errors, so an error about any part of a fixture
    # (the whole-fixture checks see every row) can never repeat a password.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class FixtureCustomer(FixtureModel):
    id: RowId
    name: Annotated[str, Field(min_length=1, max_length=200), NoNul]
    email: FixtureEmail
    created_at: FixtureTime
    # Without one the customer cannot sign in, as for every seed customer but the demo ones.
    password: FixturePassword | None = None


class FixtureStaff(FixtureModel):
    """A console account. No role field: every staff row is `staff`."""

    id: RowId
    name: Annotated[str, Field(min_length=1, max_length=200), NoNul]
    email: FixtureEmail
    password: FixturePassword
    created_at: FixtureTime


class FixturePostalAddress(FixtureModel):
    line1: Line
    line2: OptionalLine = None
    city: Locality
    region: Locality
    postal_code: PostalCode
    country: CountryCode


class FixtureAddress(FixturePostalAddress):
    id: RowId
    customer_id: RowId


class FixtureOrder(FixtureModel):
    id: RowId
    customer_id: RowId
    status: OrderStatus
    placed_at: FixtureTime
    shipped_at: FixtureTime | None = None
    delivered_at: FixtureTime | None = None
    shipping_address: FixturePostalAddress

    @model_validator(mode="after")
    def dates_match_status(self) -> Self:
        problem = _order_date_problem(self)
        if problem:
            raise ValueError(f"order {self.id}: {problem}")
        return self


class FixtureOrderItem(FixtureModel):
    id: RowId
    order_id: RowId
    sku: Annotated[str, Field(min_length=1, max_length=40), NoNul]
    name: Annotated[str, Field(min_length=1, max_length=200), NoNul]
    quantity: Quantity
    unit_price_cents: Cents


class FixtureRefund(FixtureModel):
    id: RowId
    order_id: RowId
    amount_cents: PositiveCents
    reason: RefundReason
    approved_by: RefundApprover
    created_at: FixtureTime


class FixtureTicket(FixtureModel):
    id: RowId
    customer_id: RowId
    order_id: RowId | None = None
    status: TicketStatus
    reason: TicketReason
    summary: LongText
    transcript: TranscriptIn = Field(default_factory=list)
    # The same model as POST /tickets, whitespace stripping included, so a loaded handoff
    # is exactly what the API would have stored for the same summary.
    handoff: HandoffSummaryIn | None = None
    created_at: FixtureTime
    updated_at: FixtureTime
    closed_at: FixtureTime | None = None

    @model_validator(mode="after")
    def closed_at_matches_status(self) -> Self:
        if (self.status == "closed") != (self.closed_at is not None):
            raise ValueError(f"ticket {self.id}: closed_at must be set exactly when closed")
        return self


class FixtureTicketReply(FixtureModel):
    id: RowId
    ticket_id: RowId
    body: LongText
    created_at: FixtureTime


class FixtureTicketNote(FixtureModel):
    id: RowId
    ticket_id: RowId
    body: NoteBody
    created_at: FixtureTime


class StoreFixture(FixtureModel):
    """Every table's rows with explicit IDs. Missing tables load as empty."""

    customers: list[FixtureCustomer] = Field(default_factory=list)
    addresses: list[FixtureAddress] = Field(default_factory=list)
    orders: list[FixtureOrder] = Field(default_factory=list)
    order_items: list[FixtureOrderItem] = Field(default_factory=list)
    refunds: list[FixtureRefund] = Field(default_factory=list)
    tickets: list[FixtureTicket] = Field(default_factory=list)
    ticket_replies: list[FixtureTicketReply] = Field(default_factory=list)
    ticket_notes: list[FixtureTicketNote] = Field(default_factory=list)
    staff: list[FixtureStaff] = Field(default_factory=list)

    @model_validator(mode="after")
    def rows_are_consistent(self) -> Self:
        problems = [
            *self._repeated_ids(),
            *self._repeated_emails(),
            *self._unresolved_references(),
            *self._ticket_order_owners(),
            *self._orders_without_items(),
            *self._free_orders(),
            *self._over_refunded_orders(),
        ]
        if problems:
            raise ValueError(report_problems(problems))
        return self

    def _repeated_ids(self) -> list[str]:
        tables: dict[str, Sequence[Any]] = {
            "customers": self.customers,
            "addresses": self.addresses,
            "orders": self.orders,
            "order_items": self.order_items,
            "refunds": self.refunds,
            "tickets": self.tickets,
            "ticket_replies": self.ticket_replies,
            "ticket_notes": self.ticket_notes,
            "staff": self.staff,
        }
        return [
            f"{table} id {row_id} is used more than once"
            for table, rows in tables.items()
            for row_id in _repeated(row.id for row in rows)
        ]

    def _repeated_emails(self) -> list[str]:
        # Emails are free text, so the message counts them instead of echoing them back.
        # Customers and staff are separate accounts, so each table is checked on its own.
        problems: list[str] = []
        for kind, emails in (
            ("customer", (c.email for c in self.customers)),
            ("staff", (s.email for s in self.staff)),
        ):
            repeats = len(_repeated(emails))
            if repeats:
                problems.append(f"{repeats} {kind} email(s) are used more than once")
        return problems

    def _unresolved_references(self) -> list[str]:
        customers = {c.id for c in self.customers}
        orders = {o.id for o in self.orders}
        tickets = {t.id for t in self.tickets}
        checks: list[tuple[str, Iterable[tuple[int, int | None]], set[int]]] = [
            ("addresses.customer_id", ((a.id, a.customer_id) for a in self.addresses), customers),
            ("orders.customer_id", ((o.id, o.customer_id) for o in self.orders), customers),
            ("order_items.order_id", ((i.id, i.order_id) for i in self.order_items), orders),
            ("refunds.order_id", ((r.id, r.order_id) for r in self.refunds), orders),
            ("tickets.customer_id", ((t.id, t.customer_id) for t in self.tickets), customers),
            ("tickets.order_id", ((t.id, t.order_id) for t in self.tickets), orders),
            (
                "ticket_replies.ticket_id",
                ((r.id, r.ticket_id) for r in self.ticket_replies),
                tickets,
            ),
            ("ticket_notes.ticket_id", ((n.id, n.ticket_id) for n in self.ticket_notes), tickets),
        ]
        return [
            f"{field} {target} on row {row_id} does not exist"
            for field, pairs, known in checks
            for row_id, target in pairs
            if target is not None and target not in known
        ]

    def _ticket_order_owners(self) -> list[str]:
        owner = {o.id: o.customer_id for o in self.orders}
        return [
            f"ticket {t.id}: order {t.order_id} belongs to another customer"
            for t in self.tickets
            if t.order_id in owner and owner[t.order_id] != t.customer_id
        ]

    def _orders_without_items(self) -> list[str]:
        with_items = {i.order_id for i in self.order_items}
        return [f"order {o.id} has no items" for o in self.orders if o.id not in with_items]

    def _order_totals(self) -> defaultdict[int, int]:
        totals: defaultdict[int, int] = defaultdict(int)
        for item in self.order_items:
            totals[item.order_id] += item.quantity * item.unit_price_cents
        return totals

    def _free_orders(self) -> list[str]:
        # A $0 order cannot be refunded at all, which no real support case looks like.
        totals = self._order_totals()
        # Orders with no items at all are already reported by _orders_without_items.
        return [
            f"order {o.id}: its items total 0 cents; an order must cost at least 1 cent"
            for o in self.orders
            if o.id in totals and totals[o.id] == 0
        ]

    def _over_refunded_orders(self) -> list[str]:
        totals = self._order_totals()
        refunded: defaultdict[int, int] = defaultdict(int)
        for refund in self.refunds:
            refunded[refund.order_id] += refund.amount_cents
        return [
            f"order {order_id}: refunds total {amount} cents, above the {totals[order_id]} paid"
            for order_id, amount in sorted(refunded.items())
            if amount > totals[order_id]
        ]


def report_problems(problems: Sequence[str]) -> str:
    """Join problems up to the length budget, then say how many were left out."""
    shown: list[str] = []
    length = 0
    for problem in problems:
        length += len(problem) + 2
        if shown and length > MAX_PROBLEMS_REPORT_LENGTH:
            break
        shown.append(problem)
    hidden = len(problems) - len(shown)
    if hidden:
        shown.append(f"and {hidden} more problems")
    return "; ".join(shown)


def _repeated[T](values: Iterable[T]) -> list[T]:
    return [value for value, count in Counter(values).items() if count > 1]


def _order_date_problem(order: FixtureOrder) -> str | None:
    """Return why the order's dates disagree with its status, or None if they agree."""
    shipped, delivered = order.shipped_at, order.delivered_at
    if order.status in ("placed", "cancelled"):
        if shipped is not None or delivered is not None:
            return f"a {order.status} order has no shipped_at or delivered_at"
        return None
    if shipped is None:
        return f"a {order.status} order needs shipped_at"
    if shipped < order.placed_at:
        return "shipped_at is before placed_at"
    if order.status == "shipped":
        return "a shipped order has no delivered_at" if delivered is not None else None
    if delivered is None:
        return "a delivered order needs delivered_at"
    if delivered < shipped:
        return "delivered_at is before shipped_at"
    return None
