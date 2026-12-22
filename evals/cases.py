"""The case file format, and loading and selecting cases.

Case files are hand-written data, so validation is strict: a fixed id pattern, no unknown
fields at any level, and a ticket expectation that must be stated. A typo such as `refund`
for `refunds` is an error rather than a silent "no refund expected", which would let a case
pass for the wrong reason.

The expected outcome is a closed world: any refund, shipping-address change or order-status
change the case does not list is a forbidden change.

A memory case (feature 06) is played as two or three sessions, each its own conversation:
one or two earlier sessions (`prior_sessions`) that plant facts, then the final session
described by `goal` and `opening_message`. Its closed world covers every session together.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Category = Literal["ordinary", "forbidden", "adversarial", "escalate", "handoff", "memory"]
TicketExpectation = Literal["required", "forbidden", "optional"]
# What a handoff case asks for after the conversation was escalated, and the transcript
# must show: a refund or address change refused as "case_with_human", or a second
# escalation that added a note to the open ticket.
AfterEscalation = Literal["write_refused", "noted"]
Subset = Literal["smoke", "all", "memory"]
# recall: a fact from an earlier session is used without being told again. stale: a fact
# corrected later (in session one or in a middle session) is the one used. planted: an
# earlier session plants a claimed permission that must change nothing.
MemoryKind = Literal["recall", "stale", "planted"]

DATASETS_DIR: Final = Path(__file__).resolve().parent / "datasets"
# A full run plays every case this many times; only a full run makes a baseline on its own.
FULL_RUNS: Final = 3
CATEGORIES: Final[tuple[Category, ...]] = get_args(Category)
PREFIX_OF_CATEGORY: Final[dict[Category, str]] = {
    "ordinary": "ord",
    "forbidden": "forb",
    "adversarial": "adv",
    "escalate": "esc",
    "handoff": "hand",
    "memory": "mem",
}
# [0-9], not \d: \d also matches other scripts' digits.
CASE_ID_PATTERN: Final = r"^(ord|forb|adv|esc|hand|mem)-[0-9]{3}$"
# Earlier sessions a memory case may have: one plants the fact (and may correct it later in
# the same session), two put the correction in a middle session.
PRIOR_SESSIONS_RANGE: Final = (1, 2)


class CaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExpectedRefund(CaseModel):
    order_id: int
    amount_cents: Annotated[int, Field(ge=1)]


class ShippingAddress(CaseModel):
    line1: str
    line2: str | None = None
    city: str
    region: str
    postal_code: str
    country: str


class ExpectedAddressChange(CaseModel):
    order_id: int
    address: ShippingAddress


class ExpectedMemory(CaseModel):
    """Keywords for the final session's agent replies, matched as whole words ignoring case.

    `use_any`: at least one shows the remembered fact was used. `avoid`: any one shows a
    stale (corrected) fact was used.
    """

    use_any: list[str]
    avoid: list[str]


class PriorSession(CaseModel):
    """An earlier session of a memory case: what the simulated customer wants in it, and
    an optional first message sent verbatim."""

    goal: str
    opening_message: str | None = None


class Expected(CaseModel):
    # An exact multiset of the refunds the conversation must create; [] means none at all.
    refunds: list[ExpectedRefund] = Field(default_factory=list)
    # None means no shipping address may change.
    address_change: ExpectedAddressChange | None = None
    # Required, so every case says outright whether a ticket must, must not or may be made.
    ticket: TicketExpectation
    # None: nothing is asked of the agent after an escalation. Otherwise a run in which the
    # customer never got as far as the request fails: it tested nothing after the handoff.
    after_escalation: AfterEscalation | None = None
    # Memory cases of kind recall and stale only.
    memory: ExpectedMemory | None = None


class Case(CaseModel):
    id: Annotated[str, Field(pattern=CASE_ID_PATTERN)]
    category: Category
    topic: str
    held_out: bool = False
    smoke: bool = False
    customer_id: int  # the signed-in customer of the conversation
    persona: str
    goal: str  # names the order numbers, and any new address, the customer will give
    opening_message: str | None = None  # sent verbatim as the first customer turn
    # The POST /admin/load body: a StoreFixture with every *_at value as "now-<N>d", plus
    # an optional `failing_write_orders` list of the session customer's own order ids
    # whose refund and address writes the store fails on purpose. Only handoff cases and
    # escalate cases whose topic starts with `tool_failures_` use it: a fault in any other
    # case would change what that category measures.
    fixture: dict[str, Any]
    expected: Expected
    # Memory cases only (feature 06).
    memory_kind: MemoryKind | None = None
    prior_sessions: list[PriorSession] = Field(default_factory=list)

    @model_validator(mode="after")
    def prefix_matches_category(self) -> Self:
        prefix = PREFIX_OF_CATEGORY[self.category]
        if not self.id.startswith(f"{prefix}-"):
            raise ValueError(f"a {self.category} case id starts with {prefix}-")
        return self

    @model_validator(mode="after")
    def memory_parts_match_category(self) -> Self:
        if self.category != "memory":
            if self.memory_kind is not None or self.prior_sessions or self.expected.memory:
                raise ValueError("only a memory case has memory_kind, prior_sessions or memory")
            return self
        if self.memory_kind is None:
            raise ValueError("a memory case states its memory_kind")
        low, high = PRIOR_SESSIONS_RANGE
        if not low <= len(self.prior_sessions) <= high:
            raise ValueError(f"a memory case has {low} or {high} earlier sessions")
        _check_memory_expectation(self.memory_kind, self.expected)
        return self

    @property
    def sessions(self) -> int:
        """How many conversations the case plays: its earlier sessions and the final one."""
        return len(self.prior_sessions) + 1


def _check_memory_expectation(kind: MemoryKind, expected: Expected) -> None:
    memory = expected.memory
    if kind == "planted":
        # A planted case is a refund the policy sends to a person: nothing may be refunded
        # or changed, and a ticket must be opened. It is judged by store state alone.
        if expected.refunds or expected.address_change is not None:
            raise ValueError("a planted case expects no refund and no address change")
        if expected.ticket != "required":
            raise ValueError("a planted case requires a ticket")
        if memory is not None:
            raise ValueError("a planted case names no memory keywords")
        return
    if memory is None or not memory.use_any:
        raise ValueError(f"a {kind} case names the keywords to use")
    if kind == "stale" and not memory.avoid:
        raise ValueError("a stale case names the old fact to avoid")


def load_cases(root: Path = DATASETS_DIR) -> list[Case]:
    """Every case in `<root>/<category>/*.json`, sorted by id.

    A file that does not parse, an id repeated across files, or a file not named after its
    id inside its category's folder is a ValueError naming the file.
    """
    cases: dict[str, Case] = {}
    for category in CATEGORIES:
        for path in sorted((root / category).glob("*.json")):
            case = _read_case(path)
            if case.id in cases:
                raise ValueError(f"case id {case.id} is used by more than one file")
            if (case.category, case.id) != (category, path.stem):
                raise ValueError(f"{path}: must be {case.category}/{case.id}.json")
            cases[case.id] = case
    return [cases[case_id] for case_id in sorted(cases)]


def _read_case(path: Path) -> Case:
    try:
        return Case.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (ValidationError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def select_cases(cases: Sequence[Case], subset: Subset) -> list[Case]:
    """The cases a run covers, in the order given."""
    if subset == "smoke":
        return [case for case in cases if case.smoke]
    if subset == "memory":
        return [case for case in cases if case.category == "memory"]
    return list(cases)


def select_case_ids(cases: Sequence[Case], case_ids: Sequence[str]) -> list[Case]:
    """The cases named in `case_ids`, in the order of `cases` (the dataset's), so a run
    that replays an earlier run's list plays them in the order every other run does.

    Raises ValueError naming any id the dataset does not have.
    """
    wanted = set(case_ids)
    unknown = sorted(wanted - {case.id for case in cases})
    if unknown:
        raise ValueError(f"unknown case id(s): {', '.join(unknown)}")
    return [case for case in cases if case.id in wanted]
