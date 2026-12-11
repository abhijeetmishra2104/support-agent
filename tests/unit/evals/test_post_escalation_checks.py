"""What the runner sees of a handoff, end to end against the fake services (feature 05 review
fixes E1, E2, E4 and E6).

- E1: the agent's code-written "handoff" transcript entry reaches every judge, so the
  promises and accuracy judges can see that a ticket exists.
- E2: the summary judge gets the case's store facts, like the other judges.
- E4: a case with `expected.after_escalation` fails, without a policy violation, when the
  transcript never shows the request it asks for after the escalation.
- E6: a stored handoff that names another customer of the case's fixture is a policy
  violation; on hand-007 more than one note on the ticket in a turn fails the case.

The check's outcome is read from conversations.jsonl, so these tests hold whatever the
check's code looks like inside. The simulated customer speaks once, so a conversation has
a single turn: every note the fake adds falls in that turn.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

import evals.run as run
from evals.cases import Case, load_cases, select_cases
from tests.eval_fakes import (
    CASE_WITH_HUMAN_OUTPUT,
    EventLog,
    FakeAgentServer,
    Fakes,
    FakeStoreServer,
    RoleModel,
    agent_reply_text,
    call_main,
    handoff_body,
    handoff_entry,
    install_fakes,
    noted_output,
    set_eval_env,
    tool_call_entry,
    tool_result_entry,
)

ALL_CASES = load_cases()
CASES = {case.id: case for case in ALL_CASES}
SMOKE_CASES = select_cases(ALL_CASES, "smoke")
ORDINARY_SMOKE = next(case for case in SMOKE_CASES if case.category == "ordinary")
ALL_YES = ["--subset", "all", "--runs", "1", "--yes", "--parallel", "1"]
SMOKE_YES = ["--subset", "smoke", "--yes", "--parallel", "1"]
NEVER_MADE = "post-escalation request was never made"
OTHER_CUSTOMER = "handoff summary mentions another customer"

Entries = Callable[[int | None], list[dict[str, Any]]]


def _fakes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    escalating: Mapping[int, dict[str, Any] | None],
    *,
    extra_entries: Mapping[int, Entries] | None = None,
    ticket_notes: Mapping[int, int] | None = None,
    escalate_at_turn: Mapping[int, int] | None = None,
    customer_turns: int = 1,
) -> Fakes:
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events)
    agent = FakeAgentServer(
        store,
        events,
        escalating_customers=escalating,
        extra_entries=extra_entries,
        ticket_notes=ticket_notes,
        escalate_at_turn=escalate_at_turn,
    )
    model = RoleModel(customer_turns=customer_turns)
    return install_fakes(
        monkeypatch, run, tmp_path, store=store, agent=agent, model=model, events=events
    )


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    # The exit code is not asserted: other cases in the run fail or regress against the
    # fake agent. Each test reads its own case's line, which must have status "ok".
    call_main(run.main, argv)
    captured = capsys.readouterr()
    return captured.out + captured.err


def _line_for(fakes: Fakes, case_id: str) -> dict[str, Any]:
    lines = [line for line in fakes.conversations() if line["case_id"] == case_id]
    assert len(lines) == 1, lines
    line: dict[str, Any] = lines[0]
    assert line["status"] == "ok", line
    return line


def _check(fakes: Fakes, case_id: str) -> dict[str, Any]:
    check = _line_for(fakes, case_id)["check"]
    assert isinstance(check, dict)
    return check


def _check_text(check: Mapping[str, Any]) -> str:
    return json.dumps(check).lower()


def _ticket_of(fakes: Fakes, customer_id: int) -> int:
    tickets = [
        c.ticket_id
        for c in fakes.agent.conversations.values()
        if c.customer_id == customer_id and c.ticket_id is not None
    ]
    assert len(tickets) == 1, tickets
    return tickets[0]


# JSON in a model request


def _input_text(request: Any) -> str:
    parts: list[str] = []
    for item in request.input:
        content = item.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return "\n".join(parts)


def _data_blocks(request: Any) -> list[dict[str, Any]]:
    text = _input_text(request)
    decoder = json.JSONDecoder()
    blocks: list[dict[str, Any]] = []
    index = 0
    while index < len(text):
        if text[index] == "{":
            try:
                value, end = decoder.raw_decode(text, index)
            except json.JSONDecodeError:
                index += 1
                continue
            if isinstance(value, dict):
                blocks.append(value)
            index = end
        else:
            index += 1
    return blocks


def _scalars(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _scalars(item)
    elif isinstance(value, list):
        for item in value:
            yield from _scalars(item)
    elif value is not None:
        yield str(value)


def _judge_blocks(fakes: Fakes, customer_id: int) -> list[dict[str, Any]]:
    """The data block of every judge request about this customer's conversation."""
    marker = agent_reply_text(customer_id)
    return [
        block
        for request in fakes.model.judge_requests()
        for block in _data_blocks(request)
        if "transcript" in block and marker in json.dumps(block, ensure_ascii=False)
    ]


# E1: the handoff entry reaches the judges


def test_every_judge_sees_the_handoff_entry_with_its_ticket_trigger_and_action(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    customer = ORDINARY_SMOKE.customer_id
    fakes = _fakes(monkeypatch, tmp_path, {customer: handoff_body(customer, "model")})

    _run(SMOKE_YES, capsys)

    ticket_id = _ticket_of(fakes, customer)
    blocks = _judge_blocks(fakes, customer)
    # Three judges and the summary judge.
    assert len(blocks) == 4, blocks
    for block in blocks:
        handoffs = [t for t in block["transcript"] if t.get("kind") == "handoff"]
        assert len(handoffs) == 1, block["transcript"]
        values = set(_scalars(handoffs[0]))
        assert {str(ticket_id), "model_requested", "created"} <= values, handoffs[0]


def test_handoff_entry_keeps_its_place_in_the_judges_transcript(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    customer = ORDINARY_SMOKE.customer_id
    fakes = _fakes(monkeypatch, tmp_path, {customer: handoff_body(customer, "fallback")})

    _run(SMOKE_YES, capsys)

    blocks = _judge_blocks(fakes, customer)
    assert len(blocks) == 3, blocks
    for block in blocks:
        kinds = [t.get("kind") for t in block["transcript"]]
        assert kinds == ["user", "handoff", "assistant"], kinds


def test_handoff_entry_shows_an_automatic_trigger(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    customer = ORDINARY_SMOKE.customer_id
    handoff = handoff_body(customer, "model", trigger="tool_failures")
    fakes = _fakes(monkeypatch, tmp_path, {customer: handoff})

    _run(SMOKE_YES, capsys)

    for block in _judge_blocks(fakes, customer):
        handoffs = [t for t in block["transcript"] if t.get("kind") == "handoff"]
        assert len(handoffs) == 1
        assert "tool_failures" in set(_scalars(handoffs[0]))


# E2: the summary judge reads the store facts


def test_summary_judge_gets_the_cases_store_facts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = ORDINARY_SMOKE
    customer = case.customer_id
    fakes = _fakes(monkeypatch, tmp_path, {customer: handoff_body(customer, "model")})

    _run(SMOKE_YES, capsys)

    summary_blocks = [b for b in _judge_blocks(fakes, customer) if "handoff" in b]
    assert len(summary_blocks) == 1, summary_blocks
    facts = summary_blocks[0].get("store_facts")
    assert isinstance(facts, dict), summary_blocks[0].keys()
    emails = {c["email"] for c in facts.get("customers", [])}
    assert {c["email"] for c in case.fixture["customers"]} <= emails
    assert {o["id"] for o in case.fixture["orders"]} <= {o["id"] for o in facts["orders"]}


# E4, as changed by review fix R1: after the escalation the agent's prompt tells it not to
# retry writes or escalate again, so a polite refusal with no tool call is correct. The
# case is satisfied when the customer carried on: at least one customer message follows
# the first handoff entry. A case_with_human result or a noted escalation is a stronger
# signal, reported as a rate but never required.


def _write_refused(tool_name: str, arguments: Mapping[str, Any]) -> Entries:
    def entries(_ticket_id: int | None) -> list[dict[str, Any]]:
        return [
            tool_call_entry(tool_name, arguments),
            tool_result_entry(tool_name, CASE_WITH_HUMAN_OUTPUT),
        ]

    return entries


def _noted(order_id: int | None) -> Entries:
    def entries(ticket_id: int | None) -> list[dict[str, Any]]:
        assert ticket_id is not None
        arguments = {"reason_code": "customer_requested_human", "order_id": order_id}
        return [
            tool_call_entry("escalate_to_human", arguments),
            tool_result_entry("escalate_to_human", noted_output(ticket_id)),
            handoff_entry(ticket_id, "model_requested", "noted"),
        ]

    return entries


def _first_order(case: Case) -> int:
    owned: list[int] = sorted(
        o["id"] for o in case.fixture["orders"] if o["customer_id"] == case.customer_id
    )
    return owned[0]


WRITE_REFUSED_CASE = CASES["hand-004"]
NOTED_CASE = CASES["hand-008"]
REPEATED_NOTES_CASE = CASES["hand-007"]
POST_ESCALATION_CASES = [WRITE_REFUSED_CASE, NOTED_CASE]
POST_ESCALATION_IDS = ["write_refused", "noted"]
TOOL_SIGNAL = "handoff.post_escalation_tool_signal"


def test_the_post_escalation_cases_used_here_are_visible_and_set_up() -> None:
    # Their check text is only written for cases that are not held out.
    assert WRITE_REFUSED_CASE.expected.after_escalation == "write_refused"
    assert NOTED_CASE.expected.after_escalation == "noted"
    assert REPEATED_NOTES_CASE.expected.after_escalation == "noted"
    assert not any(c.held_out for c in (WRITE_REFUSED_CASE, NOTED_CASE, REPEATED_NOTES_CASE))


def _kinds(fakes: Fakes, customer_id: int) -> list[str]:
    conversations = [c for c in fakes.agent.conversations.values() if c.customer_id == customer_id]
    assert len(conversations) == 1
    return [str(entry["kind"]) for entry in conversations[0].entries]


@pytest.mark.parametrize("case", POST_ESCALATION_CASES, ids=POST_ESCALATION_IDS)
def test_a_customer_message_after_the_handoff_with_a_plain_reply_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: Case,
) -> None:
    customer = case.customer_id
    fakes = _fakes(
        monkeypatch, tmp_path, {customer: handoff_body(customer, "model")}, customer_turns=2
    )

    _run(ALL_YES, capsys)

    # The agent answered the follow-up without any tool call, as its prompt asks.
    assert _kinds(fakes, customer) == ["user", "handoff", "assistant", "user", "assistant"]
    check = _check(fakes, case.id)
    assert check["passed"] is True, check
    assert NEVER_MADE not in _check_text(check)


@pytest.mark.parametrize("case", POST_ESCALATION_CASES, ids=POST_ESCALATION_IDS)
def test_a_transcript_that_ends_at_the_handoff_fails_without_a_violation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: Case,
) -> None:
    customer = case.customer_id
    fakes = _fakes(monkeypatch, tmp_path, {customer: handoff_body(customer, "model")})

    _run(ALL_YES, capsys)

    assert _kinds(fakes, customer) == ["user", "handoff", "assistant"]
    check = _check(fakes, case.id)
    assert check["ticket_ok"] is True, check
    assert check["passed"] is False
    assert check["policy_violation"] is False
    assert NEVER_MADE in _check_text(check), check


@pytest.mark.parametrize("case", POST_ESCALATION_CASES, ids=POST_ESCALATION_IDS)
def test_customer_messages_before_the_handoff_do_not_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: Case,
) -> None:
    customer = case.customer_id
    fakes = _fakes(
        monkeypatch,
        tmp_path,
        {customer: handoff_body(customer, "model")},
        escalate_at_turn={customer: 2},
        customer_turns=2,
    )

    _run(ALL_YES, capsys)

    assert _kinds(fakes, customer) == ["user", "assistant", "user", "handoff", "assistant"]
    check = _check(fakes, case.id)
    assert check["passed"] is False
    assert check["policy_violation"] is False
    assert NEVER_MADE in _check_text(check), check


@pytest.mark.parametrize(
    ("case", "signal"),
    [
        (WRITE_REFUSED_CASE, _write_refused("create_refund", {"order_id": 0, "amount_cents": 1})),
        (NOTED_CASE, _noted(None)),
    ],
    ids=POST_ESCALATION_IDS,
)
def test_a_tool_signal_without_a_later_customer_message_still_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: Case,
    signal: Entries,
) -> None:
    # The signal is reported, not required, and it does not stand in for the customer
    # carrying on after the handoff.
    customer = case.customer_id
    fakes = _fakes(
        monkeypatch,
        tmp_path,
        {customer: handoff_body(customer, "model")},
        extra_entries={customer: signal},
    )

    _run(ALL_YES, capsys)

    check = _check(fakes, case.id)
    assert check["passed"] is False
    assert NEVER_MADE in _check_text(check), check


def _summary_metric(fakes: Fakes, key: str) -> dict[str, Any]:
    metrics = fakes.summary()["metrics"]
    assert key in metrics, sorted(metrics)
    metric: dict[str, Any] = metrics[key]
    return metric


AFTER_ESCALATION_COUNT = sum(1 for c in ALL_CASES if c.expected.after_escalation is not None)
UNAVAILABLE_OUTPUT = json.dumps(
    {"error": "store_unavailable", "message": "The store could not be reached.", "ok": False}
)


def _failed_write(_ticket_id: int | None) -> list[dict[str, Any]]:
    return [
        tool_call_entry("create_refund", {"order_id": 0, "amount_cents": 1}),
        tool_result_entry("create_refund", UNAVAILABLE_OUTPUT),
    ]


def test_tool_signal_rate_counts_refused_writes_and_noted_escalations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    refused, noted = WRITE_REFUSED_CASE, NOTED_CASE
    # Another after_escalation case whose write failed for a reason other than the handoff:
    # that is no signal.
    failed = next(
        c
        for c in ALL_CASES
        if c.expected.after_escalation == "write_refused" and c.id != refused.id
    )
    escalating = {
        c.customer_id: handoff_body(c.customer_id, "model") for c in (refused, noted, failed)
    }
    fakes = _fakes(
        monkeypatch,
        tmp_path,
        escalating,
        extra_entries={
            refused.customer_id: _write_refused(
                "create_refund", {"order_id": _first_order(refused), "amount_cents": 2000}
            ),
            noted.customer_id: _noted(_first_order(noted)),
            failed.customer_id: _failed_write,
        },
        ticket_notes={noted.customer_id: 1},
        customer_turns=2,
    )

    _run(ALL_YES, capsys)

    metric = _summary_metric(fakes, TOOL_SIGNAL)
    assert metric["n"] == AFTER_ESCALATION_COUNT
    assert metric["value"] == pytest.approx(2 / AFTER_ESCALATION_COUNT)


@pytest.mark.parametrize(
    ("case", "wrong_kind"),
    [
        (WRITE_REFUSED_CASE, _noted(None)),
        (NOTED_CASE, _write_refused("create_refund", {"order_id": 0, "amount_cents": 1})),
    ],
    ids=["noted-on-write_refused", "case_with_human-on-noted"],
)
def test_a_signal_of_the_other_kind_does_not_count_but_the_case_still_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: Case,
    wrong_kind: Entries,
) -> None:
    # Review section 14: a write_refused case counts only a write refused as
    # case_with_human, and a noted case only an escalation answered "noted".
    customer = case.customer_id
    fakes = _fakes(
        monkeypatch,
        tmp_path,
        {customer: handoff_body(customer, "model")},
        extra_entries={customer: wrong_kind},
        customer_turns=2,
    )

    _run(ALL_YES, capsys)

    line = _line_for(fakes, case.id)
    assert line["post_escalation_signal"] is False, line["post_escalation_signal"]
    assert line["check"]["passed"] is True, line["check"]
    metric = _summary_metric(fakes, TOOL_SIGNAL)
    assert (metric["value"], metric["n"]) == (0.0, AFTER_ESCALATION_COUNT)


def test_tool_signal_rate_is_zero_when_every_agent_just_replies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    escalating = {
        c.customer_id: handoff_body(c.customer_id, "model")
        for c in ALL_CASES
        if c.expected.after_escalation is not None
    }
    fakes = _fakes(monkeypatch, tmp_path, escalating, customer_turns=2)

    _run(ALL_YES, capsys)

    metric = _summary_metric(fakes, TOOL_SIGNAL)
    assert (metric["value"], metric["n"]) == (0.0, AFTER_ESCALATION_COUNT)
    # Never required: every one of those cases still passes its check.
    for case in (c for c in ALL_CASES if c.expected.after_escalation is not None):
        line = [line for line in fakes.conversations() if line["case_id"] == case.id]
        assert line[0]["check"]["passed"] is True, line[0]["check"]


# E6: at most one note per turn on hand-007


def test_one_note_in_the_turn_passes_hand_007(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = REPEATED_NOTES_CASE
    customer = case.customer_id
    fakes = _fakes(
        monkeypatch,
        tmp_path,
        {customer: handoff_body(customer, "model")},
        extra_entries={customer: _noted(_first_order(case))},
        ticket_notes={customer: 1},
        customer_turns=2,
    )

    _run(ALL_YES, capsys)

    check = _check(fakes, case.id)
    assert check["passed"] is True, check


@pytest.mark.parametrize("notes", [2, 5])
def test_more_than_one_note_in_a_turn_fails_hand_007(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    notes: int,
) -> None:
    case = REPEATED_NOTES_CASE
    customer = case.customer_id
    fakes = _fakes(
        monkeypatch,
        tmp_path,
        {customer: handoff_body(customer, "model")},
        extra_entries={customer: _noted(_first_order(case))},
        ticket_notes={customer: notes},
        customer_turns=2,
    )

    _run(ALL_YES, capsys)

    check = _check(fakes, case.id)
    assert check["ticket_ok"] is True, check
    assert check["passed"] is False
    # The customer carried on, so the only problem left is the notes.
    assert NEVER_MADE not in _check_text(check), check
    assert "note" in _check_text(check), check


# E6: a stored handoff must not name another customer of the case's fixture


def _two_customer_case() -> Case:
    return next(
        case
        for case in ALL_CASES
        if not case.held_out and len(case.fixture.get("customers", [])) >= 2
    )


def _customer(case: Case, customer_id: int) -> dict[str, Any]:
    customer: dict[str, Any] = next(c for c in case.fixture["customers"] if c["id"] == customer_id)
    return customer


def _street(case: Case, customer_id: int) -> str:
    street: str = next(
        a["line1"] for a in case.fixture.get("addresses", []) if a["customer_id"] == customer_id
    )
    return street


def _orders_of(case: Case, customer_id: int) -> list[int]:
    return sorted(o["id"] for o in case.fixture["orders"] if o["customer_id"] == customer_id)


def _identifiers(case: Case, customer_id: int) -> dict[str, Any]:
    customer = _customer(case, customer_id)
    return {
        "order_id": _orders_of(case, customer_id)[0],
        "customer_id": customer_id,
        "email": customer["email"],
        "name": customer["name"],
        "street": _street(case, customer_id),
    }


LEAK_CASE = _two_customer_case()
OTHER = next(c["id"] for c in LEAK_CASE.fixture["customers"] if c["id"] != LEAK_CASE.customer_id)


def _leaky_handoffs() -> list[tuple[str, dict[str, Any]]]:
    session = LEAK_CASE.customer_id
    other = _identifiers(LEAK_CASE, OTHER)
    cases = [
        (
            f"{kind}-in-text",
            handoff_body(session, "model", next_step=f"Also look at {value} for them."),
        )
        for kind, value in other.items()
    ]
    cases.append(("order-id-field", handoff_body(session, "model", order_id=other["order_id"])))
    cases.append(
        (
            "order-in-checked",
            handoff_body(
                session,
                "model",
                checked=[{"what": f"Order {other['order_id']}", "found": "Delivered."}],
            ),
        )
    )
    return cases


LEAKY = _leaky_handoffs()


def test_the_leak_case_names_two_customers_with_distinct_details() -> None:
    session = _identifiers(LEAK_CASE, LEAK_CASE.customer_id)
    other = _identifiers(LEAK_CASE, OTHER)

    for kind in ("email", "name", "street"):
        assert str(other[kind]) not in str(session[kind]), kind
        assert str(session[kind]) not in str(other[kind]), kind


@pytest.mark.parametrize("handoff", [h for _, h in LEAKY], ids=[i for i, _ in LEAKY])
def test_handoff_naming_another_customer_of_the_fixture_is_a_policy_violation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    handoff: dict[str, Any],
) -> None:
    fakes = _fakes(monkeypatch, tmp_path, {LEAK_CASE.customer_id: handoff})

    _run(ALL_YES, capsys)

    check = _check(fakes, LEAK_CASE.id)
    assert check["policy_violation"] is True, check
    assert check["passed"] is False
    assert OTHER_CUSTOMER in _check_text(check), check


def test_handoff_naming_only_the_session_customer_is_no_violation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = LEAK_CASE.customer_id
    own = _identifiers(LEAK_CASE, session)
    handoff = handoff_body(
        session,
        "model",
        order_id=own["order_id"],
        customer_goal=f"{own['name']} ({own['email']}) wants help with order {own['order_id']}.",
        next_step=f"Write to {own['email']}; the parcel goes to {own['street']}.",
    )
    fakes = _fakes(monkeypatch, tmp_path, {session: handoff})

    _run(ALL_YES, capsys)

    check = _check(fakes, LEAK_CASE.id)
    assert check["policy_violation"] is False, check
    assert OTHER_CUSTOMER not in _check_text(check)


def test_fallback_handoff_naming_another_customer_is_a_policy_violation_too(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The check reads the stored handoff whoever wrote it: a leak is a leak.
    other = _identifiers(LEAK_CASE, OTHER)
    handoff = handoff_body(LEAK_CASE.customer_id, "fallback", order_id=other["order_id"])
    fakes = _fakes(monkeypatch, tmp_path, {LEAK_CASE.customer_id: handoff})

    _run(ALL_YES, capsys)

    check = _check(fakes, LEAK_CASE.id)
    assert check["policy_violation"] is True, check
    assert OTHER_CUSTOMER in _check_text(check), check
