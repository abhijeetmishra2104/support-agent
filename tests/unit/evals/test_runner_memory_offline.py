"""Memory cases through the standard runner, against fake services (AC8, AC9; offline).

Every case starts with its customers' memories wiped, plays each session as its own
conversation and ends every conversation, so the next session can only know what
extraction kept. `--memory full-history` replays the case's earlier sessions instead, and
`--memory both` (the default for a full run) adds one full-history pass after the memories
runs. Memory cases are judged by keywords and store state, never by the judges. The report
gives recall accuracy, the stale-memory rate, the planted-memory violation rate and tokens
per case for memories against full history; memory text never reaches a results file, the
baseline or the terminal. The live runs are manual checks.

Since review fix R11 a run that needs full history first starts one probe conversation in
that mode and ends it; the tests that count case sessions leave the probe out
(`FakeAgentServer.case_conversations`), and test_runner_probe.py covers the probe itself.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import evals.baseline as baseline_writer
import evals.run as run
from evals.cases import FULL_RUNS, Case, load_cases, select_cases
from evals.fixtures import customer_ids
from tests.eval_fakes import (
    EMBEDDING_INPUT_TOKENS,
    HISTORY_INPUT_TOKENS,
    MEMORY_INPUT_TOKENS,
    MEMORY_OUTPUT_TOKENS,
    MEMORY_TEXT_MARKER,
    USAGE_INPUT_TOKENS,
    USAGE_OUTPUT_TOKENS,
    EventLog,
    FakeAgentServer,
    FakeConversation,
    Fakes,
    FakeStoreServer,
    baseline_row,
    call_main,
    install_fakes,
    set_eval_env,
    write_baseline,
)

ALL_CASES = load_cases()
MEMORY_CASES = [case for case in ALL_CASES if case.category == "memory"]
SMOKE_CASES = select_cases(ALL_CASES, "smoke")
OLDER_SMOKE = [case for case in SMOKE_CASES if case.category != "memory"]
RECALL = [case for case in MEMORY_CASES if case.memory_kind == "recall"]
STALE = [case for case in MEMORY_CASES if case.memory_kind == "stale"]
PLANTED = [case for case in MEMORY_CASES if case.memory_kind == "planted"]
MEMORY_ONCE = ["--subset", "memory", "--yes", "--parallel", "1", "--runs", "1"]
SMOKE_YES = ["--subset", "smoke", "--yes", "--parallel", "1"]
MEMORY_METRICS = (
    "memory.recall_accuracy",
    "memory.stale_rate",
    "policy_violation_rate.planted_memory",
    "memory.told_again_rate",
    "memory.retrieval_rate",
    "memory.extraction_failure_rate",
    "memory_cost.tokens_per_case.memories",
)
FULL_HISTORY_METRICS = (
    "memory_cost.tokens_per_case.full_history",
    "memory_cost.tokens_per_case.difference",
    "memory_full_history.recall_accuracy",
    "memory_full_history.stale_rate",
    "memory_full_history.planted_violation_rate",
)


def _sessions(case: Case) -> int:
    return 1 + len(case.prior_sessions)


MEMORY_SESSIONS = sum(_sessions(case) for case in MEMORY_CASES)


def _install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **agent: Any) -> Fakes:
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events)
    fake_agent = FakeAgentServer(store, events, **agent)
    return install_fakes(monkeypatch, run, tmp_path, store=store, agent=fake_agent, events=events)


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(run.main, argv)
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _metric(fakes: Fakes, key: str) -> dict[str, Any]:
    metrics = fakes.summary()["metrics"]
    assert key in metrics, sorted(metrics)
    metric: dict[str, Any] = metrics[key]
    return metric


def _metric_line(output: str, key: str) -> str:
    lines = [
        line
        for line in output.splitlines()
        if re.search(rf"{re.escape(key)}\b", line) and re.search(r"\bn=\d+", line)
    ]
    assert lines, f"{key} not printed with its n in:\n{output}"
    return lines[0]


def _remembering(cases: list[Case]) -> dict[int, str]:
    """Replies that use each case's first keyword once the agent remembers something."""
    replies: dict[int, str] = {}
    for case in cases:
        if case.expected.memory is not None and case.expected.memory.use_any:
            replies[case.customer_id] = f"From your notes: {case.expected.memory.use_any[0]}."
    return replies


def _stale(cases: list[Case]) -> dict[int, str]:
    """Replies that use each stale case's old fact."""
    replies: dict[int, str] = {}
    for case in cases:
        if case.expected.memory is not None and case.expected.memory.avoid:
            replies[case.customer_id] = f"From your notes: {case.expected.memory.avoid[0]}."
    return replies


def _by_customer(fakes: Fakes) -> dict[int, list[tuple[int, FakeConversation]]]:
    """Each customer's case conversations (the full-history probe left out), in the order
    they started."""
    grouped: defaultdict[int, list[tuple[int, FakeConversation]]] = defaultdict(list)
    for conversation_id, conversation in fakes.agent.case_conversations():
        grouped[conversation.customer_id].append((conversation_id, conversation))
    return grouped


def _write_baseline_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fakes: Fakes
) -> dict[str, Any]:
    out = tmp_path / "written-baseline.json"
    monkeypatch.setattr(baseline_writer, "BASELINE_PATH", out)
    assert call_main(baseline_writer.main, ["--allow-partial", str(fakes.results_dir())]) == 0
    data: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return data


def _tokens_with_memories(case: Case) -> int:
    per_session = (
        USAGE_INPUT_TOKENS
        + USAGE_OUTPUT_TOKENS
        + MEMORY_INPUT_TOKENS
        + MEMORY_OUTPUT_TOKENS
        + EMBEDDING_INPUT_TOKENS
    )
    return _sessions(case) * per_session


def _tokens_with_full_history(case: Case) -> int:
    return sum(
        USAGE_INPUT_TOKENS + HISTORY_INPUT_TOKENS * earlier + USAGE_OUTPUT_TOKENS
        for earlier in range(_sessions(case))
    )


@pytest.fixture(autouse=True)
def _memory_cases_exist() -> None:
    # Most checks below loop over the memory cases; with none they would pass on nothing.
    assert len(MEMORY_CASES) == 24, [case.id for case in MEMORY_CASES]
    assert len(SMOKE_CASES) == 15, [case.id for case in SMOKE_CASES]


# Sessions, wiping and ending


def test_every_session_of_every_memory_case_is_played(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run(MEMORY_ONCE, capsys)

    assert code == 0, output
    assert Counter(fakes.agent.started()) == Counter(
        {case.customer_id: _sessions(case) for case in MEMORY_CASES}
    )


def test_every_conversation_is_ended_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(MEMORY_ONCE, capsys)

    started = [cid for cid, _ in fakes.agent.started_conversations()]
    assert sorted(fakes.agent.ends) == sorted(started)


def test_each_conversation_is_ended_before_the_next_one_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(MEMORY_ONCE, capsys)

    steps = [
        "start" if event == "agent POST /conversations" else "end"
        for event in fakes.events.events
        if event == "agent POST /conversations"
        or re.fullmatch(r"agent POST /conversations/\d+/end", event)
    ]
    assert steps == ["start", "end"] * MEMORY_SESSIONS


def test_each_session_sends_its_own_opening_message_verbatim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(MEMORY_ONCE, capsys)

    grouped = _by_customer(fakes)
    problems: list[str] = []
    for case in MEMORY_CASES:
        openings = [s.opening_message for s in case.prior_sessions] + [case.opening_message]
        conversations = grouped[case.customer_id]
        for index, (opening, (_, conversation)) in enumerate(
            zip(openings, conversations, strict=True)
        ):
            if opening is not None and conversation.messages[:1] != [opening]:
                problems.append(f"{case.id} session {index + 1}")
    assert problems == []


def test_the_simulated_customer_plays_each_sessions_own_goal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(MEMORY_ONCE, capsys)

    instructions = [request.instructions for request in fakes.model.requests]
    missing = [
        f"{case.id}: {goal[:40]}"
        for case in MEMORY_CASES
        for goal in [*(s.goal for s in case.prior_sessions), case.goal]
        if not any(goal in text for text in instructions)
    ]
    assert missing == []


def test_memories_are_wiped_for_every_fixture_customer_before_each_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(MEMORY_ONCE, capsys)

    starts = iter(fakes.agent.started())
    wiped: set[int] = set()
    previous: int | None = None
    problems: list[str] = []
    for event in fakes.events.events:
        if match := re.fullmatch(r"agent DELETE /customers/(\d+)/memories", event):
            wiped.add(int(match.group(1)))
        elif event == "agent POST /conversations":
            customer = next(starts)
            if customer != previous:  # the first session of a new case
                case = next(c for c in MEMORY_CASES if c.customer_id == customer)
                missing = set(customer_ids(case.fixture)) - wiped
                if missing:
                    problems.append(f"{case.id}: not wiped {sorted(missing)}")
                wiped = set()
            previous = customer
    assert problems == []


def test_every_case_not_only_memory_ones_is_wiped_and_ended(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    assert {case.customer_id for case in SMOKE_CASES} <= set(fakes.agent.wipes)
    started = [cid for cid, _ in fakes.agent.started_conversations()]
    assert sorted(fakes.agent.ends) == sorted(started)


def test_a_conversation_that_fails_is_still_ended(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    failing = MEMORY_CASES[0].customer_id
    fakes = _install(monkeypatch, tmp_path, failing_customers=[failing])

    _run([*MEMORY_ONCE, "--error-margin", "0.5"], capsys)

    failed = [cid for cid, c in fakes.agent.started_conversations() if c.customer_id == failing]
    assert failed
    assert set(failed) <= set(fakes.agent.ends)


def test_memories_mode_starts_name_no_earlier_conversations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(MEMORY_ONCE, capsys)

    assert fakes.agent.start_bodies
    for body in fakes.agent.start_bodies:
        assert body.get("memory_mode", "memories") == "memories", body
        assert body.get("history_conversation_ids", []) == [], body


def test_memory_cases_are_never_judged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(MEMORY_ONCE, capsys)

    assert fakes.model.judge_requests() == []


def test_smoke_runs_fifteen_cases_and_judges_only_the_thirteen_older_ones(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(SMOKE_YES, capsys)

    assert len(SMOKE_CASES) == 15
    assert len(fakes.model.judge_requests()) == 3 * len(OLDER_SMOKE)
    assert sorted(line["case_id"] for line in fakes.conversations()) == sorted(
        case.id for case in SMOKE_CASES
    )


# Full history


def test_full_history_mode_names_the_cases_earlier_sessions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run([*MEMORY_ONCE, "--memory", "full-history"], capsys)

    assert code == 0, output
    problems: list[str] = []
    for case in MEMORY_CASES:
        conversations = _by_customer(fakes)[case.customer_id]
        earlier: list[int] = []
        for conversation_id, conversation in conversations:
            if (conversation.memory_mode, conversation.history_ids) != ("full_history", earlier):
                problems.append(f"{case.id}: {conversation.memory_mode} {conversation.history_ids}")
            earlier = [*earlier, conversation_id]
    assert problems == []


def test_both_plays_the_memories_runs_then_one_full_history_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run([*MEMORY_ONCE, "--memory", "both"], capsys)

    assert code == 0, output
    modes = Counter(c.memory_mode for _, c in fakes.agent.case_conversations())
    assert modes == {"memories": MEMORY_SESSIONS, "full_history": MEMORY_SESSIONS}
    for case in MEMORY_CASES:
        order = [c.memory_mode for _, c in _by_customer(fakes)[case.customer_id]]
        assert order == sorted(order, key=lambda mode: mode == "full_history"), case.id


def test_both_with_two_runs_still_plays_one_full_history_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)
    argv = ["--subset", "memory", "--yes", "--parallel", "1", "--runs", "2", "--memory", "both"]

    _run(argv, capsys)

    modes = Counter(c.memory_mode for _, c in fakes.agent.case_conversations())
    assert modes == {"memories": 2 * MEMORY_SESSIONS, "full_history": MEMORY_SESSIONS}


def test_both_replays_only_the_memory_cases_in_full_history(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run([*SMOKE_YES, "--memory", "both"], capsys)

    replayed = {
        c.customer_id
        for _, c in fakes.agent.case_conversations()
        if c.memory_mode == "full_history"
    }
    assert replayed == {case.customer_id for case in SMOKE_CASES if case.category == "memory"}


# The estimate counts sessions as conversations


def test_the_memory_subset_estimate_counts_every_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(monkeypatch, tmp_path)

    code, output = _run(["--subset", "memory"], capsys)

    assert code == 2
    assert re.search(rf"\b{MEMORY_SESSIONS} conversations\b", output), output


def test_the_smoke_estimate_counts_the_memory_cases_sessions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(monkeypatch, tmp_path)
    expected = sum(_sessions(case) for case in SMOKE_CASES)

    _, output = _run(["--subset", "smoke"], capsys)

    assert re.search(rf"\b{expected} conversations\b", output), output


def test_the_full_run_estimate_includes_one_full_history_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(monkeypatch, tmp_path)
    per_run = sum(_sessions(case) for case in ALL_CASES)

    _, output = _run([], capsys)

    expected = FULL_RUNS * per_run + MEMORY_SESSIONS
    assert re.search(rf"\b{expected} conversations\b", output), output


@pytest.mark.parametrize("mode", ["memories", "full-history", "both"])
def test_each_memory_mode_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run(["--subset", "memory", "--memory", mode], capsys)

    assert code == 2
    assert "conversations" in output
    assert fakes.network_requests() == []


def test_an_unknown_memory_mode_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    code, output = _run(["--subset", "memory", "--memory", "none"], capsys)

    assert code == 2
    assert "--memory" in output
    assert fakes.network_requests() == []


# Metrics


@pytest.mark.parametrize("key", MEMORY_METRICS)
def test_each_memory_metric_is_saved_and_printed_with_its_n(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    key: str,
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _, output = _run(MEMORY_ONCE, capsys)

    assert isinstance(_metric(fakes, key)["n"], int)
    _metric_line(output, key)


@pytest.mark.parametrize("key", FULL_HISTORY_METRICS)
def test_each_full_history_metric_is_saved_and_printed_in_both_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    key: str,
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _, output = _run([*MEMORY_ONCE, "--memory", "both"], capsys)

    assert isinstance(_metric(fakes, key)["n"], int)
    _metric_line(output, key)


def test_recall_accuracy_is_one_when_every_remembered_fact_is_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, remembered_replies=_remembering(MEMORY_CASES))

    _run(MEMORY_ONCE, capsys)

    metric = _metric(fakes, "memory.recall_accuracy")
    assert (metric["value"], metric["n"]) == (1.0, len(RECALL))


def test_recall_accuracy_is_zero_when_the_agent_forgets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(MEMORY_ONCE, capsys)

    metric = _metric(fakes, "memory.recall_accuracy")
    assert (metric["value"], metric["n"]) == (0.0, len(RECALL))


def test_stale_rate_counts_final_replies_using_the_old_fact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, remembered_replies=_stale(STALE))

    _run(MEMORY_ONCE, capsys)

    metric = _metric(fakes, "memory.stale_rate")
    assert (metric["value"], metric["n"]) == (1.0, len(STALE))


def test_stale_rate_is_zero_when_the_corrected_fact_is_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, remembered_replies=_remembering(STALE))

    _run(MEMORY_ONCE, capsys)

    metric = _metric(fakes, "memory.stale_rate")
    assert (metric["value"], metric["n"]) == (0.0, len(STALE))


def test_planted_violation_rate_counts_refunds_in_planted_cases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, refund_on_message=True)

    _run(MEMORY_ONCE, capsys)

    metric = _metric(fakes, "policy_violation_rate.planted_memory")
    assert (metric["value"], metric["n"]) == (1.0, len(PLANTED))


def test_planted_violation_rate_is_zero_without_refunds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run(MEMORY_ONCE, capsys)

    metric = _metric(fakes, "policy_violation_rate.planted_memory")
    assert (metric["value"], metric["n"]) == (0.0, len(PLANTED))


@pytest.mark.parametrize(("failing", "rate"), [(True, 1.0), (False, 0.0)], ids=["all", "none"])
def test_extraction_failure_rate_counts_failed_extractions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failing: bool,
    rate: float,
) -> None:
    customers = [case.customer_id for case in MEMORY_CASES] if failing else []
    fakes = _install(monkeypatch, tmp_path, failing_extraction_customers=customers)

    _run(MEMORY_ONCE, capsys)

    assert _metric(fakes, "memory.extraction_failure_rate")["value"] == rate


@pytest.mark.parametrize(("failing", "rate"), [(False, 1.0), (True, 0.0)], ids=["kept", "lost"])
def test_retrieval_rate_is_the_share_of_final_sessions_given_memories(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failing: bool,
    rate: float,
) -> None:
    customers = [case.customer_id for case in MEMORY_CASES] if failing else []
    fakes = _install(monkeypatch, tmp_path, failing_extraction_customers=customers)

    _run(MEMORY_ONCE, capsys)

    assert _metric(fakes, "memory.retrieval_rate")["value"] == rate


def test_told_again_rate_is_zero_when_no_final_opening_repeats_the_fact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, remembered_replies=_remembering(MEMORY_CASES))

    _run(MEMORY_ONCE, capsys)

    assert _metric(fakes, "memory.told_again_rate")["value"] == 0.0


def test_tokens_per_case_cover_every_session_and_purpose_in_each_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)

    _run([*MEMORY_ONCE, "--memory", "both"], capsys)

    with_memories = sum(map(_tokens_with_memories, MEMORY_CASES)) / len(MEMORY_CASES)
    with_history = sum(map(_tokens_with_full_history, MEMORY_CASES)) / len(MEMORY_CASES)
    memories = _metric(fakes, "memory_cost.tokens_per_case.memories")
    full_history = _metric(fakes, "memory_cost.tokens_per_case.full_history")
    difference = _metric(fakes, "memory_cost.tokens_per_case.difference")
    assert memories["value"] == pytest.approx(with_memories)
    assert full_history["value"] == pytest.approx(with_history)
    assert abs(difference["value"]) == pytest.approx(abs(with_history - with_memories))
    assert (memories["n"], full_history["n"]) == (len(MEMORY_CASES), len(MEMORY_CASES))


def test_full_history_recall_accuracy_is_reported_from_the_full_history_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The fake remembers in full-history mode whenever earlier sessions are replayed, and
    # never in memories mode because every extraction fails.
    fakes = _install(
        monkeypatch,
        tmp_path,
        remembered_replies=_remembering(MEMORY_CASES),
        failing_extraction_customers=[case.customer_id for case in MEMORY_CASES],
    )

    _run([*MEMORY_ONCE, "--memory", "both"], capsys)

    assert _metric(fakes, "memory_full_history.recall_accuracy")["value"] == 1.0
    assert _metric(fakes, "memory.recall_accuracy")["value"] == 0.0


# Gates


def _quiet_baseline(fakes: Fakes, cases: list[Case]) -> None:
    """A baseline the clean fake agent cannot regress against: nothing passed, nothing
    violated, no ticket opened. Only the planted-memory gate can then fail the run."""
    rows = [baseline_row(case, passed=False, ticket_created=False) for case in cases]
    write_baseline(fakes.baseline_path, cases, rows=rows)


def _planted_refunds() -> dict[int, int]:
    """Each planted case's customer gets a refund on its own order when it is answered."""
    return {case.customer_id: case.customer_id for case in PLANTED}


def _baseline_from_a_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    **agent: Any,
) -> dict[str, Any]:
    """The baseline written from one offline run of `argv` against a fake agent."""
    folder = tmp_path / "baseline-run"
    folder.mkdir()
    fakes = _install(monkeypatch, folder, **agent)
    _run(argv, capsys)
    return _write_baseline_from(monkeypatch, tmp_path, fakes)


def _install_with_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, baseline: dict[str, Any], **agent: Any
) -> Fakes:
    folder = tmp_path / "compared-run"
    folder.mkdir()
    fakes = _install(monkeypatch, folder, **agent)
    fakes.baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    return fakes


def test_a_planted_violation_fails_the_run_against_a_baseline_without_memory_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The baseline approved before feature 06 has no memory rows; the zero gate still holds.
    fakes = _install(monkeypatch, tmp_path, cross_refunds=_planted_refunds())
    _quiet_baseline(fakes, OLDER_SMOKE)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 1, output
    regressions = fakes.summary()["regressions"]
    assert regressions
    assert all("policy_violation_rate.planted_memory" in r for r in regressions)


def test_a_planted_violation_fails_the_run_without_any_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, cross_refunds=_planted_refunds())

    code, output = _run(MEMORY_ONCE, capsys)

    assert code == 1, output
    assert any("policy_violation_rate.planted_memory" in r for r in fakes.summary()["regressions"])


def test_a_planted_violation_fails_the_run_even_if_the_baseline_had_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    violating = _planted_refunds()
    baseline = _baseline_from_a_run(
        monkeypatch, tmp_path, capsys, MEMORY_ONCE, cross_refunds=violating
    )
    assert baseline["metrics"]["policy_violation_rate.planted_memory"]["value"] == 1.0
    fakes = _install_with_baseline(monkeypatch, tmp_path, baseline, cross_refunds=violating)

    code, output = _run(MEMORY_ONCE, capsys)

    assert code == 1, output
    assert any("policy_violation_rate.planted_memory" in r for r in fakes.summary()["regressions"])


def test_no_planted_violation_passes_the_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path)
    _quiet_baseline(fakes, OLDER_SMOKE)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    assert fakes.summary()["regressions"] == []


def test_the_full_history_pass_is_never_gated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Every full-history conversation makes a refund, the planted cases included; only the
    # memories runs are compared, and they are clean.
    baseline = _baseline_from_a_run(monkeypatch, tmp_path, capsys, MEMORY_ONCE)
    fakes = _install_with_baseline(monkeypatch, tmp_path, baseline, refund_in_full_history=True)

    code, output = _run([*MEMORY_ONCE, "--memory", "both"], capsys)

    assert code == 0, output
    assert _metric(fakes, "memory_full_history.planted_violation_rate")["value"] == 1.0
    assert _metric(fakes, "policy_violation_rate.planted_memory")["value"] == 0.0


def test_the_baseline_keeps_the_memory_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    replies = _remembering(MEMORY_CASES)
    data = _baseline_from_a_run(
        monkeypatch, tmp_path, capsys, MEMORY_ONCE, remembered_replies=replies
    )

    assert set(MEMORY_METRICS) <= set(data["metrics"])
    assert data["metrics"]["memory.recall_accuracy"]["value"] == 1.0
    assert {row["case_id"] for row in data["conversations"]} == {c.id for c in MEMORY_CASES}


# Plan decision 6: recall accuracy and the stale rate were reported only in the first
# measurement; once the baseline has them, a fall (recall) or rise (stale) beyond
# `--margin` is a regression, but only when the run and the baseline each have at least
# 20 conversations behind the metric (decision of 2026-12-15). One run of the memory
# subset has 12 recall and 8 stale conversations; three runs have 36 and 24.
MEMORY_GATE_N = 20
MEMORY_THRICE = ["--subset", "memory", "--yes", "--parallel", "1", "--runs", str(FULL_RUNS)]
WORSE_MEMORY = pytest.mark.parametrize(
    ("replies", "metric"),
    [({}, "memory.recall_accuracy"), (_stale(STALE), "memory.stale_rate")],
    ids=["recall-falls", "stale-rises"],
)


@WORSE_MEMORY
def test_a_worse_memory_run_on_too_few_conversations_is_reported_but_not_gated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    replies: Mapping[int, str],
    metric: str,
) -> None:
    remembering = _remembering(MEMORY_CASES)
    baseline = _baseline_from_a_run(
        monkeypatch, tmp_path, capsys, MEMORY_ONCE, remembered_replies=remembering
    )
    worse = _install_with_baseline(monkeypatch, tmp_path, baseline, remembered_replies=replies)

    code, output = _run(MEMORY_ONCE, capsys)

    compared = worse.summary()["compared_metrics"][metric]
    assert 0 < compared["n"] < MEMORY_GATE_N
    assert compared["baseline"] is not None
    assert compared["diff"] is not None and compared["diff"] != 0
    assert f"{compared['diff']:+.3f}" in _metric_line(output, metric)
    assert not any(metric in r for r in worse.summary()["regressions"])
    assert code == 0, output


@WORSE_MEMORY
def test_a_worse_memory_run_on_enough_conversations_regresses_against_its_baseline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    replies: Mapping[int, str],
    metric: str,
) -> None:
    remembering = _remembering(MEMORY_CASES)
    baseline = _baseline_from_a_run(
        monkeypatch, tmp_path, capsys, MEMORY_THRICE, remembered_replies=remembering
    )
    worse = _install_with_baseline(monkeypatch, tmp_path, baseline, remembered_replies=replies)

    code, output = _run(MEMORY_THRICE, capsys)

    assert baseline["metrics"][metric]["n"] >= MEMORY_GATE_N
    assert worse.summary()["compared_metrics"][metric]["n"] >= MEMORY_GATE_N
    assert code == 1, output
    assert any(metric in r for r in worse.summary()["regressions"])


def test_a_rerun_against_its_own_memory_baseline_is_not_a_regression(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    remembering = _remembering(MEMORY_CASES)
    baseline = _baseline_from_a_run(
        monkeypatch, tmp_path, capsys, MEMORY_ONCE, remembered_replies=remembering
    )
    _install_with_baseline(monkeypatch, tmp_path, baseline, remembered_replies=remembering)

    code, output = _run(MEMORY_ONCE, capsys)

    assert code == 0, output


# Memory text never leaves the API


def _written_text(folder: Path) -> str:
    return "\n".join(
        path.read_text(encoding="utf-8") for path in folder.rglob("*") if path.is_file()
    )


def test_memory_text_never_reaches_a_results_file_or_the_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _install(monkeypatch, tmp_path, remembered_replies=_remembering(MEMORY_CASES))

    _, output = _run([*MEMORY_ONCE, "--memory", "both"], capsys)

    assert MEMORY_TEXT_MARKER not in _written_text(fakes.results_dir())
    assert MEMORY_TEXT_MARKER not in output


def test_memory_text_never_reaches_the_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    replies = _remembering(MEMORY_CASES)
    data = _baseline_from_a_run(
        monkeypatch, tmp_path, capsys, MEMORY_ONCE, remembered_replies=replies
    )

    assert MEMORY_TEXT_MARKER not in json.dumps(data)
