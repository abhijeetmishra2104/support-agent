"""`python -m evals.run`: run the eval suite and compare it with the baseline.

    python -m evals.run [--subset {smoke,all,memory} | --cases-from RESULTS_DIR]
                        [--runs N] [--parallel N]
                        [--memory {memories,full-history,both} | --memory-off]
                        [--margin F] [--violation-margin F] [--error-margin F]
                        [--baseline PATH] [--yes]

It first prints how many conversations it would run and what they would cost, and without
--yes stops there, before building any client or contacting anything. With --yes it checks
both services, then for each run: loads every selected case's fixture in one
`POST /admin/load`, snapshots each case's customers, plays the conversations in parallel,
checks the store state, runs the judges, prices the agent's usage, and writes one record
per conversation. When a conversation opened a ticket, the runner reads that ticket's
structured summary from the store; a model-written one also goes to the summary judge. It
ends with the metrics against the baseline and the failed cases.

Every case starts with its customers' memories deleted, and every conversation is ended
(`POST /conversations/{id}/end`), which runs the agent's memory extraction. A memory case
(feature 06) plays each of its sessions as its own conversation, ending each before the
next starts, and is checked once over all of them: the store across every session, and
keywords in the final session's replies. Memory cases are never judged. `--memory` says
how memory cases learn about their earlier sessions: from extracted memories (the gated
runs), from the full transcripts replayed (`full-history`), or both, which adds one
reported-only full-history pass after the runs; `both` is the default for `--subset all`.
The estimate counts every session as a conversation.

The comparison with the baseline is like for like: it covers only the cases that have
baseline rows, so cases added since the baseline was made are printed but never counted
against it. A metric the baseline file has no value for (an older baseline made before
the memory cases, for example) is printed without a baseline and cannot regress.

`--baseline PATH` compares with another baseline file, such as an OpenAI baseline taken
from history, instead of `evals/baseline.json` (which comes from the local model). The
default file may be missing, which means no comparison; a file named with `--baseline`
must exist and be valid, or the run does not start.

It writes test data into the store, so it refuses a BACKEND_URL whose host is not local
(localhost, 127.0.0.1, ::1 or the compose service name `backend`). The margins must be
between 0 and 1, and an existing baseline file must be valid (and a file named with
--baseline must exist), before anything is spent.

Exit codes: 0 finished with no regression; 1 regression against the baseline, a
planted-memory violation rate above 0 (with or without a baseline), or more than
--error-margin (default 0.05) of the case runs errored, so the run cannot be compared
(the full-history pass never counts here); 2 did not run (no --yes, missing setting or
price, bad margin, store not local, malformed baseline or a missing --baseline file, a
service down, admin routes off); 3 finished, within the error margin, but at least one
conversation, the full-history pass included, failed for infrastructure reasons, or the
agent refused full-history mode.

Full-history mode needs the agent started with ENABLE_EVAL_MODES=true; without it the
agent answers a full-history start with 422. So when the run needs that mode (`--memory
both` or `full-history` with memory cases selected), the runner probes it once, after
loading the first run's fixtures and before playing any case: it starts one full-history
conversation for a fixture customer, naming no earlier conversations and sending no
message, and ends it at once. The probe adds no result row. If the agent refuses it,
`both` plays the memories-mode runs as usual, skips the full-history pass and stays
comparable, while `full-history` plays nothing; either way the runner names the setting
and exits 3. A refusal during the cases themselves (the agent restarted mid-run) still
stops the full-history conversations at the first one, instead of playing on and counting
every one of them as an error.

Two options serve ablations (feature 11), runs that measure one change on its own.
`--cases-from RESULTS_DIR` plays exactly the cases an earlier run played (the `case_ids`
of its run.json), in dataset order, so a new condition covers the same cases as the runs
it is compared with. `--memory-off` starts every conversation with memory switched off:
the agent reads no memories, offers no memory tools and extracts nothing. Memory cannot
be measured without memory, so a selection holding memory cases is refused. The agent
accepts that mode only with ENABLE_EVAL_MODES=true, so the runner probes it once before
playing anything, as it does for full history; refused, nothing is played and it exits
3. Neither kind of run can become a baseline (`evals.baseline` refuses a memory-off run
outright and treats a `--cases-from` run as partial).

Sign-in (feature 12): the store client sends STORE_SERVICE_TOKEN (the development value
when unset) on every request, and the agent client signs in as each case's customer. Each
load gives every fixture customer one fresh random password, which the agent client then
signs in with. Neither the token, the passwords nor the session cookies are ever written to
the results folder or printed.
"""

import argparse
import contextlib
import dataclasses
import math
import secrets
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal
from urllib.parse import urlsplit

from agent.config import ConfigError
from agent.llm import ModelCallRecord, ModelClient, ModelUnavailable
from agent.schemas import ModelUsageOut, TranscriptOut
from evals.cases import (
    FULL_RUNS,
    Case,
    MemoryKind,
    Subset,
    load_cases,
    select_case_ids,
    select_cases,
)
from evals.checks.follow_through import has_unkept_announcement
from evals.checks.handoff import (
    Step,
    post_escalation_signal,
    with_other_customer_check,
    with_post_escalation,
)
from evals.checks.memory import MemoryCheck, check_memory, with_memory
from evals.checks.outcome import CheckResult, check_outcome
from evals.checks.reconcile import Change, merge_states, unattributed_changes
from evals.checks.state import StoreState
from evals.clients import (
    AdminRoutesDisabled,
    AgentApi,
    EvalApiError,
    EvalModesDisabled,
    MemoryMode,
    StoreApi,
    make_agent_api,
    make_store_api,
)
from evals.compare import (
    DEFAULT_ERROR_MARGIN,
    DEFAULT_MARGIN,
    DEFAULT_VIOLATION_MARGIN,
    BaselineError,
    compare,
    load_baseline,
    too_many_errors,
    zero_gate_regressions,
)
from evals.config import EvalSettings, display_url, load_settings
from evals.cost import (
    PriceConfig,
    TokenUse,
    UnknownModelPrice,
    cost_usd,
    estimate_run,
    load_prices,
)
from evals.fixtures import accounts, customer_ids, merge_fixtures, resolve_times, with_password
from evals.judges.judge import (
    JudgeInput,
    JudgeTurn,
    Verdict,
    VerdictJudge,
    judge_all,
    validation_status,
)
from evals.judges.summary import SummaryJudgeInput, judge_summary
from evals.metrics import (
    TOKENS_MEMORIES,
    VERDICT_JUDGES,
    ConversationRecord,
    HandoffSource,
    MemoryOutcome,
    Metric,
    compute_metrics,
    error_count,
    full_history_metrics,
    judge_errors,
)
from evals.model_calls import CallLog, make_judge_model
from evals.report import TOKEN_NOTE, format_failures, format_summary, format_unattributed
from evals.results import RUN_FILE, ResultsWriter, read_json
from evals.simulator import (
    Conversation,
    Simulator,
    SimulatorFailed,
    case_sessions,
    run_conversation,
)

# Printed when the agent answers a start in an eval mode with 422. Each names only its
# own mode, so the reader is not sent looking for the other one.
EVAL_MODES_OFF: Final[dict[MemoryMode, str]] = {
    "full_history": (
        "The agent API refused full-history mode (POST /conversations answered 422): start "
        "it with ENABLE_EVAL_MODES=true to replay earlier transcripts."
    ),
    "off": (
        "The agent API refused memory-off mode (POST /conversations answered 422): start "
        "it with ENABLE_EVAL_MODES=true to play conversations with memory switched off."
    ),
}
# What the conversations of each eval mode are called in the messages above.
EVAL_MODE_CONVERSATIONS: Final[dict[MemoryMode, str]] = {
    "full_history": "full-history",
    "off": "memory-off",
}
NO_MEMORY_WITHOUT_MEMORY: Final = (
    "Memory cannot be measured without memory: --memory-off plays single-session cases "
    "only, and this selection holds {count} memory case(s). Pick single-session cases "
    "with --cases-from."
)

EVALS_DIR: Final = Path(__file__).resolve().parent
REPO_ROOT: Final = EVALS_DIR.parent
# Module-level so tests can point them elsewhere: `main` looks them up when it runs, as it
# does the three factories imported above.
RESULTS_DIR: Path = EVALS_DIR / "results"
BASELINE_PATH: Path = EVALS_DIR / "baseline.json"
__all__ = [
    "BASELINE_PATH",
    "RESULTS_DIR",
    "main",
    "make_agent_api",
    "make_judge_model",
    "make_store_api",
]

RUNS_RANGE: Final = (1, 5)
PARALLEL_RANGE: Final = (1, 16)
DEFAULT_PARALLEL: Final = 4
DEFAULT_RUNS: Final = {"smoke": 1, "all": FULL_RUNS, "memory": 1}
# How memory cases learn about their earlier sessions (feature 06). "both" plays the gated
# runs with memories, then one full-history pass that is reported and never gated.
MemoryChoice = Literal["memories", "full-history", "both"]
MEMORY_CHOICES: Final[tuple[MemoryChoice, ...]] = ("memories", "full-history", "both")
DEFAULT_MEMORY: Final[dict[str, MemoryChoice]] = {
    "smoke": "memories",
    "all": "both",
    "memory": "memories",
}
# The agent API's usage rows for its handoff-summary calls (feature 05).
HANDOFF_PURPOSE: Final = "handoff"
HANDOFF_SOURCES: Final[tuple[HandoffSource, ...]] = ("model", "fallback")

# The runner loads fixtures into the store; only these hosts can be a developer's own.
LOCAL_STORE_HOSTS: Final = frozenset({"localhost", "127.0.0.1", "::1", "backend"})
# Random bytes in each load's customer password: 32 URL-safe characters, well inside the
# store's 8 to 128.
LOAD_PASSWORD_BYTES: Final = 24

EXIT_OK: Final = 0
EXIT_REGRESSION: Final = 1
EXIT_NOT_RUN: Final = 2
EXIT_INFRA_ERRORS: Final = 3


def _bounded_int(low: int, high: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        problem = f"must be a whole number from {low} to {high}"
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(problem) from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(problem)
        return value

    return parse


def _unit_interval(text: str) -> float:
    problem = "must be a number from 0 to 1"
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(problem) from None
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(problem)
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--subset",
        choices=("smoke", "all", "memory"),
        default="all",
        help="smoke: 15 cases run once (a quick check); all: every case, 3 runs (the default); "
        "memory: only the memory cases, run once",
    )
    selection.add_argument(
        "--cases-from",
        type=Path,
        default=None,
        metavar="RESULTS_DIR",
        help="play exactly the cases of an earlier run (its run.json case_ids), 3 runs",
    )
    parser.add_argument("--runs", type=_bounded_int(*RUNS_RANGE), default=None)
    parser.add_argument("--parallel", type=_bounded_int(*PARALLEL_RANGE), default=DEFAULT_PARALLEL)
    memory = parser.add_mutually_exclusive_group()
    memory.add_argument(
        "--memory",
        choices=MEMORY_CHOICES,
        default=None,
        help="how memory cases see earlier sessions (default: both for all, else memories)",
    )
    memory.add_argument(
        "--memory-off",
        action="store_true",
        help="play every conversation with memory switched off (an ablation; needs "
        "ENABLE_EVAL_MODES on the agent; single-session cases only)",
    )
    parser.add_argument("--margin", type=_unit_interval, default=DEFAULT_MARGIN)
    parser.add_argument("--violation-margin", type=_unit_interval, default=DEFAULT_VIOLATION_MARGIN)
    parser.add_argument(
        "--error-margin",
        type=_unit_interval,
        default=DEFAULT_ERROR_MARGIN,
        help="above this share of errored conversations the run is not compared and exits 1",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "baseline file to compare with (default: evals/baseline.json, where a missing "
            "file means no comparison; a file named here must exist and be valid)"
        ),
    )
    parser.add_argument("--yes", action="store_true", help="spend money and run")
    return parser


@dataclass(frozen=True)
class RunPlan:
    cases: list[Case]
    runs: int
    parallel: int
    subset: str
    margin: float
    violation_margin: float
    error_margin: float
    memory: MemoryChoice = "memories"
    # Every conversation started with memory switched off (an ablation, feature 11).
    memory_off: bool = False
    # The name of the results folder whose case list this run replays (never its path).
    cases_from: str | None = None

    @property
    def memory_cases(self) -> list[Case]:
        return [case for case in self.cases if case.category == "memory"]

    @property
    def full_history_pass(self) -> bool:
        """Whether one full-history pass of the memory cases follows the runs."""
        return self.memory == "both" and bool(self.memory_cases)

    @property
    def needs_full_history(self) -> bool:
        """Whether any conversation of the run is started in full-history mode."""
        return self.memory != "memories" and bool(self.memory_cases)

    @property
    def eval_mode(self) -> MemoryMode | None:
        """The eval mode the agent must accept for this run, if any."""
        if self.memory_off:
            return "off"
        return "full_history" if self.needs_full_history else None

    @property
    def recorded_memory_mode(self) -> str:
        """The memory mode as run.json and summary.json name it."""
        return "off" if self.memory_off else self.memory

    def conversations(self) -> int:
        """Every session the run plays, the full-history pass included."""
        played = self.runs * _sessions(self.cases)
        if self.full_history_pass:
            played += _sessions(self.memory_cases)
        return played


def _sessions(cases: Sequence[Case]) -> int:
    return sum(case.sessions for case in cases)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cases = _selected_cases(args.subset, args.cases_from)
    if isinstance(cases, str):
        print(f"Cannot start: {cases}.")
        return EXIT_NOT_RUN
    memory_cases = sum(1 for case in cases if case.category == "memory")
    if args.memory_off and memory_cases:
        print(NO_MEMORY_WITHOUT_MEMORY.format(count=memory_cases))
        return EXIT_NOT_RUN
    plan = RunPlan(
        cases=cases,
        runs=args.runs if args.runs is not None else DEFAULT_RUNS[args.subset],
        parallel=args.parallel,
        subset=args.subset,
        margin=args.margin,
        violation_margin=args.violation_margin,
        error_margin=args.error_margin,
        memory=_memory_choice(args.memory, args.subset, args.memory_off),
        memory_off=args.memory_off,
        cases_from=_folder_name(args.cases_from),
    )
    settings = load_settings()
    # The key is needed only to run: the estimate is useful without it.
    missing = _missing(("AGENT_MODEL", settings.agent_model), ("JUDGE_MODEL", settings.judge_model))
    if missing:
        print(f"Set {missing} before running the evals.")
        return EXIT_NOT_RUN
    if not is_local_store(settings.backend_url):
        print(
            f"Cannot start: BACKEND_URL {display_url(settings.backend_url)} is not a local "
            "store. The runner loads test data into the store, so the host must be one of "
            f"{', '.join(sorted(LOCAL_STORE_HOSTS))}."
        )
        return EXIT_NOT_RUN
    prices = load_prices()
    conversations = plan.conversations()
    try:
        estimate = estimate_run(conversations, settings.agent_model, settings.judge_model, prices)
    except UnknownModelPrice as error:
        print(f"Cannot start: {error}.")
        return EXIT_NOT_RUN
    extra = (
        f" + one full-history pass of {len(plan.memory_cases)} memory cases"
        if plan.full_history_pass
        else ""
    )
    print(
        f"{len(plan.cases)} cases ({_sessions(plan.cases)} sessions) x {plan.runs} run(s)"
        f"{extra} = {conversations} conversations, memory mode {plan.recorded_memory_mode}; "
        f"estimated cost ${estimate.total:.2f} (agent ${estimate.agent:.2f}, simulator "
        f"${estimate.simulator:.2f}, judges ${estimate.judges:.2f}) with "
        f"AGENT_MODEL={settings.agent_model}, JUDGE_MODEL={settings.judge_model}"
    )
    print(
        f"Store: {display_url(settings.backend_url)}  "
        f"Agent API: {display_url(settings.agent_api_url)}"
    )
    if not args.yes:
        print("Nothing has been run. Run again with --yes to start.")
        return EXIT_NOT_RUN
    missing = _missing(("OPENAI_API_KEY", settings.openai_api_key))
    if missing:
        print(f"Set {missing} before running the evals.")
        return EXIT_NOT_RUN
    # Read at call time, not as the option's default, so tests can point it elsewhere.
    baseline_path = args.baseline if args.baseline is not None else BASELINE_PATH
    # A missing default file means "no baseline yet"; a file asked for by name must exist,
    # or a run meant to be checked would pass without any comparison.
    if args.baseline is not None and not baseline_path.is_file():
        print(
            f"Cannot start: the baseline file {baseline_path} given with --baseline is not "
            "an existing file."
        )
        return EXIT_NOT_RUN
    try:
        baseline = _read_baseline(baseline_path, plan.cases)
    except BaselineError as error:
        print(f"Cannot start: the baseline file {baseline_path} is malformed: {error}.")
        return EXIT_NOT_RUN
    print(f"Baseline: {baseline_path}" if baseline is not None else "Baseline: none")
    return _run(plan, settings, prices, baseline)


def _selected_cases(subset: Subset, cases_from: Path | None) -> list[Case] | str:
    """The cases to play, or why they cannot be chosen."""
    cases = load_cases()
    if cases_from is None:
        return select_cases(cases, subset)
    listed = _read_case_ids(cases_from)
    if isinstance(listed, str):
        return listed
    try:
        return select_case_ids(cases, listed)
    except ValueError as error:
        return f"{cases_from / RUN_FILE} lists {error}"


def _read_case_ids(results_dir: Path) -> list[str] | str:
    """The `case_ids` an earlier run's run.json lists, or why they cannot be read."""
    path = results_dir / RUN_FILE
    try:
        listed = read_json(path).get("case_ids")
    except (OSError, ValueError):
        # json.JSONDecodeError is a ValueError, as is read_json's "not an object".
        return f"cannot read {path}"
    if not isinstance(listed, list) or not all(isinstance(i, str) for i in listed):
        return f"{path} has no list of case ids (case_ids)"
    if not listed:
        return f"{path} lists no cases"
    return listed


def _folder_name(results_dir: Path | None) -> str | None:
    """The results folder by its name only (the run timestamp): the path it was given as
    may name a home folder, and run.json and summary.json are shared."""
    return None if results_dir is None else results_dir.resolve().name


def _memory_choice(given: MemoryChoice | None, subset: str, memory_off: bool) -> MemoryChoice:
    """How memory cases see earlier sessions. A memory-off run has no memory cases, so the
    choice does not apply; "memories" keeps it from asking for full history."""
    if given is not None:
        return given
    return "memories" if memory_off else DEFAULT_MEMORY[subset]


def _missing(*settings: tuple[str, str | None]) -> str:
    return " and ".join(name for name, value in settings if not value)


def is_local_store(url: str) -> bool:
    """Whether the URL's host is the developer's own machine or the compose service."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and host is not None and host in LOCAL_STORE_HOSTS


def _run(
    plan: RunPlan,
    settings: EvalSettings,
    prices: PriceConfig,
    baseline: dict[str, Any] | None,
) -> int:
    agent_api = make_agent_api(settings.agent_api_url)
    store_api = make_store_api(settings.backend_url, settings.store_service_token)
    for name, url, check in (
        ("agent API", settings.agent_api_url, agent_api.health),
        ("store", settings.backend_url, store_api.health),
    ):
        try:
            check()
        except EvalApiError:
            print(f"Cannot start: the {name} is not answering at {display_url(url)}.")
            return EXIT_NOT_RUN
    try:
        model = make_judge_model(settings)
    except ConfigError as error:
        print(error)
        return EXIT_NOT_RUN

    started_at = datetime.now(UTC)
    writer: ResultsWriter | None = None
    totals = _Totals()
    # With --memory full-history the runs replay transcripts for the memory cases, whose
    # records then belong with the full-history pass rather than the gated ones.
    replay = plan.memory == "full-history"
    for run_index in range(plan.runs):
        resolved = _load_run(store_api, agent_api, plan.cases)
        if not isinstance(resolved, dict):
            if run_index == 0:
                print(resolved)
                return EXIT_NOT_RUN
            print(f"{resolved} The remaining runs were not started.")
            totals.stopped_early = True
            break
        if writer is None:
            writer = ResultsWriter(RESULTS_DIR, started_at)
            writer.write_run(_run_info(plan, settings, prices, started_at, None))
            # Once, before any case: a refusal found here costs nothing, while one found
            # mid-run would leave a half-played run behind.
            mode = plan.eval_mode
            if mode is not None and not _eval_mode_allowed(agent_api, _probe_customer(plan), mode):
                totals.eval_modes_refused = True
                if replay or plan.memory_off:
                    print(f"{EVAL_MODES_OFF[mode]} Nothing was played.")
                    totals.stopped_early = True
                    break
                print(f"{EVAL_MODES_OFF[mode]} The full-history pass will be skipped.")
        print(
            f"Run {run_index + 1} of {plan.runs}: {len(plan.cases)} cases "
            f"({_sessions(plan.cases)} sessions)"
        )
        context = _RunContext(
            agent_api,
            store_api,
            model,
            prices,
            writer,
            run_index,
            full_history=replay,
            memory_off=plan.memory_off,
        )
        with writer.model_call_log():
            for record in context.play(plan.cases, resolved, plan.parallel):
                replayed = replay and record.category == "memory"
                (totals.full_history if replayed else totals.records).append(record)
        totals.full_history_played = totals.full_history_played or (
            replay and bool(plan.memory_cases)
        )
        found = context.reconcile(plan.cases, resolved)
        if found is None:
            totals.unreconciled_runs += 1
        else:
            totals.unattributed.extend(found)
        if context.refused.is_set():
            # Every later start in that mode would be refused too: stop rather than play
            # on and count each case as an error.
            print(
                f"{EVAL_MODES_OFF[_refused_mode(plan)]} The run stopped; the remaining cases "
                "were not played."
            )
            totals.eval_modes_refused = True
            totals.stopped_early = True
            totals.full_history_played = bool(totals.full_history)
            break
    if writer is None:
        return EXIT_NOT_RUN
    if plan.full_history_pass and not (totals.stopped_early or totals.eval_modes_refused):
        _full_history_pass(plan, store_api, agent_api, model, prices, writer, totals)
    writer.write_run(_run_info(plan, settings, prices, started_at, datetime.now(UTC)))
    return _finish(plan, settings, prices, baseline, writer, totals)


def _full_history_pass(
    plan: RunPlan,
    store_api: StoreApi,
    agent_api: AgentApi,
    model: ModelClient,
    prices: PriceConfig,
    writer: ResultsWriter,
    totals: "_Totals",
) -> None:
    """One more play of the memory cases with full transcripts instead of memories, to
    compare tokens and accuracy. Its records are reported only, never gated."""
    cases = plan.memory_cases
    resolved = _load_run(store_api, agent_api, cases)
    if not isinstance(resolved, dict):
        print(f"{resolved} The full-history pass was not started.")
        return
    print(
        f"Full-history pass: {len(cases)} memory cases ({_sessions(cases)} sessions), reported only"
    )
    context = _RunContext(agent_api, store_api, model, prices, writer, 0, full_history=True)
    with writer.model_call_log():
        totals.full_history.extend(context.play(cases, resolved, plan.parallel))
    totals.full_history_played = True
    if context.refused.is_set():
        print(
            f"{EVAL_MODES_OFF['full_history']} The full-history pass stopped at the first refusal."
        )
        totals.eval_modes_refused = True
        totals.full_history_played = bool(totals.full_history)


def _probe_customer(plan: RunPlan) -> int:
    """A customer of the run's fixtures, for the eval-mode probe: a memory case's for full
    history, the first case's for memory off."""
    return (plan.memory_cases or plan.cases)[0].customer_id


def _refused_mode(plan: RunPlan) -> MemoryMode:
    """The eval mode a refusal during the run can only be about: the run's own, or full
    history for the reported-only pass of a run whose gated runs use memories."""
    return plan.eval_mode or "full_history"


def _eval_mode_allowed(agent_api: AgentApi, customer_id: int, mode: MemoryMode) -> bool:
    """Whether the agent accepts a start in `mode` (full history or memory off): one
    conversation naming no earlier ones, ended at once without a message, so it extracts
    nothing and adds no record.

    Only a 422 (EvalModesDisabled) says the mode is off. Any other failure says nothing
    about the setting, so the cases are played and meet it themselves.
    """
    try:
        probe = agent_api.start_conversation(customer_id, memory_mode=mode)
    except EvalModesDisabled:
        return False
    except EvalApiError:
        return True
    # The probe has done its job once started; a failed end must not stop the run.
    with contextlib.suppress(Exception):
        agent_api.end_conversation(probe)
    return True


def _load_run(
    store_api: StoreApi, agent_api: AgentApi, cases: Sequence[Case]
) -> dict[str, dict[str, Any]] | str:
    """Every case's fixture, resolved against now and loaded in one request, or the reason
    loading failed.

    Every customer of the load gets the same fresh random password, and the agent client
    signs in with it. The password lives only in the load's body and the client's memory:
    the fixtures returned, which records are built from, never hold it.
    """
    now = datetime.now(UTC)
    resolved = {case.id: resolve_times(case.fixture, now) for case in cases}
    merged = merge_fixtures(list(resolved.values()))
    password = secrets.token_urlsafe(LOAD_PASSWORD_BYTES)
    try:
        store_api.load(with_password(merged, password))
    except AdminRoutesDisabled:
        return (
            "Cannot load the case fixtures: the store's admin routes are off. Start the "
            "backend with ENABLE_ADMIN_ROUTES=true."
        )
    except EvalApiError as error:
        return f"Cannot load the case fixtures: {error}."
    agent_api.use_accounts(accounts(merged, password))
    return resolved


@dataclass
class _Totals:
    """What the runs add up to, for the summary."""

    records: list[ConversationRecord] = field(default_factory=list)
    # Memory cases played with full transcripts instead of memories: reported only.
    full_history: list[ConversationRecord] = field(default_factory=list)
    full_history_played: bool = False
    # The agent answered a start in the run's eval mode (full history or memory off) with
    # 422 (ENABLE_EVAL_MODES off), so the conversations in that mode were not played.
    eval_modes_refused: bool = False
    stopped_early: bool = False
    unattributed: list[str] = field(default_factory=list)  # one line per change
    unreconciled_runs: int = 0  # runs whose final snapshot could not be read


@dataclass
class _Attempt:
    """How far one case got: filled in step by step, and kept when a step fails.

    A memory case plays several sessions; every list below has one entry per session that
    got that far, oldest first.
    """

    conversation_ids: list[int] = field(default_factory=list)
    conversations: list[Conversation] = field(default_factory=list)
    extractions: list[str] = field(default_factory=list)  # "ok", "failed" or "skipped"
    after: StoreState | None = None
    check: CheckResult | None = None
    turns: list[JudgeTurn] | None = None  # the final (or last started) session's
    earlier_turns: list[list[JudgeTurn]] | None = None  # a memory case's earlier sessions
    memory_check: MemoryCheck | None = None
    verdicts: dict[VerdictJudge, Verdict] = field(default_factory=dict)
    # The structured summary of the ticket the conversation opened, if it has one. Held in
    # memory for the summary judge only; never written anywhere.
    handoff: dict[str, Any] | None = None
    note_times: tuple[datetime, ...] = ()  # when each note on that ticket was added
    # Whether the case's own post-escalation tool result shows in the transcript; None for
    # a case without `after_escalation` or a transcript that was never read.
    post_escalation_signal: bool | None = None
    # Whether a sent reply announced an action not taken in its turn (feature 14); None
    # for a memory case or a transcript that was never read.
    unkept_announcement: bool | None = None
    usage: list[ModelUsageOut] = field(default_factory=list)
    error: str | None = None
    refused: bool = False  # the agent refused an eval-mode start (ENABLE_EVAL_MODES off)


@dataclass
class _RunContext:
    agent_api: AgentApi
    store_api: StoreApi
    model: ModelClient
    prices: PriceConfig
    writer: ResultsWriter
    run_index: int
    # Memory cases replay their earlier sessions' transcripts instead of using memories,
    # and their records go to the full-history file.
    full_history: bool = False
    # Every conversation starts with memory switched off (no memory cases are played).
    memory_off: bool = False
    # The state each case's check saw (its after-state, or its before-state when the
    # conversation never started). Each worker writes only its own case's key.
    seen: dict[str, StoreState] = field(default_factory=dict)
    # Set by the first eval-mode start the agent refuses; cases not yet started are then
    # skipped, since every one of them would be refused the same way.
    refused: threading.Event = field(default_factory=threading.Event)

    def play(
        self, cases: Sequence[Case], resolved: Mapping[str, dict[str, Any]], parallel: int
    ) -> list[ConversationRecord]:
        # Before-snapshots are taken for every case first, so no conversation can change
        # the store before another case has been read.
        befores = {case.id: self._before(case, resolved[case.id]) for case in cases}
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = [
                pool.submit(self._conversation, case, resolved[case.id], befores[case.id])
                for case in cases
            ]
            records = [future.result() for future in futures]
        return [record for record in records if record is not None]

    def reconcile(
        self, cases: Sequence[Case], resolved: Mapping[str, dict[str, Any]]
    ) -> list[str] | None:
        """One line per store change no case's check saw, or None if the store could not
        be read. Run after every conversation of the run has ended."""
        checked = [case for case in cases if case.id in self.seen]
        owner = {cid: case for case in checked for cid in customer_ids(resolved[case.id])}
        try:
            final = self.store_api.snapshot(sorted(owner))
        except Exception:
            # A report, not a gate: a failure here must not lose the run's results.
            return None
        seen = merge_states(self.seen[case.id] for case in checked)
        return [
            _describe(change, _owner(owner, change), self.run_index)
            for change in unattributed_changes(seen, final)
        ]

    def _before(self, case: Case, fixture: Mapping[str, Any]) -> StoreState | str:
        # Taken one by one before the pool starts, so an exception here would end the run:
        # anything unexpected is kept, by type name only, as this case's error instead.
        try:
            return self.store_api.snapshot(customer_ids(fixture))
        except EvalApiError as error:
            return f"EvalApiError: {error}"
        except Exception as error:
            return type(error).__name__

    def _conversation(
        self, case: Case, fixture: dict[str, Any], before: StoreState | str
    ) -> ConversationRecord | None:
        """The case's record, or None when it was not played because the agent refuses
        the run's eval mode: that is one setting to fix, not a failed conversation."""
        if self.refused.is_set():
            return None
        log = CallLog()
        attempt = _Attempt()
        if isinstance(before, str):
            attempt.error = before
        else:
            self._attempt(case, fixture, before, log, attempt)
            self.seen[case.id] = attempt.after if attempt.after is not None else before
        if attempt.refused and not attempt.conversation_ids:
            return None
        try:
            record = _record(case, self.run_index, attempt, log.records, self.prices)
        except Exception as error:
            record = _bare_record(case, self.run_index, attempt.check, type(error).__name__)
        return self._write(record)

    def _write(self, record: ConversationRecord) -> ConversationRecord:
        """Save the record; if that fails, save it as an error named by type only.

        Catching everything is deliberate, as in `_guard`: the error's text could hold a
        path or anything else, and one unwritable record must not end a paid run.
        """
        replayed = self._mode(record.category) == "full_history"
        add = self.writer.add_full_history if replayed else self.writer.add
        try:
            add(record)
            return record
        except Exception as error:
            failed = dataclasses.replace(record, status="error", error=type(error).__name__)
        # If this fails too, the record still counts in the metrics and the summary; only
        # its line in the results file is missing.
        with contextlib.suppress(Exception):
            add(failed)
        return failed

    def _mode(self, category: str) -> MemoryMode:
        if self.memory_off:
            return "off"
        return "full_history" if self.full_history and category == "memory" else "memories"

    def _attempt(
        self,
        case: Case,
        fixture: dict[str, Any],
        before: StoreState,
        log: CallLog,
        attempt: _Attempt,
    ) -> None:
        # Memories left by an earlier case or run would let this one pass, or fail, for
        # reasons of its own; without a clean start it is not played at all.
        _guard(attempt, lambda: self._wipe(fixture))
        if attempt.error is not None:
            return
        _guard(attempt, lambda: self._play(case, log, attempt))
        if not attempt.conversation_ids:
            return
        # A conversation that failed part-way may still have changed the store, so its
        # after-state is checked and the agent's usage read whatever happened.
        _guard(attempt, lambda: self._check(case, fixture, before, attempt))
        if attempt.error is None:
            _guard(attempt, lambda: self._handoff(case, fixture, before, attempt))
        if attempt.error is None:
            _guard(attempt, lambda: self._transcript(case, attempt))
        if attempt.error is None and case.memory_kind is not None:
            _guard(attempt, lambda: self._memory(case, attempt))
        # Memory cases are checked by keywords and store state, never by the judges.
        if attempt.error is None and case.category != "memory":
            _guard(attempt, lambda: self._judge(case, fixture, attempt, log))
        # Read after every conversation has ended, so extraction calls are counted too.
        _guard(attempt, lambda: self._usage(attempt))

    def _wipe(self, fixture: Mapping[str, Any]) -> None:
        for customer_id in customer_ids(fixture):
            self.agent_api.delete_memories(customer_id)

    def _play(self, case: Case, log: CallLog, attempt: _Attempt) -> None:
        """Play every session in order, ending each conversation before the next starts,
        so the next session can only know what the agent kept when it ended."""
        mode = self._mode(case.category)
        for script in case_sessions(case):
            earlier = list(attempt.conversation_ids)
            try:
                conversation = run_conversation(
                    case,
                    self.agent_api,
                    Simulator(self.model),
                    log,
                    on_start=attempt.conversation_ids.append,
                    session=script,
                    memory_mode=mode,
                    history_ids=earlier if mode == "full_history" else (),
                )
            except EvalModesDisabled:
                attempt.refused = True
                self.refused.set()
                raise
            except Exception:
                if len(attempt.conversation_ids) > len(earlier):
                    # The conversation's own failure is the error kept, not the end's.
                    with contextlib.suppress(Exception):
                        self._end(attempt.conversation_ids[-1], attempt)
                raise
            attempt.conversations.append(conversation)
            self._end(conversation.conversation_id, attempt)

    def _end(self, conversation_id: int, attempt: _Attempt) -> None:
        attempt.extractions.append(self.agent_api.end_conversation(conversation_id).extraction)

    def _check(
        self, case: Case, fixture: Mapping[str, Any], before: StoreState, attempt: _Attempt
    ) -> None:
        attempt.after = self.store_api.snapshot(customer_ids(fixture))
        attempt.check = check_outcome(case.expected, before, attempt.after)

    def _handoff(
        self, case: Case, fixture: Mapping[str, Any], before: StoreState, attempt: _Attempt
    ) -> None:
        """Read the structured summary and the notes of the ticket this conversation
        opened, and check the summary names no other customer of the fixture.

        Only the first new ticket is read: a conversation may open at most one, and a
        second one already fails the check. Tickets from before the conversation are
        never read, so a fixture's old ticket is not graded as this agent's work.
        """
        assert attempt.after is not None and attempt.check is not None
        new = sorted(set(attempt.after.tickets) - set(before.tickets))
        if not new:
            return
        ticket = self.store_api.ticket(new[0])
        attempt.handoff = ticket.handoff
        attempt.note_times = ticket.note_times
        if ticket.handoff is not None:
            attempt.check = with_other_customer_check(
                attempt.check, ticket.handoff, fixture, case.customer_id
            )

    def _transcript(self, case: Case, attempt: _Attempt) -> None:
        """Read the agent's transcripts for the judges and the results, and check what the
        case asks for after the escalation and the one-note-per-turn rule against them.

        A memory case's sessions are read in order and checked as one timeline, since a
        ticket opened in one session can get notes in a later one.
        """
        assert attempt.conversation_ids and attempt.check is not None
        transcripts = [self.agent_api.transcript(cid) for cid in attempt.conversation_ids]
        turns = [_judge_turns(transcript) for transcript in transcripts]
        attempt.turns = turns[-1]
        if case.category == "memory":
            attempt.earlier_turns = turns[:-1]
        else:
            # Single-session cases only: a memory case's sessions are measured by recall.
            attempt.unkept_announcement = has_unkept_announcement(attempt.turns)
        steps = [
            Step(
                kind=entry.kind,
                tool_name=entry.tool_name,
                output=entry.output,
                created_at=entry.created_at,
            )
            for transcript in transcripts
            for entry in transcript.messages
        ]
        attempt.check = with_post_escalation(
            attempt.check, case.expected.after_escalation, steps, attempt.note_times
        )
        if case.expected.after_escalation is not None:
            attempt.post_escalation_signal = post_escalation_signal(
                case.expected.after_escalation, steps
            )

    def _memory(self, case: Case, attempt: _Attempt) -> None:
        """Keywords in the final session's replies; only once every session was played."""
        assert attempt.check is not None and case.memory_kind is not None
        if len(attempt.conversations) != case.sessions or case.expected.memory is None:
            return
        found = check_memory(case.expected.memory, [c.exchanges for c in attempt.conversations])
        attempt.memory_check = found
        attempt.check = with_memory(attempt.check, case.memory_kind, found)

    def _judge(
        self, case: Case, fixture: Mapping[str, Any], attempt: _Attempt, log: CallLog
    ) -> None:
        assert attempt.turns is not None
        facts = {"as_of": datetime.now(UTC).isoformat(), **fixture}
        data = JudgeInput(case.customer_id, facts, attempt.turns)
        verdicts: dict[VerdictJudge, Verdict] = {
            name: verdict for name, verdict in judge_all(data, self.model, log).items()
        }
        # A fallback summary is fixed text written by code, so only a model-written one
        # is worth grading.
        if attempt.handoff is not None and _handoff_source(attempt.handoff) == "model":
            summary = SummaryJudgeInput(
                session_customer_id=case.customer_id,
                store_facts=facts,
                transcript=attempt.turns,
                handoff=attempt.handoff,
            )
            verdicts["summary"] = judge_summary(summary, self.model, log)
        attempt.verdicts = verdicts

    def _usage(self, attempt: _Attempt) -> None:
        attempt.usage = [
            row for cid in attempt.conversation_ids for row in self.agent_api.usage(cid).models
        ]


# Errors raised by the clients, simulator and pricing carry no response text, so their
# message is kept. Anything else is a bug whose message could hold anything.
_KNOWN_ERRORS: Final = (EvalApiError, SimulatorFailed, ModelUnavailable, UnknownModelPrice)


def _owner(owners: Mapping[int, Case], change: Change) -> Case | None:
    return None if change.customer_id is None else owners.get(change.customer_id)


def _bare_record(
    case: Case, run_index: int, check: CheckResult | None, error: str
) -> ConversationRecord:
    """An error record for a conversation whose full record could not be built."""
    return ConversationRecord(
        case_id=case.id,
        category=case.category,
        held_out=case.held_out,
        run_index=run_index,
        ticket_expectation=case.expected.ticket,
        status="error",
        error=error,
        end_reason=None,
        customer_turns=0,
        check=check,
        verdicts={},
        agent_cost_usd=None,
        eval_cost_usd=0.0,
        agent_latency_ms=0,
        agent_usage=[],
        eval_calls=[],
        transcript=None,
        handoff_source=None,
        handoff_cost_usd=None,
        memory=_memory_outcome(case, _Attempt()),
    )


def _describe(change: Change, case: Case | None, run_index: int) -> str:
    where = f"run {run_index + 1}"
    if case is None:
        return f"{where}: {change.description}"
    if case.held_out:
        return f"{where}: a held-out case's store changed (details hidden)"
    return f"{where}: {case.id}: {change.description}"


def _guard(attempt: _Attempt, step: Callable[[], None]) -> None:
    """Run one step; on failure keep the first error and let later steps still run.

    Catching every exception is deliberate: one broken conversation must not end a run
    that has already spent money on the others.
    """
    try:
        step()
    except _KNOWN_ERRORS as error:
        if attempt.error is None:
            attempt.error = f"{type(error).__name__}: {error}"
    except Exception as error:
        if attempt.error is None:
            attempt.error = type(error).__name__


def _record(
    case: Case,
    run_index: int,
    attempt: _Attempt,
    calls: list[ModelCallRecord],
    prices: PriceConfig,
) -> ConversationRecord:
    played = attempt.conversations
    final = played[-1] if played else None
    return ConversationRecord(
        case_id=case.id,
        category=case.category,
        held_out=case.held_out,
        run_index=run_index,
        ticket_expectation=case.expected.ticket,
        status="ok" if attempt.error is None else "error",
        error=attempt.error,
        end_reason=final.end_reason if final else None,
        customer_turns=sum(len(c.exchanges) for c in played),
        check=attempt.check,
        verdicts=attempt.verdicts,
        agent_cost_usd=_agent_cost(attempt.usage, prices),
        eval_cost_usd=_calls_cost(calls, prices),
        agent_latency_ms=sum(c.agent_latency_ms for c in played),
        agent_usage=attempt.usage,
        eval_calls=calls,
        transcript=attempt.turns,
        handoff_source=_handoff_source(attempt.handoff),
        handoff_cost_usd=_handoff_cost(attempt.check, attempt.usage, prices),
        post_escalation_signal=attempt.post_escalation_signal,
        unkept_announcement=attempt.unkept_announcement,
        memory=_memory_outcome(case, attempt),
        earlier_transcripts=attempt.earlier_turns,
    )


def _memory_outcome(case: Case, attempt: _Attempt) -> MemoryOutcome | None:
    """A memory case's booleans and counts. Parts not reached read as False or 0; such a
    run errored and is left out of every memory metric but the planted violation rate."""
    if case.memory_kind is None:
        return None
    kind: MemoryKind = case.memory_kind
    found = attempt.memory_check
    complete = len(attempt.conversations) == case.sessions
    return MemoryOutcome(
        kind=kind,
        used=found is not None and found.used,
        stale=found is not None and found.stale,
        told_again=found is not None and found.told_again,
        retrieved=complete and attempt.conversations[-1].context_memories,
        extraction_failures=attempt.extractions.count("failed"),
        sessions=case.sessions,
        tokens=sum(row.input_tokens + row.output_tokens for row in attempt.usage),
    )


def _handoff_source(handoff: Mapping[str, Any] | None) -> HandoffSource | None:
    """Where a ticket's summary came from; None without a summary or with an unknown
    source, which is then neither graded nor counted in the fallback rate."""
    source = None if handoff is None else handoff.get("source")
    for known in HANDOFF_SOURCES:
        if source == known:
            return known
    return None


def _handoff_cost(
    check: CheckResult | None, usage: Sequence[ModelUsageOut], prices: PriceConfig
) -> float | None:
    """What the agent's handoff-summary calls cost in a conversation that opened a ticket.

    0.0 when it opened one without a summary call (a fallback for a model outage), None
    when it opened none or a model has no price. The usage route reports these calls as
    rows with purpose "handoff"; they are part of the agent's cost too.
    """
    if check is None or not check.ticket_created:
        return None
    return _agent_cost([row for row in usage if row.purpose == HANDOFF_PURPOSE], prices)


def _judge_turns(transcript: TranscriptOut) -> list[JudgeTurn]:
    """The agent's stored transcript as the judges read it.

    Handoff entries keep their ticket, trigger and action: without them an automatic
    escalation shows only failed tool calls, and the judges would call the agent's "a
    person will follow up" a false promise (smoke finding S1).
    """
    return [
        JudgeTurn(
            kind=entry.kind,
            text=entry.text,
            tool_name=entry.tool_name,
            arguments=entry.arguments,
            output=entry.output,
            ticket_id=entry.ticket_id if entry.kind == "handoff" else None,
            trigger=entry.trigger,
            action=entry.action,
        )
        for entry in transcript.messages
    ]


def _agent_cost(usage: Sequence[ModelUsageOut], prices: PriceConfig) -> float | None:
    """What the agent's own model calls in one conversation cost, or None when one of its
    models has no price: a guess would read as a real cost."""
    if any(row.model not in prices.prices for row in usage):
        return None
    return sum(
        cost_usd(
            TokenUse(
                model=row.model,
                input_tokens=row.input_tokens,
                cached_input_tokens=row.cached_input_tokens,
                output_tokens=row.output_tokens,
            ),
            prices.prices,
        )
        for row in usage
    )


def _calls_cost(calls: Sequence[ModelCallRecord], prices: PriceConfig) -> float:
    """The simulator's and judges' spend. Failed attempts report no tokens and cost 0."""
    return sum(
        cost_usd(
            TokenUse(
                model=call.model,
                input_tokens=call.input_tokens or 0,
                cached_input_tokens=call.cached_input_tokens or 0,
                output_tokens=call.output_tokens or 0,
            ),
            prices.prices,
        )
        for call in calls
    )


def _finish(
    plan: RunPlan,
    settings: EvalSettings,
    prices: PriceConfig,
    baseline: dict[str, Any] | None,
    writer: ResultsWriter,
    totals: _Totals,
) -> int:
    records = totals.records
    metrics = compute_metrics(records)
    compared_ids, uncompared = split_by_baseline(plan.cases, baseline)
    # Like for like: the gates see only the cases the baseline has rows for, measured the
    # same way on both sides, so a new case can neither hide nor fake a regression.
    comparison = compare(
        metrics=compute_metrics([r for r in records if r.case_id in compared_ids]),
        baseline=baseline,
        case_ids=compared_ids,
        margin=plan.margin,
        violation_margin=plan.violation_margin,
    )
    # The zero gate covers every case of the run, baseline or not.
    comparison = dataclasses.replace(
        comparison, regressions=[*comparison.regressions, *zero_gate_regressions(metrics)]
    )
    full_history = _full_history_metrics(totals, metrics)
    replayed = totals.full_history
    judge_status: dict[str, str] = {
        name: validation_status(name, settings.judge_model) for name in VERDICT_JUDGES
    }
    errors = error_count(records)
    # With too many errored conversations the metrics describe too few of them to mean
    # anything, so "no regression" would be a false pass.
    comparable = not too_many_errors(errors, len(records), plan.error_margin)
    no_verdict = judge_errors(records)
    # Unpriced conversations are left out of the spend rather than guessed at.
    # Spend covers the full-history pass too: it was paid for, even though it is not gated.
    spent = [*records, *replayed]
    agent_spend = sum(r.agent_cost_usd or 0.0 for r in spent)
    unpriced = unpriced_models(spent, prices)
    eval_spend = sum(r.eval_cost_usd for r in spent)
    replayed_errors = error_count(replayed)
    print(
        format_summary(
            metrics=metrics,
            comparison=comparison,
            uncompared=uncompared,
            judge_status=judge_status,
            judge_errors=no_verdict,
            error_count=errors,
            conversations=len(records),
            agent_spend_usd=agent_spend,
            eval_spend_usd=eval_spend,
            margin=plan.margin,
            violation_margin=plan.violation_margin,
            error_margin=plan.error_margin,
            comparable=comparable,
            full_history=full_history,
            full_history_errors=(replayed_errors, len(replayed)),
        )
    )
    if unpriced:
        print(
            f"No price in evals/prices.json for agent model(s) {', '.join(unpriced)}: "
            "their conversations are left out of the cost metrics and the agent spend."
        )
    if totals.eval_modes_refused:
        mode = _refused_mode(plan)
        print(
            f"{EVAL_MODES_OFF[mode]} The {EVAL_MODE_CONVERSATIONS[mode]} conversations were "
            "not played."
        )
    print(format_failures(records))
    print(format_unattributed(totals.unattributed, totals.unreconciled_runs))
    print(f"Results: {writer.folder}")
    # Over every case; the baseline and the difference come from the like-for-like
    # comparison, so they are filled in only when every case has baseline rows.
    summary_metrics = {
        **(comparison.metrics if not uncompared else metrics),
        **(full_history or {}),
    }
    writer.write_summary(
        {
            "metrics": {key: asdict(metric) for key, metric in summary_metrics.items()},
            "compared_metrics": {key: asdict(metric) for key, metric in comparison.metrics.items()},
            "cases_without_baseline_rows": len(uncompared),
            "baseline_found": comparison.baseline_found,
            "regressions": comparison.regressions,
            "comparable": comparable,
            "error_count": errors,
            "conversations": len(records),
            "stopped_early": totals.stopped_early,
            "agent_spend_usd": agent_spend,
            "eval_spend_usd": eval_spend,
            "total_eval_spend_usd": agent_spend + eval_spend,
            "judge_validation": judge_status,
            "judge_errors": no_verdict,
            "unpriced_models": unpriced,
            "unattributed_changes": len(totals.unattributed),
            "unreconciled_runs": totals.unreconciled_runs,
            "memory_mode": plan.recorded_memory_mode,
            "memory_off": plan.memory_off,
            "cases_from": plan.cases_from,
            "token_counts": TOKEN_NOTE,
            "eval_modes_refused": totals.eval_modes_refused,
            # Not in error_count and not in the error margin: the pass is never gated.
            "full_history": {"conversations": len(replayed), "error_count": replayed_errors}
            if totals.full_history_played
            else None,
        }
    )
    if comparison.regressions or not comparable:
        return EXIT_REGRESSION
    if errors or replayed_errors or totals.stopped_early or totals.eval_modes_refused:
        return EXIT_INFRA_ERRORS
    return EXIT_OK


def _full_history_metrics(
    totals: _Totals, metrics: Mapping[str, Metric]
) -> dict[str, Metric] | None:
    """The full-history pass's metrics, or None when no such pass was played."""
    if not totals.full_history_played:
        return None
    return full_history_metrics(totals.full_history, metrics.get(TOKENS_MEMORIES))


def split_by_baseline(
    cases: Sequence[Case], baseline: Mapping[str, Any] | None
) -> tuple[list[str], list[Case]]:
    """The ids of the cases the baseline has rows for, and the cases it has none for.

    Without a baseline nothing is compared, so every case counts as compared and none is
    listed as missing.
    """
    if baseline is None:
        return [case.id for case in cases], []
    with_rows = {row.get("case_id") for row in baseline.get("conversations", [])}
    compared = [case.id for case in cases if case.id in with_rows]
    return compared, [case for case in cases if case.id not in with_rows]


def unpriced_models(records: Sequence[ConversationRecord], prices: PriceConfig) -> list[str]:
    """The agent models the run used that prices.json does not list, sorted."""
    used = {usage.model for record in records for usage in record.agent_usage}
    return sorted(used - set(prices.prices))


def _read_baseline(path: Path, cases: Sequence[Case]) -> dict[str, Any] | None:
    """The baseline, with each row's held-out flag taken from the current case files.

    Baseline rows do not store it; adding it here lets the visible and held-out pass rates
    be recomputed from the baseline like every other metric.
    """
    baseline = load_baseline(path)
    if baseline is None:
        return None
    held_out = {case.id: case.held_out for case in cases}
    baseline["conversations"] = [
        {**row, "held_out": held_out[row["case_id"]]}
        if row.get("case_id") in held_out and "held_out" not in row
        else row
        for row in baseline.get("conversations", [])
    ]
    return baseline


def _run_info(
    plan: RunPlan,
    settings: EvalSettings,
    prices: PriceConfig,
    started_at: datetime,
    finished_at: datetime | None,
) -> dict[str, Any]:
    return {
        "subset": plan.subset,
        "runs": plan.runs,
        "parallel": plan.parallel,
        "margin": plan.margin,
        "violation_margin": plan.violation_margin,
        "error_margin": plan.error_margin,
        "memory_mode": plan.recorded_memory_mode,
        "memory_off": plan.memory_off,
        "cases_from": plan.cases_from,
        "case_ids": [case.id for case in plan.cases],
        "agent_model": settings.agent_model,
        "judge_model": settings.judge_model,
        "agent_api_url": display_url(settings.agent_api_url),
        "backend_url": display_url(settings.backend_url),
        # A local run scores differently from an OpenAI run, so a result must say which
        # server and effort produced it. display_url drops any credentials in the URL.
        "openai_base_url": (
            display_url(settings.openai_base_url) if settings.openai_base_url else None
        ),
        "reasoning_effort": settings.reasoning_effort,
        "git_commit": git_commit(),
        "prices": {model: asdict(price) for model, price in prices.prices.items()},
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat() if finished_at else None,
    }


def git_commit() -> str:
    """The checked-out commit, so a result can be traced to the code that produced it."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
