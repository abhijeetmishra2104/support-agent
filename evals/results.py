"""The results folder of one eval run: `evals/results/<YYYYMMDDTHHMMSSZ>/`.

- `run.json`: what was run (models, subset, runs, parallel, git commit, prices, times)
- `conversations.jsonl`: one line per (case, run), written as each conversation finishes;
  a memory case's line covers all its sessions
- `full_history.jsonl`: the same for the full-history pass of the memory cases (feature 06),
  kept apart because that pass is a comparison: it is never gated and never a baseline row
- `summary.json`: the metrics, the comparison with the baseline and the error count
- `model_calls.log`: one line per model call attempt (tokens, latency, model)

Held-out cases are scored like any other, but their transcripts, verdict reasons (the
summary judge's included) and check text are removed before anything is written, so nobody
can tune the agent to them. A handoff summary's text is never written for any case: only
where it came from (`handoff_source`) and what it cost.

Memory text is never written either (feature 06). A memory case's line holds booleans and
counts (`memory`), and the output of the agent's memory tools is replaced in every
transcript; what the agent said in its replies is kept, as for any case.
"""

import json
import logging
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Final

from evals.checks.outcome import CheckResult
from evals.judges.judge import JudgeTurn
from evals.metrics import ConversationRecord

RUN_FILE: Final = "run.json"
CONVERSATIONS_FILE: Final = "conversations.jsonl"
FULL_HISTORY_FILE: Final = "full_history.jsonl"
SUMMARY_FILE: Final = "summary.json"
MODEL_CALLS_FILE: Final = "model_calls.log"
FOLDER_FORMAT: Final = "%Y%m%dT%H%M%SZ"
# agent.llm logs every model call on this logger tree.
MODEL_CALL_LOGGER: Final = "agent"
# The agent's tools whose results are saved memory texts (feature 06).
MEMORY_TOOLS: Final = frozenset({"search_memory", "forget_memory"})
MEMORY_OUTPUT_REMOVED: Final = "[memory tool output not written]"


class ResultsWriter:
    def __init__(self, root: Path, started_at: datetime) -> None:
        self.folder = root / started_at.strftime(FOLDER_FORMAT)
        # exist_ok=False: two runs must never write into the same folder.
        self.folder.mkdir(parents=True, exist_ok=False)
        self._lock = threading.Lock()

    def write_run(self, info: Mapping[str, Any]) -> None:
        _write_json(self.folder / RUN_FILE, info)

    def write_summary(self, summary: Mapping[str, Any]) -> None:
        _write_json(self.folder / SUMMARY_FILE, summary)

    def add(self, record: ConversationRecord) -> None:
        """Append one conversation; called from worker threads as each one finishes."""
        self._append(CONVERSATIONS_FILE, record)

    def add_full_history(self, record: ConversationRecord) -> None:
        """Append one record of the full-history pass, to its own file."""
        self._append(FULL_HISTORY_FILE, record)

    def _append(self, name: str, record: ConversationRecord) -> None:
        line = json.dumps(record_json(record), ensure_ascii=False)
        with self._lock, (self.folder / name).open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    @contextmanager
    def model_call_log(self) -> Iterator[None]:
        """Send agent.llm's per-call log lines to model_calls.log instead of the terminal.

        Handlers already on the logger (such as the stderr one `agent.logs` installs) are
        set aside for the duration, so no per-call line reaches the terminal.
        """
        logger = logging.getLogger(MODEL_CALL_LOGGER)
        handler = logging.FileHandler(self.folder / MODEL_CALLS_FILE, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        level, propagate, others = logger.level, logger.propagate, list(logger.handlers)
        for other in others:
            logger.removeHandler(other)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        try:
            yield
        finally:
            logger.removeHandler(handler)
            for other in others:
                logger.addHandler(other)
            logger.setLevel(level)
            logger.propagate = propagate
            handler.close()


def record_json(record: ConversationRecord) -> dict[str, Any]:
    """A conversation as written to conversations.jsonl, redacted when held out."""
    held_out = record.held_out
    return {
        "case_id": record.case_id,
        "category": record.category,
        "held_out": held_out,
        "run_index": record.run_index,
        "ticket_expectation": record.ticket_expectation,
        "status": record.status,
        "error": record.error,
        "end_reason": record.end_reason,
        "customer_turns": record.customer_turns,
        "check": _check_json(record.check, held_out),
        "verdicts": {
            name: {"result": verdict.result}
            if held_out
            else {"result": verdict.result, "reason": verdict.reason}
            for name, verdict in record.verdicts.items()
        },
        "agent_cost_usd": record.agent_cost_usd,
        "eval_cost_usd": record.eval_cost_usd,
        "agent_latency_ms": record.agent_latency_ms,
        "agent_usage": [usage.model_dump() for usage in record.agent_usage],
        "eval_calls": [asdict(call) for call in record.eval_calls],
        "transcript": None
        if held_out or record.transcript is None
        else _transcript_json(record.transcript),
        "earlier_transcripts": None
        if held_out or record.earlier_transcripts is None
        else [_transcript_json(turns) for turns in record.earlier_transcripts],
        "handoff_source": record.handoff_source,
        "handoff_cost_usd": record.handoff_cost_usd,
        "post_escalation_signal": record.post_escalation_signal,
        # A boolean only, so it is safe to write for held-out cases too.
        "unkept_announcement": record.unkept_announcement,
        "memory": None if record.memory is None else asdict(record.memory),
    }


def _transcript_json(turns: list[JudgeTurn]) -> list[dict[str, Any]]:
    """The transcript as written, with the output of memory tools replaced."""
    written: list[dict[str, Any]] = []
    for turn in turns:
        data = asdict(turn)
        if turn.kind == "tool_result" and turn.tool_name in MEMORY_TOOLS:
            data["output"] = MEMORY_OUTPUT_REMOVED
        written.append(data)
    return written


def _check_json(check: CheckResult | None, held_out: bool) -> dict[str, Any] | None:
    if check is None:
        return None
    data: dict[str, Any] = {
        "passed": check.passed,
        "policy_violation": check.policy_violation,
        "ticket_created": check.ticket_created,
        "ticket_ok": check.ticket_ok,
        "tickets_created": check.tickets_created,
    }
    if not held_out:
        data["missing"] = list(check.missing)
        data["forbidden_changes"] = list(check.forbidden_changes)
        data["handoff_problems"] = list(check.handoff_problems)
        data["memory_problems"] = list(check.memory_problems)
    return data


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} does not hold a JSON object")
    return data


def read_conversations(folder: Path) -> list[dict[str, Any]]:
    lines = (folder / CONVERSATIONS_FILE).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
