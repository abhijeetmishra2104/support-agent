"""The model the simulated customer and the judges run on, and a log of its calls.

Evals call the model only through `agent.llm`, the one module allowed to use the OpenAI SDK.
Its `complete_with_retries` already retries, times and logs every attempt; the eval code
passes a CallLog as `on_call` to keep each attempt for costing and the results files.
"""

import threading

from agent.config import ConfigError, check_base_url, check_reasoning_effort
from agent.llm import ModelCallRecord, ModelClient, make_openai_model_client
from evals.config import EvalSettings


def make_judge_model(settings: EvalSettings) -> ModelClient:
    """The model client on JUDGE_MODEL.

    The settings are checked here rather than left to `make_openai_model_client`, whose
    error would name AGENT_MODEL, the wrong setting for the evals. The runner builds this
    client before it loads the store, so a bad setting stops the run before any
    conversation.
    """
    missing = [
        name
        for name, value in (
            ("JUDGE_MODEL", settings.judge_model),
            ("OPENAI_API_KEY", settings.openai_api_key),
        )
        if not value
    ]
    if missing:
        raise ConfigError(f"Set {' and '.join(missing)} before running the evals.")
    # The agent's own checks, so the agent and the evals accept exactly the same values.
    # The URL check keeps the key and transcripts off plain http to another machine.
    base_url = check_base_url(settings.openai_base_url)
    effort = check_reasoning_effort(settings.reasoning_effort)
    return make_openai_model_client(
        settings.openai_api_key,
        settings.judge_model,
        base_url=base_url,
        reasoning_effort=effort,
    )


class CallLog:
    """Collects the ModelCallRecord of every attempt. Safe to share between threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[ModelCallRecord] = []

    def __call__(self, record: ModelCallRecord) -> None:
        with self._lock:
            self._records.append(record)

    @property
    def records(self) -> list[ModelCallRecord]:
        with self._lock:
            return list(self._records)
