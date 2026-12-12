"""The model the simulated customer and the judges run on, and a log of its calls.

Evals call the model only through `agent.llm`, the one module allowed to use the OpenAI SDK.
Its `complete_with_retries` already retries, times and logs every attempt; the eval code
passes a CallLog as `on_call` to keep each attempt for costing and the results files.
"""

import threading

from agent.config import ConfigError
from agent.llm import ModelCallRecord, ModelClient, make_openai_model_client
from evals.config import EvalSettings, is_valid_reasoning_effort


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
    effort = settings.reasoning_effort
    if effort is not None and not is_valid_reasoning_effort(effort):
        # repr() shows hidden characters, so a stray space or quote is visible in the error.
        raise ConfigError(
            f"MODEL_REASONING_EFFORT must be a single lower-case word such as none, low or "
            f"high, not {effort!r}. Leave it empty to send no reasoning setting."
        )
    return make_openai_model_client(
        settings.openai_api_key,
        settings.judge_model,
        base_url=settings.openai_base_url,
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
