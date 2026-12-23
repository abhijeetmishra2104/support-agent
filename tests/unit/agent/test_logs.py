"""The agent's log lines are actually emitted when it runs as a service or in the terminal.

Python's root logger defaults to WARNING, so without its own setup the per-call INFO line
(model, tokens, latency) would be dropped. `agent.logs` is imported inside each test: it is
added by this fix, and a module that fails to import would stop the whole test run.
"""

import logging
from collections.abc import Iterator

import pytest

from agent.config import AgentSettings
from agent.db import make_engine, make_sessionmaker
from agent.service import AgentService
from tests.agent_fakes import FAKE_MODEL, ScriptedModel, default_store, store_client
from tests.conftest import UNREACHABLE_DATABASE_URL

AGENT_LOGGER = "agent"
# The HTTP libraries' loggers: at INFO, httpx2 writes every request's full URL, ids included.
HTTP_LOGGERS = ("httpx2", "httpcore2")


@pytest.fixture(autouse=True)
def restore_agent_logger() -> Iterator[None]:
    """Put the "agent" logger back as it was, so these tests do not leak handlers or
    levels into other tests."""
    logger = logging.getLogger(AGENT_LOGGER)
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    logger.handlers.clear()
    logger.setLevel(logging.NOTSET)
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


@pytest.fixture
def restore_http_loggers() -> Iterator[None]:
    """Put the HTTP libraries' logger levels back, so a level set here does not leak."""
    levels = {name: logging.getLogger(name).level for name in HTTP_LOGGERS}
    yield
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


def _settings() -> AgentSettings:
    return AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://store.test",
        agent_model=FAKE_MODEL,
        openai_api_key="test-key-not-real",
    )


def _build_app() -> None:
    from agent.api import create_app

    engine = make_engine(UNREACHABLE_DATABASE_URL)
    service = AgentService(
        sessions=make_sessionmaker(engine),
        model=ScriptedModel(),
        store=store_client(default_store().transport),
    )
    create_app(_settings(), service=service)
    engine.dispose()


def test_configure_logging_enables_info_for_agent_modules() -> None:
    from agent.logs import configure_logging

    configure_logging()

    assert logging.getLogger("agent.llm").isEnabledFor(logging.INFO)


def test_configure_logging_twice_adds_one_handler() -> None:
    from agent.logs import configure_logging

    configure_logging()
    configure_logging()

    assert len(logging.getLogger(AGENT_LOGGER).handlers) == 1


def test_configure_logging_keeps_propagation_so_records_still_reach_the_root() -> None:
    from agent.logs import configure_logging

    configure_logging()

    assert logging.getLogger(AGENT_LOGGER).propagate is True


def test_building_the_app_enables_info_logging_for_agent_modules() -> None:
    _build_app()

    assert logging.getLogger("agent.llm").isEnabledFor(logging.INFO)


def test_building_the_app_twice_adds_one_handler() -> None:
    _build_app()
    _build_app()

    assert len(logging.getLogger(AGENT_LOGGER).handlers) == 1


def test_terminal_chat_enables_info_logging_even_when_it_cannot_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent.cli import main

    # No model or key: main reports a ConfigError and returns 1 without contacting anything.
    for name in ("AGENT_MODEL", "OPENAI_API_KEY", "AGENT_DATABASE_URL", "BACKEND_URL"):
        monkeypatch.delenv(name, raising=False)

    assert main(["--customer", "1"]) == 1
    assert logging.getLogger("agent.llm").isEnabledFor(logging.INFO)


# A store call never writes its URL, ids included, to the log (feature 17 review fix)


@pytest.mark.usefixtures("restore_http_loggers")
def test_a_store_read_writes_no_path_with_ids_when_the_root_logger_is_at_info(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from agent.logs import configure_logging

    caplog.set_level(logging.INFO)
    configure_logging()

    store_client(default_store().transport).get_customer(1)

    assert [r.getMessage() for r in caplog.records if "/customers/" in r.getMessage()] == []


@pytest.mark.usefixtures("restore_http_loggers")
@pytest.mark.parametrize("name", HTTP_LOGGERS)
def test_configure_logging_keeps_the_http_libraries_at_warning(
    name: str, caplog: pytest.LogCaptureFixture
) -> None:
    from agent.logs import configure_logging

    caplog.set_level(logging.INFO)
    configure_logging()

    assert not logging.getLogger(name).isEnabledFor(logging.INFO)
    assert logging.getLogger(name).isEnabledFor(logging.WARNING)
