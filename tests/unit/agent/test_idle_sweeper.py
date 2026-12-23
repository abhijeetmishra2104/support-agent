"""The idle sweeper keeps ending idle conversations in the background (review fix A4).

A sweep that fails is logged and the next one still runs; stop returns promptly even when
the interval is long; a sweeper can be started again after it was stopped; and the app
runs one only for the service it built itself, never for a test's injected service.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import ClassVar, cast

import pytest
from fastapi.testclient import TestClient

import agent.api
from agent.api import create_app
from agent.config import AgentSettings
from agent.idle import IdleSweeper
from agent.service import AgentService
from agent.tools.base import utc_now
from tests.conftest import UNREACHABLE_DATABASE_URL

WAIT_SECONDS = 2.0
SETTINGS = AgentSettings(
    database_url=UNREACHABLE_DATABASE_URL,
    backend_url="http://127.0.0.1:1",
    agent_model="fake-model",
    openai_api_key="sk-test-not-a-real-key-55",
    embedding_model="fake-embedding-model",
)


class CountingEnder:
    """Counts sweeps; raises on the ones listed in `failing` (1 for the first)."""

    def __init__(self, failing: frozenset[int] = frozenset()) -> None:
        self.calls: list[tuple[int, int]] = []
        self.failing = failing
        self.called = threading.Event()
        self._lock = threading.Lock()

    def end_idle_conversations(self, minutes: int, limit: int) -> list[int]:
        with self._lock:
            self.calls.append((minutes, limit))
            count = len(self.calls)
        self.called.set()
        if count in self.failing:
            raise RuntimeError("the database went away")
        return []


def _wait_for_calls(ender: CountingEnder, count: int) -> bool:
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        if len(ender.calls) >= count:
            return True
        time.sleep(0.005)
    return False


def test_a_failing_sweep_is_swallowed_and_the_next_one_still_runs() -> None:
    ender = CountingEnder(failing=frozenset({1}))
    sweeper = IdleSweeper(ender, interval_seconds=60)

    sweeper.sweep()
    sweeper.sweep()

    assert len(ender.calls) == 2


def test_a_sweep_asks_for_thirty_idle_minutes_and_five_conversations() -> None:
    ender = CountingEnder()

    IdleSweeper(ender, interval_seconds=60).sweep()

    assert ender.calls == [(30, 5)]


def test_the_running_sweeper_keeps_going_after_a_failure() -> None:
    ender = CountingEnder(failing=frozenset({1}))
    sweeper = IdleSweeper(ender, interval_seconds=0.01)

    sweeper.start()
    try:
        assert _wait_for_calls(ender, 3)
    finally:
        sweeper.stop()


def test_stop_returns_promptly_even_with_a_long_interval() -> None:
    sweeper = IdleSweeper(CountingEnder(), interval_seconds=60)
    sweeper.start()

    started = time.monotonic()
    sweeper.stop()

    assert time.monotonic() - started < 1.0


def test_stop_without_start_returns_at_once() -> None:
    sweeper = IdleSweeper(CountingEnder(), interval_seconds=60)

    started = time.monotonic()
    sweeper.stop()

    assert time.monotonic() - started < 1.0


def test_a_stopped_sweeper_can_be_started_again() -> None:
    ender = CountingEnder()
    sweeper = IdleSweeper(ender, interval_seconds=0.01)
    sweeper.start()
    sweeper.stop()
    swept_before = len(ender.calls)

    sweeper.start()
    try:
        assert _wait_for_calls(ender, swept_before + 2)
    finally:
        sweeper.stop()


def test_stopped_means_no_more_sweeps() -> None:
    ender = CountingEnder()
    sweeper = IdleSweeper(ender, interval_seconds=0.01)
    sweeper.start()
    assert _wait_for_calls(ender, 1)

    sweeper.stop()
    after_stop = len(ender.calls)
    time.sleep(0.1)

    assert len(ender.calls) == after_stop


# The app's lifespan


class RecordingSweeper:
    """Stands in for IdleSweeper in create_app; records what the lifespan does with it."""

    built: ClassVar[list[RecordingSweeper]] = []

    def __init__(self, service: object, **_kwargs: object) -> None:
        self.service = service
        self.events: list[str] = []
        RecordingSweeper.built.append(self)

    def start(self) -> None:
        self.events.append("start")

    def stop(self) -> None:
        self.events.append("stop")


@pytest.fixture
def recording_sweeper(monkeypatch: pytest.MonkeyPatch) -> type[RecordingSweeper]:
    RecordingSweeper.built = []
    monkeypatch.setattr(agent.api, "IdleSweeper", RecordingSweeper)
    return RecordingSweeper


def test_the_app_runs_a_sweeper_for_the_service_it_built(
    monkeypatch: pytest.MonkeyPatch, recording_sweeper: type[RecordingSweeper]
) -> None:
    built_service = SimpleNamespace(name="built", now=utc_now)
    monkeypatch.setattr(agent.api, "build_service", lambda _settings: built_service)

    with TestClient(create_app(SETTINGS)):
        [sweeper] = recording_sweeper.built
        assert sweeper.service is built_service
        assert sweeper.events == ["start"]

    assert sweeper.events == ["start", "stop"]


def test_the_app_runs_no_sweeper_for_an_injected_service(
    recording_sweeper: type[RecordingSweeper],
) -> None:
    injected = cast(AgentService, SimpleNamespace(name="injected", now=utc_now))

    with TestClient(create_app(SETTINGS, service=injected)):
        pass

    assert recording_sweeper.built == []
