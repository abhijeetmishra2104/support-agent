"""The fixed-window limiter behind the message rate limit (feature 08).

Each key may be hit `limit` times per window; the next hit raises RateLimited with the
whole seconds left in the window (at least 1). Every window starts with every count back at
zero. The clock is injected, so these tests never sleep. The first hit of each test lands
on a multiple of the window, so the window's edges are the same however the limiter
aligns them.

`agent.ratelimit` is imported inside each test, so a missing name fails these tests alone
instead of stopping the whole run at collection.
"""

import threading
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from agent.ratelimit import FixedWindowLimiter

LIMIT = 3
WINDOW = 60.0
START = 1200.0  # a multiple of the window
THREADS = 50


class FakeClock:
    def __init__(self, now: float = START) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _limiter(clock: FakeClock, limit: int = LIMIT) -> "FixedWindowLimiter":
    from agent.ratelimit import FixedWindowLimiter

    return FixedWindowLimiter(limit, window_seconds=WINDOW, clock=clock)


def test_the_limit_number_of_hits_pass() -> None:
    limiter = _limiter(FakeClock())

    for _ in range(LIMIT):
        limiter.hit("203.0.113.7")


def test_one_hit_over_the_limit_is_refused() -> None:
    from agent.ratelimit import RateLimited

    limiter = _limiter(FakeClock())
    for _ in range(LIMIT):
        limiter.hit("203.0.113.7")

    with pytest.raises(RateLimited):
        limiter.hit("203.0.113.7")


def test_a_refused_hit_says_how_many_seconds_are_left_in_the_window() -> None:
    from agent.ratelimit import RateLimited

    clock = FakeClock()
    limiter = _limiter(clock)
    for _ in range(LIMIT):
        limiter.hit("203.0.113.7")
    clock.now = START + 15

    with pytest.raises(RateLimited) as raised:
        limiter.hit("203.0.113.7")

    assert raised.value.retry_after_seconds == 45


def test_retry_after_is_never_zero() -> None:
    from agent.ratelimit import RateLimited

    clock = FakeClock()
    limiter = _limiter(clock)
    for _ in range(LIMIT):
        limiter.hit("203.0.113.7")
    clock.now = START + WINDOW - 0.5

    with pytest.raises(RateLimited) as raised:
        limiter.hit("203.0.113.7")

    assert raised.value.retry_after_seconds == 1


def test_refused_hits_keep_being_refused_until_the_window_ends() -> None:
    from agent.ratelimit import RateLimited

    clock = FakeClock()
    limiter = _limiter(clock)
    for _ in range(LIMIT):
        limiter.hit("203.0.113.7")

    for offset in (1.0, 30.0, WINDOW - 1):
        clock.now = START + offset
        with pytest.raises(RateLimited):
            limiter.hit("203.0.113.7")


def test_a_new_window_lets_the_full_limit_through_again() -> None:
    from agent.ratelimit import RateLimited

    clock = FakeClock()
    limiter = _limiter(clock)
    for _ in range(LIMIT):
        limiter.hit("203.0.113.7")
    clock.now = START + WINDOW

    for _ in range(LIMIT):
        limiter.hit("203.0.113.7")
    with pytest.raises(RateLimited):
        limiter.hit("203.0.113.7")


def test_every_keys_count_starts_again_in_a_new_window() -> None:
    from agent.ratelimit import RateLimited

    clock = FakeClock()
    limiter = _limiter(clock)
    for _ in range(LIMIT):
        limiter.hit("203.0.113.7")
    # A key that was hit in the old window, but not in the new one before this point.
    limiter.hit("198.51.100.9")
    clock.now = START + WINDOW
    limiter.hit("203.0.113.7")

    for _ in range(LIMIT):
        limiter.hit("198.51.100.9")
    with pytest.raises(RateLimited):
        limiter.hit("198.51.100.9")


def test_keys_are_counted_separately() -> None:
    from agent.ratelimit import RateLimited

    limiter = _limiter(FakeClock())
    for _ in range(LIMIT):
        limiter.hit("203.0.113.7")

    for _ in range(LIMIT):
        limiter.hit("198.51.100.9")
    with pytest.raises(RateLimited):
        limiter.hit("203.0.113.7")


def test_a_limit_of_one_allows_exactly_one_hit() -> None:
    from agent.ratelimit import RateLimited

    limiter = _limiter(FakeClock(), limit=1)
    limiter.hit("203.0.113.7")

    with pytest.raises(RateLimited):
        limiter.hit("203.0.113.7")


def test_concurrent_hits_let_exactly_the_limit_through() -> None:
    from agent.ratelimit import RateLimited

    limit = 10
    limiter = _limiter(FakeClock(), limit=limit)
    start = threading.Barrier(THREADS)
    passed: list[int] = []
    refused: list[int] = []
    record = threading.Lock()

    def hit(index: int) -> None:
        start.wait()
        try:
            limiter.hit("203.0.113.7")
        except RateLimited:
            with record:
                refused.append(index)
        else:
            with record:
                passed.append(index)

    threads = [threading.Thread(target=hit, args=(i,)) for i in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(passed) == limit
    assert len(refused) == THREADS - limit


def test_rate_limited_carries_the_seconds_to_wait() -> None:
    from agent.ratelimit import RateLimited

    assert RateLimited(retry_after_seconds=17).retry_after_seconds == 17


def test_the_rate_limited_message_asks_the_customer_to_wait() -> None:
    from agent.ratelimit import RATE_LIMITED_MESSAGE

    assert RATE_LIMITED_MESSAGE == "Too many messages. Please wait a minute and try again."
