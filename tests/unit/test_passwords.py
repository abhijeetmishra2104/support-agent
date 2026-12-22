"""Passwords are stored only as Argon2id hashes (feature 12, AC1 and AC2).

`backend.passwords` hashes with argon2-cffi's PasswordHasher and checks a password with
exactly one Argon2 verify on every path, including an account with no hash at all, so a
wrong email and a wrong password take the same time. At most two hashes or verifies run at
once, so a burst of logins cannot exhaust the store's memory.

`backend.passwords` is imported inside each test, so a missing module fails these tests
alone instead of stopping the whole run at collection.
"""

import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from argon2 import PasswordHasher

PASSWORD = "correct-horse-battery"
ARGON2ID_PREFIX = "$argon2id$v=19$"


def hash_password(password: str) -> str:
    from backend.passwords import hash_password

    return hash_password(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    from backend.passwords import verify_password

    return verify_password(password_hash, password)


@pytest.fixture
def verify_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Count every Argon2 verify, whichever PasswordHasher instance makes it."""
    calls: list[str] = []
    original = PasswordHasher.verify

    def counting(self: PasswordHasher, hash: str | bytes, password: str | bytes) -> bool:
        calls.append("verify")
        return original(self, hash, password)

    monkeypatch.setattr(PasswordHasher, "verify", counting)
    yield calls


# Hashing


def test_a_hash_is_argon2id() -> None:
    assert hash_password(PASSWORD).startswith(ARGON2ID_PREFIX)


def test_a_hash_does_not_contain_the_password() -> None:
    assert PASSWORD not in hash_password(PASSWORD)


def test_the_same_password_hashes_differently_each_time() -> None:
    # A random salt per hash: two customers with the same password do not share a hash.
    assert hash_password(PASSWORD) != hash_password(PASSWORD)


def test_a_hash_verifies_with_the_standard_argon2_library() -> None:
    # The stored format is the standard PHC string, so any Argon2 library can check it.
    assert PasswordHasher().verify(hash_password(PASSWORD), PASSWORD) is True


# Verifying


def test_the_right_password_verifies() -> None:
    assert verify_password(hash_password(PASSWORD), PASSWORD) is True


@pytest.mark.parametrize(
    "attempt",
    [PASSWORD + "x", PASSWORD[:-1], PASSWORD.upper(), "", " " + PASSWORD],
    ids=["extra-char", "missing-char", "other-case", "empty", "leading-space"],
)
def test_a_wrong_password_does_not_verify(attempt: str) -> None:
    assert verify_password(hash_password(PASSWORD), attempt) is False


def test_an_account_without_a_hash_never_verifies() -> None:
    assert verify_password(None, PASSWORD) is False


def test_an_account_without_a_hash_does_not_verify_an_empty_password() -> None:
    assert verify_password(None, "") is False


# One Argon2 verify on every path, so the time taken does not say which check failed


def test_the_right_password_takes_exactly_one_verify(verify_calls: list[str]) -> None:
    stored = hash_password(PASSWORD)

    verify_password(stored, PASSWORD)

    assert len(verify_calls) == 1


def test_a_wrong_password_takes_exactly_one_verify(verify_calls: list[str]) -> None:
    stored = hash_password(PASSWORD)

    verify_password(stored, "wrong-password")

    assert len(verify_calls) == 1


def test_an_account_without_a_hash_still_takes_exactly_one_verify(
    verify_calls: list[str],
) -> None:
    verify_password(None, PASSWORD)

    assert len(verify_calls) == 1


def test_every_missing_hash_takes_exactly_one_verify_not_just_the_first(
    verify_calls: list[str],
) -> None:
    # The dummy hash may be built once and reused, but each check must still verify.
    for _ in range(3):
        verify_password(None, PASSWORD)

    assert len(verify_calls) == 3


# At most two Argon2 operations at once


def _run_concurrently(count: int, work: Callable[[], Any]) -> None:
    threads = [threading.Thread(target=work) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)


def test_no_more_than_two_verifies_run_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    stored = hash_password(PASSWORD)
    lock = threading.Lock()
    running = 0
    peak = 0
    original = PasswordHasher.verify

    def slow(self: PasswordHasher, hash: str | bytes, password: str | bytes) -> bool:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        try:
            time.sleep(0.05)
            return original(self, hash, password)
        finally:
            with lock:
                running -= 1

    monkeypatch.setattr(PasswordHasher, "verify", slow)

    _run_concurrently(6, lambda: verify_password(stored, PASSWORD))

    assert 1 <= peak <= 2


def test_no_more_than_two_hashes_run_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    lock = threading.Lock()
    running = 0
    peak = 0
    original = PasswordHasher.hash

    def slow(self: PasswordHasher, password: str | bytes, **kwargs: Any) -> str:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        try:
            time.sleep(0.05)
            return original(self, password, **kwargs)
        finally:
            with lock:
                running -= 1

    monkeypatch.setattr(PasswordHasher, "hash", slow)

    _run_concurrently(6, lambda: hash_password(PASSWORD))

    assert 1 <= peak <= 2
