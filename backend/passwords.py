"""Argon2id password hashing for customer and staff accounts.

argon2-cffi's default PasswordHasher uses RFC 9106's low-memory profile (Argon2id, 64 MiB,
3 passes, 4 lanes) and stores the standard PHC string, salt and parameters included.

Every check costs exactly one Argon2 verify, even for an account with no hash (an unknown
email, or a customer without a password): it is checked against a dummy hash instead. So
the time a check takes does not say whether the email exists.

Each hash or verify holds 64 MiB while it runs, so at most two run at once; a burst of
sign-ins queues instead of exhausting the store's memory. A check waits at most
HASH_SLOT_TIMEOUT_SECONDS for a slot and then fails with 503 `busy`, so a burst cannot
tie up every worker thread waiting either.
"""

import secrets
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from backend.errors import Unavailable

# Longer passwords are refused before hashing, so the work one request can cause is
# bounded. The fixture and credential schemas use the same limit.
MAX_PASSWORD_LENGTH = 128
# Argon2 operations allowed at once: 2 x 64 MiB at most.
MAX_CONCURRENT_HASHES = 2
# How long a hash or verify waits for a slot. Read at each call, so tests can shorten it.
# At most half the agent's store timeout (5 s): the wait plus a verify then ends before the
# agent gives up, so a slot that frees late never runs a verify nobody is waiting for.
HASH_SLOT_TIMEOUT_SECONDS = 2.0
BUSY_CODE = "busy"
BUSY_MESSAGE = (
    "The store is checking too many passwords at once. Nothing was checked; try again in "
    "a few seconds."
)

_hasher = PasswordHasher()
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_HASHES)


@contextmanager
def _slot() -> Iterator[None]:
    """Hold one Argon2 slot, or raise Unavailable(503 `busy`) if none frees up in time.

    A wait that times out never acquired the slot, so it releases nothing.
    """
    if not _slots.acquire(timeout=HASH_SLOT_TIMEOUT_SECONDS):
        raise Unavailable(BUSY_CODE, BUSY_MESSAGE)
    try:
        yield
    finally:
        _slots.release()


def hash_password(password: str) -> str:
    """An Argon2id PHC string for the password, with a fresh random salt."""
    with _slot():
        return _hasher.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    """True only when `password_hash` is set and matches. One Argon2 verify on every path."""
    # Built before taking a slot: the dummy's own hashing takes one too, and the
    # semaphore is not re-entrant.
    target = password_hash if password_hash is not None else _dummy_hash()
    with _slot():
        try:
            matched = _hasher.verify(target, password)
        except (VerificationError, InvalidHashError):
            return False
    return matched and password_hash is not None


def prepare_dummy_hash() -> None:
    """Build the dummy hash now. The store calls this at start-up, so even the first
    unknown email costs one verify and no hash, the same as a wrong password."""
    _dummy_hash()


@cache
def _dummy_hash() -> str:
    # A random password nobody knows, hashed with the same parameters as a real one, so
    # verifying against it costs the same. Built once: at start-up in the running store,
    # or on first use where nothing started it (scripts and unit tests).
    return hash_password(secrets.token_urlsafe(32))
