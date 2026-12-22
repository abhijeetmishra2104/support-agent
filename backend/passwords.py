"""Argon2id password hashing for customer and staff accounts.

argon2-cffi's default PasswordHasher uses RFC 9106's low-memory profile (Argon2id, 64 MiB,
3 passes, 4 lanes) and stores the standard PHC string, salt and parameters included.

Every check costs exactly one Argon2 verify, even for an account with no hash (an unknown
email, or a customer without a password): it is checked against a dummy hash instead. So
the time a check takes does not say whether the email exists.

Each hash or verify holds 64 MiB while it runs, so at most two run at once; a burst of
sign-ins queues instead of exhausting the store's memory.
"""

import secrets
import threading
from functools import cache

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

# Longer passwords are refused before hashing, so the work one request can cause is
# bounded. The fixture and credential schemas use the same limit.
MAX_PASSWORD_LENGTH = 128
# Argon2 operations allowed at once: 2 x 64 MiB at most.
MAX_CONCURRENT_HASHES = 2

_hasher = PasswordHasher()
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_HASHES)


def hash_password(password: str) -> str:
    """An Argon2id PHC string for the password, with a fresh random salt."""
    with _slots:
        return _hasher.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    """True only when `password_hash` is set and matches. One Argon2 verify on every path."""
    # Built before taking a slot: the dummy's own hashing takes one too, and the
    # semaphore is not re-entrant.
    target = password_hash if password_hash is not None else _dummy_hash()
    with _slots:
        try:
            matched = _hasher.verify(target, password)
        except (VerificationError, InvalidHashError):
            return False
    return matched and password_hash is not None


@cache
def _dummy_hash() -> str:
    # A random password nobody knows, hashed with the same parameters as a real one, so
    # verifying against it costs the same. Built once, on the first check that needs it.
    return hash_password(secrets.token_urlsafe(32))
