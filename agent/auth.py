"""Signed session cookies: who is signed in, for customers and for staff.

A session is a stateless token, `v1.<payload>.<mac>`. The payload is the base64url (no
padding) of the UTF-8 bytes of a compact JSON object {"v": 1, "role", "sub", "name", "exp"};
the MAC is the base64url HMAC-SHA256 of the payload segment, keyed with SESSION_SECRET. Nothing is stored on the
server, so a restart keeps everyone signed in, and nothing but the secret can make a token
the agent accepts. The price is that a session cannot be revoked before it expires: signing
out clears the cookie in that browser only.

Two cookies, one per role, so a customer and a staff member can be signed in side by side
and a token is only ever read under its own role's name. The MAC is checked before the
payload is parsed, so attacker-controlled bytes never reach the JSON parser.
"""

import base64
import binascii
import hashlib
import hmac
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final, Literal

from fastapi import Request, Response

Role = Literal["customer", "staff"]
CUSTOMER_COOKIE: Final = "customer_session"
STAFF_COOKIE: Final = "staff_session"
COOKIE_NAMES: Final[dict[Role, str]] = {"customer": CUSTOMER_COOKIE, "staff": STAFF_COOKIE}
# Eight hours from sign-in, not extended by use: a stolen cookie is good for a working day
# at most.
SESSION_TTL_SECONDS: Final = 8 * 60 * 60
# Above the longest token the agent issues (a 200-character name of 4-byte characters gives
# about 1,200), and the bound on how much input the reader handles before refusing it.
MAX_COOKIE_LENGTH: Final = 2048
NOT_SIGNED_IN_MESSAGE: Final = "Please sign in."
# The same upper bound as every other id: Postgres INTEGER.
_MAX_ID: Final = 2_147_483_647
_VERSION: Final = "v1"
_PAYLOAD_KEYS: Final = frozenset({"v", "role", "sub", "name", "exp"})
# base64url without padding: anything else in a segment means the token was not ours.
_SEGMENT = re.compile(r"[A-Za-z0-9_-]+")


class NotSignedIn(Exception):  # noqa: N818 (named for the answer it becomes)
    """No valid session for the role the route needs: 401 not_signed_in."""


@dataclass(frozen=True)
class Account:
    """Someone the store has just verified: what a session is issued for."""

    id: int
    name: str
    role: Role


@dataclass(frozen=True)
class SessionUser:
    """Who a valid session cookie says is signed in, and until when."""

    role: Role
    id: int
    name: str
    expires_at: datetime


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(segment: str) -> bytes:
    return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))


class SessionSigner:
    """Issues and reads session tokens with one secret.

    `clock` returns seconds since the epoch; tests move it to check expiry.
    """

    def __init__(
        self,
        secret: str,
        *,
        ttl_seconds: int = SESSION_TTL_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._key = secret.encode()
        self._ttl_seconds = ttl_seconds
        self._clock = clock

    def __repr__(self) -> str:
        # The key never appears in a log line or traceback that prints the signer.
        return f"SessionSigner(ttl_seconds={self._ttl_seconds})"

    def issue(self, account: Account) -> str:
        payload = {
            "v": 1,
            "role": account.role,
            "sub": account.id,
            "name": account.name,
            "exp": int(self._clock()) + self._ttl_seconds,
        }
        # UTF-8 rather than \u escapes: an escape costs six bytes (twelve for an emoji) where
        # UTF-8 costs at most four, so any name the store allows fits MAX_COOKIE_LENGTH.
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        segment = _b64encode(text.encode("utf-8"))
        return f"{_VERSION}.{segment}.{self._mac(segment)}"

    def read(self, token: str) -> SessionUser | None:
        """The session the token holds, or None when it is malformed, tampered with,
        signed with another secret or expired. Never raises for bad input."""
        if len(token) > MAX_COOKIE_LENGTH or not token.isascii():
            return None
        parts = token.split(".")
        if len(parts) != 3 or parts[0] != _VERSION:
            return None
        _, segment, mac = parts
        if not (_SEGMENT.fullmatch(segment) and _SEGMENT.fullmatch(mac)):
            return None
        # Constant time, so the time taken says nothing about how much of a MAC was right.
        if not hmac.compare_digest(mac, self._mac(segment)):
            return None
        return self._parse(segment)

    def _mac(self, segment: str) -> str:
        return _b64encode(hmac.new(self._key, segment.encode("ascii"), hashlib.sha256).digest())

    def _parse(self, segment: str) -> SessionUser | None:
        """The payload read strictly: a signed token of the wrong shape is still refused,
        so a bug that ever signed one cannot turn into a session."""
        try:
            # Decoded as UTF-8 here, not by json.loads, which would also take UTF-16 or
            # UTF-32. UnicodeDecodeError is a ValueError.
            payload = json.loads(_b64decode(segment).decode("utf-8"))
        except (binascii.Error, ValueError, RecursionError):
            return None
        if not isinstance(payload, dict) or set(payload) != _PAYLOAD_KEYS:
            return None
        version, role, sub = payload["v"], payload["role"], payload["sub"]
        name, exp = payload["name"], payload["exp"]
        # type() rather than isinstance(): true is an int to isinstance.
        if (
            type(version) is not int
            or version != 1
            or role not in COOKIE_NAMES
            or type(sub) is not int
            or not 1 <= sub <= _MAX_ID
            or not isinstance(name, str)
            or type(exp) is not int
        ):
            return None
        if self._clock() >= exp:
            return None
        return SessionUser(
            role=role, id=sub, name=name, expires_at=datetime.fromtimestamp(exp, UTC)
        )


def signed_in(request: Request, role: Role) -> SessionUser | None:
    """Who is signed in as `role` on this request, from that role's cookie only.

    A token of the other role under this cookie's name is refused, so a customer cannot
    reach the console by renaming their cookie.
    """
    token = request.cookies.get(COOKIE_NAMES[role])
    if not token:
        return None
    signer: SessionSigner = request.app.state.session_signer
    user = signer.read(token)
    if user is None or user.role != role:
        return None
    return user


def current_customer(request: Request) -> SessionUser:
    """Route dependency: the signed-in customer, or NotSignedIn."""
    user = signed_in(request, "customer")
    if user is None:
        raise NotSignedIn()
    return user


def current_staff(request: Request) -> SessionUser:
    """Route dependency: the signed-in staff member, or NotSignedIn."""
    user = signed_in(request, "staff")
    if user is None:
        raise NotSignedIn()
    return user


def set_session_cookie(response: Response, role: Role, token: str, *, secure: bool) -> None:
    # HttpOnly: page scripts cannot read it. SameSite=Lax: another site's page cannot send
    # it with a POST, on top of the origin check. Secure when the web UI is served over
    # https, so it never crosses the network in clear.
    response.set_cookie(
        COOKIE_NAMES[role],
        token,
        max_age=SESSION_TTL_SECONDS,
        path="/",
        secure=secure,
        httponly=True,
        samesite="lax",
    )


def clear_session_cookie(response: Response, role: Role, *, secure: bool) -> None:
    response.delete_cookie(
        COOKIE_NAMES[role], path="/", secure=secure, httponly=True, samesite="lax"
    )
