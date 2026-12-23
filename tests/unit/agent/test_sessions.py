"""Signed session cookies (feature 12, AC8): a tampered or expired cookie is refused.

A session is a stateless token, `v1.<payload>.<mac>`: the payload is the base64url (no
padding) of a JSON object {"v": 1, "role", "sub", "name", "exp"}, and the MAC is the
base64url (no padding) HMAC-SHA256, keyed with SESSION_SECRET, of the payload segment's
ASCII bytes. Tokens are built by hand here in that documented format, so the tests can
check what the reader does with a payload whose MAC is valid but whose content is not.

`read` may either return None or raise NotSignedIn for a refused token; both count as
refused here. Any other exception is a failure: a cookie is attacker-controlled input.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from datetime import datetime
from typing import Any

import pytest

from agent.auth import (
    CUSTOMER_COOKIE,
    MAX_COOKIE_LENGTH,
    SESSION_TTL_SECONDS,
    STAFF_COOKIE,
    Account,
    NotSignedIn,
    SessionSigner,
    SessionUser,
)

SECRET = "unit-test-session-secret-0123456789abcdef"  # gitleaks:allow
OTHER_SECRET = "another-session-secret-0123456789abcdefgh"  # gitleaks:allow
T0 = 1_800_000_000
ADA = Account(id=1, name="Ada Lovelace", role="customer")
STAFF = Account(id=7, name="Sam Staff", role="staff")


class Clock:
    """Seconds since the epoch, moved by the test."""

    def __init__(self, now: float = T0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _signer(clock: Clock | None = None, secret: str = SECRET) -> SessionSigner:
    return SessionSigner(secret, ttl_seconds=SESSION_TTL_SECONDS, clock=clock or Clock())


def _read(signer: SessionSigner, token: str) -> SessionUser | None:
    try:
        return signer.read(token)
    except NotSignedIn:
        return None


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _mac(segment: str, secret: str = SECRET) -> str:
    return _b64(hmac.new(secret.encode(), segment.encode("ascii"), hashlib.sha256).digest())


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "v": 1,
        "role": "customer",
        "sub": 1,
        "name": "Ada Lovelace",
        "exp": T0 + SESSION_TTL_SECONDS,
    }
    payload.update(overrides)
    return payload


def _forge(payload: dict[str, Any] | bytes, *, secret: str = SECRET, version: str = "v1") -> str:
    """A token in the documented format with a MAC that is valid for `secret`."""
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    segment = _b64(raw)
    return f"{version}.{segment}.{_mac(segment, secret)}"


def _epoch(value: object) -> float:
    if isinstance(value, datetime):
        return value.timestamp()
    assert isinstance(value, int | float)
    return float(value)


# Names and limits


def test_cookie_names_lifetime_and_length_limit() -> None:
    assert CUSTOMER_COOKIE == "customer_session"
    assert STAFF_COOKIE == "staff_session"
    assert SESSION_TTL_SECONDS == 8 * 60 * 60
    assert MAX_COOKIE_LENGTH == 2048


# A good token


def test_an_issued_token_reads_back_as_the_account() -> None:
    signer = _signer()

    user = _read(signer, signer.issue(ADA))

    assert user is not None
    assert (user.role, user.id, user.name) == ("customer", 1, "Ada Lovelace")


def test_an_issued_staff_token_reads_back_with_the_staff_role() -> None:
    signer = _signer()

    user = _read(signer, signer.issue(STAFF))

    assert user is not None
    assert (user.role, user.id, user.name) == ("staff", 7, "Sam Staff")


def test_the_session_expires_eight_hours_after_it_was_issued() -> None:
    signer = _signer(Clock(T0))

    user = _read(signer, signer.issue(ADA))

    assert user is not None
    assert _epoch(user.expires_at) == T0 + SESSION_TTL_SECONDS


def test_an_issued_token_has_the_documented_shape_and_payload() -> None:
    token = _signer(Clock(T0)).issue(ADA)

    version, payload, mac = token.split(".")
    assert version == "v1"
    assert json.loads(_unb64(payload)) == _payload()
    assert mac == _mac(payload)
    assert len(token) <= MAX_COOKIE_LENGTH


def test_a_token_built_in_the_documented_format_is_accepted() -> None:
    user = _read(_signer(), _forge(_payload(sub=2, name="Grace Hopper")))

    assert user is not None
    assert (user.role, user.id, user.name) == ("customer", 2, "Grace Hopper")


def test_a_name_outside_ascii_round_trips() -> None:
    signer = _signer()

    user = _read(signer, signer.issue(Account(id=3, name="Zoë Ångström", role="customer")))

    assert user is not None
    assert user.name == "Zoë Ångström"


def test_a_new_signer_with_the_same_secret_reads_the_token() -> None:
    """A restart of the agent keeps everyone signed in: there is no server-side state."""
    token = _signer().issue(ADA)

    assert _read(_signer(), token) is not None


def test_the_payload_carries_no_email_or_password() -> None:
    token = _signer().issue(ADA)

    payload = json.loads(_unb64(token.split(".")[1]))
    assert set(payload) == {"v", "role", "sub", "name", "exp"}


# Expiry


def test_a_token_is_accepted_one_second_before_it_expires() -> None:
    clock = Clock(T0)
    signer = _signer(clock)
    token = signer.issue(ADA)

    clock.now = T0 + SESSION_TTL_SECONDS - 1

    assert _read(signer, token) is not None


def test_a_token_is_refused_at_the_moment_it_expires() -> None:
    clock = Clock(T0)
    signer = _signer(clock)
    token = signer.issue(ADA)

    clock.now = T0 + SESSION_TTL_SECONDS

    assert _read(signer, token) is None


def test_a_token_is_refused_long_after_it_expired() -> None:
    clock = Clock(T0)
    signer = _signer(clock)
    token = signer.issue(ADA)

    clock.now = T0 + 30 * 24 * 60 * 60

    assert _read(signer, token) is None


def test_an_expired_payload_with_a_valid_mac_is_refused() -> None:
    assert _read(_signer(Clock(T0)), _forge(_payload(exp=T0 - 1))) is None


def test_a_far_future_expiry_is_honoured_only_as_signed() -> None:
    """The expiry comes from the signed payload, so a client cannot extend it: changing it
    breaks the MAC."""
    signer = _signer(Clock(T0))
    version, _, mac = signer.issue(ADA).split(".")
    extended = _b64(json.dumps(_payload(exp=T0 + 10 * SESSION_TTL_SECONDS)).encode())

    assert _read(signer, f"{version}.{extended}.{mac}") is None


# Tampering


def _flip_last_char(text: str) -> str:
    return text[:-1] + ("A" if text[-1] != "A" else "B")


def test_a_token_with_a_changed_mac_is_refused() -> None:
    signer = _signer()
    version, payload, mac = signer.issue(ADA).split(".")

    assert _read(signer, f"{version}.{payload}.{_flip_last_char(mac)}") is None


def test_a_token_with_another_customer_id_and_the_old_mac_is_refused() -> None:
    signer = _signer()
    version, _, mac = signer.issue(ADA).split(".")
    other = _b64(json.dumps(_payload(sub=2)).encode())

    assert _read(signer, f"{version}.{other}.{mac}") is None


def test_a_customer_token_relabelled_as_staff_is_refused() -> None:
    signer = _signer()
    version, _, mac = signer.issue(ADA).split(".")
    staff = _b64(json.dumps(_payload(role="staff")).encode())

    assert _read(signer, f"{version}.{staff}.{mac}") is None


def test_a_token_signed_with_another_secret_is_refused() -> None:
    token = _signer(secret=OTHER_SECRET).issue(ADA)

    assert _read(_signer(), token) is None


def test_a_token_without_a_mac_is_refused() -> None:
    version, payload, _ = _signer().issue(ADA).split(".")

    assert _read(_signer(), f"{version}.{payload}.") is None
    assert _read(_signer(), f"{version}.{payload}") is None


@pytest.mark.parametrize("version", ["v0", "v2", "V1", "", "v1 "])
def test_a_token_with_another_version_prefix_is_refused(version: str) -> None:
    assert _read(_signer(), _forge(_payload(), version=version)) is None


@pytest.mark.parametrize(
    "payload",
    [
        _payload(v=2),
        _payload(v="1"),
        _payload(role="admin"),
        _payload(role=""),
        _payload(sub="1"),
        _payload(sub=True),
        _payload(sub=0),
        _payload(sub=-1),
        _payload(sub=1.5),
        _payload(sub=None),
        _payload(sub=2**31),
        _payload(name=None),
        _payload(name=42),
        _payload(exp=str(T0 + SESSION_TTL_SECONDS)),
        _payload(exp=None),
        _payload(exp=True),
    ],
    ids=[
        "version-2",
        "version-string",
        "role-admin",
        "role-empty",
        "sub-string",
        "sub-bool",
        "sub-zero",
        "sub-negative",
        "sub-float",
        "sub-null",
        "sub-too-big",
        "name-null",
        "name-number",
        "exp-string",
        "exp-null",
        "exp-bool",
    ],
)
def test_a_payload_of_the_wrong_shape_is_refused_even_with_a_valid_mac(
    payload: dict[str, Any],
) -> None:
    assert _read(_signer(Clock(T0)), _forge(payload)) is None


@pytest.mark.parametrize("missing", ["v", "role", "sub", "name", "exp"])
def test_a_payload_missing_a_field_is_refused_even_with_a_valid_mac(missing: str) -> None:
    payload = _payload()
    del payload[missing]

    assert _read(_signer(Clock(T0)), _forge(payload)) is None


@pytest.mark.parametrize(
    "raw",
    [b"not json", b"[1, 2]", b'"a string"', b"null", b"", b"\xff\xfe"],
    ids=["text", "array", "string", "null", "empty", "not-utf8"],
)
def test_a_payload_that_is_not_a_json_object_is_refused_even_with_a_valid_mac(
    raw: bytes,
) -> None:
    assert _read(_signer(), _forge(raw)) is None


def test_a_payload_that_is_not_base64url_is_refused_even_with_a_valid_mac() -> None:
    segment = "not*base64!"

    assert _read(_signer(), f"v1.{segment}.{_mac(segment)}") is None


def test_a_token_longer_than_the_limit_is_refused_even_with_a_valid_mac() -> None:
    token = _forge(_payload(name="A" * MAX_COOKIE_LENGTH))
    assert len(token) > MAX_COOKIE_LENGTH

    assert _read(_signer(Clock(T0)), token) is None


@pytest.mark.parametrize(
    "token",
    [
        "",
        " ",
        "v1",
        "v1..",
        "...",
        "v1.a.b.c",
        "garbage",
        "v1.é.é",
        "v1.\x00.\x00",
        "x" * 10_000,
    ],
    ids=[
        "empty",
        "space",
        "version-only",
        "empty-parts",
        "dots",
        "four-parts",
        "garbage",
        "non-ascii",
        "nul",
        "huge",
    ],
)
def test_malformed_tokens_are_refused_without_an_error(token: str) -> None:
    assert _read(_signer(), token) is None


def test_the_issue_time_comes_from_the_injected_clock() -> None:
    later = T0 + 1000
    token = _signer(Clock(later)).issue(ADA)

    payload = json.loads(_unb64(token.split(".")[1]))
    assert payload["exp"] == later + SESSION_TTL_SECONDS


# Review fix A2: every name the store allows (up to 200 characters) fits in the cookie.
# The payload is compact UTF-8 JSON, so a character costs its UTF-8 bytes (at most 4),
# not a six- or twelve-byte \u escape.
LONGEST_NAME = 200


@pytest.mark.parametrize(
    "character",
    ["\U0001f600", "\U00010348", "é", "中", "A"],
    ids=["emoji-4-bytes", "gothic-4-bytes", "latin-2-bytes", "cjk-3-bytes", "ascii"],
)
def test_the_longest_name_fits_the_cookie_and_round_trips(character: str) -> None:
    name = character * LONGEST_NAME
    signer = _signer(Clock(T0))

    token = signer.issue(Account(id=2_147_483_647, name=name, role="customer"))
    user = _read(signer, token)

    assert len(token) <= MAX_COOKIE_LENGTH
    assert user is not None
    assert (user.id, user.name) == (2_147_483_647, name)


def test_a_long_staff_name_of_four_byte_characters_round_trips() -> None:
    name = "\U0001f600" * LONGEST_NAME
    signer = _signer(Clock(T0))

    token = signer.issue(Account(id=7, name=name, role="staff"))
    user = _read(signer, token)

    assert len(token) <= MAX_COOKIE_LENGTH
    assert user is not None
    assert (user.role, user.name) == ("staff", name)


def test_an_issued_payload_is_a_utf8_json_object_with_exactly_the_fields() -> None:
    name = "Zoë \U0001f600 中"
    token = _signer(Clock(T0)).issue(Account(id=3, name=name, role="customer"))

    payload = json.loads(_unb64(token.split(".")[1]).decode("utf-8"))

    assert payload == _payload(sub=3, name=name)


def test_a_utf8_payload_built_in_the_documented_format_is_accepted() -> None:
    name = "\U0001f600" * LONGEST_NAME
    raw = json.dumps(_payload(name=name), ensure_ascii=False, separators=(",", ":")).encode()

    user = _read(_signer(Clock(T0)), _forge(raw))

    assert user is not None
    assert user.name == name


@pytest.mark.parametrize(
    "raw",
    [
        # A JSON object whose name holds a byte that is not UTF-8.
        b'{"v":1,"role":"customer","sub":1,"name":"Ada \xff","exp":%d}'
        % (T0 + SESSION_TTL_SECONDS),
        # A truncated four-byte character.
        b'{"v":1,"role":"customer","sub":1,"name":"\xf0\x9f\x98","exp":%d}'
        % (T0 + SESSION_TTL_SECONDS),
        # Latin-1 rather than UTF-8.
        json.dumps(_payload(name="Zoë"), ensure_ascii=False).encode("latin-1"),
    ],
    ids=["invalid-byte", "truncated-character", "latin-1"],
)
def test_a_payload_that_is_not_utf8_is_refused_even_with_a_valid_mac(raw: bytes) -> None:
    assert _read(_signer(Clock(T0)), _forge(raw)) is None


@pytest.mark.parametrize(
    "payload",
    [
        {**_payload(), "admin": True},
        {**_payload(), "email": "ada@example.com"},
    ],
    ids=["extra-admin", "extra-email"],
)
def test_a_payload_with_an_extra_field_is_refused_even_with_a_valid_mac(
    payload: dict[str, Any],
) -> None:
    assert _read(_signer(Clock(T0)), _forge(payload)) is None
