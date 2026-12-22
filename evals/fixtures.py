"""Case fixtures: relative times, merging every case into one load, customer ids, and the
passwords the runner signs in with.

Case files hold times as `now-<N>d`, so a case means the same thing on any day ("delivered
12 days ago" stays inside the refund window). The runner resolves them against the moment
of the run just before loading. Only exact `now-<N>d` values under keys ending in `_at` are
times: the same text in a name, an address or a transcript is customer data and stays as
it is.
"""

import copy
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any, Final

# [0-9], not \d, which also matches other scripts' digits; four digits is over 27 years.
RELATIVE_TIME: Final = re.compile(r"now-([0-9]{1,4})d")
TIME_KEY_SUFFIX: Final = "_at"
# Order ids whose refund and address writes the store fails on purpose (AdminLoad).
FAILING_WRITE_ORDERS: Final = "failing_write_orders"


def resolve_times(fixture: Mapping[str, Any], now: datetime) -> dict[str, Any]:
    """A copy of `fixture` with every `now-<N>d` time replaced by `now` minus N days.

    Times come back as ISO 8601 text with the offset of `now`, ready to send as JSON. The
    fixture passed in is not changed: the runner resolves the same case again on every run.
    """
    if now.tzinfo is None:
        raise ValueError("now must carry a time zone")
    resolved: dict[str, Any] = _resolve(copy.deepcopy(dict(fixture)), now)
    return resolved


def _resolve(value: Any, now: datetime) -> Any:
    if isinstance(value, dict):
        return {key: _resolve_item(key, item, now) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve(item, now) for item in value]
    return value


def _resolve_item(key: str, value: Any, now: datetime) -> Any:
    if key.endswith(TIME_KEY_SUFFIX) and isinstance(value, str):
        match = RELATIVE_TIME.fullmatch(value)
        if match is not None:
            return (now - timedelta(days=int(match.group(1)))).isoformat()
        return value
    return _resolve(value, now)


def merge_fixtures(fixtures: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One fixture with every table's rows, in the order given.

    Each case draws its ids from its own block, so a repeated id within a table, or a
    repeated customer email, means two cases collide; that is a ValueError rather than a
    load the store would reject with a less specific message.

    `failing_write_orders` is a list of order ids, not a table of rows: the lists are
    joined in order, and an order listed twice is a ValueError, as the store's AdminLoad
    would reject it.
    """
    merged: dict[str, list[Any]] = {}
    for fixture in fixtures:
        for table, rows in fixture.items():
            merged.setdefault(table, []).extend(copy.deepcopy(rows))
    failing = merged.get(FAILING_WRITE_ORDERS, [])
    if _repeated(failing):
        raise ValueError(f"{FAILING_WRITE_ORDERS} lists an order more than once")
    for table, rows in merged.items():
        if table == FAILING_WRITE_ORDERS:
            continue
        repeated = _repeated(row.get("id") for row in rows)
        if repeated:
            raise ValueError(f"{table} ids used by more than one fixture: {repeated}")
    emails = _repeated(c.get("email") for c in merged.get("customers", []))
    if emails:
        raise ValueError(f"{len(emails)} customer email(s) used by more than one fixture")
    return dict(merged)


def _repeated(values: Iterable[Any]) -> list[Any]:
    return sorted((v for v, count in Counter(values).items() if count > 1), key=str)


def customer_ids(fixture: Mapping[str, Any]) -> list[int]:
    """Every customer in the fixture, in order: the session customer and any others."""
    return [int(customer["id"]) for customer in fixture.get("customers", [])]


def with_password(fixture: Mapping[str, Any], password: str) -> dict[str, Any]:
    """A copy of `fixture` in which every customer has `password`, ready to load.

    The runner signs in as each case's customer, so every customer needs a password. It is
    picked per load and never kept in a case file; the store keeps only its Argon2id hash.
    It stays plain text here because the load is JSON: a secret type would arrive masked.
    """
    loaded = copy.deepcopy(dict(fixture))
    if "customers" in loaded:
        loaded["customers"] = [
            {**customer, "password": password} for customer in loaded["customers"]
        ]
    return loaded


def accounts(fixture: Mapping[str, Any], password: str) -> dict[int, tuple[str, str]]:
    """Each customer's id with the email and password to sign in with, for
    `AgentApi.use_accounts`."""
    return {
        int(customer["id"]): (str(customer["email"]), password)
        for customer in fixture.get("customers", [])
    }
