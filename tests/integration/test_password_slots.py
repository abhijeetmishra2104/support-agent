"""Password checks under load (feature 12, review fixes B4 and B5).

B4: at most MAX_CONCURRENT_HASHES Argon2 operations run at once. A check that cannot get a
slot within HASH_SLOT_TIMEOUT_SECONDS (a few seconds, at most half the agent's store
timeout, so a slot that frees late never runs a verify nobody waits for) is not left waiting
forever: the verify routes answer 503 `{"code": "busy", "message": ...}`, whatever the
credentials, and the slot it never got is not counted as taken. Here two checks are held
inside Argon2 so no slot can free up, and the timeout is shortened so the test is fast; a
safety timer frees them after SAFETY_RELEASE_SECONDS so a store without the timeout fails
the test instead of hanging it.

B5: the dummy hash that an unknown email is checked against is built when the app starts,
not on the first unknown email, so even the very first wrong-email check costs one Argon2
verify and no hash, the same as a wrong password. Each check runs in a fresh interpreter,
since a dummy hash built by any earlier test in this process would hide a lazy one.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient

from tests.conftest import STORE_TEST_SERVICE_TOKEN, STORE_TEST_URL
from tests.integration.factories import FixtureBuilder, load

REPO_ROOT = Path(__file__).resolve().parents[2]
CUSTOMER_VERIFY = "/auth/customers/verify"
STAFF_VERIFY = "/auth/staff/verify"
ADA_EMAIL = "ada@example.com"
ADA_PASSWORD = "ada-password-2291"
STAFF_EMAIL = "desk@example.com"
STAFF_PASSWORD = "desk-password-6604"
CREDENTIALS = {
    CUSTOMER_VERIFY: {"email": ADA_EMAIL, "password": ADA_PASSWORD},
    STAFF_VERIFY: {"email": STAFF_EMAIL, "password": STAFF_PASSWORD},
}
SHORT_TIMEOUT_SECONDS = 0.05
SAFETY_RELEASE_SECONDS = 10.0
HOLDER_PREFIX = "argon2-slot-holder"


@pytest.fixture
def store(client: TestClient) -> TestClient:
    load(
        client,
        FixtureBuilder()
        .customer(1, name="Ada Lovelace", email=ADA_EMAIL, password=ADA_PASSWORD)
        .staff(7, name="Desk Lead", email=STAFF_EMAIL, password=STAFF_PASSWORD)
        .build(),
    )
    return client


class SlotHolders:
    """Threads that sit inside Argon2 verify, holding every slot, until released."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, count: int) -> None:
        self.count = count
        self.release = threading.Event()
        self._entered = threading.Semaphore(0)
        self._threads: list[threading.Thread] = []
        original = PasswordHasher.verify

        def held(self_: PasswordHasher, hash: str | bytes, password: str | bytes) -> bool:
            if threading.current_thread().name.startswith(HOLDER_PREFIX):
                self._entered.release()
                self.release.wait(timeout=SAFETY_RELEASE_SECONDS)
            return original(self_, hash, password)

        monkeypatch.setattr(PasswordHasher, "verify", held)

    def hold(self) -> None:
        from backend.passwords import hash_password, verify_password

        stored = hash_password("holder-password-1")
        for number in range(self.count):
            thread = threading.Thread(
                target=verify_password,
                args=(stored, "holder-password-1"),
                name=f"{HOLDER_PREFIX}-{number}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)
        for _ in range(self.count):
            assert self._entered.acquire(timeout=5), "the holders never got their slots"

    def let_go(self) -> None:
        self.release.set()
        for thread in self._threads:
            thread.join(timeout=SAFETY_RELEASE_SECONDS + 5)
        assert not any(thread.is_alive() for thread in self._threads)


@pytest.fixture
def held_slots(monkeypatch: pytest.MonkeyPatch) -> Iterator[SlotHolders]:
    import backend.passwords

    # raising=False: if the timeout has another name, the test still checks the behaviour,
    # only at the real timeout's pace; test_the_slot_timeout_is_a_few_seconds pins the name.
    monkeypatch.setattr(
        backend.passwords, "HASH_SLOT_TIMEOUT_SECONDS", SHORT_TIMEOUT_SECONDS, raising=False
    )
    holders = SlotHolders(monkeypatch, backend.passwords.MAX_CONCURRENT_HASHES)
    holders.hold()
    try:
        yield holders
    finally:
        holders.let_go()


def _assert_busy(response: Any) -> None:
    assert response.status_code == 503, response.text
    body = response.json()
    assert set(body) == {"code", "message"}, body
    assert body["code"] == "busy"


# B4


def test_the_slot_timeout_is_a_few_seconds() -> None:
    from backend.passwords import HASH_SLOT_TIMEOUT_SECONDS

    assert 0 < HASH_SLOT_TIMEOUT_SECONDS <= 10


def test_the_slot_wait_ends_well_before_the_agent_stops_waiting_for_the_store() -> None:
    # The agent gives up on a store call after STORE_TIMEOUT_SECONDS. A slot wait that came
    # close to it would let a slot free up late and run a verify nobody is waiting for.
    from agent.tools.store_client import STORE_TIMEOUT_SECONDS
    from backend.passwords import HASH_SLOT_TIMEOUT_SECONDS

    assert HASH_SLOT_TIMEOUT_SECONDS <= STORE_TIMEOUT_SECONDS / 2


@pytest.mark.parametrize("path", [CUSTOMER_VERIFY, STAFF_VERIFY], ids=["customer", "staff"])
def test_a_check_that_gets_no_slot_is_503_busy(
    store: TestClient, held_slots: SlotHolders, path: str
) -> None:
    response = store.post(path, json=CREDENTIALS[path])

    _assert_busy(response)


@pytest.mark.parametrize(
    "credentials",
    [
        {"email": ADA_EMAIL, "password": "not-the-password"},
        {"email": "nobody@example.com", "password": ADA_PASSWORD},
    ],
    ids=["wrong-password", "unknown-email"],
)
def test_busy_is_the_answer_whatever_the_credentials(
    store: TestClient, held_slots: SlotHolders, credentials: dict[str, str]
) -> None:
    _assert_busy(store.post(CUSTOMER_VERIFY, json=credentials))


def test_the_busy_answer_never_echoes_the_password(
    store: TestClient, held_slots: SlotHolders
) -> None:
    response = store.post(CUSTOMER_VERIFY, json=CREDENTIALS[CUSTOMER_VERIFY])

    assert ADA_PASSWORD not in response.text


def test_a_check_that_timed_out_takes_no_slot_with_it(
    store: TestClient, held_slots: SlotHolders
) -> None:
    for _ in range(3):
        _assert_busy(store.post(CUSTOMER_VERIFY, json=CREDENTIALS[CUSTOMER_VERIFY]))

    held_slots.let_go()
    answers = [store.post(CUSTOMER_VERIFY, json=CREDENTIALS[CUSTOMER_VERIFY]) for _ in range(3)]

    assert [answer.status_code for answer in answers] == [200, 200, 200]


# B5


_FIRST_UNKNOWN_EMAIL = """
import json, sys
from argon2 import PasswordHasher

counts = {"hash": 0, "verify": 0}
original_hash, original_verify = PasswordHasher.hash, PasswordHasher.verify

def counting_hash(self, password, **kwargs):
    counts["hash"] += 1
    return original_hash(self, password, **kwargs)

def counting_verify(self, hash, password):
    counts["verify"] += 1
    return original_verify(self, hash, password)

PasswordHasher.hash = counting_hash
PasswordHasher.verify = counting_verify

from fastapi.testclient import TestClient
from backend.config import Settings
from backend.main import create_app

database_url, token, base_url, path = sys.argv[1:5]
app = create_app(
    Settings(database_url=database_url, enable_admin_routes=False, service_token=token)
)
headers = {"Authorization": f"Bearer {token}"}
with TestClient(app, base_url=base_url, headers=headers) as client:
    counts["hash"] = counts["verify"] = 0
    response = client.post(
        path, json={"email": "nobody-at-all@example.com", "password": "some-password-1"}
    )
    during = dict(counts)
app.state.engine.dispose()
print(json.dumps({"status": response.status_code, "body": response.json(), **during}))
"""


def _first_unknown_email_check(test_db_url: str, path: str) -> dict[str, Any]:
    finished = subprocess.run(
        [
            sys.executable,
            "-c",
            _FIRST_UNKNOWN_EMAIL,
            test_db_url,
            STORE_TEST_SERVICE_TOKEN,
            STORE_TEST_URL,
            path,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert finished.returncode == 0, finished.stderr[-2000:]
    result: dict[str, Any] = json.loads(finished.stdout.strip().splitlines()[-1])
    return result


@pytest.mark.parametrize("path", [CUSTOMER_VERIFY, STAFF_VERIFY], ids=["customer", "staff"])
def test_the_first_unknown_email_after_start_up_builds_no_hash(test_db_url: str, path: str) -> None:
    result = _first_unknown_email_check(test_db_url, path)

    assert result["status"] == 401, result
    assert result["body"]["code"] == "invalid_credentials"
    assert (result["hash"], result["verify"]) == (0, 1), result
