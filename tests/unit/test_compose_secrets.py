"""The compose files and the sign-in secrets (feature 12, AC9).

`docker-compose.prod.yml` must refuse to start without SESSION_SECRET and
STORE_SERVICE_TOKEN: it reads them as `${NAME:?message}`, never with a default, and runs
the backend and the agent with ENVIRONMENT "production" written into the file, so no .env
can switch the production rules off. Sign-in is rate limited there by default.

`docker-compose.yml` (local work and evals) gives both secrets fixed development
defaults, which must be exactly the values the code falls back to (`agent.config` and
`backend.config`), so the backend and the agent agree on the store token out of the box.
Its sign-in limit is off by default: an eval run signs in every fixture customer from one
address.

The files are read with a small indentation reader instead of a YAML library, so the test
needs no new dependency. The last test asks `docker compose config` itself, and is skipped
where docker is not installed.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_FILE = REPO_ROOT / "docker-compose.yml"
PROD_FILE = REPO_ROOT / "docker-compose.prod.yml"
SECRETS = ("SESSION_SECRET", "STORE_SERVICE_TOKEN")
REQUIRED = re.compile(r"^\$\{([A-Z_][A-Z0-9_]*):\?[^}]+\}$")
DEFAULTED = re.compile(r"^\$\{([A-Z_][A-Z0-9_]*):-([^}]*)\}$")


def _environment(path: Path, service: str) -> dict[str, str]:
    """The `environment` mapping of one compose service: services at two spaces, keys at
    four, variables at six. A trailing ` # comment` is not part of the value."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = lines.index(f"  {service}:")
    environment: dict[str, str] = {}
    inside = False
    for line in lines[start + 1 :]:
        if re.match(r"^  \S", line):
            break
        if line == "    environment:":
            inside = True
            continue
        if inside:
            if re.match(r"^    \S", line):
                break
            match = re.match(r"^      ([A-Z_][A-Z0-9_]*): (.*)$", line)
            if match:
                value = re.sub(r"\s+#.*$", "", match.group(2)).strip()
                environment[match.group(1)] = value.strip('"')
    return environment


def _default(value: str, name: str) -> str:
    match = DEFAULTED.match(value)
    assert match is not None, f"{name} is not given a default: {value}"
    assert match.group(1) == name, value
    return match.group(2)


def test_the_reader_finds_existing_variables() -> None:
    # Guards the reader: if it found nothing, the checks below could not fail.
    assert _environment(PROD_FILE, "agent")["AGENT_MODEL"].startswith("${AGENT_MODEL:?")
    assert "WEB_ORIGIN" in _environment(DEV_FILE, "backend")


# Production


@pytest.mark.parametrize(
    ("service", "name"),
    [
        ("backend", "STORE_SERVICE_TOKEN"),
        ("agent", "SESSION_SECRET"),
        ("agent", "STORE_SERVICE_TOKEN"),
    ],
)
def test_production_requires_each_secret_with_no_default(service: str, name: str) -> None:
    value = _environment(PROD_FILE, service).get(name)

    assert value is not None, f"{service} does not get {name}"
    match = REQUIRED.match(value)
    assert match is not None, f"{service}'s {name} is not required: {value}"
    assert match.group(1) == name
    assert ":-" not in value


@pytest.mark.parametrize("service", ["backend", "agent"])
def test_production_hard_codes_the_production_environment(service: str) -> None:
    assert _environment(PROD_FILE, service).get("ENVIRONMENT") == "production"


def test_production_never_writes_a_secret_value_into_the_file() -> None:
    text = PROD_FILE.read_text(encoding="utf-8")

    assert "dev-session-secret" not in text
    assert "dev-store-service-token" not in text


def test_production_rate_limits_sign_in_by_default() -> None:
    value = _environment(PROD_FILE, "agent").get("LOGIN_RATE_LIMIT_PER_MINUTE", "")

    default = _default(value, "LOGIN_RATE_LIMIT_PER_MINUTE")
    assert default.isdigit() and int(default) > 0


# Development


def test_development_session_secret_defaults_to_the_agents_dev_value() -> None:
    from agent.config import DEV_SESSION_SECRET

    value = _environment(DEV_FILE, "agent")["SESSION_SECRET"]

    assert _default(value, "SESSION_SECRET") == DEV_SESSION_SECRET


def test_development_agent_token_defaults_to_the_agents_dev_value() -> None:
    from agent.config import DEV_STORE_SERVICE_TOKEN

    value = _environment(DEV_FILE, "agent")["STORE_SERVICE_TOKEN"]

    assert _default(value, "STORE_SERVICE_TOKEN") == DEV_STORE_SERVICE_TOKEN


def test_development_backend_token_defaults_to_the_stores_dev_value() -> None:
    from backend.config import DEV_STORE_SERVICE_TOKEN

    value = _environment(DEV_FILE, "backend")["STORE_SERVICE_TOKEN"]

    assert _default(value, "STORE_SERVICE_TOKEN") == DEV_STORE_SERVICE_TOKEN


def test_the_agent_and_the_store_share_one_dev_token() -> None:
    import agent.config
    import backend.config

    assert agent.config.DEV_STORE_SERVICE_TOKEN == backend.config.DEV_STORE_SERVICE_TOKEN


def test_the_dev_values_are_at_least_32_bytes_and_differ() -> None:
    from agent.config import DEV_SESSION_SECRET, DEV_STORE_SERVICE_TOKEN

    assert len(DEV_SESSION_SECRET.encode()) >= 32
    assert len(DEV_STORE_SERVICE_TOKEN.encode()) >= 32
    assert DEV_SESSION_SECRET != DEV_STORE_SERVICE_TOKEN


@pytest.mark.parametrize("service", ["backend", "agent"])
def test_development_is_not_production(service: str) -> None:
    assert _environment(DEV_FILE, service).get("ENVIRONMENT", "") != "production"


def test_development_leaves_sign_in_unlimited_by_default() -> None:
    value = _environment(DEV_FILE, "agent").get("LOGIN_RATE_LIMIT_PER_MINUTE")

    assert value is not None, "the agent does not get LOGIN_RATE_LIMIT_PER_MINUTE"
    assert _default(value, "LOGIN_RATE_LIMIT_PER_MINUTE") == ""


# Compose itself refuses


def _required_names() -> list[str]:
    text = PROD_FILE.read_text(encoding="utf-8")
    return sorted(set(re.findall(r"\$\{([A-Z_][A-Z0-9_]*):\?", text)))


def _compose_config(env_file: Path, values: dict[str, str]) -> subprocess.CompletedProcess[str]:
    # Only PATH and HOME come from the real environment; an empty --env-file keeps the
    # developer's .env out of it.
    environment = {key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ}
    environment.update(values)
    return subprocess.run(
        ["docker", "compose", "--env-file", str(env_file), "-f", str(PROD_FILE), "config", "-q"],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
@pytest.mark.parametrize("missing", SECRETS)
def test_compose_refuses_the_production_file_without_each_secret(
    tmp_path: Path, missing: str
) -> None:
    env_file = tmp_path / "empty.env"
    env_file.write_text("", encoding="utf-8")
    values = {name: "x" * 40 for name in _required_names()}
    assert set(SECRETS) <= set(values)

    complete = _compose_config(env_file, values)
    del values[missing]
    refused = _compose_config(env_file, values)

    if complete.returncode != 0 and "Cannot connect" in complete.stderr:
        pytest.skip("docker compose could not run here")
    assert complete.returncode == 0, complete.stderr
    assert refused.returncode != 0
    assert missing in refused.stderr
