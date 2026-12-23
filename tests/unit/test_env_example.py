"""`.env.example` lists every variable the app reads (feature 08).

The names are collected from the code, not from a list kept by hand, so a variable added
later without documenting it fails here:

- Python: `os.environ.get("NAME")`, `os.environ["NAME"]`, `os.getenv("NAME")` and the
  `_optional("NAME")` helper, in agent/, backend/, evals/ and the test conftests
- both compose files: every `${NAME` they interpolate (`$${...}` is an escaped literal)
- the web UI: every `VITE_*` name in web/src and web/vite.config.ts, and every
  `process.env.NAME` in web/vite.config.ts

Each name must appear in `.env.example` as `NAME=` or commented out as `# NAME=`.
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_EXAMPLE = REPO_ROOT / ".env.example"
PYTHON_DIRS = ("agent", "backend", "evals")
COMPOSE_FILES = ("docker-compose.yml", "docker-compose.prod.yml")
VITE_CONFIG = REPO_ROOT / "web" / "vite.config.ts"
WEB_SOURCE = REPO_ROOT / "web" / "src"

# Read by the code but set by the system or the test runner, never by a user's .env.
NOT_APP_SETTINGS = {
    "PATH": "the shell's search path, passed through to subprocesses",
    "PYTHONPATH": "Python's own import path, passed through to subprocesses",
    "PYTHONHASHSEED": "fixed by tests that need repeatable hashing in a subprocess",
}

# Variables this feature adds; each must be found by the scan below and documented.
FEATURE_08_VARIABLES = (
    "DAILY_COST_LIMIT_USD",
    "MESSAGE_RATE_LIMIT_PER_MINUTE",
    "ALLOWED_HOSTS",
    "BIND_ADDRESS",
    "POSTGRES_PASSWORD",
)

# Variables feature 12 (sign-in) adds.
FEATURE_12_VARIABLES = (
    "SESSION_SECRET",
    "STORE_SERVICE_TOKEN",
    "LOGIN_RATE_LIMIT_PER_MINUTE",
    "ENVIRONMENT",
)

# Variable feature 16 (fitting requests into the model's context) adds.
FEATURE_16_VARIABLES = ("MODEL_CONTEXT_TOKENS",)

_NAME = r"([A-Z][A-Z0-9_]*)"
PYTHON_READS = (
    re.compile(rf"os\.environ\.get\(\s*[\"']{_NAME}[\"']"),
    re.compile(rf"os\.environ\[\s*[\"']{_NAME}[\"']\s*\]"),
    re.compile(rf"os\.getenv\(\s*[\"']{_NAME}[\"']"),
    re.compile(rf"_optional\(\s*[\"']{_NAME}[\"']"),
)
COMPOSE_READ = re.compile(rf"(?<!\$)\$\{{{_NAME}")
VITE_NAME = re.compile(r"\b(VITE_[A-Z0-9_]+)\b")
PROCESS_ENV = re.compile(rf"process\.env(?:\.{_NAME}|\[\s*[\"']{_NAME}[\"']\s*\])")


def _python_files() -> list[Path]:
    files = [
        path
        for folder in PYTHON_DIRS
        for path in (REPO_ROOT / folder).rglob("*.py")
        if "__pycache__" not in path.parts
    ]
    return files + sorted((REPO_ROOT / "tests").rglob("conftest.py"))


def _python_names() -> set[str]:
    names: set[str] = set()
    for path in _python_files():
        source = path.read_text(encoding="utf-8")
        for pattern in PYTHON_READS:
            names.update(pattern.findall(source))
    return names


def _compose_names() -> set[str]:
    # Runs at collection time for the parametrisation, so a missing file must not raise
    # here: that would stop the whole run. test_both_compose_files_exist reports it instead.
    names: set[str] = set()
    for name in COMPOSE_FILES:
        path = REPO_ROOT / name
        if path.is_file():
            names.update(COMPOSE_READ.findall(path.read_text(encoding="utf-8")))
    return names


def _web_names() -> set[str]:
    sources = [VITE_CONFIG, *sorted(WEB_SOURCE.rglob("*.ts")), *sorted(WEB_SOURCE.rglob("*.tsx"))]
    names: set[str] = set()
    for path in sources:
        names.update(VITE_NAME.findall(path.read_text(encoding="utf-8")))
    for dotted, indexed in PROCESS_ENV.findall(VITE_CONFIG.read_text(encoding="utf-8")):
        names.add(dotted or indexed)
    return names


def _documented(name: str) -> bool:
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    return re.search(rf"^(?:#\s*)?{re.escape(name)}=", text, re.MULTILINE) is not None


def _read_names() -> set[str]:
    return (_python_names() | _compose_names() | _web_names()) - set(NOT_APP_SETTINGS)


# The scan itself


def test_the_scan_finds_variables_from_every_kind_of_source() -> None:
    # Guards the scan: if a pattern stopped matching, every other test here would pass
    # without checking anything.
    assert {"AGENT_MODEL", "STORE_DATABASE_URL", "OPENAI_BASE_URL"} <= _python_names()
    assert {"TEST_STORE_DATABASE_URL", "TEST_AGENT_DATABASE_URL"} <= _python_names()
    assert {"AGENT_MODEL", "WEB_ORIGIN", "AGENT_OPENAI_BASE_URL"} <= _compose_names()
    assert {"VITE_AGENT_API_URL", "VITE_STORE_API_URL"} <= _web_names()


def test_both_compose_files_exist() -> None:
    for name in COMPOSE_FILES:
        assert (REPO_ROOT / name).is_file(), f"{name} is missing"


def test_an_escaped_dollar_in_compose_is_not_a_variable() -> None:
    assert COMPOSE_READ.findall("command: sh -c 'echo $${HOME}' ${REAL_ONE:-x}") == ["REAL_ONE"]


# The rule


@pytest.mark.parametrize("name", sorted(_read_names()))
def test_every_variable_the_app_reads_is_in_the_env_example(name: str) -> None:
    assert _documented(name), f"{name} is read but not listed in .env.example"


@pytest.mark.parametrize("name", FEATURE_08_VARIABLES)
def test_the_new_deployment_variables_are_read_and_documented(name: str) -> None:
    assert name in _read_names(), f"{name} is not read anywhere the scan looks"
    assert _documented(name), f"{name} is not listed in .env.example"


@pytest.mark.parametrize("name", FEATURE_12_VARIABLES)
def test_the_sign_in_variables_are_read_and_documented(name: str) -> None:
    assert name in _read_names(), f"{name} is not read anywhere the scan looks"
    assert _documented(name), f"{name} is not listed in .env.example"


@pytest.mark.parametrize("name", ["SESSION_SECRET", "STORE_SERVICE_TOKEN"])
def test_the_sign_in_secrets_are_read_by_the_python_code(name: str) -> None:
    # Compose passing them on is not enough: the services must read them.
    assert name in _python_names(), f"{name} is not read by agent/, backend/ or evals/"


@pytest.mark.parametrize("name", ["SESSION_SECRET", "STORE_SERVICE_TOKEN"])
def test_the_env_example_holds_no_value_for_a_sign_in_secret(name: str) -> None:
    # An example value would be copied into real .env files and used in production.
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    values = re.findall(rf"^(?:#\s*)?{name}=(.*)$", text, re.MULTILINE)
    assert values
    assert all(value.strip() == "" for value in values), f"{name} has a value in .env.example"


@pytest.mark.parametrize("name", FEATURE_16_VARIABLES)
def test_the_context_size_variable_is_read_and_documented(name: str) -> None:
    assert name in _python_names(), f"{name} is not read by agent/, backend/ or evals/"
    assert _documented(name), f"{name} is not listed in .env.example"


@pytest.mark.parametrize("compose_file", COMPOSE_FILES)
def test_both_compose_files_pass_the_context_size_to_the_agent(compose_file: str) -> None:
    path = REPO_ROOT / compose_file
    assert "MODEL_CONTEXT_TOKENS" in COMPOSE_READ.findall(path.read_text(encoding="utf-8"))


def test_the_env_example_says_to_set_the_context_size_to_0_for_openai() -> None:
    explanation = _explanation_of("MODEL_CONTEXT_TOKENS")

    assert "OpenAI" in explanation, explanation
    assert re.search(r"\b0\b", explanation), explanation
    assert "4096" in explanation.replace(",", ""), explanation


def _explanation_of(name: str) -> str:
    """The line in .env.example that sets `name` and the indented comment lines under it,
    the file's way of explaining a variable."""
    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if re.match(rf"(?:#\s*)?{name}=", line)), None)
    assert start is not None, f"{name} is not set in .env.example"
    block = [lines[start]]
    for line in lines[start + 1 :]:
        if not re.match(r"#\s{2,}\S", line):
            break
        block.append(line)
    return "\n".join(block)
