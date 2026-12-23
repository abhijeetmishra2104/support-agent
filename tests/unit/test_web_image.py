"""The production web image and its nginx config (feature 13, AC1 to AC3).

The production stack serves the built UI from an unprivileged nginx image instead of
`vite preview`. `web/Dockerfile.prod` is a multi-stage build: the same pinned Node image as
the development one builds `web/dist`, runs the bundle's secret scan and renders the nginx
config; the final stage is `nginx-unprivileged`, pinned by digest, running as a non-root
user with a health check. The development image (`web/Dockerfile`, `vite preview`) and the
development compose file are unchanged.

The nginx config comes from two templates in `web/nginx/`, filled in at build time (the
`@SERVER_NAMES@` and `@CONTENT_SECURITY_POLICY@` tokens). nginx drops a server's
add_header lines in any location that has add_header lines of its own, so every location
that sets a header includes the shared security-header snippet. Hashed assets are cached
for a year, index.html never; an unknown path gets index.html (the SPA fallback) but a
missing asset is a 404. Only the configured host names are served (anything else is 400
from a default server), only GET and HEAD (else 405), and the access log leaves out query
strings, cookies and headers.

Everything here is read from the files, without Docker: the compose files with a small
indentation reader (no YAML dependency), the Dockerfiles line by line and the nginx
templates with a tokenizer that respects quotes. CI's prod-stack job checks the served
headers for real.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB = REPO_ROOT / "web"
PROD_DOCKERFILE = WEB / "Dockerfile.prod"
DEV_DOCKERFILE = WEB / "Dockerfile"
SERVER_TEMPLATE = WEB / "nginx" / "default.conf.template"
HEADERS_TEMPLATE = WEB / "nginx" / "security-headers.conf.template"
DEV_COMPOSE = REPO_ROOT / "docker-compose.yml"
PROD_COMPOSE = REPO_ROOT / "docker-compose.prod.yml"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"

SNIPPET_PATH = "/etc/nginx/snippets/security-headers.conf"
NGINX_ROOT = "/usr/share/nginx/html"
PORT = "5173"
PLACEHOLDERS = {"SERVER_NAMES", "CONTENT_SECURITY_POLICY"}
ONE_YEAR_SECONDS = 31_536_000
DIGEST = r"@sha256:[0-9a-f]{64}"
NGINX_IMAGE = re.compile(
    rf"^(?:docker\.io/)?(?:nginxinc|nginx)/nginx-unprivileged:[^@\s]+{DIGEST}$"
)
PINNED_NODE_IMAGE = re.compile(rf"^(?:docker\.io/)?(?:library/)?node:[^@\s]+{DIGEST}$")
ROOT_USERS = {"root", "0", "root:root", "0:0", "root:0", "0:root"}


# Compose files: a small reader for the subset of YAML they use


Node = Union[str, list["Node"], dict[str, "Node"]]  # noqa: UP007 (a recursive alias)
_KEY = re.compile(r"^([A-Za-z0-9_.\-]+):(?:\s+(.*))?$")


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _scalar(value: str) -> Node:
    """A scalar, or an inline list such as `["ALL"]`."""
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        return [_unquote(part) for part in inner.split(",")] if inner else []
    return _unquote(value)


def _yaml_lines(path: Path) -> list[tuple[int, str]]:
    """(indent, text) for every line that is not blank or only a comment, with a trailing
    ` # comment` removed."""
    lines: list[tuple[int, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        text = re.sub(r"\s+#.*$", "", stripped)
        lines.append((len(raw) - len(raw.lstrip(" ")), text))
    return lines


def _parse_yaml(lines: list[tuple[int, str]], start: int, indent: int) -> tuple[Node, int]:
    """The block at `indent` starting at line `start`, and the index after it."""
    if lines[start][1].startswith("- "):
        items: list[Node] = []
        index = start
        while index < len(lines) and lines[index][0] == indent:
            if not lines[index][1].startswith("- "):
                break
            items.append(_scalar(lines[index][1][2:]))
            index += 1
        return items, index
    mapping: dict[str, Node] = {}
    index = start
    while index < len(lines) and lines[index][0] == indent:
        match = _KEY.match(lines[index][1])
        assert match is not None, f"cannot read line: {lines[index][1]!r}"
        key, value = match.group(1), match.group(2)
        index += 1
        if value:
            mapping[key] = _scalar(value)
        elif index < len(lines) and lines[index][0] > indent:
            mapping[key], index = _parse_yaml(lines, index, lines[index][0])
        else:
            mapping[key] = ""
    return mapping, index


def _compose(path: Path) -> dict[str, Node]:
    lines = _yaml_lines(path)
    document, _ = _parse_yaml(lines, 0, 0)
    assert isinstance(document, dict)
    return document


def _mapping(node: Node | None, name: str) -> dict[str, Node]:
    assert isinstance(node, dict), f"{name} is not a mapping: {node!r}"
    return node


def _web_service(path: Path) -> dict[str, Node]:
    services = _mapping(_compose(path).get("services"), "services")
    return _mapping(services.get("web"), "services.web")


def _as_list(node: Node | None) -> list[str]:
    """A compose list given as a block, inline, or a single string."""
    if node is None:
        return []
    if isinstance(node, str):
        return [node]
    assert isinstance(node, list), node
    return [item for item in node if isinstance(item, str)]


def _build_args(service: dict[str, Node]) -> dict[str, str]:
    build = _mapping(service.get("build"), "web.build")
    args = build.get("args", {})
    if isinstance(args, list):
        # The `- NAME=value` form.
        pairs = [item.split("=", 1) for item in _as_list(args)]
        return {pair[0]: pair[1] if len(pair) > 1 else "" for pair in pairs}
    return {
        key: value
        for key, value in _mapping(args, "web.build.args").items()
        if isinstance(value, str)
    }


def test_the_compose_reader_finds_known_values() -> None:
    # Guards the reader: if it found nothing, the checks below could not fail.
    dev_web = _web_service(DEV_COMPOSE)
    services = _mapping(_compose(PROD_COMPOSE).get("services"), "services")
    agent = _mapping(services.get("agent"), "services.agent")

    assert _mapping(dev_web.get("build"), "build")["context"] == "./web"
    assert (
        _build_args(dev_web)["VITE_AGENT_API_URL"] == "${VITE_AGENT_API_URL:-http://localhost:8001}"
    )
    assert _as_list(agent.get("networks")) == ["default", "data"]
    assert _mapping(agent.get("environment"), "environment")["ENVIRONMENT"] == "production"


# Dockerfiles: instructions grouped by build stage


@dataclass
class Stage:
    image: str
    name: str | None
    instructions: list[tuple[str, str]] = field(default_factory=list)

    def all(self, keyword: str) -> list[str]:
        return [args for kw, args in self.instructions if kw == keyword]

    def text(self) -> str:
        return "\n".join(f"{kw} {args}" for kw, args in self.instructions)


def _instructions(path: Path) -> list[tuple[str, str]]:
    """(KEYWORD, arguments) per instruction, with comments dropped and `\\` continuations
    joined."""
    logical: list[str] = []
    pending = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if stripped.startswith("#") or (not stripped and not pending):
            continue
        if stripped.endswith("\\"):
            pending += stripped[:-1] + " "
            continue
        logical.append(pending + stripped)
        pending = ""
    if pending:
        logical.append(pending)
    result: list[tuple[str, str]] = []
    for line in logical:
        keyword, _, args = line.partition(" ")
        result.append((keyword.upper(), args.strip()))
    return result


def _stages(path: Path) -> list[Stage]:
    stages: list[Stage] = []
    for keyword, args in _instructions(path):
        if keyword == "FROM":
            parts = [part for part in args.split() if not part.startswith("--")]
            name = parts[2] if len(parts) >= 3 and parts[1].upper() == "AS" else None
            stages.append(Stage(image=parts[0], name=name))
        elif stages:
            stages[-1].instructions.append((keyword, args))
    assert stages, f"{path.name} has no FROM"
    return stages


def _prod_stages() -> list[Stage]:
    assert PROD_DOCKERFILE.is_file(), "web/Dockerfile.prod does not exist"
    return _stages(PROD_DOCKERFILE)


def _final_stage() -> Stage:
    return _prod_stages()[-1]


def _build_stages() -> list[Stage]:
    return _prod_stages()[:-1]


def test_the_dockerfile_reader_reads_the_development_image() -> None:
    stages = _stages(DEV_DOCKERFILE)

    assert len(stages) == 1
    assert PINNED_NODE_IMAGE.match(stages[0].image)
    assert stages[0].all("CMD")


# AC1: the production stack serves the UI from the static server


def test_the_production_web_service_builds_the_production_dockerfile() -> None:
    build = _mapping(_web_service(PROD_COMPOSE).get("build"), "web.build")

    assert build.get("context") == "./web"
    assert build.get("dockerfile") == "Dockerfile.prod"


def test_the_development_web_service_still_builds_the_vite_image() -> None:
    build = _mapping(_web_service(DEV_COMPOSE).get("build"), "web.build")

    assert build.get("context") == "./web"
    assert build.get("dockerfile", "Dockerfile") == "Dockerfile"


def test_the_development_image_still_runs_vite_preview() -> None:
    command = " ".join(_stages(DEV_DOCKERFILE)[-1].all("CMD"))

    assert "vite" in command
    assert "preview" in command


def test_the_production_image_is_a_multi_stage_build() -> None:
    assert len(_prod_stages()) >= 2


def test_the_production_image_serves_with_unprivileged_nginx_pinned_by_digest() -> None:
    image = _final_stage().image

    assert NGINX_IMAGE.match(image), f"the final stage is not pinned nginx-unprivileged: {image}"


def test_the_production_image_builds_with_the_development_images_pinned_node() -> None:
    dev_image = _stages(DEV_DOCKERFILE)[0].image
    build_images = [stage.image for stage in _build_stages()]

    assert PINNED_NODE_IMAGE.match(build_images[0]), build_images[0]
    assert build_images[0] == dev_image


def test_every_production_build_stage_is_pinned_by_digest() -> None:
    for stage in _prod_stages():
        assert re.search(DIGEST + "$", stage.image), f"{stage.image} is not pinned by digest"


def test_the_production_image_does_not_serve_with_vite_or_node() -> None:
    final = _final_stage()
    text = final.text().lower()

    assert "vite" not in text
    assert "preview" not in text
    assert "npm" not in text
    for command in [*final.all("CMD"), *final.all("ENTRYPOINT")]:
        assert "node" not in command.lower(), command


def test_the_production_image_scans_the_bundle_for_secrets_while_building() -> None:
    build_text = "\n".join(stage.text() for stage in _build_stages())

    assert re.search(r"npm run build\b", build_text)
    assert "npm run check:bundle" in build_text


def test_the_production_image_renders_the_nginx_config_while_building() -> None:
    build_text = "\n".join(stage.text() for stage in _build_stages())

    assert "write-nginx-config" in build_text


def test_the_production_image_copies_the_build_into_the_nginx_root() -> None:
    build_names = {stage.name for stage in _build_stages() if stage.name}
    copies = _final_stage().all("COPY")

    from_build = [
        copy
        for copy in copies
        if any(f"--from={name}" in copy for name in build_names) and "dist" in copy
    ]
    assert from_build, f"no COPY of dist from a build stage: {copies}"
    assert any(copy.rstrip("/").endswith(NGINX_ROOT) for copy in from_build), from_build


def test_the_production_image_installs_the_config_and_the_header_snippet() -> None:
    text = _final_stage().text()

    assert "/etc/nginx/conf.d" in text
    assert "/etc/nginx/snippets" in text


def test_the_production_image_checks_its_nginx_config_while_building() -> None:
    runs = _final_stage().all("RUN")

    assert any(re.search(r"\bnginx -t\b", run) for run in runs), runs


def test_the_production_image_exposes_the_web_port() -> None:
    assert any(PORT in expose.split() for expose in _final_stage().all("EXPOSE"))


@pytest.mark.parametrize("name", ["ALLOWED_HOSTS", "VITE_AGENT_API_URL", "VITE_STORE_API_URL"])
def test_the_production_image_takes_each_setting_as_a_build_argument(name: str) -> None:
    arguments = [arg.split("=", 1)[0] for stage in _build_stages() for arg in stage.all("ARG")]

    assert name in arguments


@pytest.mark.parametrize("name", ["ALLOWED_HOSTS", "VITE_AGENT_API_URL", "VITE_STORE_API_URL"])
def test_the_production_compose_file_passes_each_setting_to_the_build(name: str) -> None:
    value = _build_args(_web_service(PROD_COMPOSE)).get(name)

    assert value is not None, f"web is not built with {name}"
    assert value.startswith(f"${{{name}:-"), value


# AC3: the web container runs as a non-root user


def test_the_production_image_runs_as_a_non_root_user() -> None:
    users = _final_stage().all("USER")

    assert users, "the final stage sets no USER, so it runs as the base image's user"
    assert users[-1].strip() not in ROOT_USERS


def test_the_production_image_has_a_health_check() -> None:
    checks = _final_stage().all("HEALTHCHECK")

    assert checks, "the final stage has no HEALTHCHECK"
    assert checks[-1].strip().upper() != "NONE"
    assert PORT in checks[-1]


def test_the_production_web_container_has_a_read_only_file_system() -> None:
    service = _web_service(PROD_COMPOSE)

    assert service.get("read_only") == "true"


@pytest.mark.parametrize("path", ["/tmp", "/var/cache/nginx"])
def test_the_production_web_container_gets_a_writable_tmpfs_for(path: str) -> None:
    mounts = [entry.split(":", 1)[0] for entry in _as_list(_web_service(PROD_COMPOSE).get("tmpfs"))]

    assert path in mounts


def test_the_production_web_container_drops_every_capability() -> None:
    assert _as_list(_web_service(PROD_COMPOSE).get("cap_drop")) == ["ALL"]


def test_the_production_web_container_cannot_gain_privileges() -> None:
    options = _as_list(_web_service(PROD_COMPOSE).get("security_opt"))

    assert any(option.replace("=", ":") == "no-new-privileges:true" for option in options), options


# nginx templates: a tokenizer that respects quotes, and the directive tree


@dataclass
class Directive:
    name: str
    args: list[str]
    block: list[Directive] | None = None

    def find(self, name: str) -> list[Directive]:
        return [child for child in self.block or [] if child.name == name]


_SYMBOLS = "{};"


def _nginx_tokens(text: str) -> list[tuple[str, str]]:
    """("sym", "{" | "}" | ";") or ("word", text), with quotes removed from quoted words."""
    tokens: list[tuple[str, str]] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
        elif char == "#":
            end = text.find("\n", index)
            index = len(text) if end == -1 else end
        elif char in _SYMBOLS:
            tokens.append(("sym", char))
            index += 1
        elif char in "\"'":
            end = index + 1
            while end < len(text) and text[end] != char:
                end += 2 if text[end] == "\\" else 1
            assert end < len(text), "unterminated quote in the nginx template"
            tokens.append(("word", text[index + 1 : end]))
            index = end + 1
        else:
            end = index
            while end < len(text) and not text[end].isspace() and text[end] not in _SYMBOLS:
                end += 1
            tokens.append(("word", text[index:end]))
            index = end
    return tokens


def _nginx_block(tokens: list[tuple[str, str]], start: int) -> tuple[list[Directive], int]:
    directives: list[Directive] = []
    words: list[str] = []
    index = start
    while index < len(tokens):
        kind, value = tokens[index]
        index += 1
        if kind == "word":
            words.append(value)
        elif value == ";":
            assert words, "an empty directive"
            directives.append(Directive(words[0], words[1:]))
            words = []
        elif value == "{":
            assert words, "a block without a directive"
            block, index = _nginx_block(tokens, index)
            directives.append(Directive(words[0], words[1:], block))
            words = []
        else:
            assert not words, f"unfinished directive {words}"
            return directives, index
    assert not words, f"unfinished directive {words}"
    return directives, index


def _nginx(path: Path) -> Directive:
    assert path.is_file(), f"{path.relative_to(REPO_ROOT)} does not exist"
    directives, _ = _nginx_block(_nginx_tokens(path.read_text(encoding="utf-8")), 0)
    return Directive("<file>", [], directives)


def _servers() -> list[Directive]:
    servers = _nginx(SERVER_TEMPLATE).find("server")
    assert servers, "the template has no server block"
    return servers


def _is_default(server: Directive) -> bool:
    return any("default_server" in listen.args for listen in server.find("listen"))


def _app_server() -> Directive:
    apps = [server for server in _servers() if not _is_default(server)]
    assert len(apps) == 1, f"expected one server for the app, found {len(apps)}"
    return apps[0]


def _locations() -> dict[str, Directive]:
    """The app server's locations by their match, such as "/assets/" or "= /index.html"."""
    return {" ".join(location.args): location for location in _app_server().find("location")}


def _location(match: str) -> Directive:
    locations = _locations()
    assert match in locations, f"no `location {match}`; found {sorted(locations)}"
    return locations[match]


def _headers(location: Directive) -> dict[str, list[str]]:
    return {header.args[0].lower(): header.args[1:] for header in location.find("add_header")}


def _includes_snippet(location: Directive) -> bool:
    return any(include.args == [SNIPPET_PATH] for include in location.find("include"))


def test_the_nginx_reader_keeps_quoted_braces_inside_words() -> None:
    tokens = _nginx_tokens("log_format x '{\"a\":$status}'; server { listen 1; }")

    directives, _ = _nginx_block(tokens, 0)
    assert [d.name for d in directives] == ["log_format", "server"]
    assert directives[0].args == ["x", '{"a":$status}']
    assert directives[1].find("listen")[0].args == ["1"]


# AC2: the headers, the caching and the SPA fallback


def test_the_app_server_has_the_expected_locations() -> None:
    assert {"/assets/", "= /index.html", "/"} <= set(_locations())


def test_every_location_sends_the_security_headers() -> None:
    server_level = _includes_snippet(_app_server()) and not _app_server().find("add_header")
    for match, location in _locations().items():
        # A location with add_header lines of its own drops the server's, so it must
        # include the snippet itself.
        if location.find("add_header") or not server_level:
            assert _includes_snippet(location), f"`location {match}` misses the header snippet"


def test_the_header_snippet_sets_the_policy_nosniff_and_no_referrer_always() -> None:
    headers = {
        header.args[0]: header.args[1:] for header in _nginx(HEADERS_TEMPLATE).find("add_header")
    }

    assert headers.get("Content-Security-Policy") == ["@CONTENT_SECURITY_POLICY@", "always"]
    assert headers.get("X-Content-Type-Options") == ["nosniff", "always"]
    assert headers.get("Referrer-Policy") == ["no-referrer", "always"]


def test_hashed_assets_are_cached_for_a_year_and_immutable() -> None:
    cache = _headers(_location("/assets/")).get("cache-control")

    assert cache is not None, "/assets/ sets no Cache-Control"
    max_age = re.search(r"max-age=(\d+)", cache[0])
    assert max_age is not None and int(max_age.group(1)) >= ONE_YEAR_SECONDS
    assert "immutable" in cache[0]


def test_a_missing_assets_404_is_not_cached_as_immutable() -> None:
    # Without `always`, nginx adds the header only to successful and redirect answers, so
    # a 404 for an asset that is not there yet (a deploy in progress) is not cached for a
    # year. The security headers keep `always`.
    cache = _headers(_location("/assets/")).get("cache-control")

    assert cache is not None, "/assets/ sets no Cache-Control"
    assert "always" not in cache, cache


@pytest.mark.parametrize("match", ["= /index.html", "/"])
def test_index_html_is_never_cached(match: str) -> None:
    cache = _headers(_location(match)).get("cache-control")

    assert cache is not None, f"`location {match}` sets no Cache-Control"
    assert cache == ["no-cache", "always"]


def test_an_unknown_path_falls_back_to_index_html() -> None:
    tries = _location("/").find("try_files")

    assert tries, "`location /` has no try_files"
    assert tries[0].args[0] == "$uri"
    assert tries[0].args[-1] == "/index.html"


def test_a_missing_asset_is_404_not_index_html() -> None:
    tries = _location("/assets/").find("try_files")

    assert tries, "`location /assets/` has no try_files"
    assert tries[0].args == ["$uri", "=404"]


def test_the_app_is_served_from_the_nginx_root() -> None:
    roots = _app_server().find("root")

    assert [root.args for root in roots] == [[NGINX_ROOT]]


def test_the_app_server_answers_only_the_configured_host_names() -> None:
    names = _app_server().find("server_name")

    assert [name.args for name in names] == [["@SERVER_NAMES@"]]


def test_any_other_host_gets_400_from_a_default_server() -> None:
    defaults = [server for server in _servers() if _is_default(server)]

    assert len(defaults) == 1
    default = defaults[0]
    assert [r.args for r in default.find("return")] == [["400"]]
    assert not default.find("root")
    assert not default.find("location")


def test_both_servers_listen_on_the_web_port() -> None:
    for server in _servers():
        assert [listen.args[0] for listen in server.find("listen")] == [PORT]


def test_methods_other_than_get_and_head_get_405() -> None:
    checks = [
        condition
        for condition in _app_server().find("if")
        if "$request_method" in condition.args[0] or "$request_method" in condition.args
    ]

    assert checks, "the app server does not check the request method"
    condition = " ".join(checks[0].args)
    assert "GET" in condition and "HEAD" in condition
    assert [r.args for r in checks[0].find("return")] == [["405"]]


def test_the_405_answer_carries_the_security_headers() -> None:
    # The method check answers at server level, before any location, so only headers set
    # at server level reach the 405.
    assert _includes_snippet(_app_server()), "the app server misses the header snippet"


def test_the_default_servers_400_carries_the_security_headers() -> None:
    [default] = [server for server in _servers() if _is_default(server)]

    assert _includes_snippet(default), "the default server misses the header snippet"


def _size_in_bytes(value: str) -> int:
    match = re.fullmatch(r"(\d+)([kKmMgG]?)", value)
    assert match is not None, f"cannot read the size {value!r}"
    unit = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3}[match.group(2).lower()]
    return int(match.group(1)) * unit


def test_the_app_server_refuses_request_bodies_over_one_kilobyte() -> None:
    # Only GET and HEAD are served, so no real request has a body; a large one would only
    # end up in nginx's error log. 0 would turn the check off.
    sizes = [d.args for d in _app_server().find("client_max_body_size")] or [
        d.args for d in _nginx(SERVER_TEMPLATE).find("client_max_body_size")
    ]

    assert sizes, "no client_max_body_size, so nginx's default of 1 MB applies"
    assert len(sizes[-1]) == 1, sizes
    assert 0 < _size_in_bytes(sizes[-1][0]) <= 1024, sizes


def test_the_server_does_not_send_its_version() -> None:
    tokens = [d.args for d in _nginx(SERVER_TEMPLATE).find("server_tokens")]
    tokens += [d.args for server in _servers() for d in server.find("server_tokens")]

    assert ["off"] in tokens


def test_every_server_logs_with_a_format_defined_here() -> None:
    formats = {d.args[0] for d in _nginx(SERVER_TEMPLATE).find("log_format")}
    for server in _servers():
        logs = server.find("access_log")
        # The image's own "main" format logs the whole request line, query string included.
        assert logs, "a server without access_log falls back to the image's main format"
        for log in logs:
            assert log.args == ["off"] or (len(log.args) >= 2 and log.args[1] in formats), log.args


_LEAKY_VARIABLES = re.compile(
    r"\$(request(?![_a-z])|request_uri|args|arg_\w+|query_string|is_args|request_body"
    r"|http_\w+|cookie_\w+|sent_http_set_cookie|remote_user)"
)


def test_the_access_log_leaves_out_query_strings_cookies_and_headers() -> None:
    formats = _nginx(SERVER_TEMPLATE).find("log_format")

    assert formats, "the template defines no log format"
    for log_format in formats:
        pattern = " ".join(log_format.args[1:])
        assert _LEAKY_VARIABLES.search(pattern) is None, pattern
        assert "$status" in pattern and "$request_method" in pattern


# The logged path is the one the client asked for, without its query string


_MAP_KEYWORDS = {"default", "hostnames", "volatile", "include"}
_PCRE_NAMED_GROUP = re.compile(r"\(\?<(?=[A-Za-z_])")
_MAP_VARIABLE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")


def _log_path_variable() -> str:
    [log_format] = _nginx(SERVER_TEMPLATE).find("log_format")
    pattern = " ".join(log_format.args[1:])
    match = re.search(r'"path":"(\$\w+)"', pattern)
    assert match is not None, f"the log format has no path field: {pattern}"
    return match.group(1)


def _map_for(variable: str) -> Directive:
    maps = [d for d in _nginx(SERVER_TEMPLATE).find("map") if d.args[1:] == [variable]]
    assert len(maps) == 1, f"no single `map ... {variable}` in the template"
    return maps[0]


def _substitute(value: str, match: re.Match[str]) -> str:
    def variable(found: re.Match[str]) -> str:
        name = found.group(1) or found.group(2)
        if name.isdigit():
            return match.group(int(name)) or ""
        groups = match.groupdict()
        assert name in groups, f"the map's value uses ${name}, which no capture sets"
        return groups[name] or ""

    return _MAP_VARIABLE.sub(variable, value)


def _map_value(directive: Directive, source: str) -> str:
    """What nginx's `map` gives for `source`: an exact match first, then the regular
    expressions in order, then the default ("" when none)."""
    entries = [entry for entry in directive.block or [] if entry.name not in _MAP_KEYWORDS]
    for entry in entries:
        if not entry.name.startswith("~") and entry.name == source:
            return entry.args[0]
    for entry in entries:
        if entry.name.startswith("~"):
            flags = re.IGNORECASE if entry.name.startswith("~*") else 0
            expression = _PCRE_NAMED_GROUP.sub("(?P<", entry.name.lstrip("~*"))
            match = re.search(expression, source, flags)
            if match is not None:
                return _substitute(entry.args[0], match)
    defaults = [entry.args[0] for entry in directive.block or [] if entry.name == "default"]
    return defaults[0] if defaults else ""


def test_the_map_reader_reads_a_named_capture() -> None:
    # Guards the reader: if it returned its input unchanged, the checks below could pass.
    directives, _ = _nginx_block(
        _nginx_tokens('map $request_uri $p { "~^(?<p>[^?]*)" $p; default x; }'), 0
    )

    assert _map_value(directives[0], "/a?b") == "/a"


def test_the_access_log_does_not_log_the_rewritten_uri() -> None:
    # $uri is index.html after the SPA fallback, so every deep link would log as /index.html.
    [log_format] = _nginx(SERVER_TEMPLATE).find("log_format")
    pattern = " ".join(log_format.args[1:])

    assert re.search(r"\$uri\b", pattern) is None, pattern


def test_the_logged_path_is_mapped_from_the_requested_uri() -> None:
    variable = _log_path_variable()

    assert _map_for(variable).args[0] == "$request_uri"


@pytest.mark.parametrize(
    ("requested", "logged"),
    [
        ("/", "/"),
        ("/console/tickets/7", "/console/tickets/7"),
        ("/assets/index-3f9a1c.js", "/assets/index-3f9a1c.js"),
        ("/console/tickets/7?token=secret-canary", "/console/tickets/7"),
        ("/?", "/"),
        ("/a?b=1?c=2", "/a"),
    ],
)
def test_the_logged_path_leaves_out_the_query_string(requested: str, logged: str) -> None:
    assert _map_value(_map_for(_log_path_variable()), requested) == logged


def test_the_templates_use_only_the_known_placeholders() -> None:
    found: set[str] = set()
    for template in (SERVER_TEMPLATE, HEADERS_TEMPLATE):
        assert template.is_file(), f"{template.relative_to(REPO_ROOT)} does not exist"
        found |= set(re.findall(r"@([A-Z_]+)@", template.read_text(encoding="utf-8")))

    assert found == PLACEHOLDERS


def test_the_server_template_includes_the_snippet_where_the_image_installs_it() -> None:
    includes = {
        " ".join(include.args)
        for location in _locations().values()
        for include in location.find("include")
    }

    assert SNIPPET_PATH in includes


# CI checks the served headers, the fallback and the user


@pytest.mark.parametrize(
    "check",
    [
        "content-security-policy",
        "frame-ancestors",
        "x-content-type-options",
        "referrer-policy",
        "cache-control",
        "immutable",
        "id -u",
    ],
)
def test_the_ci_prod_stack_job_checks(check: str) -> None:
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")
    match = re.search(r"^  prod-stack:\n(.*?)(?=^  \S|\Z)", workflow, re.MULTILINE | re.DOTALL)

    assert match is not None, "the CI workflow has no prod-stack job"
    assert check in match.group(1).lower()


@pytest.mark.parametrize(
    "target",
    [
        "/assets/missing.js",
        "-X POST http://localhost:5173/",
        "-H 'Host: evil.example' http://localhost:5173/",
    ],
    ids=["missing-asset-404", "post-405", "foreign-host-400"],
)
def test_the_ci_prod_stack_job_reads_the_headers_of_nginxs_own_answers(target: str) -> None:
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")
    match = re.search(r"^  prod-stack:\n(.*?)(?=^  \S|\Z)", workflow, re.MULTILINE | re.DOTALL)

    assert match is not None, "the CI workflow has no prod-stack job"
    calls = [line for line in match.group(1).splitlines() if re.search(r"\bheaders\s", line)]
    assert any(target in line for line in calls), f"no `headers ... {target}` call"
