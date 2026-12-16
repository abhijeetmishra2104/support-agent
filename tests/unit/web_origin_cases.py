"""The cases for WEB_ORIGIN, shared by the agent's and the store's tests (feature 07).

The agent cannot import the store's code, so each service has its own check_web_origin.
Both must behave the same, so both run this one table: a case added here is checked
against both, and the two cannot drift apart unnoticed.

An origin is compared byte for byte by the browser and by CORSMiddleware, so the check
either returns the one canonical spelling of an origin or refuses the value.
"""

# value -> what check_web_origin returns
ACCEPTED_ORIGINS: dict[str, tuple[str, str]] = {
    "localhost-port": ("http://localhost:5173", "http://localhost:5173"),
    "https-port": ("https://x.example:8443", "https://x.example:8443"),
    "https-no-port": ("https://chat.example", "https://chat.example"),
    "trailing-slash": ("http://localhost:5173/", "http://localhost:5173"),
    "upper-case-host": ("http://LocalHost:5173", "http://localhost:5173"),
    "upper-case-scheme": ("HTTP://localhost:5173", "http://localhost:5173"),
    "surrounding-space": ("  http://localhost:5173  ", "http://localhost:5173"),
    "ipv4": ("http://127.0.0.1:5173", "http://127.0.0.1:5173"),
    "ipv6": ("http://[::1]:5173", "http://[::1]:5173"),
    "hyphenated-host": ("https://chat-ui.example", "https://chat-ui.example"),
    "highest-port": ("http://localhost:65535", "http://localhost:65535"),
    "lowest-port": ("http://localhost:1", "http://localhost:1"),
    # A browser sends the port without leading zeros, so the setting must match that.
    "leading-zero-port": ("http://localhost:05173", "http://localhost:5173"),
    # A browser leaves out the scheme's default port in the Origin header.
    "http-default-port": ("http://x.example:80", "http://x.example"),
    "https-default-port": ("https://x.example:443", "https://x.example"),
    # Only the scheme's own default is dropped.
    "http-on-443": ("http://x.example:443", "http://x.example:443"),
    "https-on-80": ("https://x.example:80", "https://x.example:80"),
}

# Unset: no origin, so no CORS at all.
BLANK_ORIGINS: dict[str, str | None] = {"none": None, "empty": "", "blank": "   "}

REFUSED_ORIGINS: dict[str, str] = {
    "wildcard": "*",
    "null": "null",
    "no-scheme": "localhost:5173",
    "ftp": "ftp://x.example",
    "path": "http://a.example/b",
    "double-slash-path": "http://localhost:5173//",
    "query": "http://localhost:5173?q",
    "empty-query": "http://localhost:5173/?",
    "fragment": "http://localhost:5173#f",
    "userinfo": "http://user@host.example",
    "comma-list": "http://a.example,http://b.example",
    "no-host": "http://",
    "wildcard-host": "http://*",
    "wildcard-subdomain": "http://*.example.com",
    "space-in-host": "http://a b",
    "space-inside-name": "http://exa mple.com",
    "semicolon": "http://a;b",
    "underscore": "http://a_b.com",
    "non-ascii": "http://bücher.example",
    "empty-port": "http://localhost:",
    "port-zero": "http://localhost:0",
    "port-too-high": "http://localhost:65536",
    "signed-port": "http://localhost:+80",
    "space-in-port": "http://localhost:8 0",
}

# A refused origin carrying tokens that must not be echoed in the error.
SECRET_ORIGIN = "http://user:pw-8841@private-8841.example/path"
SECRET_PARTS = ("8841", "private")
