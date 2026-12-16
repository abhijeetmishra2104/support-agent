"""The cases for ALLOWED_HOSTS, shared by the agent's and the store's tests (feature 08).

ALLOWED_HOSTS adds host names (a deployed demo's domain) to the Host check each service
already runs against DNS rebinding; localhost, 127.0.0.1 and the compose service name stay
allowed. The agent cannot import the store's code, so each service has its own
check_allowed_hosts. Both must behave the same, so both run this one table.

A value is a comma-separated list of DNS names or IPv4 addresses, at most 20 of them. A
wildcard would undo the Host check, and a port, scheme or path is not a host name, so any
of those stops the service from starting.
"""

TWENTY_NAMES = tuple(f"h{index}.example" for index in range(20))
TWENTY_ONE_NAMES = (*TWENTY_NAMES, "h20.example")

# value -> what check_allowed_hosts returns
ACCEPTED_HOSTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "one-name": ("chat.example", ("chat.example",)),
    "two-names": ("chat.example,api.example", ("chat.example", "api.example")),
    "spaces-around-names": (" chat.example , api.example ", ("chat.example", "api.example")),
    "subdomain": ("demo.chat.example.com", ("demo.chat.example.com",)),
    "hyphenated": ("chat-ui.example", ("chat-ui.example",)),
    "single-label": ("myhost", ("myhost",)),
    "ipv4": ("203.0.113.7", ("203.0.113.7",)),
    "twenty": (",".join(TWENTY_NAMES), TWENTY_NAMES),
}

# Unset: no extra names, only the defaults.
BLANK_HOSTS: dict[str, str | None] = {"none": None, "empty": "", "blank": "   "}

REFUSED_HOSTS: dict[str, str] = {
    "wildcard": "*",
    "wildcard-subdomain": "*.example.com",
    "wildcard-in-list": "chat.example,*",
    "port": "chat.example:8001",
    "port-in-list": "chat.example,api.example:443",
    "http-scheme": "http://chat.example",
    "https-scheme": "https://chat.example",
    "space-inside-name": "chat example",
    "path": "chat.example/admin",
    "ipv6": "[::1]",
    "twenty-one": ",".join(TWENTY_ONE_NAMES),
}

# A refused value carrying tokens that must not be echoed in the error.
SECRET_HOSTS = "secret-4471.example:9999"
SECRET_PARTS = ("4471", "secret")

EXTRA_HOST = "chat.example"
FOREIGN_HOST = "evil.example"
