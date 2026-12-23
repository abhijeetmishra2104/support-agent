"""Make the agent's own log lines visible.

Python's root logger drops anything below WARNING, so without this the per-call INFO line
(model, tokens, latency) that evals and cost reports read would never be written.
"""

import logging

AGENT_LOGGER = "agent"
_HANDLER_NAME = "agent-stderr"
_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
# At INFO, httpx2 writes every request's full URL, and the store's URLs hold customer and
# order ids. Kept at WARNING so a host that sets the root logger to INFO never logs them.
_HTTP_LOGGERS = ("httpx2", "httpcore2")


def configure_logging() -> None:
    """Send the "agent" loggers' INFO lines to stderr, and keep the HTTP libraries' request
    lines out. Safe to call more than once."""
    for name in _HTTP_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    logger = logging.getLogger(AGENT_LOGGER)
    logger.setLevel(logging.INFO)
    if any(handler.name == _HANDLER_NAME for handler in logger.handlers):
        return
    handler = logging.StreamHandler()
    handler.name = _HANDLER_NAME
    handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(handler)
    # Propagation stays on so a host that configures the root logger (pytest's caplog, a
    # log collector) still receives the records.
