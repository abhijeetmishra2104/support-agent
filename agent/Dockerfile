# Agent API. Built from the repository root: docker compose sets context to ".".
# The same pinned base images as the store's, by tag for readers and by digest (multi-arch
# index) for reproducibility: a re-pushed tag cannot change what gets built.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

COPY --from=ghcr.io/astral-sh/uv:0.13.14@sha256:c27ad011934a5ce853963fef628d402706dac38f6621bf9ccdae416e8fb225e8 /uv /uvx /bin/

# Use the image's Python rather than downloading one; compile dependencies at build time
# because the non-root user cannot write bytecode at runtime.
ENV UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so editing agent code does not reinstall them.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# Only the agent package: it reaches the store over HTTP, so the image holds no store code.
COPY agent/ agent/

RUN useradd --system --no-create-home --uid 10002 agent
USER agent

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8001

# Migrate, then serve. exec makes uvicorn PID 1 so it receives the stop signal from docker
# directly. The app factory raises if AGENT_MODEL or OPENAI_API_KEY is empty, so the
# container exits instead of serving a half-configured agent. --no-proxy-headers keeps
# uvicorn from replacing the client address with X-Forwarded-For, which the message rate
# limit is keyed on and a client could otherwise set per request. --no-access-log turns off
# uvicorn's own request line, which prints the full path and query string: the app writes
# its own line instead, with the route template and no query.
CMD ["sh", "-c", "alembic -c agent/alembic.ini upgrade head && exec uvicorn --factory agent.api:create_app --host 0.0.0.0 --port 8001 --no-proxy-headers --no-access-log"]
