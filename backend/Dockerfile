# Mock store API. Built from the repository root: docker compose sets context to ".".
# Images are pinned by tag for readers and by digest (multi-arch index) for
# reproducibility: a re-pushed tag cannot change what gets built.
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

# Dependencies first, so editing backend code does not reinstall them.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY backend/ backend/

RUN useradd --system --no-create-home --uid 10001 store
USER store

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000

# Migrate, seed only an empty store, then serve. exec makes uvicorn PID 1 so it receives
# the stop signal from docker directly. --no-proxy-headers keeps uvicorn from replacing
# the client address and scheme with X-Forwarded-* headers, which it otherwise trusts
# from 127.0.0.1 and a client could set per request. Behind a reverse proxy the store
# then sees the proxy's address, which it does not act on.
CMD ["sh", "-c", "alembic -c backend/alembic.ini upgrade head && python -m backend.seed --if-empty && exec uvicorn --factory backend.main:create_app --host 0.0.0.0 --port 8000 --no-proxy-headers"]
