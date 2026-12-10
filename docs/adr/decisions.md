# Decisions

- 2026-12-10: Sync SQLAlchemy 2 with psycopg 3 for the store, not async SQLAlchemy with asyncpg: FastAPI runs sync routes in a thread pool, and at this scale async adds session and lazy-loading pitfalls for no gain.
- 2026-12-10: One root uv project with `package = false`, not a uv workspace of installable packages: `backend`, `agent` and `evals` are imported from the repository root with one lock file.
- 2026-12-10: The shipping address is a snapshot in columns on the order, not a foreign key to the address book: changing where one order ships must not move other orders or the saved address.
- 2026-12-10: Refunds and address changes lock the order row with `SELECT ... FOR UPDATE`, not SERIALIZABLE isolation or advisory locks: it serialises writes per order with no retry loop and no separate lock-key scheme.
- 2026-12-10: Deterministic IDs come from explicit IDs, `TRUNCATE ... RESTART IDENTITY` and `setval` to the highest ID + 1, not from relying on sequence order: every reset gives the same IDs and new rows continue after the loaded ones.
- 2026-12-10: Every non-2xx response, including reshaped 422s, is one `{code, message}` body, not FastAPI's default `detail` shapes: the agent reads one shape, and the default 422 echoes the input.
- 2026-12-10: Admin routes are not registered unless `ENABLE_ADMIN_ROUTES` is exactly `true`, not registered and guarded at runtime: a missing route returns 404 for every method, cannot be reached through a guard bug and is absent from OpenAPI.
- 2026-12-10: Integration tests run on a real Postgres `store_test` database built by the migrations, serialised by an advisory lock, not on SQLite or testcontainers: row locks, jsonb, CHECK constraints and sequences behave as in production without another dependency.
- 2026-12-10: Fixture timestamps are absolute and timezone-aware, not relative ("5 days ago"): a load is exact and reads return what was loaded; the eval runner converts relative dates.
- 2026-12-10: Seed data uses fixed word lists and one `random.Random(42)`, not Faker: no extra dependency, and the output cannot change with a library upgrade.
- 2026-12-10: Write routes call `session.commit()` explicitly, not a session dependency that commits on exit: the commit happens before the response is built, so a failed commit can never follow a success response.
- 2026-12-10: Tests use `httpx2` for FastAPI's `TestClient`, not `httpx`: Starlette's test client now requires `httpx2` and deprecates `httpx`.
- 2026-12-10: Ticket replies live in a `ticket_replies` table, not a JSON array on the ticket: each reply gets its own ID and timestamp, and concurrent replies do not overwrite each other.
- 2026-12-10: The backend connects as a least-privilege `store` role that owns only the store database, not as the Postgres superuser: a bug or injection in the store cannot reach the agent's database.
- 2026-12-10: Postgres error messages are withheld (replaced by SQLSTATE and schema names) and SQL parameters hidden, not logged as reported: Postgres quotes row data in its messages, and that would put customer data in logs.
- 2026-12-10: Docker images are pinned by tag and digest, not by tag alone: a re-pushed tag cannot change what gets built.
- 2026-12-10: Store sessions are pinned to UTC with a `-c TimeZone=UTC` startup option on every connection, not left to the server or database default: psycopg reads `timestamptz` in the session zone, so under a zone east of UTC the latest valid fixture instant would land in year 10000 and fail to read back.
