# Walkthrough: CI, deployment and README (feature 08)

## What it does

Makes the project repeatable and safe to show:

- **CI.** Every push and pull request runs four GitHub Actions jobs (`.github/workflows/ci.yml`):
  - `python`: ruff, mypy and pytest against a Postgres service container;
  - `web`: lint, type check, tests, build and the bundle secret scan;
  - `prod-stack`: starts the production compose file on a clean runner from a placeholder `.env`, and checks that the admin routes answer 404 and full-history mode is refused;
  - `secrets`: gitleaks over the whole git history.

  No job calls a model.
- **Paid evals, by hand only.** `.github/workflows/evals.yml` runs the smoke subset on the OpenAI API. It can only be started from the Actions tab, fails unless the person types `spend`, gives the `OPENAI_API_KEY` secret only to the steps that need it, compares the run with the OpenAI baseline from the history (`--baseline`), and uploads the results.
- **Production compose.** `docker-compose.prod.yml` runs the whole app from one `.env` file:
  - admin routes and eval modes are always off;
  - the database password is required and the database is on an internal network the web server cannot reach;
  - the ports listen on `BIND_ADDRESS`;
  - it has its own project name, so it never reuses the development data.

  `docs/deploy.md` explains every variable.
- **Demo guards.** On a public demo:
  - the agent refuses more than `MESSAGE_RATE_LIMIT_PER_MINUTE` messages per client address per minute (429), with separate counts of the same size for starting and ending conversations;
  - once the day's recorded model cost passes `DAILY_COST_LIMIT_USD`, it answers "the demo is paused" (503) and ending a conversation saves no memories.

  Both are off when unset, the development default.
- **Host and origin checks.** Both APIs and `vite preview` accept extra host names from `ALLOWED_HOSTS`. Both APIs refuse writes whose `Origin` header is not the web UI's (403), which closes the bodiless-POST gap feature 07 left open.
- **README, licence and docs.**
  - The README reports the measured results with their sources, and compares the four baselines.
  - A walkthrough follows one message end to end (`00-overview.md`).
  - Added an MIT licence.
  - `.env.example` lists every variable, which a test checks.

## How the code flows from file to file

**Rate limit.** `agent/api.py` builds three `FixedWindowLimiter`s (`agent/ratelimit.py`) in `create_app` when a limit is set, one each for messages, starting and ending, kept in `app.state.rate_limiters` by route. Each of the three routes has a dependency built by `_rate_limit(route)` that calls `limiter.hit(request.client.host)` on its own limiter. The limiter keeps a dict of counts for the current 60-second window and clears it when a new window starts, so memory never grows past the addresses seen in one minute. Past the limit, `hit` raises `RateLimited(retry_after_seconds)`, and `agent/errors.py` turns that into 429 `rate_limited` with `Retry-After`. The handler runs inside CORS, so the browser can read it. The dependency runs before the route's body validation, so a request with a wrong body still counts. A body that is not JSON at all is refused by FastAPI first and does not count; it never reaches the service, so it costs nothing.

**Spending guard.**
- `agent/service.py`, `build_service` makes a `SpendingGuard` (`agent/spending.py`) from `DAILY_COST_LIMIT_USD` and `agent/prices.json`. It refuses to start if the agent or embedding model has no price.
- `AgentService.send_message` checks the guard after the 404 and 409 checks and before anything else: no model call, no store call and no saved row.
- `SpendingGuard.check` calls `cost_since(session, start_of_utc_day(now), prices)`. That sums today's input, cached and output tokens per model from the `model_calls` table, the rows `agent/llm.py` already writes for every attempt, and prices the sums. Over the limit, or if a model with tokens has no price, it raises `DemoPaused(seconds until midnight UTC)`. `agent/errors.py` turns that into 503 `demo_paused`.
- `_end` checks the same guard before memory extraction. While paused, the conversation is still ended, with `extraction="skipped"`.
- `agent/cli.py` prints the paused message.

**Origin check.** `OriginCheck` (`agent/middleware.py`, `backend/origin.py`) is plain ASGI middleware between TrustedHost and CORS. For any method other than GET, HEAD and OPTIONS, every `Origin` header must equal `WEB_ORIGIN` exactly, or the request gets 403 `origin_not_allowed` before routing. A request with no `Origin` (curl, the eval runner, the agent calling the store) passes.

**Allowed hosts.** `check_allowed_hosts` in `agent/config.py` and `backend/config.py`, and `parseAllowedHosts` in `web/src/lib/allowedHosts.ts`, accept the same values: up to 20 plain host names or IPv4 addresses, separated by commas. Wildcards, ports, schemes and empty entries are refused. The value is read at start-up; the error names the variable but never repeats its value. `create_app` adds the names to the defaults.

**Proxy headers.** Both Dockerfiles run uvicorn with `--no-proxy-headers`, so a client cannot choose its own address with `X-Forwarded-For` and reset its rate-limit count.

**Eval baseline option.** `evals/run.py --baseline PATH` compares the run with another baseline file. A missing or malformed named file exits 2 before anything runs. The OpenAI baseline has no memory metrics; those are shown as `baseline n/a` and not gated, and the planted-memory zero gate still applies.

## Decisions and the alternatives rejected

- **Cost is computed from `model_calls`, not stored.** A cost column would need a migration and could drift from a price change; tokens are already recorded for every attempt.
- **A fixed window in process, not a sliding window or Redis.** No new dependency or service. It allows up to twice the limit across a window edge, which is fine for a cost guard. It needs one worker, which is what the images run.
- **Pause with 503 before the model, not a normal reply with a "paused" outcome.** The web UI already shows any `{code, message}` error and gives the draft back, so no type changed, and nothing is saved for a refused turn.
- **Fail closed on an unpriced model.** An unknown price could be anything; pausing is the safe answer for a cost guard.
- **Hard-code admin routes and eval modes off in the production compose file, not read them from `.env`.** `.env.example` turns admin routes on for local work, and copying it must not open reset and load on a public demo.
- **Origin check, not CSRF tokens or requiring a JSON content type.** It closes the cross-site bodiless POSTs with no change to the API's contract, and clients that are not browsers send no `Origin`.
- **Reuse the existing Dockerfiles as the production images.** They were already pinned, non-root and without dev dependencies.
- **gitleaks as a pinned container in CI, not the gitleaks action.** No licence key is needed, and nothing is added to the project's dependencies.
- **The README's before and after shows all four baselines, but calls only the two local ones like for like.** Feature 04 used other models and fewer cases, so comparing it with the final numbers would mislead.

## Five questions an interviewer might ask

1. **How do you stop a public demo running up a bill?**
   - A per-address rate limit on the routes that can cost money.
   - A daily cost cap computed from the tokens the agent already records for every model call, checked before each message and before each memory extraction.
   - An unpriced model pauses the demo rather than spending blindly.
2. **Why can the spending guard go slightly over the limit?** It is checked before work starts, not during it. A turn or extraction that is already running finishes, and its cost lands after the check. Bounding that would mean cancelling model calls half-way, which would leave a conversation in a half-written state for a few cents.
3. **What does CI prove, and what doesn't it?**
   - **Proves:** every test, lint and type check passes on a clean machine; the production stack starts from only a `.env` file with the admin routes off; no secret is anywhere in the history.
   - **Doesn't prove:** agent quality. That needs model calls, so the eval workflow is separate and manual.
4. **Why does the eval workflow compare with a baseline from an old commit?** `evals/baseline.json` now comes from the free local model. An OpenAI run must be compared with the last OpenAI baseline, or every number would look like an improvement.
5. **What would you change to run this for real users?**
   - Real sign-in, with the store's write routes reachable only by the agent.
   - The rate limit in a shared store, or at the proxy keyed on the real client address.
   - A production web server instead of `vite preview`.
   - Monitoring of errors and spend.
