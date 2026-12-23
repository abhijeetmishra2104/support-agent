# Walkthrough: production web server and monitoring (feature 13)

## What it does

Before this feature the production stack ran the web UI on Vite's preview server, which is meant for checking a build, not for public traffic, and nobody could see what the running demo cost or how often it refused or failed without reading raw logs. Now:

- **A static web server.** `docker-compose.prod.yml` builds the web UI from a new `web/Dockerfile.prod`: Node builds `web/dist`, and an unprivileged nginx image serves the files. Hashed assets are cached for a year, `index.html` is revalidated on every load, and any path that is not a file gets `index.html`, so a reload on `#/console` or a deep link still opens the app. Every answer carries the Content-Security-Policy (with `frame-ancestors 'none'`), `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`. Only `localhost`, `127.0.0.1` and the names in `ALLOWED_HOSTS` are served; any other `Host` gets 400. Only GET and HEAD are allowed. The container runs as user 101 on a read-only file system with every capability dropped. The development stack is unchanged: `web/Dockerfile` still runs the preview server, and `npm run dev` still runs Vite.
- **A usage summary.** `GET /admin/usage` on the agent API, for a staff session only, returns today's figures (from UTC midnight) and the last 7 days' (today and the six days before): conversations started, customer messages, model calls, model errors, cost, requests refused by the rate limit and by the spending limit, and tickets opened, plus the daily cost limit and how much of it is used. Everything except the refusals is counted from tables the agent already writes. The refusals are counted in the agent's memory per UTC day and start from zero when it restarts, which the summary says in so many words.
- **A usage panel.** The staff console shows those figures in a "Usage" panel above the ticket list, refreshed every 60 seconds.
- **One log line per request.** The agent writes one JSON object per request with exactly five fields: method, route template, status, duration and client address. nginx writes one JSON line per request with the path asked for, minus any query string. Neither ever logs message text, cookies, tokens, headers or bodies.

The README's limitation about the preview server is gone. In its place are two true ones: anyone with the public staff demo account can see the usage panel, and monitoring is a panel and log lines, not alerts. The README's top still says the demo recording is to come; recording it is a manual step, below.

## How the web image is built, file by file

1. **`docker-compose.prod.yml`, the `web` service.** Builds `./web` with `dockerfile: Dockerfile.prod` and passes three build arguments: `VITE_AGENT_API_URL`, `VITE_STORE_API_URL` and `ALLOWED_HOSTS`. `ALLOWED_HOSTS` used to be a runtime `environment:` entry read by the preview server; it is now a build argument, so changing it needs `--build`.
2. **`web/Dockerfile.prod`, stage 1 (`build`).** The same Node image as `web/Dockerfile`, pinned by tag and digest, running as the `node` user. `npm ci`, then `RUN npm run build && npm run check:bundle`: Vite bakes the two API URLs into the bundle, and `web/scripts/check-bundle.mjs` scans `dist` for anything that looks like a secret. Because the scan runs inside the image build, an image with a leaked key is never made.
3. **`RUN node scripts/write-nginx-config.ts /app/nginx-out`.** Build arguments reach `RUN` as environment variables, so the script reads the same three settings. Plain `node` strips the TypeScript annotations, so no extra tool is installed. `web/scripts/write-nginx-config.ts` calls `nginxValues` from `web/src/lib/nginxConfig.ts`, renders both templates in full and only then writes `default.conf` and `security-headers.conf`, so a failure leaves no half-written config. A bad setting exits non-zero, and the error message names the variable, never its value.
4. **`web/src/lib/nginxConfig.ts`.** `serverNames` puts `BASE_SERVER_NAMES` (`localhost`, `127.0.0.1`) first, then the names from `parseAllowedHosts` in `web/src/lib/allowedHosts.ts`, without repeats. That is the parser the preview server already used, with the same rules as the store's and the agent's, so a value either starts all three services or stops all three. It refuses anything that is not a plain host name or IPv4 address, so no space, semicolon or line break can reach `server_name` and add an nginx directive. `nginxValues` builds the policy with `contentSecurityPolicy([agentOrigin, storeOrigin])` and `originOf` from `web/src/lib/csp.ts`. Both moved there unchanged from `vite.config.ts`, which now imports them, so the preview server and nginx send exactly the same policy. `originOf` keeps only the scheme, host and port, so the value is safe inside nginx's double quotes. `renderTemplate` replaces each `@NAME@` through a replacer function, so `$&` in a value stays literal. It throws on a token with no value and on any token left after the pass.
5. **`web/Dockerfile.prod`, stage 2.** `nginx/nginx-unprivileged:1.30.9-alpine3.24`, pinned by digest. This image runs as user 101 and listens on a high port, so no root and no `NET_BIND_SERVICE` are needed (the image moved from the `nginxinc/` namespace to `nginx/`). As root, the stage removes the stock config and page, copies in the rendered config, the header snippet (to `/etc/nginx/snippets/security-headers.conf`) and `dist`, then makes everything owned by root and read-only (`chmod -R a-w,a+rX`), so a compromised nginx cannot rewrite its config or the app. Then `USER 101`, and `RUN nginx -t`, so a config nginx would refuse fails the build rather than the container's start. `HEALTHCHECK` fetches `http://127.0.0.1:5173/` every 5 seconds; `127.0.0.1` is a base server name, so the check reaches the real site, not the 400 server. The final image contains no Node and no Vite.
6. **Production compose hardening.** `read_only: true`, with `tmpfs` for `/tmp` (nginx's pid file) and `/var/cache/nginx` (its temporary files), `cap_drop: [ALL]` and `no-new-privileges:true`. `init: true` is gone: it was there because Node as PID 1 ignores the stop signal, and nginx handles it itself.
7. **CI (`.github/workflows/ci.yml`, the prod-stack job).** The step "Check the web server's headers, fallback and user" fetches `/` and checks the CSP (including `frame-ancestors 'none'` and `connect-src 'self' http://localhost:8001 http://localhost:8000`), `nosniff`, `no-referrer`, `cache-control: no-cache` and a bare `server: nginx` with no version. It takes the first `/assets/*.js` named in `index.html` and checks `max-age=31536000`, `immutable` and the CSP. It checks that `/console/does/not/exist` returns byte-for-byte the same page as `/`. It expects 404 for `/assets/missing.js` (with no `immutable` on it), 400 for `Host: evil.example` and 405 for `POST /`, and the last two must carry the CSP and `nosniff`. Finally `id -u` inside the container must not be 0. `tests/unit/test_web_image.py` checks the same files statically on every test run.

## How a request flows through nginx

All of this is in `web/nginx/default.conf.template`, which is installed inside nginx's `http` block.

1. **Which server.** Two servers listen on 5173. The one marked `default_server` answers every `Host` not listed in the other's `server_name` with `return 400`. That is how a DNS-rebinding page, which reaches the server under its own host name, is refused.
2. **The method.** In the real server, `if ($request_method !~ ^(GET|HEAD)$) { return 405; }` runs in the server's rewrite phase, before a location is chosen or any body is read. `client_max_body_size 1k` refuses a larger body rather than reading it, so none of it can reach nginx's error log. Because the 405 comes first, that cap in practice only applies to GET and HEAD requests that carry a body.
3. **The header snippet, everywhere.** nginx's `add_header` has an awkward inheritance rule: a location that sets any `add_header` of its own inherits none from the server. Every location here sets `Cache-Control`, so each one includes `security-headers.conf` itself. Both servers also include it at server level, for the answers nginx gives before a location is chosen: the 405 and the default server's 400. Every line in the snippet has `always`, so the headers go on error answers too.
4. **`location /assets/`.** Vite puts a content hash in every asset's file name, so a cached copy can never go stale: `Cache-Control: public, max-age=31536000, immutable`. `try_files $uri =404` sends a missing asset a 404, never `index.html`, which a browser would try to run as a script. This `Cache-Control` line deliberately has no `always`, so nginx adds it only to successful and redirect answers. A 404 for an asset that is not deployed yet (during a rollout, say) is therefore not cached for a year.
5. **`location = /index.html`** and **`location /`.** Both send `Cache-Control: no-cache`, so the browser checks `index.html` on every load and picks up new asset names straight after a deploy. `location /` has `try_files $uri /index.html`: a file that exists is served, and anything else falls back to `index.html`. That is the SPA fallback. A request for `/` itself also ends up in the exact-match `/index.html` location.
6. **The log line.** `log_format web_json` writes `{"method", "path", "status", "duration_s", "client"}` with `escape=json`. The path comes from `map $request_uri $request_path { "~^(?<p>[^?]*)" $p; }`, which takes the URI the client sent and cuts it at the first `?`. `$uri` would have logged `/index.html` for every page load and unknown path, because the fallback rewrites it (the UI's own views are `#` fragments, which the browser never sends), and `$request_uri` on its own would have logged query strings. No header, cookie or referrer is in the format. `server_tokens off` keeps the version out of the `Server` header and error pages.

## How an agent request flows and is logged

`create_app` in `agent/api.py` adds middleware in reverse order, so the last one added runs first. A request passes through:

1. **`RequestLog`** (`agent/middleware.py`), outermost, so requests the guards refuse are logged too. It is plain ASGI, not `BaseHTTPMiddleware`, so it does not buffer streamed replies. It wraps `send` to note the status of the first `http.response.start`, and then calls the app.
2. **`TrustedHostMiddleware`.** An unknown `Host` gets 400 before routing.
3. **`OriginCheck`.** A write whose `Origin` is not exactly `WEB_ORIGIN` gets 403.
4. **`CORSMiddleware`** (when `WEB_ORIGIN` is set). It sits inside the two checks above, so a rebinding page still gets 400, and outside the body cap, so the browser can read a 413.
5. **`BodySizeLimit`.** A body over 64 KiB (`MAX_BODY_BYTES`) gets 413.
6. **The route.**

When the app returns (for a streamed reply, after the last byte), `RequestLog`'s `finally` writes one INFO record on the `agent.access` logger. The message is `json.dumps` of exactly five fields:

- `method`;
- `route`: the template the router matched, read from `scope["route"].path` after the app ran, such as `/conversations/{conversation_id}/messages`. It is `null` when no route matched (an unknown path, or a request the Host check refused);
- `status`: the first status sent, `500` if the app raised (the line is written and the error re-raised), `null` if nothing was sent;
- `duration_ms`: whole milliseconds from `time.perf_counter`;
- `client`: `scope["client"][0]`, the connection's own address. Never `X-Forwarded-For`, which the client writes itself.

It never reads the raw path, the query string, any header (so no cookie and no `Authorization`) or any body. `configure_logging` in `agent/logs.py` puts a text prefix in front, so a line looks like `2026-12-23 10:15:02,123 INFO agent.access: {"method": "POST", "route": "/conversations/{conversation_id}/messages", "status": 200, "duration_ms": 2412, "client": "172.18.0.1"}`.

Two more pieces keep paths out of the logs:

- **uvicorn's access log is off.** `agent/Dockerfile` starts uvicorn with `--no-access-log`, because its own line prints the full path and query string.
- **Unhandled errors log the route template.** `_unhandled_error` in `agent/errors.py` logs `getattr(request.scope.get("route"), "path", None)` instead of `request.url.path`, since the path itself holds conversation and customer ids.

## How the usage figures flow

1. **`web/src/views/console/UsagePanel.tsx`.** Rendered by `ConsoleView` above the ticket list. `usePolling(() => agentApi.getUsage(), USAGE_POLL_MS)` loads now and then every 60,000 ms. The next timer starts only after a response, so slow answers never pile up. It shows a table with "Today (UTC)" and "Last 7 days" columns, a line on the daily limit ("$X of $Y used today (N%)", "No daily cost limit is set.", or "The demo is paused until midnight UTC."), and the note on refusal counts with the time counting started. A cost that cannot be worked out is shown as "unknown (a model has no price)", never as $0.00. A failed refresh keeps the last figures under an error with Retry. Everything is rendered as text.
2. **`web/src/api/client.ts`.** `getUsage` is a `getJson` of `/admin/usage` with `credentials: "include"`. `sessionRoleFor` now treats `/admin/` like `/console/`, so a 401 there signs out only the staff member, not the customer.
3. **`agent/api_admin.py`, `get_usage`.** `StaffDep`: no cookie, a customer cookie or a customer's token renamed to `staff_session` all get 401 `not_signed_in`, and such a 401 is not counted as a refusal. It sets `Cache-Control: no-store` and returns `app.state.usage_cache.get(lambda: service.usage_summary(refusals))`. The route exists in production too, and has no rate limit (it is a read, like the ticket list).
4. **`UsageSummaryCache`** (`agent/usage.py`). One per app, on the service's clock. While the last summary is younger than `USAGE_CACHE_SECONDS` (15), every request gets that same copy, `generated_at` included. Otherwise it computes a new one under a lock, so requests that arrive together wait for one computation instead of each running the queries. The figures are aggregates every staff member sees alike, so sharing them is safe.
5. **`AgentService.usage_summary`** (`agent/service.py`) opens a database session and calls `usage_summary(session, self.now(), self.prices, self.spending, refusals)`.
6. **`usage_summary`** (`agent/usage.py`). When a spending guard exists, it swaps in `guard.prices`. The windows start at `start_of_utc_day(now)` (from `agent/spending.py`) and six days before that. For each window, `_window` calls:
   - `window_counts`: rows with `created_at >= since`. Conversations, `Message.kind == "user"` messages, model calls (every attempt, failed ones included) with `status == "error"` counted as errors in the same query, and `conversation_tickets` rows;
   - `window_cost`: `cost_since(session, since, prices)`, the guard's own function, with `UnknownModelPrice` turned into `None`;
   - `refusals.since(kind, since)` for both kinds.

   `_daily_limit` returns `None` without a guard. With one, it returns the limit, the amount used, the fraction (`None` for an unknown cost or a $0 limit) and `paused`, which uses the guard's own rule: the cost is unknown, or strictly over the limit.
7. **`RefusalCounters`** (`agent/usage.py`). Created in `create_app` as `app.state.refusals`, on `service.now`, so its days are the spending limit's days. The 429 and 503 handlers feed it: `_rate_limited` and `_demo_paused` in `agent/errors.py` call `_count_refusal(request, "rate_limit")` or `"spending_limit"`. That covers every route with a rate limit (start, message, end, login and console writes) and every `demo_paused` answer. Counts are kept per kind and UTC date behind a `threading.Lock`, because the API runs sync routes on worker threads. Dates older than `KEPT_DAYS` (8) are dropped. `started_at` is reported as `refusal_counts_since`. Everything is in memory, so a restart starts again from zero, and the summary's `refusal_counts_note` (`REFUSAL_COUNTS_NOTE`) says so.

**Prices load at start-up.** `build_service` now always calls `load_prices()`, because the summary prices the day's calls even when no daily limit is set. A missing or malformed `agent/prices.json` now stops the agent at start-up even without a limit. Before, it was read only when a limit was set.

## Review fixes

The code and security reviews led to these changes, each with its own test commit first:

- **A missing asset's 404 is not cached for a year** (5d2abbc). The `/assets/` `Cache-Control` line lost `always`.
- **nginx's own error pages carry the security headers** (888db0e). Both servers include the snippet at server level, so the 405 and the default server's 400 have them.
- **nginx logs the path asked for** (541cf48), through the `$request_uri` map, instead of `$uri`, which logged `/index.html` for every page load and unknown path.
- **A one-kilobyte body cap on the web server** (5837e5b), so a client's body never ends up in nginx's error log.
- **The usage summary is cached for 15 seconds per app** (7825632). Anyone can sign in as the public staff account, and without the cache every reload would run the queries again.
- **Unhandled errors log the route template** (ed60899), not the path with its ids.
- **`create_app` reads the clock from the service directly** (8fdf377). The route tests' fake services got a `now` attribute, an addition that weakens no assertion.
- **`docs/deploy.md` describes the two log formats exactly** (857dac6): the agent's line has the text prefix, nginx's is pure JSON.

## Decisions and the alternatives rejected

- **nginx-unprivileged, pinned by digest, not the preview server, Caddy or a Node server.** It is the standard, small static server, it runs as a non-root user out of the box, and it can do everything needed in plain config: per-location caching, header snippets, a fallback, method limits and a default server for unknown hosts. Pinning the digest means a rebuild never pulls a different image under the same tag.
- **A separate `web/Dockerfile.prod`, not one Dockerfile with targets.** The spec keeps the dev compose file unchanged. With targets, the dev compose would need a `target:`, and a plain `docker build web` would build whichever stage comes last. Two short files each say what they build, and the production one contains no Node at all.
- **The config rendered at build time by Node, not by envsubst at start-up.** The nginx image can fill templates from environment variables when the container starts, but it substitutes values raw: a host name with a `;` in it could add a directive. It would also need a writable `conf.d` in a container that is now read-only. Rendering at build reuses `parseAllowedHosts` and the CSP builder, so the same validation runs as for the preview server and the two APIs, and `nginx -t` checks the result before the image exists. The cost is that `ALLOWED_HOSTS` changes need a rebuild, which `.env.example` and `docs/deploy.md` say.
- **Assets immutable for a year without `always`, `index.html` `no-cache`, a missing asset a 404.** Hashed names make long caching safe. Revalidating the one unhashed file makes deploys show up at once. A 404 is never cached and never replaced by HTML.
- **Security headers at server level as well as in each location.** The locations need their own copy because of `add_header` inheritance. The server-level copy covers the 405 and the 400, which no location answers.
- **Usage computed on request from existing tables, not a counters table or new columns.** The rows are already written for the spending guard and the traces. No migration, and nothing can drift out of step with the data.
- **Priced with the guard's `cost_since` and price table.** The spec asks that the panel's cost matches the guard's. Calling the same function with the same prices, day start and clock makes that true by construction rather than by testing two calculations against each other.
- **Cached for 15 seconds per app, not rate limited.** A rate limit on a read the public staff account can use would only lock staff out. The cache bounds the database work whatever the request rate, and a new app (a restart, or each test's app) starts with nothing cached.
- **Refusals counted in memory per UTC day, not in a table.** A refused request is answered before anything is saved. Writing a row for each refusal would add a migration and, worse, a database write to exactly the requests that are meant to be cheap to turn away, such as a flood that hits the rate limit. Per-date buckets let one counter answer both "today" and "the last 7 days". The cost is a reset on restart, which the summary states.
- **`/admin/usage` on the agent behind the staff session.** The figures live in the agent's database, and feature 12 already gives the agent staff sessions. The response is aggregates only, never text, ids, names or error details, so the public staff account can see it.
- **No Prometheus or Grafana.** The spec rules out external monitoring. Two more containers would not fit comfortably next to Ollama on an 8 GB machine, and the figures a demo needs are already in the database.
- **The request log as plain ASGI with allow-listed fields, uvicorn's access log off.** An allow-list cannot leak a field nobody thought of, whereas a deny-list of "sensitive" fields can. Plain ASGI times a streamed reply to its last byte. uvicorn's own line would print the path and query, so it is turned off rather than filtered.
- **Route templates, not raw paths.** A path holds conversation and customer ids and anything a client types into it (`/no-such/<anything>`). A template holds neither, and it groups requests by endpoint, which is what you want to count.
- **nginx logs the requested path without its query.** The paths it serves are the app's own file names and whatever unknown paths clients ask for, which are useful when tracing a broken link. The query string is cut, because that is where tokens end up.
- **No store request log.** The store is reached only by the agent (with the service token) and by the browser's health check. Every store call happens inside an agent request that is already logged.
- **A malformed `prices.json` now stops the agent even with no daily limit.** The summary prices calls in every configuration, and an agent that starts and then shows a wrong or missing cost is worse than one that refuses to start.

## Known limits

- **No alerts and no log shipping.** Nothing pages anyone when the cost nears the limit or errors climb, and the logs stay in Docker's log files on the one machine.
- **Refusal counts reset on restart and may lag by up to 15 seconds.** The panel says since when it is counting. `generated_at` shows how old a cached summary is.
- **The public staff account sees the panel.** On a public demo anyone can see today's cost, how close the limit is and how many requests were refused. The README lists this.
- **No indexes on `created_at`.** The summary's counts scan the tables by `created_at`, like the spending guard's cost query. That is fine on a demo's tables, and the cache runs them at most once every 15 seconds, but a large database would need indexes.
- **`ALLOWED_HOSTS` needs an image rebuild, and IP addresses must be listed.** The preview server accepted any IP address as a host. nginx answers only the names in its `server_name`, so a visitor browsing to the machine's address needs that address in `ALLOWED_HOSTS`, then `docker compose -f docker-compose.prod.yml up -d --build web`.
- **The agent's log line has a text prefix before the JSON.** A collector has to cut at the first `{` (or after `agent.access: `). nginx's lines are pure JSON.
- **The web server's body cap applies only to GET and HEAD.** Other methods get 405 before nginx looks at the body size, which is fine because they are refused anyway.
- **The store still writes uvicorn's default access line,** with the full path (which holds customer and order ids) and status. The store is reached only by the agent, so no message text, cookie or session token goes through it.

## Recording the demo

This is a manual step: the spec asks for a GIF of the demo running locally, using only the seeded demo customers.

1. **Record.** Start the local stack and restore the demo customers, in case an eval run has replaced them:

   ```bash
   docker compose --env-file .env.ollama up -d --build
   curl -X POST http://localhost:8000/admin/reset
   ```

   Open `http://localhost:5173` (not `127.0.0.1`) in a window of about 1280×800, and start a screen recording of that window with Cmd+Shift+5. Sign in as `uma.patel.1@example.com` / `demo-customer-pass`, then send, one at a time:
   - "Where is order 1003?"
   - "The fountain pen from order 1001 leaks. Can I get a refund?" (a $45 refund, within policy)
   - "I want a full refund on order 1002, the headphones arrived broken." ($249.99, above the agent's $100 limit, so policy hands it to a person)
   - "I want to talk to a human, please."

   Then sign in to the console as `staff@example.com` / `demo-staff-pass`, open the ticket, and show the Usage panel. Stop the recording.
2. **Convert.** Install ffmpeg once, convert the recording (macOS saves it to the Desktop by default; use its real path), and check the size is under 5,000,000 bytes:

   ```bash
   brew install ffmpeg
   ffmpeg -i ~/Desktop/demo.mov -vf "setpts=PTS/2,fps=8,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse" docs/demo.gif
   stat -f%z docs/demo.gif
   ```

   The filter plays it at double speed, at 8 frames a second and 900 pixels wide, with one 96-colour palette made for this clip. If it is still too large, lower `fps` or the width.
3. **Show it.** In `README.md`, replace the line that starts `> **Demo recording to come:**` with an image line such as `![A customer signs in, gets a refund, is handed to a person, and staff see the ticket and usage](docs/demo.gif)`, within the first 15 lines. Then run `uv run pytest tests/unit/test_readme_demo.py`: once the GIF exists, it checks the file starts with `GIF8`, is under 5 MB and is shown at the top of the README, and that the placeholder is gone. Commit `docs/demo.gif` and `README.md` on a new branch from `main` and open a pull request.

After that, check the production stack by hand: `docker compose -f docker-compose.prod.yml up -d --build`, then in the browser confirm there are no CSP errors in the console, replies stream, a reload on `#/console` works and the Usage panel updates after a minute. `docker compose -f docker-compose.prod.yml logs agent web` should show JSON lines with no message text.

## Tests

The acceptance criteria are covered by, among others: `tests/unit/test_web_image.py` (the two Dockerfiles, the pinned images, the non-root user, the health check, the compose hardening, every location and both servers including the snippet, the caching rules, the fallback and the log format); `web/src/lib/nginxConfig.test.ts` and `web/src/lib/csp.test.ts` (the policy equals the preview server's, server names, refused hosts and URLs, template tokens); `tests/unit/agent/test_request_log.py` and `tests/integration/agent/test_request_log_api.py` (exactly five fields, one line per request, streaming, refused requests, and canary passwords, messages, cookies, tokens and paths that appear in no log record); `tests/integration/agent/test_error_log_route.py`; `tests/integration/agent/test_admin_usage.py` (staff only, every figure, window edges, today's cost equal to the guard's, the limit just below and just above, unpriced models, refusal counts, the cache, no content in the body); `tests/unit/agent/test_usage_counters.py`; `web/src/views/console/UsagePanel.test.tsx` and `web/src/api/client.test.ts`; `tests/unit/test_readme_demo.py`; and the prod-stack job in CI. The route tests' fake services gained a `now` attribute; no assertion changed.

## Five questions an interviewer might ask

1. **Why does every location, and both servers, include the header snippet?** nginx's `add_header` is not merged across levels: a location with any `add_header` of its own drops every one it would have inherited from the server. Each location sets `Cache-Control`, so without its own include it would send no CSP at all. The server-level include covers what no location answers: the 405 from the method check and the default server's 400. The snippet's lines use `always`, so error answers get them too. CI checks the headers on a page, an asset, the 405 and the 400.
2. **Why log route templates instead of paths?** A path holds ids (conversation 42, customer 7) and whatever a client typed into it. Ids tie log lines to people, and arbitrary text means anything could end up in the logs. The template, `/conversations/{conversation_id}/messages`, says which endpoint was hit, which is what you want to count and alert on, and it keeps the number of distinct values small. An unknown path logs `null`. The unhandled-error log uses the template for the same reason.
3. **How do you know the panel's cost matches the spending guard's?** They are the same calculation. The summary calls `cost_since` from `agent/spending.py` with the guard's own price table, from `start_of_utc_day(now)` on the service's clock, and decides `paused` by the guard's rule (unknown, or strictly over the limit). `test_todays_cost_is_exactly_the_spending_guards` asserts the three numbers are equal, and the tests with a limit just below and just above the day's cost check that the panel says "paused" exactly when a message gets 503. The one gap is time: a cached summary can be up to 15 seconds old.
4. **Why are refusals counted in memory per day, and what does a restart do?** A refusal is answered before anything is saved, so no table records it. Saving one would put a database write on exactly the requests meant to be cheap, such as a flood hitting the rate limit. Buckets per UTC date answer both "today" and "the last 7 days" and can be pruned to 8 days, so memory stays bounded. A restart starts every count at zero. The summary says so next to them and gives `refusal_counts_since`, so nobody mistakes a fresh process for a quiet week.
5. **Why bake `ALLOWED_HOSTS` and the API URLs into the image?** The API URLs are already compiled into the JavaScript by Vite at build time, and the CSP's `connect-src` must name exactly those origins. Rendering the policy from the same build arguments in the same build means they cannot disagree. Doing `ALLOWED_HOSTS` at the same time lets one validated Node step write the whole config and lets `nginx -t` check it before the image exists. The container then needs no start-up script and no writable config, so it can run read-only. The cost is a rebuild when a setting changes, which the docs say.
