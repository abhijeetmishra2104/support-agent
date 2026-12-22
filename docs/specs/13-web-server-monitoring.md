# Feature 13: Production web server, monitoring and the demo recording

Owners: `frontend-builder` for `web/`, `agent-builder` for the agent's usage summary, `backend-builder` for any store change, and the main session for compose, CI and the README. Security review is required: the usage summary is a new staff route.

## What it does

The production stack still serves the web UI with `vite preview`, and nobody can see what the running demo is costing or how often it fails without reading logs. After this feature:

- The built UI is served by a small, hardened static web server.
- Staff can see a usage panel in the console.
- The README opens with a recorded demo.

## Behaviour

### Web server

- The production web image is a multi-stage build: Node builds `web/dist`, and an unprivileged nginx image serves it. It serves:
  - long-cache headers for hashed assets and `no-cache` for `index.html`;
  - an SPA fallback to `index.html`;
  - security headers: a Content-Security-Policy that allows only the app itself plus the agent and store API origins it calls, `X-Content-Type-Options`, `Referrer-Policy` and `frame-ancestors 'none'`;
  - only the configured host names (`ALLOWED_HOSTS`, the same list as now).
- The dev compose file and `npm run dev` are unchanged.
- The image runs as a non-root user and has a health check, and CI's prod-stack job checks the headers and the SPA fallback.

### Monitoring

- `GET /admin/usage` on the agent API (staff session only, from feature 12) returns, for today in UTC and for the last 7 days:
  - conversations started;
  - messages;
  - model calls and their cost from the price table;
  - the daily cost limit and how much of it is used;
  - model errors;
  - requests refused by the rate limit and by the spending guard;
  - tickets opened.
- The figures come from the agent database's existing tables, plus counters for refusals. Counters reset on restart; the summary says so.
- The console gets a "Usage" panel that shows these numbers and refreshes every 60 seconds.
- Every request logs one structured line, with method, route template, status, duration and client address. Message text, cookies and tokens are never logged.

### Demo recording

- After the UI changes are in, the main session records a short GIF of the demo running locally:
  - sign in;
  - ask about an order;
  - get a refund within policy;
  - get refused one above the limit;
  - ask for a person;
  - see the ticket in the console.
- The GIF is saved as `docs/demo.gif`, under 5 MB, and shown at the top of the README in place of the placeholder.
- The demo uses only the seeded demo customers, so no real personal data appears.

## Acceptance criteria

- [ ] The production stack serves the UI from the static server, not `vite preview`
- [ ] The listed headers are present, and CI checks them; an unknown path returns `index.html`
- [ ] The web container runs as a non-root user
- [ ] `/admin/usage` refuses a non-staff session and returns the listed figures; its cost figure matches the spending guard's for the same day
- [ ] Request log lines never contain message text, cookies or tokens (tested)
- [ ] The console's usage panel is covered by tests with mocked responses
- [ ] `docs/demo.gif` exists, is under 5 MB, and the README shows it
- [ ] The README's limitation about `vite preview` is removed

## Out of scope

- External monitoring services (Prometheus, Grafana, hosted APM), alerting, and long-term metric storage.
- Hosting the demo publicly: the user decided against it for now.

## Metrics

None. The smoke subset must not regress.

## Open questions

None.
