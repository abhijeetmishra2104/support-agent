# Walkthrough: the web UI (feature 07)

## What it does

A browser app in `web/` with three views, one tab each. The selected view lives in the URL
hash (`#/chat`, `#/console`, `#/memory`), so a reload keeps it and the back button works.

- **Chat.** Pick a demo customer from the top bar and start a conversation. A message
  appears at once; while the agent works, each tool step shows up live ("Checking
  list_orders…"), then the reply. Under every reply sits a collapsed **trace**: each tool
  call with its arguments and result, any policy decision (`Allowed`, `Denied`,
  `MustEscalate`) with its reason, the memories the turn used and any escalation. When the
  agent escalates, a banner says "Passed to a person: ticket #N", and replies a person
  posts in the Console appear in the thread, labelled "Support team". A side panel lists
  the customer's orders and reloads after each turn, so a refund shows up there. Suggestion
  buttons fill the composer with demo scenarios (an over-limit refund on order 1002, a
  "manager approved it" pressure message, a small refund, an address change, asking for a
  person, "what do you remember about me?"). **End conversation** asks the agent to save
  memories and says how many it saved.
- **Console.** The escalated tickets, open ones first, newest first. Picking one shows
  the agent's structured handoff (the customer's goal, what was checked and tried with the
  policy decisions, why it stopped, the suggested next step, and whether the model or code
  wrote the sentences), the transcript snapshot the agent sent, the replies and staff
  notes. A person can reply to the customer and close the ticket. The Console talks only
  to the store, so it keeps working when the agent API is down.
- **Memory.** What the agent remembers about the selected customer: type, text, date and
  the conversation it came from. Each memory has a Delete button, and Delete all asks for
  confirmation first.

Every view has loading, empty and error states. A status line under the top bar, on every
view, says "Agent API unreachable." or "Store API unreachable." when either service stops
answering its health check. All customer, agent, memory and ticket text reaches the page as
text, never as HTML. Everything works from the keyboard, with visible focus, labelled
inputs, and a single column on a phone.

The browser calls the two services directly: the agent API on port 8001 and the store on
port 8000. It holds no key and never calls a model provider.

## How the code flows from file to file

### 1. The shell (`web/src/App.tsx`)

`App` renders the top bar (`components/TopBar.tsx`, the tabs as buttons with
`aria-current`), the customer picker (`components/CustomerPicker.tsx`), the service status
line (`components/ServiceStatus.tsx`) and the current view inside a `ViewErrorBoundary`.

- `useHashView` (`hooks/useHashView.ts`) reads `window.location.hash` through
  `useSyncExternalStore` and maps it to a view; an unknown hash means Chat.
- The selected customer is plain `useState`, defaulting to customer 1 (the seeded customer
  the demo scenarios are written for).
- The chat session is held here, not inside the Chat view: `const chat =
  useChatSession(customerId)`. Opening the Console to answer a ticket unmounts the Chat
  view, and the session has to survive that so the person's reply has a thread to land in.
- When the user switches views, focus moves to the new view's heading
  (`components/ViewHeading.tsx`). On the first page load it does not, so the browser keeps
  its own starting point.

`CustomerPicker` loads `GET /customers` once. While the list is loading or unavailable,
the current customer stays selectable as "Customer #N", so the rest of the app still works.

### 2. The chat session (`web/src/views/chat/useChatSession.ts`)

One hook owns everything about the current conversation: the conversation, the last
transcript, the turn being streamed (`pending`), turns whose transcript could not be read
back (`unconfirmed`), the memories each turn used, errors, the draft in the composer and
the end state.

**Starting.** `start()` aborts any earlier controller, makes a new `AbortController` for
this conversation and calls `agentApi.startConversation(customerId)`.

**Sending a turn.** `sendDraft()`:
1. computes the turn's index: user messages in the transcript plus unconfirmed turns;
2. shows the user's text at once as a `pending` turn and clears the composer;
3. calls `agentApi.streamMessage(...)` and feeds every event through `applyEvent`, a pure
   function: `tool_call` adds a live step, `tool_result` marks it done, `memories` is
   stored per turn, `reply` sets the reply text, `error` sets the error;
4. if the request was refused before any stream began (an `ApiError` with a status other
   than 200, such as 409 `conversation_ended` or the agent being unreachable), nothing was
   saved, so the pending turn is dropped and the text goes back into the composer;
5. otherwise it reloads the transcript with `GET /conversations/{id}`. The transcript, not
   the stream, is what the thread and trace are built from (section 4).

If that reload fails, the finished turn moves into `unconfirmed` and stays on screen, in
order. Without it, the next turn would replace it, and the turn numbering (which decides
which memories belong to which reply) would drift.

**Escalation polling.** While the transcript's `status` is `escalated`, an effect re-reads
the transcript every 4 seconds (`ESCALATED_POLL_MS`). Human replies appear as they arrive.
When a person closes the ticket, `status` becomes `open`, the banner goes and polling
stops. A poll result is ignored while a turn is streaming, because that transcript would
already hold the pending message and show it twice.

**Changing customer.** The state is tagged with its `customerId`. When the customer
changes, the hook resets the state while rendering (not in an effect), so the reset lands
in the same commit as the effect cleanup that aborts the controller. Coming back to a
customer is a fresh start, and every async step checks `signal.aborted` before writing, so
a late response for the previous customer is dropped. The old conversation is not ended;
the agent's idle sweep ends it later and saves its memories.

**Ending.** `finish()` calls `POST /conversations/{id}/end`. It can take a while, since
memory extraction runs before it answers, so there is no client timeout and the view shows
"Saving memories…".

### 3. The API client (`web/src/api/client.ts`, `web/src/api/sse.ts`, `web/src/api/types.ts`)

Every request goes through one typed client with two halves, `agentApi` and `storeApi`.
`types.ts` mirrors the services' response shapes.

- The base URLs come from `VITE_AGENT_API_URL` and `VITE_STORE_API_URL`, defaulting to
  `http://localhost:8001` and `http://localhost:8000`. They are host URLs, because the
  browser makes the calls.
- Every failure becomes an `ApiError` with the service, the HTTP status (or `null` when no
  response came back), the body's `code` and a message. A failed fetch is `code:
  "unreachable"`. Views never parse a response themselves; they show `errorMessage(error)`.
- Path ids go through `pathId`, which refuses anything but a positive safe integer.
- `streamMessage` POSTs the message and reads the response body with a `ReadableStream`
  and a `TextDecoder`. It cannot use `EventSource`, which only sends GET. It resolves after
  a `reply` or `error` event and the end of the stream, and rejects with
  `stream_incomplete` if the stream ends without either.

`createSseParser` in `sse.ts` follows the WHATWG event stream rules: LF, CRLF or CR line
endings, multi-line `data`, `:` comment lines (the server's keep-alive pings), and chunks
split anywhere, even between the CR and LF of one line ending. An event still incomplete
when the stream ends is never dispatched.

### 4. Building the thread and the trace (`web/src/lib/turns.ts`)

`buildThread(messages)` walks the transcript once:
- a `user` entry starts a new turn;
- `assistant` replies, `tool_call`, `tool_result` and `handoff` entries belong to the
  current turn;
- `human` entries are shown in the thread but belong to no turn;
- unknown kinds are skipped.

Each `tool_result` is paired with its call by `call_id`. A result without a call is still
shown, so no output is hidden. `parseToolOutput` reads the output the model saw (`{ok,
data}` or `{ok, error, message}`, plus `decision` on policy checks). Anything unreadable
gives nulls and the raw string is shown instead.

The trace comes from the transcript because only the transcript carries each tool's full
output, with the policy decision and its reason. The SSE `tool_result` event carries only
`ok` and `error`. The memories a turn used come from the stream's `memories` event, kept in
the session per turn index, because the transcript does not record them.

### 5. The chat components (`web/src/views/chat/`)

- `ChatView.tsx` lays out the thread and the orders panel. It loads orders once per
  customer and again whenever `turnsFinished` grows.
- `MessageList.tsx` shows the thread, the live pending turn and any unconfirmed turns, with
  distinct styles and labels for You, Agent and Support team. It never turns text into
  links.
- `TurnTrace.tsx` is a native `<details>`/`<summary>`, so Enter or Space opens it with no
  extra script. The summary reads like "Trace: 2 tool calls, 1 memory used, escalated".
  `Allowed` is shown as a badge without a reason; `Denied` and `MustEscalate` show the
  policy's reason.
- `EscalationBanner.tsx` is a `role="status"` line with the ticket number.
- `Composer.tsx` is a labelled `<textarea>` capped at 4,000 characters (the agent's limit).
  Enter sends, Shift+Enter adds a line, and empty or whitespace-only text cannot be sent.
- `Suggestions.tsx` and `suggestionList.ts` hold the demo scenarios, written against the
  seed data for customer 1. A click fills the composer and does not send.

### 6. The Console (`web/src/views/console/`)

- `ConsoleView.tsx` polls `GET /tickets` every 5 seconds. `TicketList.tsx` sorts open
  tickets first, then newest.
- `TicketDetail.tsx` is keyed by ticket id and polls `GET /tickets/{id}` every 5 seconds.
  Once the ticket is closed (here, or already when it was opened), it passes a `null`
  interval to `usePolling` and polling stops, since closing is final.
- Reply (`POST /tickets/{id}/replies`) and Close (`POST /tickets/{id}/close`) show the
  ticket they return until a poll brings a copy at least as new (`shownTicket`). Otherwise
  a poll that left before the reply was saved would hide the reply for one round. A 409
  `ticket_closed` shows the error and refreshes.
- `HandoffSummary.tsx` shows the structured handoff, or the plain `summary` when there is
  none. It says whether the sentences were "written by the model" or "written by code (the
  model summary failed)".
- The transcript snapshot can start with an `{kind: "omitted", count}` marker, which is
  shown. A `handoff` row reads "Escalation (trigger)" with no ticket number, because the
  agent takes the snapshot before the store has created the ticket.

### 7. The Memory view (`web/src/views/memory/MemoryView.tsx`)

The list is loaded once per customer (`GET /customers/{id}/memories`), keyed by customer
so a half-finished confirmation never carries over. Delete sends `DELETE
/customers/{id}/memories/{mid}` and reloads. A 404 means the memory is already gone, so it
just reloads. Delete all shows Confirm and Cancel, with focus moved to Confirm; Cancel
sends nothing. A 503 `memory_unavailable` shows an error with a Retry button.

### 8. Polling (`web/src/hooks/usePolling.ts`)

One hook does all the periodic loading: health every 10 seconds, the ticket list and the
open ticket every 5 seconds, and one-off loads (orders, memories, the customer list) with a
`null` interval.

- The next call is scheduled only after the previous one settles, so slow responses never
  pile up.
- It restarts when its `key` changes (the customer or ticket id). A response that arrives
  after the key changed or the component unmounted is dropped, so a previous customer's
  data never shows for the next.
- The latest `load` function and interval are kept in refs, so an inline function does not
  restart polling on every render.
- Setting the interval to `null` stops polling without one more call. Stopping is one-way:
  a number set again does not restart it until `key` changes or `refresh` is called.

The escalated-transcript poll in `useChatSession` is a separate effect, because it starts
and stops with the transcript's status rather than with a key.

### 9. Guards and the error boundary (`web/src/lib/guards.ts`, `components/ViewErrorBoundary.tsx`)

The store keeps the ticket's transcript snapshot and handoff as the JSON the agent sent, so
the Console does not trust them to match the documented types. `isRecord`, `asText`,
`asNumber` and `asList` check every field at the point of display. A missing or odd field
is skipped or shown as "Not given", never as `[object Object]`, and a ticket missing a
whole section says "Part of this ticket came back in an unexpected shape".

If a view still throws while rendering, `ViewErrorBoundary` catches it and shows "This view
could not be shown" inside the page, while the top bar and tabs keep working. It resets
when the view or the customer changes. It is a class component because React offers error
boundaries only as classes.

### 10. Text stays text (`web/eslint.config.js`)

React escapes text children, so rendering `{entry.text}` is safe. The lint config bans
every way to bypass that, with `no-restricted-syntax`: the `dangerouslySetInnerHTML`
attribute, and the same prop spread in from an object (with a name or a string key);
`innerHTML` and `outerHTML` (as a property, by string key, or as an object key passed to
something like `Object.assign`); `insertAdjacentHTML`; `document.write`; `setHTMLUnsafe`,
`createContextualFragment` and `parseFromString`; `new DOMParser()` and `new
window.DOMParser()`; and an expression in `href`, `src`, `srcDoc`, `action` or `formAction`
in any letter case, or those keys in an object, since a computed URL could carry
`javascript:`. `src/test/htmlInjectionLint.test.ts` lints one sample of each banned form
and some ordinary code, so loosening a ban fails a test.

### 11. CORS on both services (`backend/main.py`, `agent/api.py`)

The page is served from `http://localhost:5173` and calls ports 8000 and 8001, which are
other origins, so both services need CORS. It is on only when `WEB_ORIGIN` is set (compose
sets it to `http://localhost:5173`), and allows exactly that one origin:

| | Store | Agent |
|---|---|---|
| Methods | GET, POST | GET, POST, DELETE (forgetting memories) |
| Headers | `Content-Type` | `Content-Type` |
| Credentials | never | never |
| Preflight cache | 600 s | 600 s |

**Middleware order.** In Starlette the last middleware added runs first.
- Agent, from the outside in: Host check, then CORS, then the body size cap, then the app.
  The Host check runs first, so a DNS-rebinding page still gets 400. CORS sits outside the
  body cap, so a 413 carries the allow-origin header and the browser can read it instead of
  reporting a CORS failure. `create_app` now reads settings even when a test injects a
  service, because the origin comes from settings.
- Store, from the outside in: Host check, then CORS, then `WriteFaults` (admin only), then
  the app. Error responses and injected faults also carry the CORS header.

### 12. The origin setting (`check_web_origin` in `backend/config.py` and `agent/config.py`)

The browser's `Origin` header and `CORSMiddleware` compare origins byte for byte, so the
setting must be the one spelling the browser sends, or be refused. `check_web_origin`:
- returns `None` when the value is unset or blank (no CORS at all);
- accepts only `http` or `https`, a host (a name or a bracketed IPv6 address) and an
  optional port;
- lower-cases the scheme and host, drops one trailing slash, writes the port without
  leading zeros and leaves out the scheme's default port (`:80` for http, `:443` for
  https);
- refuses everything else with `ConfigError`, so the service will not start: `*`, `null`,
  a comma list, a path, a query, a fragment (even empty ones), userinfo, an empty port,
  port 0 or above 65535, spaces, underscores, non-ASCII hosts;
- never repeats the value in the error, since it might hold credentials.

The agent may not import the backend's code (`test_import_boundaries` enforces that), so
each service has its own copy. To stop them drifting, both test files
(`tests/unit/agent/test_cors.py` and `tests/unit/test_store_cors.py`) run one shared table
in `tests/unit/web_origin_cases.py`: accepted values with what they normalise to, blank
values, and refused values.

### 13. The store's Host check (`backend/main.py`)

The agent already refused unknown `Host` headers. The store now does too, with
`TrustedHostMiddleware` allowing `localhost`, `127.0.0.1` and `backend` (the compose name
the agent uses). This matters once a browser is involved: a page on another domain that
re-points its own name at 127.0.0.1 (DNS rebinding) is same-origin with the store and needs
no CORS to read it, but its requests carry its own Host, so they are refused before
anything else runs.

### 14. The customer list (`backend/routes/customers.py`)

`GET /customers` returns `[{id, name}]` ordered by id, for the picker. It returns only
those two fields; email and addresses stay behind the per-customer route.

### 15. Serving and checking the build (`web/Dockerfile`, `web/vite.config.ts`, `web/scripts/check-bundle.mjs`)

- **The container** uses Node on Alpine pinned by tag and digest, runs as the `node` user,
  runs `npm ci`, then `npm run build && npm run check:bundle`, and serves `dist/` with
  `vite preview --host 0.0.0.0` on port 5173. Compose publishes it on `127.0.0.1:5173`
  only, with `init: true` so the container stops at once, and no `depends_on`: the page
  loads by itself and the status line says which API is down.
- **The headers.** `vite.config.ts` gives `vite preview` a Content-Security-Policy:
  `default-src 'self'`, `connect-src` limited to the page and the two API origins,
  `object-src 'none'`, `base-uri 'none'`, `frame-ancestors 'none'`, `form-action 'none'`,
  plus `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`. Only each API
  URL's `origin` goes into the policy, so a crafted value cannot add directives.
- **No secrets.** `envDir` is `web/`, so Vite never reads the repository's root `.env`
  (which holds the API key). `check-bundle.mjs` scans `dist/` for an `sk-` key,
  `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `postgresql+psycopg`, `DATABASE_URL` and `Bearer `,
  and fails naming the file and the kind of match, never the matched text. It runs inside
  the image build, so an image with a leaked key never exists.

## Running it

- `docker compose up -d` (or `docker compose --env-file .env.ollama up -d` for the local
  models) starts the database, both APIs and the web container. Open
  **http://localhost:5173**, not `http://127.0.0.1:5173`: only the `localhost` origin is
  allowed through CORS.
- For development, `npm --prefix web run dev` serves the same app on port 5173 with hot
  reload, against the APIs from compose.
- Checks: `npm --prefix web run lint`, `typecheck`, `test` (223 tests with Vitest and
  Testing Library), `build`, and `check:bundle` after a build.
- After an eval run the store holds the eval fixtures instead of the seed data, so the demo
  scenarios will not match. Reseed with `uv run python -m backend.seed` or `POST
  /admin/reset` (with admin routes on).

## Decisions and alternatives rejected

The full list, one line each, is in `docs/adr/decisions.md`. The main ones:

- **The trace is built from the transcript plus the stream's `memories` event.** Rejected:
  widening the SSE `tool_result` event to carry the full output. Exact-shape tests and the
  eval runner depend on that event, and the transcript already has the output the model
  read.
- **One event per step, not tokens** (the existing streaming decision). The live steps are
  enough to show progress.
- **The browser calls both services directly, with CORS for one exact origin** from
  `WEB_ORIGIN`: no credentials, no wildcard, off when unset. Rejected: the agent proxying
  store calls, which would add store routes to the agent and couple the Console to the
  agent being up.
- **CORS inside the Host check on the agent, and a Host check added to the store.** CORS
  alone does not stop DNS rebinding, because a rebound page is same-origin.
- **Polling for escalation status and human replies**, every 4 to 5 seconds. Rejected:
  server push (WebSockets or a long-lived event stream), which needs the store to notify
  the agent or the browser, for a demo where a few seconds' delay is fine.
- **`vite preview` with a CSP in the container.** Rejected: nginx (one more image and
  config to pin and explain) and the dev server (not a build, no headers).
- **Views by URL hash, no router.** Three views do not justify a dependency.
- **Vitest and Testing Library, with the tests inside `web/src`.** They share Vite's config
  and the TypeScript setup, and test the components as a user drives them.
- **The chat session lives in `App`.** At first it lived in the Chat view, so opening the
  Console to answer a ticket unmounted it, and the person's reply had no thread to appear
  in. In `App`, the session survives view switches and keeps polling for that reply.
- **A fresh start when returning to a customer.** Rejected: keeping each customer's thread
  in memory, which would bring back a conversation whose requests had been aborted.
- **`unconfirmed` turns.** A finished turn whose transcript reload failed stays on screen
  until a reload succeeds, so the next turn cannot replace it or shift the turn numbers.
- **Snapshot guards plus a view error boundary.** The ticket's snapshot and handoff are
  JSON the store stored as sent, so fields are checked where they are shown, and anything
  that still throws is contained to its view.
- **No ticket number in the Console's handoff rows.** The agent takes the snapshot before
  the ticket exists, so the field is never there; the row showed "#?" until review.
- **The bodiless-POST gap is deferred to feature 08** (see the limitations).

## Known limitations

- **No authentication.** Anyone who can reach the ports can read any conversation,
  ticket or memory list, reply to tickets and delete memories. The services listen on
  127.0.0.1 only, which is the whole protection.
- **The trace shows internals.** Tool names, arguments and policy reasons are visible.
  That is the point of the demo, but a real customer should not see them.
- **Bodiless POSTs are open to any website.** `POST /conversations/{id}/end`, `POST
  /tickets/{id}/close` and, when admin routes are on, `POST /admin/reset` take no body. A
  POST with no body and no custom headers is a CORS "simple request", which the browser
  sends without a preflight, so any page the user visits could fire them at localhost (it
  just cannot read the answer). The Host check does not stop this, because the request
  goes to `localhost` with the right Host. A fix (requiring a JSON body or a custom
  header, or checking `Origin` on writes) is deferred to feature 08.
- **The trusted origin is a port, not an app.** `http://localhost:5173` is Vite's default
  port, so another local Vite app on that port would be trusted while this web container is
  down.
- **Open the app at `localhost`.** At `http://127.0.0.1:5173` every API call fails CORS,
  because that is a different origin from the one allowed.
- **Memories used are lost on reload.** Only the stream says which memories a turn used,
  and the transcript does not store them, so a reloaded thread's traces show none.
- **`vite preview` is not a production server.** It is fine for a local demo; a real
  deployment would serve `dist/` from a proper static server with the same headers.
- **`[::1]` is refused.** The eval runner accepts `[::1]` as an API address, but both
  services' Host checks allow only `localhost`, `127.0.0.1` and their compose names.
- **The live demo may not show `MustEscalate`.** The local 4B model sometimes escalates
  without first calling `create_refund`, so the over-limit scenario can end in a ticket
  with no policy decision in the trace.
- **Eval fixtures replace the seed data.** After an eval run, reseed with `uv run python
  -m backend.seed` or `POST /admin/reset` before a demo.
- **Switching customer leaves a conversation open.** It is ended by the idle sweep after
  30 minutes, which is when its memories are saved.

## Interview questions

1. **Where does the trace come from, and why not just from the stream?**
   - Tool steps and decisions come from the saved transcript, read with `GET
     /conversations/{id}` after each reply. Only the transcript has each tool's full
     output, including the policy decision and its reason.
   - The stream shows live progress, and it is the only source for which memories a turn
     used, so those are kept per turn in the session.
   - Widening the stream's events was rejected because tests and the eval runner pin
     their exact shape.
2. **How do you make sure customer or memory text can never run as HTML?**
   - React escapes text children, and every value is rendered as a child, never as
     markup or a link.
   - Lint bans every way around that: `dangerouslySetInnerHTML` (including spread from an
     object), `innerHTML`, `outerHTML`, `document.write`, HTML parsing APIs, and computed
     `href` or `src` values. A test lints a sample of each banned form.
   - Tests render `<script>`, `<img onerror>` and `<b>` payloads in every place text
     appears and check that the text matches and no element was created.
   - The CSP limits scripts and connections to the page's own origin and the two APIs.
3. **How is CORS set up, and why is it not enough on its own?**
   - Each service allows one exact origin from `WEB_ORIGIN`, with no wildcard and no
     credentials, and only the methods it uses. Unset means no CORS at all, and a bad
     value stops the service from starting.
   - Both services share one test table for the origin rules, since the agent cannot
     import the store's code.
   - CORS does not stop DNS rebinding, where a page becomes same-origin with the API, so
     a Host check runs first on both services.
   - It also does not stop "simple" bodiless POSTs from any site; that gap is documented
     and deferred to feature 08.
4. **What happens when the user switches customer in the middle of a reply?**
   - The session state is tagged with its customer. On a change it is reset during
     render, in the same commit as the cleanup that aborts the request's
     `AbortController`.
   - Every async step checks `signal.aborted` before writing, and `usePolling` drops
     answers for an old key, so nothing from the previous customer appears.
   - The old conversation is left open for the agent's idle sweep, which ends it and
     saves its memories.
5. **How does a person's reply in the Console reach the customer's chat?**
   - The person posts `POST /tickets/{id}/replies` on the store.
   - The chat, held in `App` so it survives the trip to the Console, re-reads the
     transcript every 4 seconds while it is escalated. The agent API merges the ticket's
     replies into the transcript as `human` entries.
   - When the ticket is closed, the status turns `open`, the banner goes and polling
     stops. Polling was chosen over server push because a few seconds' delay is fine here
     and needs no new channel between the services.
