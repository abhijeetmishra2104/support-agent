# Walkthrough: the agent loop with read-only tools (feature 02)

## What it does

`agent/` is the support agent itself: a separate FastAPI service that takes a customer's
message, asks the model what to do, lets the model look things up in the store through
three tools, and returns the model's answer. Everything it says and does is saved in its
own Postgres database (`agent`), and every model call is logged and stored with its token
counts and latency.

| Route | Purpose |
|---|---|
| `GET /health` | Liveness only; no database or store call |
| `POST /conversations` | Start a conversation for a `customer_id` the store knows |
| `POST /conversations/{id}/messages` | Send a message; the reply streams as server-sent events, or comes whole with `stream=false` |
| `GET /conversations/{id}` | The transcript: messages, tool calls and tool results, oldest first |

| Tool | Returns |
|---|---|
| `get_customer` | The signed-in customer's profile and addresses (takes no arguments) |
| `list_orders` | The signed-in customer's orders, newest first (takes no arguments) |
| `get_order` | One order by `order_id`, only if it belongs to the signed-in customer |

At this stage the agent can only look things up. Asked for a refund or an address change,
it says it cannot do that yet (feature 03 adds those). A developer can also chat in the
terminal with `agent/cli.py`, which runs the same service in-process and prints each tool
call as it happens.

The hard rules are in code, not only in the prompt:

- the customer comes from the stored conversation, never from the model: no tool schema has a `customer_id`, and an extra one in the arguments is ignored;
- another customer's order gives exactly the same `order_not_found` result as an order that does not exist;
- a store failure becomes a short `store_unavailable` result, never a stack trace;
- at most 10 tool rounds and 5 tool calls per round run in one turn;
- three failed model attempts end the turn with a polite failure message, not an error.

## How one customer message flows

Take `POST /conversations/7/messages` with `{"content": "Where is my latest order?"}`.

1. **Guards** (`agent/api.py`, `agent/middleware.py`). Two middlewares run before any route.
   `TrustedHostMiddleware` refuses a `Host` header other than `localhost`, `127.0.0.1` or
   `agent` (400), so a web page on another site cannot reach the API through DNS
   rebinding. `BodySizeLimit` answers 413 `payload_too_large` to a body over 64 KiB,
   whether it declares a `Content-Length` or arrives chunked (it counts bytes as they come).
2. **Route** (`agent/api.py:send_message`). FastAPI checks the path ID (1 to 2,147,483,647)
   and the body (`agent/schemas.py:MessageIn`: 1 to 4,000 characters, no NUL, no extra
   fields). The route calls `service.send_message`.
3. **Service** (`agent/service.py:AgentService.send_message`). It loads the conversation
   and its history in one short session. A missing conversation raises
   `ConversationNotFound` here, before anything streams, so it is still a JSON 404.
   `send_message` is deliberately not a generator for that reason. It returns
   `run_turn(...)` with a `ToolContext` whose `customer_id` is the conversation's, the
   instructions for today (`agent/prompts/__init__.py:build_instructions`: `system.md`
   plus today's UTC date), and a `DbTurnRecorder` that saves the turn as it happens.
4. **Response type** (`agent/api.py`). With `stream=true` (the default) the events go out
   through `sse_stream` as server-sent events: one `tool_call`, `tool_result` or `reply`
   event per step. With `stream=false`, `collect_turn` runs the whole turn and returns one
   `TurnOut` body (`reply`, `outcome`, `tool_calls`).
5. **The loop** (`agent/loop.py:run_turn`). First it saves the customer's message on its
   own, so it is stored even if the model then fails. Then, for each round:
   - build a `ModelRequest` from the instructions, the whole conversation so far and the tool definitions;
   - call `complete_with_retries` (step 6);
   - **text and no tool calls**: save the model's output items and yield `ReplyEvent(text, "answered")`. The turn is over;
   - **blank text and no tool calls**: save and yield the failure message (`model_failure`);
   - **tool calls**: run them in order (step 7), yielding a `ToolCallEvent` before each and a `ToolResultEvent` after it, then save the round and append it to the conversation for the next call.
6. **Model call** (`agent/llm.py`). `complete_with_retries` makes up to 3 attempts.
   `OpenAIModelClient.create` calls `client.responses.create` with `store=False`, the
   instructions, the replayed input items, the tools and
   `include=["reasoning.encrypted_content"]`. SDK errors are mapped to two of our own:
   - `TransientModelError` (rate limit, timeout, connection error, 5xx, 408, 409) is retried after 1 s, then 2 s;
   - `PermanentModelError` (400, 401, 403, 404, 422, an unreadable response) is not retried.
   Either way, after the last attempt the loop gets `ModelUnavailable` and ends the turn
   with the failure message. Both errors carry only the SDK class name, because the API's
   error text can quote the request, and with it the customer's words. Every attempt,
   failed or not, is logged on one line (model, attempt, status, tokens in, out and
   cached, latency, tool names) and passed to the recorder, which writes a `model_calls`
   row. Any other exception is recorded the same way and then raised unchanged.
7. **Tools** (`agent/tools/__init__.py:run_tool`). Model output meets our code here, so
   nothing is trusted: an unregistered name gives `unknown_tool`; arguments over 10,000
   characters, not JSON, or not one JSON object give `invalid_arguments`; a handler crash
   is logged and gives `tool_failed`. `get_order` (`agent/tools/orders.py`) validates
   `order_id` as a strict integer in the database range (so `"1001"`, `true` and
   `"../admin/reset#"` never reach a URL) and calls the store client with
   `owner_id=context.customer_id`.
8. **Store client** (`agent/tools/store_client.py`). It sends `GET /orders/1001` to
   `BACKEND_URL` with a 5-second timeout. It raises only two exceptions: `StoreNotFound`
   (a 404 with the store's own `order_not_found` or `customer_not_found` code) and
   `StoreUnavailable` (anything else: transport errors, other statuses, a body that is
   not JSON or is nested too deep, a body of the wrong shape). For an order, it reads
   `customer_id` from the body first and raises `StoreNotFound` if it is not the session
   customer's, before the rest of the body is validated, so a foreign order cannot show
   through as a different error. Only the fields in the views (`agent/tools/schemas.py`)
   reach the model.
9. **Tool result** (`agent/tools/base.py:ToolResult.to_output`). Success is
   `{"ok": true, "data": ...}`; failure is `{"ok": false, "error": code, "message": ...}`.
   Messages state facts only ("The store could not be reached right now."); what to say
   to the customer is in the system prompt.
10. **Recorder** (`agent/conversations.py:DbTurnRecorder`). Each `add_items` and
    `add_model_call` is its own short transaction, so a turn that fails halfway keeps what
    was saved. `messages` holds one row per Responses API item (`kind` plus the raw item
    as `jsonb`, NUL replaced by U+FFFD); `model_calls` holds one row per attempt.
    `conversations` holds the customer ID and was written when the conversation started.

**Starting a conversation.** `POST /conversations` asks the store for the customer first
(`AgentService.start_conversation`): an unknown customer is 404 `customer_not_found`, a
store outage 503 `store_unavailable`, and no row is written in either case.

**The transcript.** `GET /conversations/{id}` reads the same `messages` rows in id order,
skips reasoning items, and gives each tool result the name of its call (matched by
`call_id`).

## The limits and the edge cases

- **The 11th call.** Rounds 1 to 10 may run tools. After round 10 the model gets one more
  call. If it answers in text, that answer is returned normally. If it asks for tools
  again, they are not run and not saved; the loop saves and returns the limit message
  ("Sorry, I couldn't complete that request. Please try again with a simpler question."),
  outcome `tool_limit`. Saving a call without its output would make the next turn's
  request invalid.
- **5 calls per round.** One response may ask for many calls at once. Calls 1 to 5 run;
  each further call is answered with `too_many_tool_calls` without touching the store.
  Its events are still yielded and its output still saved, so every call stays paired.
- **Interrupted rounds.** The round is saved in a `finally` block. If the client goes away
  mid-round (the generator is closed) or an unexpected exception escapes, the round is
  still saved in one batch: the model's items, the outputs of the calls that ran, and
  `not_run` for each call that did not. The exception then carries on. Every saved
  `function_call` always has its `function_call_output`.
- **Failure and limit messages.** Our code writes these, not the model. They are saved in
  the history as the agent's reply before their `ReplyEvent` is yielded, so the transcript
  and the next turn's history match what the customer saw.
- **Unexpected errors.** Anything that is not a model outage (a database error, a bug) is
  not hidden. With `stream=false` it becomes 500 `internal_error`; with streaming, the
  200 status has already been sent, so the stream ends with an `error` event.
- **Untrusted text in logs and the terminal.** A tool name that is not one of the three
  registered tools is logged and stored in `model_calls` as `unknown`. The terminal chat strips escape
  sequences and control characters before printing model text and tool arguments.

## Running it

1. Copy `AGENT_MODEL`, `JUDGE_MODEL` and `EMBEDDING_MODEL` from `.env.example` into your
   `.env`, and set `OPENAI_API_KEY` there. The agent refuses to start without
   `AGENT_MODEL` and `OPENAI_API_KEY`.
2. **A Postgres volume created before this feature needs one reset.** The `agent` role is
   created by the init script, which runs only on an empty volume. On an older volume the
   agent cannot log in and its container keeps restarting. Run `docker compose down -v`
   once (this deletes local data; the store reseeds on the next start).
3. `docker compose up` starts Postgres, the store on `127.0.0.1:8000` and the agent API on
   `127.0.0.1:8001`. The agent container runs its migrations before it starts.
4. To migrate the agent database from the host instead (for example to use the terminal
   chat without the agent container): `uv run alembic -c agent/alembic.ini upgrade head`.
5. Terminal chat as customer 1: `uv run --env-file .env python -m agent.cli --customer 1`.
   Type `exit` or press Ctrl-D to leave. It needs the store API and the agent database,
   not the agent API.

Tests never call OpenAI: they use a scripted fake model and a fake store transport.

## Decisions and alternatives rejected

The full list, one line each, is in `docs/adr/decisions.md`. The main ones:

- **Responses API, stateless.** OpenAI recommends Responses for new projects. With `store=False` our database is the only copy of the history, and every call replays it, rather than chaining `previous_response_id` and keeping a second copy on OpenAI's side.
- **Messages stored as raw Responses items in `jsonb`**, not as our own columns: loading the rows in order gives the next request's input exactly, including reasoning items.
- **Hand-written retries with the SDK's `max_retries=0`**, not the SDK's own retries or tenacity: each attempt is timed, logged and stored as its own row.
- **One SSE event per step, not token streaming.** The customer sees progress ("looking up your order") without the complexity of streaming partial text.
- **Synchronous end to end** (SDK, store client, database), not async: FastAPI runs each request in its thread pool, and the loop reads top to bottom.
- **Ownership checked before full validation** in the store client, so another customer's order is always exactly "not found", whatever its body looks like.
- **Tool errors state facts; the prompt holds the behaviour.** Tool output is data, so it never carries instructions.
- **At most 10 tool rounds plus an 11th answering call, and at most 5 calls per round**, so a confused model cannot loop or fan out without limit.

## Known limitations, deferred to later features

- **No authentication.** Anyone who can reach the API can start a conversation for any customer ID. The ports are bound to loopback; real sign-in arrives with the web UI (feature 07).
- **No rate limit and no history cap.** A conversation grows without bound, and every call replays all of it. Both are needed before feature 07 exposes the API.
- **Tool details are visible to the customer.** The stream and the transcript show tool names, arguments and outputs, as the spec requires for now. Separate staff and customer views come with the handoff and the web UI (features 05 and 07).
- **No Host check on the store API.** The agent API has one; the backend on `:8000` does not yet.
- **No `max_output_tokens` and no whole-turn deadline.** A turn is bounded (11 calls, 3 attempts each, 60 s timeout per attempt) but can be long. Tuning these needs a real model.
- **`Retry-After` is not read.** A 429 waits the fixed 1 s and 2 s backoff, not the time the API asks for.

## Interview questions

1. **Walk me through the loop. What stops it from running forever?**
   Call the model with the whole conversation. If it asks for tools, run them, append the
   calls and their outputs, and call again; if it answers in text, return it. At most 10
   rounds run tools; the 11th call may only answer, otherwise the limit message is
   returned. Each call is at most 3 attempts with a 60 s timeout, and each round runs at
   most 5 tool calls.
2. **How do you stop the model from reading another customer's order?**
   The model never supplies the customer: it comes from the conversation row, and no tool
   schema has a `customer_id`. `get_order` passes the session customer as `owner_id`, and
   the store client compares it with the order's `customer_id` before anything else. A
   foreign order and a missing one give the same constant result, so the model cannot
   tell which order numbers exist.
3. **What happens when OpenAI rate-limits you halfway through a turn?**
   A 429 is transient, so it is retried after 1 s and then 2 s; every attempt is logged
   and stored. After the third failure the loop saves and returns the failure message
   with outcome `model_failure`. The API still answers 200 with a reply, and the tool
   rounds already saved stay paired, so the next turn's history is valid.
4. **Why `store=False` and replay the history yourself?**
   One source of truth: our database. We can show and audit exactly what the model saw,
   nothing depends on OpenAI keeping state, and the same rows serve the transcript. The
   cost is sending the whole history every call; cached input tokens are recorded so that
   cost can be measured.
5. **Why must every saved tool call have a saved output, and how do you guarantee it?**
   The API rejects a request that replays a `function_call` without its
   `function_call_output`, so one unpaired call would break the conversation for good.
   The round is saved in one batch in a `finally` block, calls that did not run get a
   `not_run` output, and calls on the 11th call (which never run) are not saved at all.
