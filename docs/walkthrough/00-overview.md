# Overview: one customer message, end to end

This follows a single message, "Please refund the $40 charge on order 1042", from the customer's keyboard to the store's database and back, file by file. Each feature's own walkthrough goes deeper into its part.

## The pieces

| Part | Folder | Runs as | Talks to |
|---|---|---|---|
| Web UI | `web/` | `vite preview` on :5173 | the agent API and the store API, from the browser |
| Agent API | `agent/` | FastAPI on :8001 | the model API, the store API, the `agent` database |
| Mock store | `backend/` | FastAPI on :8000 | the `store` database |
| Postgres + pgvector | `docker/postgres/` | one container, two databases | |
| Evals | `evals/` | a command on the host | the agent API and the store API |

The agent never reads the store's database: everything it knows about orders comes over HTTP, as a real support tool would get it from a shop's back office.

## 1. The browser sends the message

1. **`web/src/views/chat/Composer.tsx`**: the customer types and presses Enter. The composer calls its `onSend` prop, which `ChatView.tsx` wires to `sendDraft` from the chat's state hook.
2. **`web/src/views/chat/useChatSession.ts`, `sendDraft`**: it adds a pending turn to the screen, clears the draft and calls `agentApi.streamMessage(conversationId, text, onEvent, signal)`.
3. **`web/src/api/client.ts`, `streamMessage`**: it `POST`s `{"content": ...}` to `http://localhost:8001/conversations/{id}/messages` (streaming is the default; the eval runner adds `?stream=false` to get the whole turn as one JSON body) and reads the response as server-sent events, turning each one into a typed event with `toTurnStreamEvent`.

The conversation was started earlier with `POST /conversations {customer_id}`, which checked with the store that the customer exists. The customer for every later action comes from that stored conversation, never from a request.

## 2. The agent API lets it in

**`agent/api.py`, `create_app`** wraps the routes in middleware, outermost first:

1. **TrustedHost** refuses a `Host` other than `localhost`, `127.0.0.1`, `agent` or a name in `ALLOWED_HOSTS` (400). This stops a page on another site reaching the API through DNS rebinding.
2. **`OriginCheck`** (`agent/middleware.py`) refuses a write whose `Origin` header is not exactly `WEB_ORIGIN` (403). A request with no `Origin` (curl, the eval runner) passes.
3. **CORS** lets the one web origin read the response.
4. **`BodySizeLimit`** caps the body at 64 KiB as it arrives.

Then the route itself, **`send_message`**:

5. **The rate-limit dependency** (built by `_rate_limit("message")`) counts the request against the client address (`agent/ratelimit.py`, `FixedWindowLimiter.hit`). Over `MESSAGE_RATE_LIMIT_PER_MINUTE` it raises `RateLimited`, which `agent/errors.py` turns into 429 with `Retry-After`. Off when the variable is unset.
6. The body is validated (`agent/schemas.py`, `MessageIn`): a non-empty `content` of bounded length with no NUL characters.

## 3. The service prepares the turn

**`agent/service.py`, `AgentService.send_message`**:

1. Loads the conversation from the `agent` database (`agent/conversations.py`, `get_conversation`): missing is 404, ended is 409.
2. **Spending guard** (`agent/spending.py`, `SpendingGuard.check`): if `DAILY_COST_LIMIT_USD` is set, it sums today's tokens per model from `model_calls`, prices them with `agent/prices.json`, and past the limit raises `DemoPaused` (503 "the demo is paused"). Nothing has been saved or called yet.
3. **Handoff sync** (`agent/handoff.py`): asks the store whether this conversation's ticket was closed by a person, so the agent knows whether it may still make changes.
4. Loads the stored history (`load_history`) to replay to the model: the database is the only record of the conversation.
5. On the first turn, **memory** (`agent/memory/retrieve.py`) embeds the message, finds the customer's most relevant saved facts with pgvector and passes them as a data block, not as instructions.
6. Builds the instructions (`agent/prompts/__init__.py`, `build_instructions`): today's date, the policy summary, and a line saying whether the conversation is escalated.
7. Calls **`agent/loop.py`, `run_turn`** with a `ToolContext` that holds the customer id from the conversation, the store client and the escalator.

`send_message` is not a generator, so steps 1 and 2 raise before any streamed response starts and can still become a plain 404, 409 or 503.

## 4. The loop runs the model and its tools

**`agent/loop.py`, `run_turn`**:

1. Records the customer's message (`DbTurnRecorder` in `agent/conversations.py` writes it to `messages`).
2. Calls the model: **`agent/llm.py`, `complete_with_retries`** sends the instructions, the history and the tool definitions through the OpenAI Responses API (`OpenAIModelClient`), with up to 3 attempts. Every attempt becomes a `model_calls` row with tokens, latency and model name: the same rows the spending guard prices.
3. The model asks for tools, here `get_order(1042)` and then `create_refund(order_id=1042, amount_cents=4000, reason=...)`. For each call:
   - **`agent/tools/__init__.py`, `run_tool`** finds the handler and gives it the raw arguments.
   - **`agent/tools/refunds.py`, `create_refund`** parses them with a strict pydantic model (`RefundArgs`), never trusting the model.
   - It reads the order and the customer's past refunds through **`agent/tools/store_client.py`** (`get_order(order_id, owner_id=customer_id)` raises `StoreNotFound` for another customer's order, exactly as for a missing one, so the model learns nothing about orders that are not the customer's).
   - **`agent/policy/refunds.py`, `check_refund`** decides in plain Python: within 30 days of delivery, at most $100, at most the amount still refundable, at most two agent refunds in 30 days. The answer is `Allowed`, `Denied` with a reason, or `MustEscalate`.
   - Only if allowed, under the escalator's write guard (a row lock that escalation also takes), the tool calls `store_client.create_refund`, which adds the policy's limits and a random idempotency key, and sends the request once more with the same key if the connection breaks or times out.
4. Each tool call and result is recorded and yielded as an event, so the browser can show it in the trace while the turn runs.
5. The results go back to the model, which answers in words: a `ReplyEvent`. At most 10 rounds of tools run before the loop stops.

If policy says `MustEscalate`, or the customer asks for a person, the escalate tool (`agent/tools/tickets.py`) and **`agent/handoff.py`** open a ticket in the store with a summary. Repeated tool failures escalate automatically.

## 5. The store makes the change

**`backend/routes/orders.py`, `create_refund`** receives `POST /orders/1042/refunds`. **`backend/services/refunds.py`, `create_refund`** locks the customer's row and then the order's (`SELECT ... FOR NO KEY UPDATE`). If the request's key was used before, it returns the original refund. Otherwise it checks the amount against what is left to refund, checks the agent's limits again in case another conversation was faster, and inserts the refund. The route commits before responding ([feature 24](24-safe-refunds.md) explains the locks and the key). The store enforces its own invariants too, so even a bug in the agent cannot refund more than was paid.

## 6. The reply streams back

`agent/api.py`, `sse_stream` turns each event (`tool_call`, `tool_result` with any policy decision inside it, `memories`, `reply`) into a server-sent event. In the browser, `useChatSession` applies each event to the pending turn; `web/src/views/chat/TurnTrace.tsx` shows the steps under the reply, and `MessageList.tsx` the reply itself. When the stream ends, the hook reads the transcript back (`GET /conversations/{id}`) so the screen shows what was stored.

## 7. Afterwards

- **Memory.** When the conversation ends (`POST /conversations/{id}/end`, or 30 idle minutes), `agent/memory/extract.py` asks the model for facts worth keeping, `agent/memory/update.py` decides for each whether to add it, replace an old one or skip it, and `agent/memory/store.py` saves it with its embedding.
- **A person.** If a ticket was opened, it appears in the console (`web/src/views/console/`), where someone replies and closes it through the store API. The next `handoff.sync()` sees the close and lets the agent make changes again.
- **Evals.** The runner (`evals/run.py`) plays the customer with a model, then compares the store's database before and after (`evals/checks/outcome.py`): the refund must be exactly the one the case expects, and nothing else may have changed.

## Where each rule lives

| Rule | Enforced in |
|---|---|
| Act only on the signed-in customer's orders | `ToolContext.customer_id` from the stored conversation; `get_order(..., owner_id=...)` |
| Refund limits and windows | `agent/policy/refunds.py`; the two agent limits again in `backend/services/refunds.py`, under a lock |
| No address change after shipping | `agent/policy/addresses.py` |
| No changes while escalated | the handoff write guard, under a row lock |
| Memories are data, not instructions | `agent/memory/retrieve.py` and the note block built in `agent/service.py` |
| A public demo cannot run up a bill | `agent/ratelimit.py`, `agent/spending.py` |
| Admin and eval-only routes are off in production | `backend/main.py` (not registered), `docker-compose.prod.yml` |
