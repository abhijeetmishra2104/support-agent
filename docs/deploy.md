# Deploying the app

The whole app runs on one machine with Docker: Postgres, the mock store API, the agent API and the web UI. This guide uses `docker-compose.prod.yml`, which differs from the development file in a few ways:

- The store's admin routes (reset and load data) and the agent's eval modes are always off. Asking for them returns 404 and 422.
- The database password comes from `.env`, and the database port is not published.
- Sending messages, starting conversations and ending them are rate limited per client address, and the agent pauses for the rest of the day once its model cost passes a daily limit, so a public demo cannot run up an unlimited bill.
- It has its own project name (`support-agent-prod`), so it never reuses the development database or its eval data.

Choosing a host and opening an account there is up to you. Any Linux server, cloud VM or laptop with Docker works.

## 1. What you need

- Docker Engine 24 or later with the Compose plugin (`docker compose version` prints 2.20 or later)
- About 2 GB of free memory and 5 GB of disk
- An OpenAI API key, or an OpenAI-compatible model server such as Ollama (see step 6)
- Git, to fetch the code

## 2. Get the code

```sh
git clone https://github.com/abhijeetmishra2104/support-agent.git
cd support-agent
```

## 3. Write `.env`

Create a file called `.env` in the project folder. It is ignored by git; never commit it. The smallest working file:

```sh
POSTGRES_PASSWORD=choose-a-long-random-password
OPENAI_API_KEY=sk-...
AGENT_MODEL=gpt-6-luna
EMBEDDING_MODEL=text-embedding-3-small
SESSION_SECRET=paste-the-output-of-openssl-rand-hex-32
STORE_SERVICE_TOKEN=paste-another-output-of-openssl-rand-hex-32
```

Generate each of the last two with `openssl rand -hex 32`. The production compose file refuses to start if any of these six is missing, and the agent and store refuse a secret shorter than 32 bytes or equal to the development value.

### Every variable the production stack reads

| Variable | Required | Default | What it does |
|---|---|---|---|
| `POSTGRES_PASSWORD` | yes | none | Password of the database superuser |
| `OPENAI_API_KEY` | yes | none | Key for the model API. Only the agent container receives it |
| `AGENT_MODEL` | yes | none | Model that answers customers |
| `EMBEDDING_MODEL` | yes | none | Model that embeds customer memories (768-dimension vectors with `nomic-embed-text`; see step 6) |
| `SESSION_SECRET` | yes | none | Signs the sign-in cookies. Only the agent receives it. Changing it signs everyone out |
| `STORE_SERVICE_TOKEN` | yes | none | The token the agent sends to the store; every store data route refuses requests without it. Both services receive it |
| `LOGIN_RATE_LIMIT_PER_MINUTE` | no | `10` | Most sign-in attempts (customer and staff together) one client address may make per minute. More get HTTP 429 |
| `MESSAGE_RATE_LIMIT_PER_MINUTE` | no | `10` | Most messages one client address may send per minute, and separately the most conversations it may start and end, and the most console replies and closes. More get HTTP 429 |
| `DAILY_COST_LIMIT_USD` | no | `1.00` | Once the day's recorded model cost passes this, the agent replies that the demo is paused until midnight UTC (HTTP 503) |
| `BIND_ADDRESS` | no | `127.0.0.1` | Address the three ports listen on. `0.0.0.0` serves other machines |
| `ALLOWED_HOSTS` | no | empty | Extra host names (comma-separated, no port or scheme) the store, agent and web server answer to, beyond `localhost` and `127.0.0.1`. The web server reads it when its image is built, so rebuild (`--build`) after changing it; an IP address you browse to must be listed too |
| `WEB_ORIGIN` | no | `http://localhost:5173` | The one browser origin the two APIs accept, through CORS and for writes |
| `VITE_AGENT_API_URL` | no | `http://localhost:8001` | Where the visitor's browser finds the agent API. Baked into the web build |
| `VITE_STORE_API_URL` | no | `http://localhost:8000` | Where the visitor's browser finds the store API. Baked into the web build |
| `AGENT_OPENAI_BASE_URL` | no | empty (OpenAI) | Another OpenAI-compatible server for the agent, such as Ollama |
| `MODEL_REASONING_EFFORT` | no | empty | Reasoning effort sent with every model call; leave empty unless your model needs it |

With `DAILY_COST_LIMIT_USD` set, both `AGENT_MODEL` and `EMBEDDING_MODEL` must have a price in `agent/prices.json`, or the agent refuses to start. Add a line there for any other model. The limit counts the agent's own model calls (customer turns, handoff summaries, memory extraction and embeddings). It is checked before each message and before the memory extraction that runs when a conversation ends (while the demo is paused, ending a conversation saves no memories). Work already running when the limit is reached can still carry the day a little past it.

`.env.example` lists every variable the project reads, including the development and eval ones.

## 4. Start it

```sh
docker compose -f docker-compose.prod.yml up -d --build
```

The first build takes a few minutes. Then check that the three services are healthy:

```sh
docker compose -f docker-compose.prod.yml ps
curl http://localhost:8000/health
curl http://localhost:8001/health
```

Open `http://localhost:5173`, not `http://127.0.0.1:5173`: the APIs accept exactly the browser origin in `WEB_ORIGIN`.

## 5. The data

On its first start the store migrates its database and loads the demo customers, orders and products. It does this only when the store is empty, so restarts keep any refunds and address changes visitors made.

To put the demo data back as it was (this deletes everything in the store):

```sh
docker compose -f docker-compose.prod.yml exec backend python -m backend.seed
```

A store created before sign-in was added has no passwords: after upgrading, run the command above once, or nobody can sign in. Signed-in browsers keep their session across a reseed, and a session names a customer by id, so after a reseed it acts as whoever now has that id.

The agent's database (conversations, tickets, memories, model calls) is kept separately. To wipe everything, including both databases:

```sh
docker compose -f docker-compose.prod.yml down -v
```

## 6. Using a free local model instead of OpenAI

Any OpenAI-compatible server works. With Ollama on the same machine:

```sh
ollama pull qwen3:4b-instruct
ollama pull nomic-embed-text
```

and in `.env`:

```sh
OPENAI_API_KEY=ollama
AGENT_MODEL=qwen3:4b-instruct
EMBEDDING_MODEL=nomic-embed-text
AGENT_OPENAI_BASE_URL=http://host.docker.internal:11434/v1
```

The compose file maps `host.docker.internal` to the host on Linux as well as on Docker Desktop. On Linux, Ollama must listen on more than loopback for the container to reach it (`OLLAMA_HOST=0.0.0.0` in its service settings), so keep its port 11434 closed in the firewall. Local models are priced at $0, so the spending guard never pauses them. Expect answers to take several seconds or more on a laptop.

## 7. Opening it to other machines

By default every port listens only on `127.0.0.1`, so only the machine itself can reach the app. To serve visitors at, say, `demo.example.com`:

1. Put a reverse proxy with HTTPS in front (Caddy, nginx or the host's load balancer) that forwards to ports 5173, 8000 and 8001, or set `BIND_ADDRESS=0.0.0.0` and open those ports in the firewall.
2. In `.env`, set the names visitors use:

   ```sh
   ALLOWED_HOSTS=demo.example.com
   WEB_ORIGIN=https://demo.example.com
   VITE_AGENT_API_URL=https://agent.demo.example.com
   VITE_STORE_API_URL=https://store.demo.example.com
   ```

   List every host name in `ALLOWED_HOSTS`, including the API ones if they differ (`ALLOWED_HOSTS=demo.example.com,agent.demo.example.com,store.demo.example.com`).
3. Rebuild the web image, because the API URLs are baked into it:

   ```sh
   docker compose -f docker-compose.prod.yml up -d --build
   ```

The sign-in cookie is sent only to the site that set it, so the web page and the agent API must be on the same site: the same host on different ports, or subdomains of one domain as above, both work; two unrelated domains do not. With subdomains, every other subdomain of that domain must be yours too: a page on a sibling subdomain can set a cookie that the agent API would accept as a sign-in. When `WEB_ORIGIN` starts with `https://` the cookie is marked `Secure` and is sent over HTTPS only, so serve the agent API over HTTPS too.

Behind a reverse proxy every request arrives from the proxy's address, so the per-address rate limit becomes one limit shared by all visitors. That still caps the cost, but one script sending messages at the limit then locks every other visitor out with 429s. Rate limit each client at the proxy as well (nginx's `limit_req`, or the third-party `caddy-ratelimit` module for Caddy), keyed on the visitor's real address, and then raise `MESSAGE_RATE_LIMIT_PER_MINUTE` so the shared count only stops floods: every visitor's conversation starts count against it too, and switching demo customers starts a new conversation. The agent deliberately ignores `X-Forwarded-For`, so a client cannot pick its own address. The sign-in limit (`LOGIN_RATE_LIMIT_PER_MINUTE`, 10 by default) is shared the same way, so one script can stop every visitor signing in for the rest of the minute: limit sign-in per visitor at the proxy too, then raise it.

## 8. What this setup does not do

Read these before putting it on the internet:

- **The demo passwords are public.** Customers and staff sign in, and each customer reaches only their own conversations, orders and memories, but the demo accounts' passwords are listed on the sign-in page so that visitors can try it. Anything typed while signed in to a demo account can be read by the next visitor who uses it, so do not enter real personal details. The store's data is fake; reseed it if it gets messed up (step 5).
- **The staff demo account is public too.** Anyone who signs in with it can read every escalated conversation, post replies that appear in a customer's chat as the support team, and close tickets. Replies and closes share a per-address allowance of their own, sized by `MESSAGE_RATE_LIMIT_PER_MINUTE`, and a ticket takes at most 20 replies, but on a public demo treat the console as open to everyone.
- **Only this compose file turns the production rules on.** The images themselves default to development, which uses fixed, public development values for `SESSION_SECRET` and `STORE_SERVICE_TOKEN`. Run them through `docker-compose.prod.yml`, or with `ENVIRONMENT=production` and your own secrets; otherwise anyone can forge a sign-in cookie or call the store directly.
- **A session cannot be cut short.** Sign-in cookies are signed, not stored, so signing out clears the cookie in that browser but a copied cookie stays valid until its 8 hours run out. Changing `SESSION_SECRET` signs everyone out.
- **No lockout after failed sign-ins.** Sign-in is rate limited per address, which slows guessing from one machine but not from many.
- The rate limit and the spending guard are kept in the agent's memory and database on one machine. Do not run more than one agent container or worker.
- **Monitoring is the staff console's usage panel and the logs, with no alerting or backup.** The panel shows today's and the last 7 days' conversations, messages, model calls and errors, cost against the daily limit, refused requests and tickets; anyone with the public staff demo account can see it. Refusal counts reset when the agent restarts. Read the logs with `docker compose -f docker-compose.prod.yml logs agent web`: the agent writes one line per request ending in a JSON object (after the time, level and logger name) with the method, the route template, status, duration and client address; the web server writes one pure JSON line with the method, the path asked for (a page load is logged as `/`, not as `index.html`), status, duration and client address. Neither request log ever holds message text, cookies, tokens or query strings. nginx's error log is separate: a GET carrying a body over 1 KB is refused with 413 and logged there with its request line, query string included.

## Stopping and updating

```sh
docker compose -f docker-compose.prod.yml down          # stop, keep the data
git pull && docker compose -f docker-compose.prod.yml up -d --build   # update
```
