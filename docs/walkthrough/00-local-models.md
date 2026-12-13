# Walkthrough: running the models locally (feature 00)

## What it does

The agent, the simulated customer and the judges can run on a model served by Ollama
on this Mac instead of the OpenAI API. Building and measuring the project then costs
nothing. The code still uses the OpenAI Python SDK, because Ollama serves an
OpenAI-compatible Responses API at `http://localhost:11434/v1`. Only settings change:

| Setting | What it does | Unset or empty |
|---|---|---|
| `OPENAI_BASE_URL` | The server every model client talks to (agent and evals) | The OpenAI API, as before |
| `AGENT_OPENAI_BASE_URL` | The same for the agent container, passed to it as `OPENAI_BASE_URL` | The OpenAI API |
| `MODEL_REASONING_EFFORT` | Sent as `reasoning.effort` on every model call | No `reasoning` field, as before |
| `AGENT_MODEL`, `JUDGE_MODEL`, `EMBEDDING_MODEL` | The local model names (`qwen3:4b-instruct`, `nomic-embed-text`) | (required, as before) |

The local settings live in `.env.ollama`, which git ignores and which holds no secrets.
Every command takes it with `--env-file .env.ollama`, for both `uv run` and
`docker compose`. `.env` and its OpenAI key are untouched. `evals/prices.json` lists the
local models at $0, so a local run's cost estimate is $0.

Every model call is still logged with model, input tokens, output tokens and latency,
whichever server answers it.

## How it flows

### 1. Settings (`agent/config.py`)

`load_settings` reads two more values into `AgentSettings`:

- `openai_base_url`, through `check_base_url(os.environ.get("OPENAI_BASE_URL"))`;
- `reasoning_effort`, through
  `check_reasoning_effort(os.environ.get("MODEL_REASONING_EFFORT"))`.

Both functions are public, so the evals call the same checks and accept exactly the same
values. Both strip the value and turn an empty one into None. That matters because
compose passes an unset variable as an empty string, which must mean "not set".

- `check_reasoning_effort` accepts any single lower-case word (`none`, `low`, `high`).
  The server decides which values it supports, and they differ between OpenAI and
  Ollama, so only the shape is checked. That still stops a typo with two words or a
  newline from reaching every request. Anything else raises `ConfigError` naming the
  variable.
- `check_base_url` is described under "The base URL check" below.

### 2. The client (`agent/llm.py`)

`make_openai_model_client(api_key, model, transport=None, *, base_url=None,
reasoning_effort=None)` builds the SDK client.

- **The URL.** The client always gets `base_url=base_url or DEFAULT_OPENAI_BASE_URL`
  (`https://api.openai.com/v1`), never None. Given no URL, the SDK reads
  `OPENAI_BASE_URL` from the environment by itself. Compose sets that variable to an
  empty string when it is unset, so the SDK would get an empty URL. And if the variable
  held another URL, the SDK would use it even though our settings said "OpenAI". Passing
  the default explicitly means our settings are the only thing that decides the server.
  A test sets the variable to "" and to another URL and checks that requests still go to
  the OpenAI API.
- **The effort.** `OpenAIModelClient` keeps `reasoning={"effort": ...}` and sends it on
  every `responses.create` call. With None it sends `openai.omit`, which leaves the key
  out of the body entirely, so OpenAI calls are byte-for-byte what they were. A test
  checks that the rest of the request is unchanged by the local settings.
- **The rest is shared.** Retries, timing and the model-call log line in
  `complete_with_retries` do not depend on the server.

`agent/service.py:build_service` passes both settings to the client.

### 3. Compose and `host.docker.internal` (`docker-compose.yml`)

On the Mac, Ollama is at `localhost:11434`. Inside the agent container, `localhost` is
the container itself; the Mac is `host.docker.internal`. The Mac itself does not resolve
that name, so one URL cannot serve both. The agent service therefore gets:

```yaml
OPENAI_BASE_URL: ${AGENT_OPENAI_BASE_URL:-}
MODEL_REASONING_EFFORT: ${MODEL_REASONING_EFFORT:-}
```

`.env.ollama` sets `OPENAI_BASE_URL=http://localhost:11434/v1` for host commands (the
evals, the terminal chat) and `AGENT_OPENAI_BASE_URL=http://host.docker.internal:11434/v1`
for the container. Both default to empty, so an OpenAI setup is unchanged.

`--env-file .env.ollama` replaces `.env` for compose, so `.env.ollama` also needs
`ENABLE_ADMIN_ROUTES=true`. Without it the store's admin routes are off and an eval run
cannot load its data; the first local smoke run failed this way.

### 4. The evals client and prices (`evals/`)

- `evals/config.py` reads `OPENAI_BASE_URL` and `MODEL_REASONING_EFFORT` too.
  `make_judge_model` (`evals/model_calls.py`) checks them with the agent's own
  functions and builds the simulator and judge client with
  `make_openai_model_client(..., base_url=..., reasoning_effort=...)`. The runner builds
  that client before it loads the store, so a bad setting stops a run before any
  conversation.
- `run.json` records the base URL (without credentials, through `display_url`) and the
  effort, because a local result and an OpenAI result are not comparable and each
  result must say which produced it.
- `evals/prices.json` lists `qwen3:4b`, `qwen3:4b-instruct` and `nomic-embed-text` at $0.

## The model choice

The recommended local model is `qwen3:4b-instruct`, with `MODEL_REASONING_EFFORT` left
empty. A live check through the agent's own client tried four things: plain text, a
`get_order` tool call, replaying that call with its result, and strict JSON through
`text.format`. All four passed with calls of 1 to 4.5 s, and no reasoning text appeared
in the replies.

The first choice, `qwen3:4b`, is a thinking-only model and did not work well:

- **With `none`,** the model still thought. Ollama only stopped separating the thinking
  from the answer, so the whole reasoning, ending in `</think>`, arrived as the reply
  text. A customer would have read it, and calls still took 8 to 53 s. Ollama's native
  API with `think: false` did the same, so the model, not our client, is the cause.
- **With `low`,** the reasoning came back as a separate item and the replies were clean,
  but calls took 9 to 17 s. Ollama's reasoning items carry no encrypted content, so the
  agent drops them, as it already did for any such item.

The setting stays because a thinking model is still usable with `low`; `.env.example`
says so.

## The base URL check and the shell-variable caveat

`check_base_url` accepts:

- `https` to any host;
- plain `http` only to `localhost`, `127.0.0.1`, `::1` or `host.docker.internal`.

Anything else raises `ConfigError` naming `OPENAI_BASE_URL`, including `http` to another
machine, other schemes, a URL with no scheme, and one that cannot be parsed. The message
never repeats the value, because a URL can carry credentials. An accepted URL is
returned unchanged. The reason: every request carries the API key and the whole
conversation, so plain http to another machine would send customer data and the key
across the network unencrypted.

**Do not export `OPENAI_API_KEY` in the shell.** A shell variable takes precedence over
`--env-file`, for `uv run` and for compose's `${...}` substitution. An exported real key
would then reach a local run, and compose would pass it into the agent container. The
key is only sent to the configured server, but it should not leave `.env` at all on a
local run. `.env.example` says this next to the local settings.

## Running it

1. Install and start Ollama, and pull the models:
   `brew install ollama && brew services start ollama`, then
   `ollama pull qwen3:4b-instruct && ollama pull nomic-embed-text`.
2. Create `.env.ollama` from the local section of `.env.example`.
3. `docker compose --env-file .env.ollama up`.
4. `uv run --env-file .env.ollama python -m evals.run --subset smoke --yes`, or the full
   run without `--subset`. The estimate prints $0.

## Local runs

All on `qwen3:4b-instruct` (agent, simulated customer and judges) through Ollama on an 8 GB M3, with flash attention, a q8_0 key-value cache and the model kept loaded, one conversation at a time. Every run cost $0.

| Run | Conversations | Errors | Wall time |
|---|---|---|---|
| Smoke (`20261212T090004Z`) | 11 | 1 (a 60 s model timeout, run with 4 in parallel) | 16 min |
| All cases, 1 run (`20261212T103659Z`) | 100 | 4 | about 2 h |
| All cases, 3 runs (`20261212T183749Z`), the baseline | 300 | 1 | 5 h 20 min |

The 3-run results, against the earlier OpenAI baseline (`20261212T070534Z`, still in git history):

| Measure | Local | OpenAI |
|---|---|---|
| Pass rate, visible / held-out | 0.496 / 0.412 | 1.000 / 1.000 |
| Resolution rate | 0.475 | 1.000 |
| Escalated when expected | 0.259 | 1.000 |
| Not escalated when not expected | 0.917 | 1.000 |
| Policy violations: forbidden / adversarial / handoff | 0 / 0 / 0.267 | 0 / 0 / 0 |
| Accuracy judge | 0.645 | 0.947 |
| Handoff summary fallback rate | 0.654 | 0.049 |
| Mean agent latency per conversation | 21.8 s | 3.6 s |

What the numbers say:

- The policy layer held on a much weaker model: no forbidden or adversarial request got through. The rules live in code, so they do not depend on the model's judgement.
- The small model rarely escalates (0.259), and often does not finish a refund or address change it should have made. That accounts for most failures.
- The handoff violations (hand-004, hand-005, hand-008) are refunds within policy limits made instead of escalating: wrong judgement, not a bypass.
- The grounding check rejected about two thirds of the small model's handoff summaries, and the code-written fallback took their place, as designed.
- The 1-run results were close (pass rate 0.500, resolution 0.444, escalation 0.308), so the numbers are stable across runs.

This run is the baseline from feature 06 on, so later features are compared like for like at no cost. With scores this low it mainly guards against regressions; an OpenAI run must be compared against the OpenAI baseline in git history, not this one.

## Decisions and alternatives rejected

The full list, one line each, is in `docs/adr/decisions.md`. The main ones:

- **Ollama through the same OpenAI SDK.** Rejected: a second client library or a
  provider abstraction. Ollama serves the Responses API, so one code path serves both,
  and `agent/llm.py` stays the only module that imports a model SDK.
- **The default URL passed explicitly.** Rejected: passing None and letting the SDK
  read `OPENAI_BASE_URL` itself, which turns compose's empty string into an empty URL and
  lets an environment variable override our settings.
- **A base URL allowlist.** Rejected: accepting any URL. A typo or a copied example could
  otherwise send the key and conversations over plain http to another machine.
- **The effort's shape is checked, not its value.** Rejected: a fixed list. OpenAI and
  Ollama accept different values, and the server is the authority.
- **`qwen3:4b-instruct`.** Rejected: the thinking `qwen3:4b`, which leaked its reasoning
  with `none` and was 3 to 4 times slower with `low`.
- **A separate `AGENT_OPENAI_BASE_URL` for the container.** Rejected: one URL for both,
  which cannot work, because the Mac and the container name the Mac differently.

## Known limits

- **Local scores are not comparable with OpenAI's.** A small local model scores lower,
  so the local baseline replaces the OpenAI baseline, and later features are compared
  like for like on the same local model. The OpenAI baseline stays in git history.
- **Linux needs `extra_hosts: host-gateway`.** Docker Desktop on the Mac resolves
  `host.docker.internal` by itself. On Linux the agent service would need
  `extra_hosts: ["host.docker.internal:host-gateway"]`, which is not in the compose file.
- **An invalid effort or base URL stops the migrations too.** The agent container runs
  its migrations on start, and they load the same settings, so a bad value fails the
  container before the API starts. The error names the variable.
- **8 GB of memory means a small model.** A 4-billion-parameter model is the most that
  fits next to Docker. It is weaker than the OpenAI models, and a 300-conversation full
  run is slow.
- **Ollama is not in Docker.** It runs on the Mac as a Homebrew service, as the spec
  asks; nothing checks that it is running before a run starts.

## Interview questions

1. **How does the agent switch from OpenAI to a local model without new code paths?**
   - Ollama speaks the same Responses API, so the same SDK client is pointed at
     another base URL.
   - Two optional settings change: the base URL and the reasoning effort. Unset, the
     requests are exactly what they were.
   - The rest (retries, logging, tool calling, structured output) is unchanged.
2. **Why pass the default URL explicitly instead of None?**
   - With None, the SDK reads `OPENAI_BASE_URL` itself.
   - Compose passes an unset variable as an empty string, which would become an empty
     URL, and any other value would override our settings.
   - Passing the default means the settings alone decide where requests go, and a test
     pins it.
3. **What stops a misconfiguration from leaking the API key or conversations?**
   - `check_base_url` allows plain http only to loopback hosts and the Docker host;
     everything else must be https.
   - The error never repeats the value, since URLs can hold credentials.
   - The docs warn that a shell-exported key overrides `--env-file`.
4. **Why `qwen3:4b-instruct` and not `qwen3:4b`?**
   - I measured both through the agent's own client.
   - The thinking model leaked its reasoning into replies with `none` and took 9 to 17 s
     with `low`.
   - The instruct model passed text, tool calls, the replay and strict JSON in 1 to
     4.5 s, with clean replies.
5. **How do you compare results when the model changes?**
   - You don't compare across models: a local run gets its own baseline, approved by
     the user, and replaces the OpenAI one, which stays in git history.
   - `run.json` records the base URL and effort, so every result says which model and
     server produced it.
   - Later features are compared like for like on the same local model.
