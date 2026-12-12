# Feature: local models through Ollama

Owners: `agent-builder` (agent/, docker-compose.yml, .env.example), `eval-builder` (evals/)

## What it does

The agent, the simulated customer and the judges can run on a local model served by Ollama instead of the OpenAI API, so the project can be built and measured at no cost. The code still uses the OpenAI Python SDK; only the base URL, the model names and one optional request setting change.

## Behaviour

- `OPENAI_BASE_URL`, when set and not empty, is the base URL of every model client (agent and evals). Unset or empty means the OpenAI API, exactly as before.
- `MODEL_REASONING_EFFORT`, when set and not empty, is sent as the request's reasoning effort on every model call (agent turns, the handoff summary, the simulator and the judges). Unset or empty sends no reasoning setting, so OpenAI calls are unchanged. A value that is not a single lower-case word is a configuration error at start-up. Local thinking models answer in about 2 s with `none` against 12 to 60 s with thinking on.
- The agent container gets its base URL from `AGENT_OPENAI_BASE_URL`, because inside Docker the Mac's Ollama is `host.docker.internal`, which the Mac itself does not resolve. Compose passes it as the container's `OPENAI_BASE_URL`, and passes `MODEL_REASONING_EFFORT` through. Both default to empty.
- `evals/prices.json` lists the local models at $0, so the cost gate prints $0 for a local run.
- `.env.ollama` (ignored by git, no secrets) holds the local settings; runs use `--env-file .env.ollama` for both `uv run` and `docker compose`. `.env` and its OpenAI key are untouched.
- Every model call is still logged with input tokens, output tokens, latency and model name.

## Acceptance criteria

- [ ] With `OPENAI_BASE_URL` set, the agent's and the evals' model clients send requests to that URL; unset or empty, they use the SDK's default
- [ ] With `MODEL_REASONING_EFFORT` set, every model request carries `reasoning.effort` with that value; unset or empty, no request carries a `reasoning` field
- [ ] An invalid `MODEL_REASONING_EFFORT` is refused at start-up with a clear error
- [ ] `docker-compose.yml` passes `AGENT_OPENAI_BASE_URL` (as `OPENAI_BASE_URL`) and `MODEL_REASONING_EFFORT` to the agent container, both defaulting to empty
- [ ] The cost estimate for a run on the local models is $0
- [ ] `.env.example` and `docs/walkthrough/00-local-models.md` document the local setup
- [ ] A smoke run and a full run on the local models complete within the error margin; the full run becomes the baseline only after the user approves it
- [ ] Tests, lint and type checks pass

## Out of scope

Choosing or tuning a local model for quality; running Ollama inside Docker; embeddings code (feature 06 uses `EMBEDDING_MODEL` through the same base URL).

## Metrics

A local model scores lower than the OpenAI models. The first local full run becomes the new baseline, so later features are compared like for like on the same local model.

## Open questions

None: the user specified the work directly.
