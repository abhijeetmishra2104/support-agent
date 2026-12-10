# Feature 08: CI, deployment and README

Owner: the main session, using `backend-builder` and `agent-builder` for changes inside their folders.

## What it does

Makes the project presentable and repeatable. After this feature, every push is checked automatically, the whole app runs anywhere Docker runs, and a recruiter landing on the repository understands in two minutes what was built and how well it works.

## Behaviour

### CI (`.github/workflows/`)

**`ci.yml`**, on every push and pull request:

- Python: ruff check, ruff format check, mypy, pytest (with a Postgres service container)
- Web: type check, lint, build
- No real model calls; the tests use the fake model

**`evals.yml`**, started by hand only:

- Runs the smoke subset against the real API using an `OPENAI_API_KEY` repository secret
- Fails if the comparison with the baseline fails
- Uploads the results as a build artifact
- It is manual because each run costs money

### Deployment

- A production `Dockerfile` for each of backend, agent and web
- `docker-compose.prod.yml` that runs the whole app with admin routes disabled by default
- `docs/deploy.md`: step-by-step instructions for running it on any single machine with Docker, the environment variables required, and how to seed the data
- A rate limit on the agent API's message route, configurable by environment variable, so a public demo cannot run up an unlimited bill
- A daily spending guard: when the day's recorded model cost passes `DAILY_COST_LIMIT_USD`, the agent replies that the demo is paused

Choosing a host and signing in is the user's step. Do not create accounts or deploy anywhere.

### README

In this order:

1. One paragraph: what it is
2. A screenshot or short recording of the chat with the trace open (the user supplies the recording; leave a marked placeholder)
3. **Results table** taken from `evals/baseline.json` and the latest full run: resolution rate, policy-violation rate for each category, escalation accuracy, memory recall and stale rate, cost and latency per conversation. Real numbers only. Include the number of cases and runs.
4. Before and after: the baseline from feature 04 against the final numbers, and what changed between them
5. An architecture diagram and a paragraph on each part
6. Design decisions, drawn from `docs/adr/`: why no agent framework, why policy is enforced in code, how memory handles contradictions, how evals check database state
7. Known limitations, stated plainly: no real authentication, a mock store, the simulated customer is a model, the judge's measured agreement with human labels
8. How to run it locally, and how to run the evals with their cost
9. What would come next

### Housekeeping

- `docs/walkthrough/00-overview.md`: how a single customer message travels through the whole system, file by file
- Every command in the project rules still works
- A licence file (MIT)
- `.env.example` lists every variable the app reads

## Acceptance criteria

- [ ] `ci.yml` passes on a clean checkout
- [ ] `evals.yml` can only be started by hand and reads the key from a secret
- [ ] `docker compose -f docker-compose.prod.yml up` runs the whole app from a clean machine with only a `.env` file
- [ ] In the production configuration the admin routes return 404
- [ ] Exceeding the rate limit returns 429; passing the daily cost limit returns the paused message
- [ ] Every number in the README matches a results file in the repository history or `evals/baseline.json`
- [ ] The README states every known limitation listed above
- [ ] No secret is present anywhere in the repository history
- [ ] A person following only the README can run the app and the smoke evals

## Out of scope

- Deploying to a specific host
- Monitoring, alerting and autoscaling
- A custom domain

## Metrics

None new. The README reports the final numbers.

## Open questions

None.
