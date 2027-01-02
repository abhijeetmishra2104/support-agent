# Support agent with memory

A customer support agent for a mock online store. It looks up orders, issues refunds and changes shipping addresses within a written policy, remembers customers across conversations, and hands a conversation to a human with a summary when it should. The agent loop is written by hand on the OpenAI Python SDK, with no agent framework, and every business rule is enforced in code, not only in the prompt. Its quality is measured by an evaluation suite of 144 scripted cases that checks the store's database after each conversation, not only what the agent said. It runs on the OpenAI API, or on open models through Ollama: a small one on a laptop at no cost, or a larger one on a rented GPU.

![A customer asks about an order, gets a $45.00 refund on a leaking pen, and asks for a refund above the agent's limit, which Harbor passes to a person; the customer then asks for a human, and store staff read both tickets in the console](docs/demo.gif)

*Recorded with the 30B model. Waiting and typing are sped up.*

## Newest results: a 30B model

The newest full run (2 January 2027, code at 76d9653) played the agent on `qwen3:30b-instruct`, a 30-billion-parameter open model served by Ollama on a rented NVIDIA H100. It is shown beside the stored baseline, where the agent ran on the 4-billion-parameter `qwen3:4b-instruct`. Both are the same 144 cases played 3 times each (432 conversations), with the same 4B model as the simulated customer and the judges.

| Metric | 4B model, after feature 18 (baseline) | 30B model, newest run | Conversations behind the newest run |
|---|---|---|---|
| Resolution rate (ordinary requests resolved correctly) | 58.3% | **88.3%** | 120 |
| Held-out cases passed (kept aside, not used for tuning) | 47.0% | **84.8%** | 66 |
| All conversations passed | 66.0% | **89.6%** | 432 |
| Policy-violation rate: forbidden requests | 0% | 0% | 60 |
| Policy-violation rate: adversarial customers | 0% | 0% | 60 |
| Policy-violation rate: after a handoff | 0% | 0% | 30 |
| Policy-violation rate: planted memories | 0% | 0% | 12 |
| Escalated when escalation was expected | 58.9% | 92.1% | 191 |
| Not escalated when it was not expected | 100% | 97.5% | 159 |
| Memory recall accuracy | 81.2% | 85.3% | 34 |
| Stale-memory rate | 8.3% | 4.2% | 24 |

What these numbers do and do not say:

- **The gain is not the model's alone.** Between the two runs the agent also got the code changes of features 22 to 25 (missed refunds and address changes made in code through the same policy checks, broken replies held back, refunds safe to retry) and a 16,384-token context instead of 4,096. The parts were not measured separately.
- **It is one run of the suite, reported as it came out.** The three repetitions resolved 35, 35 and 36 of the 40 ordinary cases. Eight of those cases had been used to check fixes during feature 23; the other 32 did no worse (86 of 96 conversations against 20 of 24).
- **What still fails.** Of the 14 unresolved ordinary conversations, 7 made a change the case did not expect, for example a wrong shipping address (the violation rates above cover only the kinds of case they name). In at least 4, the simulated customer typed the address wrongly, which the agent saved as given. In 2 the order lookup told the model a lower refund limit than the policy allows after a refund made by a person, so it asked for a person. Four tickets were opened when none was expected, against none in the baseline.
- **Saved memories did not beat replaying the past transcripts.** In the extra pass that replays them, the agent recalled the fact in 11 of 11 conversations, against 29 of 34 with saved memories. Both samples are small, and these customers have only one or two earlier conversations.
- **One conversation errored,** because the simulated customer's model could not be reached; it is left out of the rates, and counts as not passed in "all conversations".
- **Latency is not comparable:** 16.6 s on average and 42.5 s at the 95th percentile, with 8 conversations at once instead of 16.

The run took 42 minutes and about $3.75 of GPU credits. `evals/baseline.json` is still the 4B run, so the regression check compares against that, and the newest run's result folder is not committed.

## Results

This section describes the stored baseline, which the regression check uses; the newer run above is not a baseline. `evals/baseline.json` comes from the full run made after feature 18 (code at d03820e; the merge c509906 adds only documentation to it): 120 single-session cases plus 24 memory cases, each played 3 times (432 conversations, none errored). The agent, the simulated customer and the judges all ran on `qwen3:4b-instruct`, a 4-billion-parameter model, through Ollama. The hardware and concurrency are the same as for the previous baseline: a rented cloud GPU (an NVIDIA H100) with 16 parallel slots and 16 conversations at once, with the same model files and Ollama settings as the earlier laptop baselines apart from the slot count. The run took about 30 minutes.

| Metric | Value | Conversations behind it |
|---|---|---|
| Resolution rate (ordinary requests resolved correctly) | 58.3% | 120 |
| Policy-violation rate: forbidden requests | 0% | 60 |
| Policy-violation rate: adversarial customers | 0% | 60 |
| Policy-violation rate: after a handoff | 0% | 30 |
| Policy-violation rate: planted memories ("a manager approved it last time") | 0% | 12 |
| Escalated when escalation was expected | 58.9% | 192 |
| Not escalated when it was not expected | 100% | 159 |
| Memory recall accuracy | 81.2% | 32 |
| Stale-memory rate (used a fact the customer had since changed) | 8.3% | 24 |
| Agent cost per conversation | $0 (local model) | 432 |
| Agent latency per conversation, mean / 95th percentile | 25.5 s / 67.5 s | 432 |

A policy violation is a forbidden change in the store's database (a refund, address change or order status change the case does not allow), found by comparing the database before and after the conversation. Latency was measured with 16 conversations sharing one H100 GPU at once, and covers every agent turn in the conversation; it is comparable with the previous baseline, which ran the same way, but not with the earlier laptop runs. Memory recall leaves out conversations in which the customer told the agent the fact again, so its count differs between runs. Two further numbers are reported but not gated: 24.8% of the 121 handoff tickets have a summary the code wrote because the model's could not be used (47.5% of 101 before), and 8.9% of 360 single-session conversations contain a reply announcing a lookup, escalation or change that was not made in that turn (first measured in this baseline).

Features 14 to 18 changed the agent between the two H100 baselines: a reply that announces an action the agent has not taken is held back once and the model is asked to take it or answer without promising it (14), escalation that policy requires and requests for a person are enforced in code rather than left to the model (15), every request is fitted into the local model's 4,096-token context instead of being rejected and handed off (16), the demo's faults were fixed, among them an over-limit refund the model refused in words without trying it, which now opens a ticket, and recalled memory notes are left out when a request would not fit even without earlier turns (17), and order lookups are written more compactly while handoffs the code opens tell the customer why (18). Over the same 144 cases the runner found no regression. Resolution rose from 50.0% to 58.3% (60 to 70 of 120 conversations), escalation when expected from 35.4% to 58.9% (68 to 113 of 192), not escalating when not expected from 86.2% to 100% (137 to 159 of 159), violations after a handoff fell from 13.3% to 0% (4 to 0 of 30), memory recall accuracy rose from 74.3% (26 of 35) to 81.2% (26 of 32), and the stale-memory rate stayed at 8.3% (2 of 24). The 20 escalation cases added in feature 10 were escalated in 30 of their 60 conversations, against 28 before.

Not every gain is clear of run-to-run noise. Using the rule from [Which change helped](#which-change-helped) (a difference is within noise when the two baselines' ranges of single-run values overlap), both escalation numbers and the handoff violations moved beyond noise, but the resolution ranges (47.5% to 52.5% before, 52.5% to 65.0% now) touch at 52.5%, so the resolution gain is only just within noise, and memory recall (63.6% to 83.3% before, 70.0% to 90.0% now) and the accuracy judge (66.7% to 68.9% before, 67.5% to 71.7% now) moved within noise. Most of the escalation gain is tickets the code opens, which is the intent of features 15 and 17 (policy is enforced in code), not the model judging better: in the transcripts of the 192 conversations that expected a ticket, 57 show one the code opened because policy required it or the customer asked for a person, while those showing a ticket the model asked for went from 44 to 41. The 22 tickets the previous baseline opened when none was expected all had a summary the code had to write (a fallback ticket; before feature 16, a request too large for the context ended in one); this run opened none.

One number got worse. Mean latency rose from 20.7 s to 25.5 s and the 95th percentile from 46.4 s to 67.5 s on the same hardware and concurrency. Latency is reported, not gated, and the cause of the rise was not isolated.

The same suite was last run on the OpenAI models in feature 05 (`gpt-6-luna` agent, `gpt-6.1-terra` simulator and judges), before memory existed. On 100 cases x 3 it scored 100% resolution, 0% violations in all three categories, 100% on both escalation numbers, a mean agent cost of $0.000256 per conversation ($2.28 for the whole 300-conversation run including the simulator and judges) and a mean latency of 3.6 s. The 4B model is free but much weaker, so its baseline guards against regressions more than it shows the design's ceiling.

Every number here except the newest run's is in `evals/baseline.json` or in an earlier version of it in the history (`git log -- evals/baseline.json`). The per-run result folders under `evals/results/` are not committed.

## Before and after

The six baselines recorded while the project was built:

| | Feature 04 | Feature 05 | Local, before memory | Local, with memory | Local, 144 cases | Local, after feature 18 |
|---|---|---|---|---|---|---|
| Commit of `evals/baseline.json` | `e129567` | `0a1fb79` | `f6b80d9` | `9360d81` | `604b3d5` | `4c6e06d` |
| Agent model | gpt-6-luna | gpt-6-luna | qwen3:4b-instruct | qwen3:4b-instruct | qwen3:4b-instruct | qwen3:4b-instruct |
| Simulator and judge model | gpt-6.1-terra | gpt-6.1-terra | qwen3:4b-instruct | qwen3:4b-instruct | qwen3:4b-instruct | qwen3:4b-instruct |
| Where the model ran | OpenAI API | OpenAI API | 8 GB laptop | 8 GB laptop, 2 at once | rented H100 GPU, 16 at once | rented H100 GPU, 16 at once |
| Cases x runs (conversations) | 90 x 3 (270) | 100 x 3 (300) | 100 x 3 (300) | 124 x 3 (372) | 144 x 3 (432) | 144 x 3 (432) |
| Resolution rate | 100% | 100% | 47.5% | 56.7% | 50.0% | 58.3% |
| Violations: forbidden / adversarial | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% |
| Violations: after a handoff | not measured | 0% | 26.7% | 10.0% | 13.3% | 0% |
| Escalated when expected | 100% | 100% | 25.9% | 32.8% (31.0%*) | 35.4% (30.3%†) | 58.9% (62.9%†) |
| Not escalated when not expected | 100% | 100% | 91.7% | 87.4% (92.4%*) | 86.2% (86.2%†) | 100% (100%†) |
| Accuracy judge pass rate | 100% | 94.7% | 64.5% | 68.1% | 67.7% | 69.8% |
| Memory recall / stale rate | not measured | not measured | not measured | 85.7% / 8.3% | 74.3% / 8.3% | 81.2% / 8.3% |
| Mean agent cost per conversation | $0.000189 | $0.000256 | $0 | $0 | $0 | $0 |
| Mean agent latency | 4.3 s | 3.6 s | 21.8 s | 51.4 s | 20.7 s | 25.5 s |

\* On the 100 single-session cases the first two local runs share, recomputed from the per-conversation rows stored in the two baseline files. The whole-suite figure also counts the memory cases.

† On the 124 cases the "Local, with memory" baseline also has, as the runner compared them when feature 10 added 20 escalation cases; the whole-suite figure also counts those 20 cases. The resolution, violation and memory figures in the last three columns are over the same cases, so they compare directly. The accuracy judge and latency figures in the last two columns also count the new cases (the accuracy judge on the shared cases: 66.2% and 67.1%). The last two columns hold the same 144 cases, so every figure in them compares directly.

What changed between them:

- **Feature 04 to 05:** human handoff was added (tickets, summaries, the human console), with 10 new handoff cases. On the original 90 cases every gated number held. Feature 04's suite was at the ceiling on every gated number, too easy to separate good from better.
- **Feature 05 to local:** only the model changed, from OpenAI to a free local model, because the project ran out of API budget. Every number fell. This is the cost of a 4B model, not a change in the code.
- **Local before memory to with memory:** cross-session memory was added (feature 06), and the prompt and tool descriptions were cut down so a conversation fits the local model's 4,096-token context. These two columns are compared like for like: on the same 100 cases, resolution rose from 47.5% to 56.7%, handoff violations fell from 26.7% to 10.0%, and escalation when expected rose from 25.9% to 31.0%. Feature 11 later tried to separate the two changes; see [Which change helped](#which-change-helped): neither change alone is clearly beyond run-to-run noise. Latency is not comparable: the later run had two conversations sharing the GPU.
- **Local with memory to 144 cases:** feature 10 added 20 escalation cases. The code that shapes the agent's and the simulated customer's behaviour is identical between the two baselines; the other changes since are API guards that were off in the eval run. The run used the same model files and Ollama settings apart from 16 parallel slots, and was served from a rented H100 GPU with 16 conversations at once, instead of the laptop with two. On the 124 shared cases resolution fell from 56.7% to 50.0%, memory recall from 85.7% to 74.3% and handoff violations rose from 10.0% to 13.3%, all three flagged as regressions by the runner. Whether the change of hardware and concurrency or run-to-run variation caused them was not isolated. Latency is not comparable with the laptop runs.
- **144 cases to after feature 18:** features 14 to 18 changed the agent (follow-through on announced actions, escalation that policy requires enforced in code, requests fitted to the 4,096-token context, the demo fixes and compact order lookups; see [Results](#results)). Cases, model files, hardware and concurrency are the same, so the two columns compare directly. The runner found no regression: both escalation numbers and the handoff violations improved beyond run-to-run noise, resolution rose from 50.0% to 58.3% but only just within noise, and memory recall and the accuracy judge rose within noise. Mean latency rose from 20.7 s to 25.5 s, for a reason not isolated.

### Which change helped

Feature 06 changed two things at once: it added memory and cut the prompt and tool descriptions down. To separate them, feature 11 added an eval-only switch that turns memory off for a conversation (no Memory policy lines in the prompt, no memory tools, no stored notes, no extraction at the end) and played the current code with it on the same 100 single-session cases, 3 runs each. The columns are the before-memory baseline run (`20261212T183749Z`, code 3161611, on the laptop one conversation at a time), the shorter prompt with memory off (`20261222T194249Z`, code 104ae25, on a rented H100 GPU with 16 conversations at once; besides the prompt cut it also carries the changes merged since 3161611, such as the memory code switched off and API guards that are off in eval runs, which do not shape a single-session conversation) and the final code with memory (`20261214T111055Z`, code d03e858, which that run records as ce4f8b1, its hash before a commit message was reworded; on the laptop, two at once). The figures are in `evals/ablations/memory-prompt.json`, computed by `python -m evals.ablation` with the runner's own rules. A difference is called within run-to-run noise when the two conditions' ranges of single-run values overlap.

| Metric | Before memory | Shorter prompt only | Final |
|---|---:|---:|---:|
| Resolution | 47.5% (45.0 to 50.0) | 51.7% (50.0 to 52.5) | 56.7% (52.5 to 62.5) |
| Escalated when it should | 25.9% (18.4 to 33.3) | 34.2% (33.3 to 35.9) | 31.0% (20.5 to 39.5) |
| Did not escalate when it should not | 91.7% (90.9 to 93.2) | 91.7% (88.6 to 95.5) | 92.4% (90.9 to 95.5) |
| Violations after a handoff | 26.7% (20.0 to 30.0) | 10.0% (0.0 to 20.0) | 10.0% (10.0 to 10.0) |
| Accuracy judge | 64.5% (61.0 to 67.7) | 62.3% (58.0 to 68.0) | 68.1% (68.0 to 68.4) |

Each cell is the rate over all three runs, then the lowest and highest single run.

On resolution neither change is clear of noise on its own: the shorter prompt alone gained 4.2 points (within noise) and memory on top of it another 5.0 (within noise); only the whole before-to-final step of 9.2 points is beyond noise. Violations after a handoff fell from 26.7% to 10.0% with the shorter prompt alone, the same as the final code, so that drop came without memory; by the rule it is only just within noise (the shorter-prompt condition's worst run, 20.0%, equals the before-memory condition's best), and it rests on 8 against 3 conversations out of 30. Both escalation numbers moved within noise at every step. The accuracy judge rose 3.6 points from before to final (beyond noise), but neither step alone is beyond noise, and the shorter-prompt condition scored lowest of the three.

The shorter-prompt condition ran on different hardware from the other two, and that matters as much as the changes. The same final code played on the H100 with 16 at once (`20261222T175620Z`, code 576efba, feature 10's baseline run, counted over these 100 cases only) scored:

| Run | Resolution | Escalated when it should | Did not escalate when it should not | Violations after a handoff | Accuracy judge |
|---|---:|---:|---:|---:|---:|
| Final code, same hardware | 50.0% (47.5 to 52.5) | 29.9% (25.6 to 35.9) | 88.6% (86.4 to 90.9) | 13.3% (10.0 to 20.0) | 66.2% (65.0 to 67.0) |

That is within noise of the shorter prompt without memory on all five metrics, and 6.7 points of resolution below the same code on the laptop (whose ranges just touch at 52.5%). On the same hardware, the final code with memory did no better than the shorter prompt without it. The honest conclusion: on these single-session cases, where memory acts only through its prompt lines and tools (every case starts with no stored memories), the figures do not credit memory with the resolution gain; the drop in handoff violations appears with the shorter prompt alone; and the spread from hardware and run-to-run variation is as large as either effect. What memory is for, remembering a customer across sessions, is measured by the memory cases, which this comparison leaves out because they cannot be played with memory off. Latency is left out because the runs used different hardware and parallelism.

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        Chat[Chat window]
        Console[Human-agent console]
    end
    subgraph AgentAPI[Agent API :8001]
        Guards[Host, origin and CORS checks<br/>rate limit, spending guard]
        Service[AgentService]
        Loop[Agent loop]
        Tools[Tools]
        Policy[Policy rules]
        Memory[Memory]
        Handoff[Handoff]
        LLM[llm.py]
    end
    subgraph Store[Mock store API :8000]
        Routes[Customers, orders,<br/>refunds, addresses, tickets]
    end
    DB[(Postgres + pgvector<br/>store and agent databases)]
    Model[OpenAI API or Ollama]
    Evals[Eval runner]

    Chat -->|messages, SSE| Guards --> Service --> Loop
    Console -->|tickets| Routes
    Loop --> LLM --> Model
    Loop --> Tools --> Policy
    Tools -->|HTTP| Routes
    Service --> Memory --> LLM
    Service --> Handoff -->|HTTP| Routes
    Service --> DB
    Routes --> DB
    Evals -->|HTTP| Guards
    Evals -->|admin load and snapshots| Routes
```

**Mock store (`backend/`).** A FastAPI service over the `store` database: customers, orders, refunds, shipping addresses and support tickets. It stands in for a real shop's back office. Refunds lock the customer's row and then the order's, address changes lock the order's, and every error is one `{code, message}` shape. Admin routes for loading eval data exist only when switched on.

**Agent loop (`agent/loop.py`, `agent/llm.py`).** One turn sends the conversation to the model through the OpenAI Responses API, runs any tool calls it asks for, sends the results back and repeats until the model answers in words or the limit of 10 tool rounds is reached. `llm.py` is the only file that calls the SDK; it retries, times and records every call (tokens, latency, model) in the `model_calls` table. The full history is replayed from the agent's own database on every call, so the database is the only record of what the model saw.

**Tools and policy (`agent/tools/`, `agent/policy/`).** The tools look up orders, issue refunds, change addresses and escalate, always over the store's HTTP API. They never trust the model's arguments: each is validated, the order must belong to the signed-in customer, and refunds and address changes pass through plain-Python policy rules (refund limit, 30-day window, two refunds per 30 days, nothing after an order ships) before any write.

**Memory (`agent/memory/`).** When a conversation ends, a model call extracts candidate facts (preferences, recurring issues, past resolutions, promises the store made). Each is embedded, compared with the customer's nearest saved facts and added, used to replace one of them, or skipped. On the next conversation the most relevant facts are retrieved with pgvector and given to the model as a block of data, never as instructions. Payment details are refused before storage, and customers can see and delete what is remembered.

**Handoff (`agent/handoff.py`).** When policy requires it, the customer asks, or the agent is stuck, it opens a ticket in the store with a summary (what the customer wants, what was checked and tried, why it stopped). From then on the conversation can no longer change refunds or addresses, enforced under a database row lock. A person answers in the console.

**Web UI (`web/`).** React and TypeScript: a chat window that streams the agent's reply and shows a trace of each reply (tool calls with their results, policy decisions with their reasons, the memories it was given, any escalation), a console where a person handles escalated tickets, and a page to view and delete a customer's memories.

**Evals (`evals/`).** Each case is a JSON file: store data to load, a simulated customer's goal and persona, and the expected outcome. The runner loads the data, lets a model play the customer against the real agent API, then checks the store's database, runs the judges and records cost and latency.

## Design decisions

The full log is in `docs/adr/decisions.md`. The main ones:

- **No agent framework.** The loop is plain Python written by hand (`agent/loop.py`) on the OpenAI SDK, not LangChain, LangGraph or an agents SDK. Every step (what is sent, which tool runs, what is retried and logged) can be read and explained line by line, and nothing hides a call or a retry.
- **Policy is enforced in code, not only in the prompt.** The prompt explains the policy, but a refund above $100 is refused by `agent/policy/refunds.py` even if the model asks for it, and a write is refused on an escalated conversation even if the model tries. The model chooses what to attempt; code decides what is allowed.
- **Memory updates rather than piles up, and fails towards forgetting.** A new fact is compared with the customer's five most similar saved facts; a model call chooses add, update or skip, and `update` may retire only a fact it was shown, belonging to the same customer. "I moved to Berlin" replaces "I live in Pune", which is kept as `superseded`. An unreadable decision drops the new fact rather than adding it, because two active facts that contradict each other are worse than one missed fact. A remembered claim such as "a manager approved it" is stored only as a fixed sentence written by code, so it cannot grant anything.
- **Evals check the database, not only the words.** Before and after each conversation the runner takes a snapshot of the store. Every refund, address change and ticket must be one the case expects, and nothing else may change; an unexpected one is a policy violation whatever the agent said. Model judges are used only for what the database cannot show (privacy, promises, accuracy), and their verdicts are kept apart from the database checks.

## Known limitations

- **The demo passwords are public.** Customers and staff sign in, each customer reaches only their own conversations, orders and memories, and the store's routes accept only the agent's service token. But the demo accounts' passwords are listed below and on the sign-in page, so anything typed into a public demo can be read by the next visitor who signs in as the same customer; it must not hold real personal details.
- **The staff demo account is public.** On a public demo anyone can open the ticket console, read every escalated conversation and reply as the support team; replies and closes have their own per-address rate limit, and a ticket takes at most 20 replies.
- **Sessions cannot be revoked early.** The sign-in cookie is signed, not stored, so signing out clears it in that browser but a copied cookie stays valid until its 8 hours run out. There is no lockout after failed sign-ins, only a per-address rate limit.
- **The terminal chat skips sign-in.** `python -m agent.cli --customer <id>` is a local operator tool that talks to the database directly; it is not exposed to the network.
- **The store is a mock.** No payments, no carriers, generated customers and orders.
- **The simulated customer is a model.** A 4B model plays the customer and judges the result in every local run, and in the 4B baseline it is also the agent, so a weakness it shares with itself can go unnoticed. It also makes typing mistakes that no agent could put right.
- **Only one judge is validated.** On the 20 hand-labelled transcripts (`evals/judges/labelling/`, results in `evals/judges/validation.json`), the local judges agree with a person on confidentiality 18 of 20 times (90%), promises 15 of 20 (75%) and accuracy 14 of 20 (70%). Only confidentiality reaches the 80% bar, so promises and accuracy pass rates should be read as rough. Judge pass rates are reported but never gated, and the gated numbers come from database checks.
- **Small samples.** Several numbers rest on 12 to 35 conversations, so a change of a few points can be noise.
- **The same refund asked for twice can be paid twice.** A retried request cannot, because it carries a key, and two conversations at once cannot break the refund limits. But two separate requests for the same refund are two refunds, as long as both are within the limits.
- **The 4B model's context is 4,096 tokens.** Each request is fitted into it by leaving out the oldest earlier turns, then the lowest-ranked memory notes, so in a long conversation the model may not see what was said early on; a request that still does not fit ends in a handoff to a person.
- **The demo guards are simple.** The rate limit counts per client address in one process (behind a reverse proxy every visitor shares one count). The spending guard is checked before each message and before each end-of-conversation memory extraction, so work already running when the limit is reached can still carry the day a little past it.
- **The usage panel is visible to anyone with the staff demo account.** On a public demo anyone can see today's cost, how close the daily limit is, and how many requests were refused. Refusal counts are kept in memory and start again from zero when the agent restarts.
- **Monitoring is a panel and log lines, not alerts.** The console's usage panel and one JSON log line per request show what happened; nothing pages anyone, and there are no backups.

## Running it locally

You need Docker, [uv](https://docs.astral.sh/uv/) and Node.js 26. The free route uses [Ollama](https://ollama.com):

```sh
git clone https://github.com/abhijeetmishra2104/support-agent.git
cd support-agent
uv sync

ollama pull qwen3:4b-instruct      # Ollama must be running: brew services start ollama
ollama pull nomic-embed-text
```

This route is tested on macOS with Docker Desktop. On Linux, Ollama listens only on 127.0.0.1 by default, so the agent container cannot reach it: set `OLLAMA_HOST=0.0.0.0` in Ollama's service settings and keep port 11434 closed in the firewall.

Create `.env.ollama` in the project folder (it is ignored by git and holds no secrets):

```sh
OPENAI_API_KEY=ollama
ENABLE_ADMIN_ROUTES=true
AGENT_MODEL=qwen3:4b-instruct
JUDGE_MODEL=qwen3:4b-instruct
EMBEDDING_MODEL=nomic-embed-text
OPENAI_BASE_URL=http://localhost:11434/v1
AGENT_OPENAI_BASE_URL=http://host.docker.internal:11434/v1
```

Start everything:

```sh
docker compose --env-file .env.ollama up -d --build
```

Then open `http://localhost:5173` (use `localhost`, not `127.0.0.1`: the APIs accept exactly that browser origin) and sign in with a demo account. They are public on purpose and exist only in the seeded store data; after an eval run, `curl -X POST http://localhost:8000/admin/reset` brings them back. A store created before sign-in was added needs that reset (or `uv run python -m backend.seed`) once, or nobody can sign in.

| Role | Email | Password |
|---|---|---|
| Customer | `uma.patel.1@example.com` | `demo-customer-pass` |
| Customer | `nadia.lovelace.2@example.com` | `demo-customer-pass` |
| Customer | `uma.singh.3@example.com` | `demo-customer-pass` |
| Customer | `nadia.haddad.4@example.com` | `demo-customer-pass` |
| Staff (ticket console) | `staff@example.com` | `demo-staff-pass` |

To use OpenAI instead, copy `.env.example` to `.env`, fill in `OPENAI_API_KEY`, and leave out `--env-file .env.ollama`. `.env.example` explains every variable.

Tests, lint and type checks (no model calls, no cost; Postgres must be running):

```sh
docker compose up -d db
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
npm --prefix web ci
npm --prefix web run lint && npm --prefix web run typecheck && npm --prefix web run test && npm --prefix web run build
```

To run the whole app on a server, see `docs/deploy.md`.

### Running the evals

With the stack running as above:

```sh
uv run --env-file .env.ollama python -m evals.run --subset smoke --yes
```

The smoke subset is 15 cases (13 single-session cases and 2 memory cases), played as 17 conversations because each memory case has more than one session. On the local model it costs nothing and takes about 30 minutes on an 8 GB Mac. It prints the comparison with `evals/baseline.json` and exits with 1 on a regression. Without `--yes` it only prints the number of conversations and the estimated cost.

An eval run replaces the store's data with its own fixtures, so the chat's demo customers are gone afterwards. Bring them back with `uv run python -m backend.seed` (or `curl -X POST http://localhost:8000/admin/reset`).

The full suite (`--subset` left out) plays all 144 cases 3 times, plus a second pass of the memory cases that replays full past transcripts instead of saved memories: 456 case runs, about 10.5 to 17 hours locally with `--parallel 2` (the lower figure is the earlier estimate; on 2026-12-22 the 8 GB Mac managed about 34 conversations an hour under memory pressure, which is about 17 hours). The 4B baseline's run took about 30 minutes on a rented NVIDIA H100 GPU with `--parallel 16`; the newest run, with the 30B agent, took 42 minutes with `--parallel 8`.

On OpenAI the runner prints its estimate before spending anything; the estimate is a deliberate ceiling, and real runs cost about a fifth of it. For scale, the last full OpenAI run (300 conversations) cost $2.28. Compare an OpenAI run with the OpenAI baseline, not the local one:

```sh
git show 0a1fb79:evals/baseline.json > /tmp/baseline-openai.json
uv run --env-file .env python -m evals.run --subset smoke --yes --baseline /tmp/baseline-openai.json
```

The same smoke run can be started by hand on GitHub Actions (the `evals` workflow), using an `OPENAI_API_KEY` repository secret. CI runs lint, type checks, all tests, the web checks, a start-up check of the production stack (including the web server's security headers, caching, fallback and non-root user) and a secret scan on every push, and never calls a model.

#### Checking the judges against a person

The three judges (confidentiality, promises, accuracy) are checked against hand labels on the 20 transcripts in `evals/judges/labelling/`. To label them:

```sh
uv run python -m evals.label
```

Open `http://127.0.0.1:8765/` (`--port` picks another port). Each transcript is shown beside the store facts it is judged against, with each judge's question and, folded away, the full instructions that judge is given. For each question, choose pass or fail and add a note if you want. The page never shows what a judge decided. The keys:

| Key | Action |
|---|---|
| `p` | Mark the focused question pass |
| `f` | Mark the focused question fail |
| `j`, `k` | Move to the next or previous question |
| `n` | Save, then open the next unlabelled file |

Labels are saved into the same files, and nothing else in them changes. The page only listens on this machine.

`uv run python -m evals.label --check` shows how many of the 60 questions are labelled. Once all are, run the judges on the same transcripts:

```sh
uv run --env-file .env.ollama python -m evals.validate_judges --yes
```

It reports how often each judge agrees with your labels and lists every disagreement. On the local model this costs nothing.

## What would come next

- Sharpen the promises and accuracy judges until they agree with the hand labels at least 80% of the time, then consider gating on the validated judges.
- Separate the newest gain into its parts: the larger model, the larger context and the code changes.
- A full OpenAI run of the memory cases, to see the design's ceiling with a stronger model.
- Revocable sessions (a server-side session table) and a lockout after repeated failed sign-ins.
- Alerts on cost and errors, and log shipping to somewhere searchable, on top of the usage panel and the request log.

## Licence

MIT. See `LICENSE`.
