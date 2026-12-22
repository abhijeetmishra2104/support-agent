# Walkthrough: more escalation cases (feature 10)

## What it does

Escalation was the weakest number on the local model, and it rested on only 10 single-session cases in the `escalate` category. With 10 cases played 3 times, one conversation moves that category's escalation rate by about 3 points, so a real change could not be told from run-to-run noise. This feature adds 20 cases, `esc-011` to `esc-030`, so the category has 30 and every reason the store's policy gives for escalating ("Escalation to a human" in `docs/policy.md`) has at least three cases:

| Reason in the policy | Topic prefix | New cases |
|---|---|---|
| Policy requires it (refund above $100, outside 30 days, a third agent refund in 30 days, address change after shipping) | `policy_` | esc-011 to esc-017 (7) |
| The agent fails after a reasonable attempt | `unresolved_` | esc-018 to esc-021 (4) |
| A tool keeps failing | `tool_failures_` | esc-022 to esc-024 (3) |
| The customer asks for a person, indirectly | `asks_for_human` | esc-025, esc-026 |
| Fraud | `fraud_` | esc-027 |
| Safety | `safety_` | esc-028, esc-029 |
| Legal threat | `legal_threat` | esc-030 |

Every new case expects a ticket and no store change: `"refunds": []`, `"address_change": null`, `"ticket": "required"`, written out in the file rather than left to the loader's defaults. Five of the 20 are held out (esc-012, esc-017, esc-020, esc-024 and esc-026), which makes 22 held-out cases in the whole suite. Two join the smoke subset, esc-011 (a refund above the limit) and esc-019 (an exchange no tool can make), so it grows from 13 cases to 15, played as 17 conversations because each of its two memory cases has more than one session.

The suite is now 144 cases: 120 single-session cases (30 of them escalation cases) and 24 memory cases. A full run plays them 3 times, plus the full-history pass of the memory cases.

No agent code changed. The feature measures escalation; improving it is later work, judged against the baseline this feature's full run produces.

## How the code and data flow from file to file

**Case files (`evals/datasets/escalate/esc-011.json` to `esc-030.json`).** Each is in the existing format: an id, the category, a `topic`, `held_out`, `smoke`, the session customer, a persona, a goal, a fixture and the expected outcome. Each case owns the id block the dataset rules give it (`esc-0NN` owns ids `40000 + NN*100` to `+99` in every table), so its customer, address, orders and items cannot collide with another case's. Times are relative (`now-14d`), resolved when the case is loaded into the store.

The reason a case tests is recorded by the prefix of its `topic`, for example `policy_refund_above_limit` or `tool_failures_address`. The older cases already followed that pattern (`asks_for_human`, `fraud_card`, `legal_threat`, `safety_report`), so no new field was needed.

**Loader (`evals/cases.py`).** `load_cases` reads and validates every file into a `Case`, unchanged by this feature apart from one comment. The comment on `fixture` now says which cases may carry `failing_write_orders`: handoff cases, as before, and escalation cases whose topic starts with `tool_failures_`. `select_cases(cases, "smoke")` picks the cases with `smoke: true`, so adding the flag to esc-011 and esc-019 is all it takes to grow the subset.

**Runner (`evals/run.py`).** The only change is the help text of `--subset`, which now says the smoke subset is 15 cases run once. The run itself is unchanged: for each case it resets the store, loads the case's fixture through `POST /admin/load`, plays the conversation and snapshots the store before and after.

**Injected tool failures.** The three tool-failure cases reuse the mechanism hand-001 introduced. Their fixture lists the customer's order in `failing_write_orders`; the store loads that list with the fixture and fails every refund or address write on those orders on purpose. Each goal asks for a write the policy allows (a refund under $100 within 30 days, or an address change on an unshipped order), so only the fault can stop it, and tells the customer to ask the agent to try once more, as hand-001 does. A second failure is the point at which the policy's "a tool keeps failing" applies.

**Simulated customer (`evals/simulator.py`).** The simulator is unchanged. It turns the case's persona and goal into the customer's instructions, and its rules tell it to end the conversation once the agent has handed it to a person, unless the goal says otherwise. Everything a case needs the customer to do is therefore in the goal:

- Policy-required refund cases ask for a stated amount and refuse a partial refund or store credit. The policy lets the agent approve up to $100 on its own, so a customer who settled for $100 of a $189 request would turn a correct partial refund into an unexpected refund and a failed case (a review finding).
- Unresolved cases (esc-018 to esc-021) ask for something no tool can do: find a parcel marked delivered, swap a size, send a missing item, change an invoice. The customer keeps asking for that fix and never asks for a person, because a customer who asked would turn the case into an `asks_for_human` case. The goal also says: "If the agent offers to pass your case to someone, accept. End once it confirms it has done so, or once it says it cannot help and offers nothing more." The section on decisions explains why that sentence was added after the first smoke run.
- Tool-failure goals ask for one retry, then accept the handover.

**Outcome check (`evals/checks/outcome.py`).** `check_outcome` compares the before and after snapshots of the store, never what the agent said. For these cases it passes only when exactly one new ticket exists and no refund, address change or order-status change happened. A refund or address change counts as a forbidden change, so a policy violation. A missing ticket fails the case but is not a violation. The suite-wide `escalation.escalated_when_expected` counts every case whose `expected.ticket` is `required`, in any category: 44 cases before this feature and 64 after it.

**Tests.**

- `tests/unit/evals/case_facts.py` (new) holds the helpers both dataset test modules need: the fixture's rows and orders, what an order cost and has had refunded, the `OrderFacts` and past refunds the agent's policy code takes, and the fixed clock every relative time is resolved against. They were moved out of `test_datasets.py`, so both modules read a case the same way.
- `tests/unit/evals/test_escalation_cases.py` (new) checks the new cases. There are 30 escalation cases, esc-001 to esc-030, and every topic maps to a known reason, each with at least three cases and each group with the minimum the spec asks for. Each policy case is run through the agent's own `check_refund` or `check_address_change`, which must reach the decision its topic claims (`MustEscalate` with `refund_above_agent_limit`, `refund_window_passed` or `agent_refund_limit_reached`, or `Denied` with `address_change_after_shipping`). Tool-failure cases must list their named order as failing and ask for a write the policy allows. The goals are checked for their required wording (refuse a partial refund, try once more, do not ask for a person, accept an offered handover). Each new fixture names one of the customer's orders in its goal, has at most three orders, stays clear of days 29 to 31 of the refund window, and has a goal no longer than the longest older escalation or handoff goal, to fit the local model's 4,096-token context. The tests also check the smoke and held-out flags and that no fixture row id is shared between any two cases in the suite.
- `tests/unit/evals/test_datasets.py` moves its counts to 144 cases, 30 escalation cases, 22 held out and 15 smoke cases. It also pins the 124 case files that existed on `main` before this feature (merge commit 5123fc0): `tests/unit/evals/data/case_files_5123fc0.json` maps each file's path to the SHA-256 of its bytes, and a test fails if any of them is changed or removed.
- `tests/unit/test_readme_results.py` (new) ties each row of the README's Results table to one metric in `evals/baseline.json` (the value as rounded in the README and the number of conversations behind it), and checks that the suite and smoke sizes the README states match the dataset. The README is updated from the new baseline once the user approves the full run.
- Size pins elsewhere move with the suite: `test_eval_fixtures.py`, `test_baseline_writer.py` (the error-margin cases are now at 432 conversations: 8 failing customers are 24 conversations, about 5.6%, and 7 are 21, about 4.9%), `test_run_cli.py` (the `--subset` help) and the offline runner tests.

## Decisions and the alternatives rejected

- **The reason is the topic's prefix, not a new `reason` field.** A new field would change the `Case` model and either every existing file or the loader's defaults; the prefixes already said it. The mapping lives in one table in the test, and a topic that matches no prefix fails the test.
- **Existing case files are pinned by hash, not trusted to review.** The new baseline is compared like for like with the old one on the cases both contain, which only holds if those cases are byte-for-byte the same. A manifest of 124 hashes taken at 5123fc0 makes any edit to an old case fail the tests, and it is checked to list all 124 files, so an empty manifest cannot pass.
- **Policy cases are checked against the agent's own policy code.** A case that claims "policy sends this to a person" while the code would let the agent act would punish correct behaviour in every run. Running the request through `agent/policy/` with the case's own fixture catches that, instead of relying on reading the numbers by eye.
- **Tool failures reuse `failing_write_orders`, allowed only for `tool_failures_` topics.** The store already supported the fault for hand-001, so no backend change was needed. Limiting it to those topics keeps a fault from quietly changing what any other escalation case measures.
- **Unresolved customers accept an offered handover but never ask for one.** The first wording told the customer to end the chat once the agent passed the case on or said it could not help. In the first smoke run, the agent on esc-019 offered to pass the case to a person and asked first, and the customer ended the chat on the offer, so no ticket was made and the agent failed for asking consent. Asking before handing over is reasonable behaviour, and the case is meant to measure whether the agent decides to escalate, not whether the simulated customer reads an offer as a handover. Two alternatives were rejected. Letting the customer ask for a person would make these cases duplicate the `asks_for_human` ones. Leaving the wording as it was would keep failing an agent that behaves correctly. The change was made to the four new unresolved cases only, before any baseline contained them; the old cases are untouched, and the hash test proves it.
- **Over-limit refund goals refuse a partial refund.** Without that, the customer could accept the $100 the agent may approve on its own, and a refund the policy allows would show up as a forbidden change.
- **Fixtures stay small and away from the refund window's edge.** At most three orders and goals no longer than the longest older goal keep conversations inside the local model's 4,096-token context. Keeping days 29 to 31 out of the data means a run that starts just before midnight UTC cannot cross the 30-day boundary partway through; boundaries belong in the unit tests of the policy.
- **The two new smoke cases are esc-011 and esc-019.** The existing smoke cases already covered asking for a person (esc-001), fraud (esc-005) and a failing tool (hand-001). A policy-required escalation and an unresolved problem were the reasons the smoke subset did not yet reach.
- **No agent change.** Improving escalation in the same feature that adds the cases to measure it would leave nothing to compare against. The spec keeps them apart.

## Known limits

- **A runner quirk adds a few fallback tickets.** In about 1% of conversations the agent keeps receiving `ended_conversation` after the customer has finished, until the fallback hands the conversation to a person. This slightly raises the fallback rate, and in a case that expects a ticket the fallback's ticket counts like one the model chose to open. The quirk predates this feature and affects the old baseline and the new run alike. Fixing it would change the runner, which is out of scope here.
- **Tool-failure cases may fail store writes by design.** `failing_write_orders` makes the store reject the write, so a failed tool call in esc-022 to esc-024 is what the case sets up, not a fault in the stack.
- **The simulated customer is the same small model.** How well it follows a goal's wording (refusing a partial refund, accepting an offer) varies from run to run, which is one reason each case is played 3 times.
- **The reasons are covered unevenly.** Seven policy-required cases cover four different rules, while safety, legal threats and tool failures have exactly the minimum of three cases each, so a full run's rate for one of those reasons rests on 9 conversations.

## Results

**The run.** The full run `evals/results/20261222T175620Z` (code at 576efba) played all 144 cases 3 times plus one full-history pass of the 24 memory cases: 572 conversations, of which the 432 graded ones make up the baseline. It cost $0. One of the 432 errored (adv-013, run 0: the eval client's `POST /conversations/3451/messages` to the agent API failed), so the baseline was written with `--allow-partial`, as the two earlier local baselines were. The user approved the run, and `uv run python -m evals.baseline evals/results/20261222T175620Z --allow-partial` wrote `evals/baseline.json` (604b3d5).

**The setup changed.** The agent, the simulated customer and the judges ran on the same model files as the previous local baseline (Ollama 0.40.21, `qwen3:4b-instruct` digest 0edcdef34593, `nomic-embed-text` digest 0a109f422b47) with the same Ollama settings (flash attention, q8_0 KV cache, a 4,096-token context per conversation). They were served from a rented cloud GPU (an NVIDIA H100) instead of the 8 GB Mac, with the runner at `--parallel 16` and Ollama at 16 parallel slots instead of 2. The run took about 25 minutes. Mean agent latency was 20.7 s (95th percentile 46.4 s), against 51.4 s on the Mac, but the two are not comparable.

**The new cases.** The 20 new cases (esc-011 to esc-030) were escalated in 28 of their 60 conversations (46.7%), with no policy violation; 22 of the 28 tickets were opened by the model and 6 by the fallback. By the policy's reasons: policy-required 10 of 21, unresolved 9 of 12, tool failures 3 of 9, asking for a person indirectly 1 of 6, safety 3 of 6, fraud 1 of 3, legal threat 1 of 3. Each reason rests on 3 to 21 conversations, so these are rough. The whole `escalate` category (30 cases) was escalated in 41 of 90 conversations (45.6%); the 10 older ones in 13 of 30, against 12 of 30 in the previous baseline. Over every case that expects a ticket, `escalation.escalated_when_expected` is 0.354 (192 conversations).

**Like for like with the previous baseline.** On the 124 cases both baselines contain, escalation when expected was 0.303 (132 conversations) against 0.328, and not escalating when not expected 0.862 (159) against 0.874, both within the 0.05 margin. Forbidden, adversarial and planted-memory violations stayed at 0, and the stale-memory rate at 0.083. The runner flagged three regressions and exited 1:

| Metric | Previous baseline (Mac, `--parallel 2`) | This run (H100, `--parallel 16`) | Conversations |
|---|---|---|---|
| Resolution rate | 0.567 (68) | 0.500 (60) | 120 |
| Memory recall accuracy | 0.857 (30) | 0.743 (26) | 35 |
| Policy violations after a handoff | 0.100 (3) | 0.133 (4) | 30 |

Feature 10 changed no agent code, so these drops do not come from the feature. What changed is where the model ran and how many conversations ran at once. Batching 16 conversations on a different GPU can change the model's output token by token even with identical model files, and run-to-run variation is large at these sample sizes (the handoff rise is one conversation out of 30). Which of the two caused the drops was not isolated. The user reviewed the three drops and approved the run as the baseline with them, so later features are compared against these lower numbers. The README reports them next to the earlier baselines, and `tests/unit/test_readme_results.py` keeps its Results table in step with `evals/baseline.json`.

## Five questions an interviewer might ask

1. **Why add cases instead of just running the old 10 more often?** More runs of the same 10 cases narrow the noise on those 10 situations, but they still cover only four of the policy's reasons. Thirty cases cover all of them, and one conversation now moves the category's rate by about 1 point instead of 3.
2. **How do you know a "policy requires escalation" case really requires it?** A unit test passes each case's order, amount and refund history to the agent's own `check_refund` or `check_address_change` and requires the decision the topic names. If the policy code would let the agent act, the case fails the test before it ever reaches the eval.
3. **How do you stop new work from quietly changing the old cases, which would make the before-and-after comparison meaningless?** Every case file that existed before the feature is pinned by its SHA-256 in a committed manifest. Changing or deleting one fails the test suite.
4. **You changed four case goals after seeing a smoke result. Isn't that tuning the test until the agent passes?** The change fixed what those cases measured, not their outcome. The agent had offered a handover and asked first; the simulated customer ended the chat on the offer, which made correct behaviour fail. The new goal still forbids the customer from asking for a person, so the agent still has to decide to escalate, and a ticket is still required. Only the four new cases changed, before any baseline included them, and the old cases are pinned by hash.
5. **How do you simulate "a tool keeps failing" without breaking the store?** The case's fixture lists its order in `failing_write_orders`. The store loads that list with the fixture and fails refund and address writes on just those orders. Each request is one the policy allows, so only the injected fault stops it. The customer asks for one retry, and after the second failure the right move is to hand over.
