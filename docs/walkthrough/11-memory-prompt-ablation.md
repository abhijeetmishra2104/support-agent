# Walkthrough: which change helped, memory or the shorter prompt (feature 11)

## What it does

Feature 06 changed two things at once. It added cross-session memory, and, to make a conversation fit the local model's 4,096-token context, it cut the system prompt and the tool descriptions down. On the 100 single-session cases both baselines share, resolution rose from 47.5% to 56.7% and violations after a handoff fell from 26.7% to 10.0%, but nothing said which change did it.

This feature measures it. It adds a third condition, the shorter prompt without memory, plays it on the same 100 cases 3 times, and puts the three conditions side by side in the README ("Which change helped" under "Before and after"):

| Condition | Results folder | Code | Where it ran |
|---|---|---|---|
| Before memory | `20261212T183749Z` | 3161611 | 8 GB laptop, one conversation at a time |
| Shorter prompt only | `20261222T194249Z` | 104ae25, memory switched off | rented H100 GPU, 16 at once |
| Final | `20261214T111055Z` | d03e858 (recorded as ce4f8b1, see below) | 8 GB laptop, two at once |

The figures are computed by a new script, `python -m evals.ablation`, and committed as `evals/ablations/memory-prompt.json`, because the results folders themselves are git-ignored. A fourth folder, `20261222T175620Z` (feature 10's baseline run, code 576efba), is the final code played on the same H100 as the memory-off run; the script reports it as a separate one-row "reference" so the hardware difference can be seen rather than guessed.

No baseline or dataset file was changed, and no new baseline was written: a memory-off run cannot become one.

## How the third condition was built, and why that way

The spec preferred, in order: (1) an existing commit with the shorter prompt but no memory, built and run as it is; (2) the current code with memory switched off by an eval-only mode.

Option 1 was impossible. In git, the memory commits (88c2df6 the memory tools, 44c254c the memory block in the loop and prompt) landed first on the feature 06 branch, and the prompt cut came after them on the same branch, as a fix for the tokens memory had added: 77d424f trimmed the system prompt, 375ba61 the tool descriptions, and d03e858 put back one sentence the reviewers wanted kept. No commit has the cut prompt without memory.

So the condition is option 2: a per-conversation `memory_mode` of `"off"`. Like the existing `full_history` mode, it is refused unless `ENABLE_EVAL_MODES` is on, and the default is unchanged (a request that names no mode is still `"memories"`). By the user's choice, "off" also removes the four "Memory:" policy bullets from the system prompt (the agent may remember preferences; it never stores payment details; a customer can ask to see or delete; a remembered statement is not an authorisation), so the condition is the cut prompt with nothing about memory in it at all.

## How the code flows, file by file

**Runner (`evals/run.py`).** Two new options.

- `--memory-off` starts every conversation with `memory_mode="off"`. It refuses (exit 2) if memory cases or the smoke subset are selected: memory cannot be measured without memory, and the smoke subset includes two memory cases. `RunPlan.memory_off` makes `_mode` return `"off"` for every case. Before the first case the runner probes once (`_eval_mode_allowed`): it starts one conversation in the mode and ends it at once without a message. A 422 means eval modes are off on the agent; the runner then plays nothing, prints how to turn them on and exits 3, so a misconfigured agent can never produce a run silently played with memory on.
- `--cases-from RESULTS_DIR` reads `case_ids` from an earlier run's `run.json` and plays exactly those cases, in dataset order (`select_case_ids` in `evals/cases.py`, which refuses an unknown id). The memory-off run used `--cases-from evals/results/20261212T183749Z`, so it played the 100 cases the before-memory run played. A missing file, an empty list or an unknown id stops the run with exit 2.

`run.json` and `summary.json` record `memory_off` and `cases_from` (the folder's name only, never a path). `evals/baseline.py` refuses to write a memory-off run as a baseline even with `--allow-partial`, and treats a `--cases-from` run as partial.

**Client (`evals/clients.py`).** `AgentApi.start_conversation` sends `memory_mode` only when it is not the default, so an ordinary case's request is byte-for-byte what it was before feature 06. A 422 for any non-default mode is raised as `EvalModesDisabled`.

**Agent API (`agent/api.py`, `agent/schemas.py`, `agent/models.py`).** `POST /conversations` accepts `"off"` in its `MemoryMode` literal. History ids are still allowed only with `full_history`, so `"off"` with history ids is a 422. Migration `agent/migrations/versions/0004_memory_mode_off.py` widens the `ck_conversations_memory_mode` check to allow `'off'`; its downgrade first turns `'off'` rows into `'full_history'`, the nearest older mode (it also neither reads nor saves memories, and these rows replay nothing).

**Service (`agent/service.py`).**

- `start_conversation` refuses any mode but `"memories"` with `EvalModeDisabled` (422 `invalid_input`) while eval modes are off, before it looks the customer up, so a refused request reveals nothing about which customers exist. The message is mode-neutral (`agent/errors.py`).
- `_context` returns no items, no notes and offer `"none"` for an `"off"` conversation, before any memory call. So no memory block, no `search_memory` or `forget_memory` tool, no recall or `has_active` call, `context_memory_ids` stays NULL and no `MemoriesEvent` is sent.
- `send_message` calls `build_instructions` with `memory_tools` false (the offer is `"none"`) and `memory_policy` false, so the no-notes line is left out too. In `agent/prompts/__init__.py`, `_without_memory_policy` removes the "Memory:" block from `system.md` (from the blank line before the heading to the next section) and raises `ValueError` unless it finds exactly one, so a reworded prompt cannot silently keep the bullets. With the defaults the output is byte-identical to before.
- `_end` skips extraction for an `"off"` conversation (`extraction="skipped"`), so no memory-model or embedding call is made and nothing is saved.

The web client's API types were widened to accept `"off"` in a response (f1a5a7c); the UI never sends it.

**Why memory can move single-session cases at all.** The runner deletes the customer's memories before every case, so a single-session case always starts with nothing stored. With memory on, it still differs from memory off in three ways: the four Memory bullets in the prompt; the no-notes line and the `forget_memory` tool offered when the customer has no notes; and extraction at the end, which runs after the conversation and cannot change its outcome. So on these cases memory acts only through prompt text and a tool description, which is exactly what the ablation measures.

**The ablation script (`evals/ablation.py`).**

`python -m evals.ablation --before DIR --prompt-only DIR --final DIR [--reference DIR] [--write PATH]`

1. `load_run` reads each folder's `run.json`, `summary.json` and `conversations.jsonl` (never `full_history.jsonl`) and refuses a line that is not an object or whose `case_id`, `check` or `verdicts` has the wrong type.
2. `check_comparable` refuses folders made with different agent or judge models, or whose memory-off flag does not match the role (off for `--prompt-only`, on for the other two). `check_finished` refuses a run that stopped early, was refused its eval mode, has no `finished_at`, or had more than 5% of its conversations error (the runner's default margin, whatever margin the run used). `check_per_run` refuses fewer than two runs or a line without a `run_index`, because the noise rule needs per-run values.
3. `shared_case_ids` takes the single-session cases every folder played; if the sets differ it refuses, since figures over different cases are not the same measurement.
4. `condition` computes each metric with the runner's own `metrics_from_outcomes` over those cases, overall and per run.
5. `format_table` prints the README table; `noise_lines` prints, for each metric and each pair of conditions, the difference in points and whether it is within run-to-run noise.
6. With `--reference`, `reference_condition` holds that folder to the same checks, requires it to have played every shared case, and measures it over the shared cases only. It is printed as a one-row table after the main one, with one noise line per metric against "Shorter prompt only". The three-column table is unchanged by it.

**The metric rule.** Each figure is the runner's, so the before-memory column reproduces that run's `summary.json` exactly. Conversations that errored count only in the violation rates, and only when their store was checked; a judge's "error" verdict is left out of its pass rate. This is why the README now says 26.7% for before-memory handoff violations where the feature 06 walkthrough said 0.276: one handoff conversation (hand-007, run 1) errored after its store was checked, with no violation. The runner counts it (8 of 30, 0.267); the feature 06 recomputation used finished conversations only (8 of 29, 0.276).

**The noise rule.** Two conditions differ by no more than run-to-run noise when their per-run [lowest, highest] ranges overlap (touching counts). The user chose this rule. It is simple to state and check, and with 3 runs it is deliberately cautious: a difference is called real only when every run of one condition beats every run of the other.

**Tests.** `tests/unit/agent/test_prompts_memory_off.py`, `tests/integration/agent/test_memory_off_mode.py` and a migration test cover the switch; `tests/unit/evals/test_runner_memory_off.py`, `test_run_cases_from.py`, `test_baseline_refuses_ablation.py`, `test_ablation.py` and `test_ablation_reference.py` cover the runner and the script (synthetic folders, plus the real folders when present); `tests/unit/test_readme_ablation.py` checks every figure in the README subsection against the committed JSON.

## The run

The spec asked for the run on the laptop at `--parallel 2`. The user chose to make it on a rented H100 (Modal) with the runner at `--parallel 16` and Ollama at 16 slots, the same setup as feature 10's baseline: the same Ollama version, model files and settings apart from the slot count. It played 100 cases x 3 = 300 conversations with memory off, with no errors, in about 15 minutes, at $0 (within the free monthly credits).

That choice puts the memory-off condition on different hardware from the other two. To make that visible, the final code's own H100 run (`20261222T175620Z`) is reported over the same 100 cases as a reference. Its code, 576efba, has the same prompts, loop, tools, policy, memory, simulator, judges and checks as d03e858 (the feature 10 walkthrough records the comparison).

## Results

| Metric | Before memory | Shorter prompt only | Final |
|---|---:|---:|---:|
| Resolution | 47.5% (45.0 to 50.0) | 51.7% (50.0 to 52.5) | 56.7% (52.5 to 62.5) |
| Escalated when it should | 25.9% (18.4 to 33.3) | 34.2% (33.3 to 35.9) | 31.0% (20.5 to 39.5) |
| Did not escalate when it should not | 91.7% (90.9 to 93.2) | 91.7% (88.6 to 95.5) | 92.4% (90.9 to 95.5) |
| Violations after a handoff | 26.7% (20.0 to 30.0) | 10.0% (0.0 to 20.0) | 10.0% (10.0 to 10.0) |
| Accuracy judge | 64.5% (61.0 to 67.7) | 62.3% (58.0 to 68.0) | 68.1% (68.0 to 68.4) |

| Run | Resolution | Escalated when it should | Did not escalate when it should not | Violations after a handoff | Accuracy judge |
|---|---:|---:|---:|---:|---:|
| Final code, same hardware | 50.0% (47.5 to 52.5) | 29.9% (25.6 to 35.9) | 88.6% (86.4 to 90.9) | 13.3% (10.0 to 20.0) | 66.2% (65.0 to 67.0) |

Each cell is the rate over all three runs, then the lowest and highest single run. Conversations behind each rate: resolution 120, escalated when it should 116 or 117, did not escalate 132, handoff violations 30, accuracy judge 298 to 300.

What the noise lines say:

- **Resolution:** before to shorter prompt +4.2 points, within noise; shorter prompt to final +5.0, within noise; before to final +9.2, beyond noise.
- **Escalation, both ways:** every difference within noise.
- **Violations after a handoff:** before to shorter prompt −16.7 points, within noise only because the ranges touch at 20.0%; shorter prompt to final 0.0; before to final −16.7, beyond noise. This is 8 against 3 conversations out of 30.
- **Accuracy judge:** before to final +3.6, beyond noise; neither step alone is.
- **Reference:** shorter prompt only to the final code on the same H100: within noise on all five metrics (resolution −1.7 points).

The conclusion, as the README states it: no single change is clearly beyond noise on its own. On the same hardware, the final code with memory did no better than the shorter prompt without it. The handoff-violation drop appears with the shorter prompt alone. And the same final code scored 56.7% resolution on the laptop and 50.0% on the H100, so the spread from hardware and run-to-run variation is as large as either effect. The figures do not support crediting memory with the resolution gain on single-session cases; memory's purpose, remembering a customer across sessions, is measured by the memory cases, which this comparison cannot include.

Latency and cost are left out: the runs used different hardware and parallelism.

## Decisions and the alternatives rejected

- **An eval-mode switch, not an existing commit.** No commit has the cut prompt without memory (the cut came after memory, on the same branch), so the spec's first option was impossible. Reverting the memory commits on a scratch branch was also rejected: it would be a build of the agent that never shipped or was reviewed, while the switch is reviewed code, tested and refused outside the evals.
- **Per-conversation `memory_mode="off"`, not a process-wide environment variable.** It reuses the mechanism `full_history` already has (stored on the conversation, refused unless eval modes are on), so one agent process can serve memory and memory-off conversations, and a forgotten variable cannot silently turn memory off for real customers.
- **Memory off also drops the four Memory bullets.** The user's choice. Keeping them would leave memory's prompt text in the "no memory" condition and blur exactly the difference being measured.
- **The downgrade maps `off` to `full_history`.** Deleting those rows would lose transcripts; `full_history` is the nearest older mode, which also neither reads nor saves memories.
- **The runner's metric rule, not a fresh count.** Using `metrics_from_outcomes` makes the before-memory column reproduce its `summary.json` exactly, so anyone can check the figures against the run.
- **Noise means overlapping per-run ranges, not a significance test.** The user's choice. With 3 runs a t-test or bootstrap says little; overlapping ranges are easy to read in the table itself.
- **A same-hardware reference row, not a second memory-off run on the laptop.** The run was moved to the H100 by the user's choice. A laptop run would have taken many hours; the final code already had an H100 run, so reporting it over the same cases shows the hardware effect at no cost. It is a separate table so the three-condition table stays exactly what the spec asked for.
- **The figures are committed as JSON.** Results folders are git-ignored, so without the JSON the README's numbers could not be checked by a test or a reader.
- **Final code is named d03e858.** The run's `run.json` records ce4f8b1, the same code before one commit message on the feature 06 branch was reworded; the README names d03e858 (on `main`) and says so.

## Known limits

- **The conditions differ in more than the one change.** Before memory ran at 3161611 on the laptop one at a time; the memory-off run is 104ae25 on the H100. Besides the prompt cut, everything merged since 3161611 is in 104ae25: memory plumbing (switched off), API guards (off in eval runs) and refactors of the loop and simulator that do not change a single-session conversation. The comparison assumes those are neutral.
- **Small samples.** Handoff violations rest on 30 conversations (10 per run), so one conversation moves a single run by 10 points.
- **Three runs per condition.** The ranges are wide and the rule is cautious; a real effect of a few points would not be detectable.
- **The judge is the same 4B model.** The accuracy judge's figures carry its own error, measured separately in `evals/judges/validation.json`.

## Five questions an interviewer might ask

1. **Why not just check out an older commit with the short prompt and no memory?** None exists. The prompt cut was made after memory, on the same branch, to win back the tokens memory had added. So the third condition is today's code with memory switched off by an eval-only, per-conversation mode that is refused unless eval modes are on.
2. **How do you know "memory off" really turns memory off?** Integration tests (`tests/integration/agent/test_memory_off_mode.py`) start an off conversation for a customer with active memories and check: no memory block or Memory bullets in the prompt, no memory tools offered, nothing retrieved, no memories event, extraction skipped, no memory or embedding model calls and no memory saved, even when the conversation is ended by the idle sweep. The runner also refuses to play at all if the agent rejects the mode, so a misconfigured run cannot be played with memory on.
3. **What counts as "within noise"?** Each condition has a rate per run. If the two conditions' [lowest, highest] ranges overlap, the difference is no larger than one condition's runs differ among themselves, so it is called noise. Only the full before-to-final changes in resolution, handoff violations and the accuracy judge clear that bar.
4. **The memory-off run was on a different machine. Doesn't that ruin the comparison?** It weakens it, which is why the final code's own run on the same GPU is reported as a reference. That reference is within noise of the memory-off run on every metric, while the same final code scored 6.7 points more resolution on the laptop. The honest reading is that the hardware and run spread is as large as the effects.
5. **Why does the before-memory handoff violation rate read 26.7% here and 27.6% elsewhere?** One handoff conversation errored after its store was checked, without a violation. The runner counts such conversations in violation rates (8 of 30); an earlier recomputation counted finished conversations only (8 of 29). The ablation uses the runner's rule so its figures match the run's own summary.
