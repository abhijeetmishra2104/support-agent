# Feature 16: Fit every request into the local model's context

Owner: `agent-builder` (`agent/`). Security review required: it changes what is sent to the model.

## What it does

The local model accepts at most 4,096 tokens per request: prompt, tools, saved notes, conversation and room for the answer together. When a conversation grows past that, Ollama rejects the request with a `BadRequestError`. The turn then hands off with `model_failure`: the customer gets "Sorry, I couldn't finish this here", a fallback ticket is opened, and refunds and address changes in that conversation are locked. In the full run `20261223T084720Z`, 168 turn requests in 51 conversations were rejected this way. The largest accepted request was 4,094 tokens. The same failure broke the first take of the demo recording.

After this feature, the agent estimates each request's size before sending it. When the request would not fit, it leaves out the oldest parts of the conversation until it does. The current turn, the system prompt, the tools and the saved-notes block are never left out.

## Behaviour

- **Budget.** The context size comes from a new setting, `MODEL_CONTEXT_TOKENS` (default 4096, matching `OLLAMA_CONTEXT_LENGTH`). Setting `MODEL_CONTEXT_TOKENS=0` turns trimming off, for models with large contexts such as OpenAI's. A turn request is first sent with as much history as will most likely be accepted: the request whose estimate, divided by the smallest overcount measured in calibration, stays within the context size, with no answer reserve (as before this feature, when Ollama answered requests of up to 4,094 tokens). Only when the model rejects that request is it sent again trimmed to the conservative fit: the estimate plus a reserve for the answer (a named constant) within the context size. If the conservative fit leaves out nothing more, or it is rejected too, the request is sent once more with every earlier turn left out. Each request is sent at most once, and each attempt is recorded as its own model call. The handoff summary request uses only the conservative fit.
- **Estimate.** The size is estimated in code without a tokenizer dependency, using a conservative characters-per-token ratio for the instructions, the tool definitions and every input item. The ratio is calibrated against the `input_tokens` that Ollama reported in the run above, and documented. The estimate must never be lower than the real count for the requests logged in that run.
- **What is left out first.** Earlier turns are removed whole, oldest first: a customer message together with everything up to the next customer message. A tool call is never separated from its result. Handoff records and the conversation's escalation state are unaffected, because those are enforced in code and not in the prompt. If anything was left out, one short fixed note takes its place at the start of the conversation ("Earlier messages in this conversation are not shown."). The note holds no customer text.
- **What is never left out:** the instructions, the tool definitions, the context items (saved notes or past transcripts), the current turn's customer message, and every round of the current turn.
- **When it still does not fit.** If the request is still too large with every earlier turn left out, it is sent with every earlier turn left out (the most likely request to be accepted). If Ollama rejects it, the existing `model_failure` handoff follows, as today.
- **Nothing saved changes.** Trimming applies only to what is sent. The saved conversation, the transcript the API returns, memory extraction and handoff summaries are unchanged. The handoff summary request goes through the same fit check, because it also failed with long transcripts.
- **Logging.** When a request is trimmed, the agent logs how many turns were left out and the estimated size before and after, with no message text.

## Acceptance criteria

- [ ] With `MODEL_CONTEXT_TOKENS=4096`, a conversation whose full history would exceed the budget first sends the request with the most history whose estimate divided by the smallest measured overcount stays within 4,096 tokens; when that is rejected, the next request is within the conservative budget (estimate plus answer reserve). The oldest whole turns are left out, the fixed note comes first, and the current turn is complete (unit test with a scripted model that records requests).
- [ ] A tool call and its result are never split, and a turn is never partly left out (unit tests, including a turn with several tool rounds).
- [ ] Instructions, tools, context items and the current turn are never left out. When they alone exceed the budget, the request is sent with every earlier turn left out and the note, and the log says it does not fit (unit test).
- [ ] With `MODEL_CONTEXT_TOKENS=0`, requests are unchanged (unit test). `.env.example` documents the setting and says to set 0 for OpenAI models.
- [ ] The estimate is never below the real `input_tokens` for the turn requests logged in run `20261223T084720Z`. A test runs the estimator over a fixture of at least 20 real request shapes with their reported counts. The fixture holds no customer data beyond the eval's made-up fixtures.
- [ ] The saved history, the API transcript and memory extraction are unchanged by trimming (integration test).
- [ ] The handoff summary request is fitted the same way (unit test).
- [ ] The trimming log line holds counts only (unit test with a marker in customer text).
- [ ] A full eval run on the Modal H100 at `--parallel 16` shows no regression against `evals/baseline.json` at the default margins. The number of `BadRequestError` turn calls falls to at most 84, half the 168 in `20261223T084720Z`.

## Out of scope

- Summarising earlier turns with the model.
- A real tokenizer.
- Raising the context size on the Mac or on Modal (the baseline was made at 4,096).
- Trimming the saved notes block (feature 06's own limits apply).

## Metrics

- `handoff.fallback_rate` (about 0.5) and the count of `model_failure` handoffs should fall clearly.
- `resolution_rate` and `escalation.escalated_when_expected` should rise. Conversations that used to fail on long histories can now finish.
- `memory.recall_accuracy` must not fall. Earlier turns of the same session may be left out, but saved notes never are.

## Open questions

None. The user approved this improvement on 2026-12-23 and asked for the recommended options.
