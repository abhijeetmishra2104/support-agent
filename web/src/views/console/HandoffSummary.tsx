import { useId } from "react";
import { codeWords } from "../../lib/format.ts";
import { asList, asNumber, asText, isRecord } from "../../lib/guards.ts";

interface HandoffSummaryProps {
  /** The structured handoff as the store kept it. Typed loosely on purpose: the store keeps
   * the JSON it was sent, so every field is checked here before it is shown. */
  handoff: unknown;
  /** The ticket's plain summary, shown when there is no structured handoff. */
  summary: unknown;
}

const SOURCE_LABELS: Readonly<Record<string, string>> = {
  model: "written by the model",
  fallback: "written by code (the model summary failed)",
};

/** The source in words. The value comes from stored JSON, so only the table's own keys are
 * looked up: a name like "__proto__" would otherwise reach Object.prototype. */
function sourceLabel(source: string): string {
  return Object.hasOwn(SOURCE_LABELS, source) ? (SOURCE_LABELS[source] ?? source) : source;
}

const NOT_GIVEN = "Not given";

interface Check {
  what: string;
  found: string;
}

interface Attempt {
  action: string;
  result: string;
  decision: string | null;
  reason: string | null;
}

/** Checks with both fields readable; any other entry is skipped. */
function checks(raw: unknown): Check[] {
  return asList(raw).flatMap((item) => {
    if (!isRecord(item)) {
      return [];
    }
    const what = asText(item.what);
    const found = asText(item.found);
    return what === null || found === null ? [] : [{ what, found }];
  });
}

/** Attempts with an action and result readable; any other entry is skipped. */
function attempts(raw: unknown): Attempt[] {
  return asList(raw).flatMap((item) => {
    if (!isRecord(item)) {
      return [];
    }
    const action = asText(item.action);
    const result = asText(item.result);
    if (action === null || result === null) {
      return [];
    }
    return [{ action, result, decision: asText(item.decision), reason: asText(item.decision_reason) }];
  });
}

type Outcome = "ok" | "refused" | "failed" | "escalate" | "unknown";

/** The decision in words, so the dot's colour is never the only signal. A switch rather
 * than a table lookup, since the decision is text from stored JSON. */
function decisionWords(decision: string | null): string | null {
  switch (decision) {
    case "Allowed":
      return "allowed";
    case "Denied":
      return "refused";
    case "MustEscalate":
      return "needs a person";
    default:
      return null;
  }
}

/** The agent writes a failed lookup's finding as "error: <code>". */
function checkOutcome(check: Check): Outcome {
  return check.found.startsWith("error:") ? "failed" : "ok";
}

/** Matches the chat's step outcome: a policy decision of Denied or MustEscalate wins, then
 * a write that did not happen ("not done: <code>") is failed even when the policy allowed
 * it, and one that happened is ok. */
function attemptOutcome(attempt: Attempt): Outcome {
  if (attempt.decision === "Denied") {
    return "refused";
  }
  if (attempt.decision === "MustEscalate") {
    return "escalate";
  }
  if (attempt.result.startsWith("not done") || attempt.result.startsWith("error:")) {
    return "failed";
  }
  return attempt.decision === "Allowed" || attempt.result.startsWith("done") ? "ok" : "unknown";
}

/** The agent's structured handoff, so the person picking up the ticket knows why Harbor
 * stopped, the customer's goal, what was checked and tried, and what to do next. */
export function HandoffSummary({ handoff, summary }: HandoffSummaryProps) {
  const headingId = useId();
  const structured = isRecord(handoff);
  const why = structured ? asText(handoff.stop_reason) : asText(summary);
  return (
    <section className="handoff" aria-labelledby={headingId}>
      <div className="handoff-why">
        <h3 id={headingId} className="handoff-why-label">
          Why Harbor handed this over
        </h3>
        <p className="text">{why ?? (structured ? NOT_GIVEN : "No summary was attached.")}</p>
      </div>
      {structured && <HandoffFacts handoff={handoff} />}
    </section>
  );
}

function HandoffFacts({ handoff }: { handoff: Record<string, unknown> }) {
  const orderId = asNumber(handoff.order_id);
  const trigger = asText(handoff.trigger);
  const source = asText(handoff.source);
  const checked = checks(handoff.checked);
  const tried = attempts(handoff.tried);
  return (
    <>
      <dl className="fact-cards">
        <div className="fact-card fact-card-wide">
          <dt>Customer goal</dt>
          <dd>{asText(handoff.customer_goal) ?? NOT_GIVEN}</dd>
        </div>
        <div className="fact-card">
          <dt>Order</dt>
          <dd className="fact-value">{orderId === null ? "None named" : `#${orderId}`}</dd>
        </div>
        <div className="fact-card">
          <dt>Trigger</dt>
          <dd>{trigger === null ? NOT_GIVEN : codeWords(trigger)}</dd>
        </div>
        <div className="fact-card">
          <dt>Summary</dt>
          <dd>{source === null ? NOT_GIVEN : sourceLabel(source)}</dd>
        </div>
        <div className="fact-card fact-card-wide">
          <dt>Suggested next step</dt>
          <dd>{asText(handoff.next_step) ?? NOT_GIVEN}</dd>
        </div>
      </dl>
      <div className="handoff-lists">
        <div>
          <h4 className="small-heading">Checked</h4>
          {checked.length === 0 ? (
            <p className="hint">Nothing.</p>
          ) : (
            <ol className="timeline timeline-compact">
              {checked.map((check, index) => (
                <li key={index} className="timeline-item" data-outcome={checkOutcome(check)}>
                  <span className="timeline-dot" aria-hidden="true" />
                  <div className="timeline-body">
                    <p className="timeline-title">{check.what}</p>
                    <p className="timeline-reason">{check.found}</p>
                  </div>
                </li>
              ))}
            </ol>
          )}
        </div>
        <div>
          <h4 className="small-heading">Tried</h4>
          {tried.length === 0 ? (
            <p className="hint">Nothing.</p>
          ) : (
            <ol className="timeline timeline-compact">
              {tried.map((attempt, index) => (
                <li key={index} className="timeline-item" data-outcome={attemptOutcome(attempt)}>
                  <span className="timeline-dot" aria-hidden="true" />
                  <div className="timeline-body">
                    <p className="timeline-title">{attempt.action}</p>
                    <p className="timeline-reason">
                      {attempt.result}
                      {decisionWords(attempt.decision) !== null && <> · {decisionWords(attempt.decision)}</>}
                    </p>
                    {attempt.reason !== null && <p className="timeline-reason">{attempt.reason}</p>}
                    {attempt.decision !== null && decisionWords(attempt.decision) !== null && (
                      <p className="timeline-tool">
                        <code>{attempt.decision}</code>
                      </p>
                    )}
                  </div>
                </li>
              ))}
            </ol>
          )}
        </div>
      </div>
    </>
  );
}
