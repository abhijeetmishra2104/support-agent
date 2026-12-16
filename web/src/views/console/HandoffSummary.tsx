import { useId } from "react";
import { asList, asNumber, asText, isRecord } from "../../lib/guards.ts";

interface HandoffSummaryProps {
  /** The structured handoff as the store kept it. Typed loosely on purpose: the store keeps
   * the JSON it was sent, so every field is checked here before it is shown. */
  handoff: unknown;
  /** The ticket's plain summary, shown when there is no structured handoff. */
  summary: unknown;
}

const SOURCE_LABELS: Record<string, string> = {
  model: "written by the model",
  fallback: "written by code (the model summary failed)",
};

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

/** The agent's structured handoff, so the person picking up the ticket knows the goal,
 * what was checked and tried, why the agent stopped and what to do next. */
export function HandoffSummary({ handoff, summary }: HandoffSummaryProps) {
  const headingId = useId();
  return (
    <section className="handoff" aria-labelledby={headingId}>
      <h3 id={headingId} className="small-heading">
        Summary
      </h3>
      {isRecord(handoff) ? (
        <HandoffFacts handoff={handoff} />
      ) : (
        <p className="text">{asText(summary) ?? "No summary was attached."}</p>
      )}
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
      <dl className="facts handoff-facts">
        <dt>Customer goal</dt>
        <dd>{asText(handoff.customer_goal) ?? NOT_GIVEN}</dd>
        <dt>Order</dt>
        <dd>{orderId ?? "None named"}</dd>
        <dt>Why the agent stopped</dt>
        <dd>{asText(handoff.stop_reason) ?? NOT_GIVEN}</dd>
        <dt>Suggested next step</dt>
        <dd>{asText(handoff.next_step) ?? NOT_GIVEN}</dd>
        <dt>Trigger</dt>
        <dd>{trigger === null ? NOT_GIVEN : trigger.replace(/_/g, " ")}</dd>
        <dt>Summary</dt>
        <dd>{source === null ? NOT_GIVEN : (SOURCE_LABELS[source] ?? source)}</dd>
      </dl>
      <p className="trace-label">Checked</p>
      {checked.length === 0 ? (
        <p className="hint">Nothing.</p>
      ) : (
        <ul className="handoff-list">
          {checked.map((check, index) => (
            <li key={index}>
              {check.what}: {check.found}
            </li>
          ))}
        </ul>
      )}
      <p className="trace-label">Tried</p>
      {tried.length === 0 ? (
        <p className="hint">Nothing.</p>
      ) : (
        <ul className="handoff-list">
          {tried.map((attempt, index) => (
            <li key={index}>
              {attempt.action}: {attempt.result}
              {attempt.decision !== null && (
                <>
                  {" "}
                  <span className={`badge decision decision-${attempt.decision}`}>{attempt.decision}</span>
                </>
              )}
              {attempt.reason !== null && <span className="handoff-reason">{attempt.reason}</span>}
            </li>
          ))}
        </ul>
      )}
    </>
  );
}
