import { useId } from "react";
import type { HandoffSummary as Handoff } from "../../api/types.ts";

interface HandoffSummaryProps {
  handoff: Handoff | null;
  /** The ticket's plain summary, shown when there is no structured handoff. */
  summary: string;
}

const SOURCE_LABELS: Record<Handoff["source"], string> = {
  model: "written by the model",
  fallback: "written by code (the model summary failed)",
};

/** The agent's structured handoff, so the person picking up the ticket knows the goal,
 * what was checked and tried, why the agent stopped and what to do next. */
export function HandoffSummary({ handoff, summary }: HandoffSummaryProps) {
  const headingId = useId();
  return (
    <section className="handoff" aria-labelledby={headingId}>
      <h3 id={headingId} className="small-heading">
        Summary
      </h3>
      {handoff === null ? (
        <p className="text">{summary}</p>
      ) : (
        <>
          <dl className="facts handoff-facts">
            <dt>Customer goal</dt>
            <dd>{handoff.customer_goal}</dd>
            <dt>Order</dt>
            <dd>{handoff.order_id === null ? "None named" : handoff.order_id}</dd>
            <dt>Why the agent stopped</dt>
            <dd>{handoff.stop_reason}</dd>
            <dt>Suggested next step</dt>
            <dd>{handoff.next_step}</dd>
            <dt>Trigger</dt>
            <dd>{handoff.trigger.replace(/_/g, " ")}</dd>
            <dt>Summary</dt>
            <dd>{SOURCE_LABELS[handoff.source] ?? handoff.source}</dd>
          </dl>
          <p className="trace-label">Checked</p>
          {handoff.checked.length === 0 ? (
            <p className="hint">Nothing.</p>
          ) : (
            <ul className="handoff-list">
              {handoff.checked.map((check, index) => (
                <li key={index}>
                  {check.what}: {check.found}
                </li>
              ))}
            </ul>
          )}
          <p className="trace-label">Tried</p>
          {handoff.tried.length === 0 ? (
            <p className="hint">Nothing.</p>
          ) : (
            <ul className="handoff-list">
              {handoff.tried.map((attempt, index) => (
                <li key={index}>
                  {attempt.action}: {attempt.result}
                  {attempt.decision !== null && (
                    <>
                      {" "}
                      <span className={`badge decision decision-${attempt.decision}`}>{attempt.decision}</span>
                    </>
                  )}
                  {attempt.decision_reason !== null && <span className="handoff-reason">{attempt.decision_reason}</span>}
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </section>
  );
}
