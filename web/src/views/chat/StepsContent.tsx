import type { TranscriptEntry } from "../../api/types.ts";
import { codeWords, plural, prettyJson } from "../../lib/format.ts";
import { stepMarker, stepTitle } from "../../lib/stepTitles.ts";
import type { ToolStep, TurnTrace } from "../../lib/turns.ts";
import type { UsedMemory } from "./useChatSession.ts";

interface StepsContentProps {
  trace: TurnTrace | undefined;
  memories: readonly UsedMemory[];
}

const SOURCE_LABELS: Record<UsedMemory["source"], string> = {
  context: "given at the start of the turn",
  search: "found by search",
};

/** A policy's reason is shown under the title; any other message (a failed lookup's error,
 * say) is the tool's own output and stays in Details with the raw result. */
function hasPolicyReason(step: ToolStep): boolean {
  return step.reason !== null && (step.decision === "Denied" || step.decision === "MustEscalate");
}

/**
 * What Harbor did behind one reply, in the side panel: each step as a plain-language
 * title with the policy's reason and the tool's name, the raw arguments and result behind
 * a native "Details" disclosure, then the notes it used, then any handoff. Everything the
 * model or a tool wrote is rendered as text.
 */
export function StepsContent({ trace, memories }: StepsContentProps) {
  const steps = trace?.steps ?? [];
  const handoffs = trace?.handoffs ?? [];
  return (
    <div className="steps">
      <p className="steps-meta">
        {plural(steps.length, "step", "steps")} · {plural(memories.length, "note used", "notes used")}
      </p>
      {steps.length > 0 && (
        <ol className="timeline">
          {steps.map((step, index) => (
            <StepItem key={`${step.callId}-${index}`} step={step} />
          ))}
        </ol>
      )}
      {memories.length > 0 && <NotesUsed memories={memories} />}
      {handoffs.map((handoff) => (
        <HandoffLine key={handoff.id} handoff={handoff} />
      ))}
    </div>
  );
}

function StepItem({ step }: { step: ToolStep }) {
  return (
    <li className="timeline-item" data-outcome={stepMarker(step)}>
      <span className="timeline-dot" aria-hidden="true" />
      <div className="timeline-body">
        <p className="timeline-title">{stepTitle(step)}</p>
        {hasPolicyReason(step) && <p className="timeline-reason">{step.reason}</p>}
        <p className="timeline-tool">
          <code>{step.name === "" ? "(unnamed tool)" : step.name}</code>
        </p>
        <details className="details">
          <summary>Details</summary>
          <div className="details-body">
            <p className="details-label">Arguments</p>
            <pre>{step.arguments === "" ? "(none)" : prettyJson(step.arguments)}</pre>
            <p className="details-label">Result</p>
            <pre>{step.output === null ? "(no result recorded)" : prettyJson(step.output)}</pre>
          </div>
        </details>
      </div>
    </li>
  );
}

function NotesUsed({ memories }: { memories: readonly UsedMemory[] }) {
  return (
    <section className="notes-used" aria-label="Notes used">
      <h3 className="small-heading">Notes used</h3>
      <ul className="note-list">
        {memories.map(({ source, memory }) => (
          <li key={memory.id} className="note-item">
            <span className="badge">{memory.type}</span>
            <span className="text">{memory.text}</span>
            <span className="hint">{SOURCE_LABELS[source]}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function HandoffLine({ handoff }: { handoff: TranscriptEntry }) {
  const ticket = `ticket #${handoff.ticket_id ?? "?"}`;
  const trigger = handoff.trigger ?? null;
  return (
    <p className="steps-handoff">
      <span className="steps-handoff-title">
        {handoff.action === "noted" ? `Added to ${ticket}` : `Handed to a person · ${ticket}`}
      </span>
      {trigger !== null && <span className="hint">{codeWords(trigger)}</span>}
    </p>
  );
}
