import type { TranscriptEntry } from "../../api/types.ts";
import { prettyJson, plural } from "../../lib/format.ts";
import type { ToolStep, TurnTrace as Trace } from "../../lib/turns.ts";
import type { UsedMemory } from "./useChatSession.ts";

interface TurnTraceProps {
  trace: Trace | undefined;
  memories: readonly UsedMemory[];
}

const SOURCE_LABELS: Record<UsedMemory["source"], string> = {
  context: "given at the start of the turn",
  search: "found by search",
};

function summaryText(steps: number, memories: number, handoffs: number): string {
  const parts = [plural(steps, "tool call", "tool calls"), plural(memories, "memory used", "memories used")];
  if (handoffs > 0) {
    parts.push("escalated");
  }
  return `Trace: ${parts.join(", ")}`;
}

/**
 * What the agent did behind one reply: each tool call with its arguments and result, any
 * policy decision with its reason, the memories it was given, and any escalation. A native
 * <details>, so it opens with Enter or Space without extra script.
 */
export function TurnTrace({ trace, memories }: TurnTraceProps) {
  const steps = trace?.steps ?? [];
  const handoffs = trace?.handoffs ?? [];
  return (
    <details className="trace">
      <summary>{summaryText(steps.length, memories.length, handoffs.length)}</summary>
      <div className="trace-body">
        {steps.length === 0 && memories.length === 0 && handoffs.length === 0 && (
          <p className="hint">No tools were called and no memories were used.</p>
        )}
        {memories.length > 0 && <MemoriesUsed memories={memories} />}
        {steps.length > 0 && (
          <ol className="trace-steps">
            {steps.map((step, index) => (
              <TraceStep key={`${step.callId}-${index}`} step={step} />
            ))}
          </ol>
        )}
        {handoffs.map((handoff) => (
          <HandoffLine key={handoff.id} handoff={handoff} />
        ))}
      </div>
    </details>
  );
}

function MemoriesUsed({ memories }: { memories: readonly UsedMemory[] }) {
  return (
    <div className="trace-section">
      <p className="trace-label">Memories used</p>
      <ul className="trace-memories">
        {memories.map(({ source, memory }) => (
          <li key={memory.id}>
            <span className="badge">{memory.type}</span> <span className="text">{memory.text}</span>{" "}
            <span className="hint">({SOURCE_LABELS[source]})</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function resultLabel(step: ToolStep): string {
  if (step.output === null) {
    return "no result";
  }
  if (step.ok === null) {
    return "unreadable result";
  }
  return step.ok ? "ok" : "failed";
}

function TraceStep({ step }: { step: ToolStep }) {
  const outcome = resultLabel(step);
  return (
    <li className="trace-step">
      <p className="trace-step-head">
        <code>{step.name}</code> <span className={`badge result-${outcome.replace(" ", "-")}`}>{outcome}</span>
        {step.decision !== null && (
          <>
            {" "}
            <span className={`badge decision decision-${step.decision}`}>{step.decision}</span>
          </>
        )}
      </p>
      {step.reason !== null && <p className="trace-reason">Reason: {step.reason}</p>}
      <p className="trace-label">Arguments</p>
      <pre>{step.arguments === "" ? "(none)" : prettyJson(step.arguments)}</pre>
      <p className="trace-label">Result</p>
      <pre>{step.output === null ? "(no result recorded)" : prettyJson(step.output)}</pre>
    </li>
  );
}

function HandoffLine({ handoff }: { handoff: TranscriptEntry }) {
  const action = handoff.action === "noted" ? "added to" : "opened";
  return (
    <p className="trace-handoff">
      Escalation: {action} ticket #{handoff.ticket_id ?? "?"}
      {handoff.trigger !== null && handoff.trigger !== undefined && <> ({handoff.trigger.replace(/_/g, " ")})</>}
    </p>
  );
}
