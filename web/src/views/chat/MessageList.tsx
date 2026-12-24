import type { ReactNode } from "react";
import type { ThreadItem, TurnTrace as Trace } from "../../lib/turns.ts";
import { formatDateTime } from "../../lib/time.ts";
import { TurnTrace } from "./TurnTrace.tsx";
import type { LiveStep, PendingTurn, UsedMemory } from "./useChatSession.ts";

const LABELS: Record<ThreadItem["kind"], string> = {
  user: "You",
  assistant: "Agent",
  human: "Support team",
};

interface MessageListProps {
  items: ThreadItem[];
  traces: ReadonlyMap<number, Trace>;
  memories: ReadonlyMap<number, UsedMemory[]>;
  pending: PendingTurn | null;
  /** Finished turns whose transcript could not be read: shown as streamed, no longer live. */
  unconfirmed: readonly PendingTurn[];
}

const NO_MEMORIES: readonly UsedMemory[] = [];

/**
 * The thread. Each sender has its own label and style, and every agent reply carries the
 * trace of its turn. A turn that ended without a reply (an error) still shows its trace,
 * after the customer's message, so no tool call is hidden.
 */
export function MessageList({ items, traces, memories, pending, unconfirmed }: MessageListProps) {
  const repliedTurns = new Set(
    items.filter((item) => item.kind === "assistant" && item.turnIndex !== null).map((item) => item.turnIndex),
  );
  const memoriesFor = (turnIndex: number): readonly UsedMemory[] => memories.get(turnIndex) ?? NO_MEMORIES;

  if (items.length === 0 && pending === null && unconfirmed.length === 0) {
    return null;
  }

  return (
    <ol className="messages" aria-label="Conversation">
      {items.map((item) => {
        const turn = item.turnIndex;
        const showTrace = turn !== null && item.kind === "assistant";
        const orphanTrace =
          turn !== null &&
          item.kind === "user" &&
          !repliedTurns.has(turn) &&
          (traces.has(turn) || memoriesFor(turn).length > 0) &&
          pending?.turnIndex !== turn;
        return [
          <Bubble key={`${item.kind}-${item.entry.id}`} kind={item.kind} text={item.entry.text ?? ""} time={item.entry.created_at}>
            {showTrace && <TurnTrace trace={traces.get(turn)} memories={memoriesFor(turn)} />}
          </Bubble>,
          orphanTrace && (
            <li key={`trace-${item.entry.id}`} className="message message-trace-only">
              <p className="message-label">No reply for this message</p>
              <TurnTrace trace={traces.get(turn)} memories={memoriesFor(turn)} />
            </li>
          ),
        ];
      })}
      {unconfirmed.map((turn) => (
        <PendingRows key={`unconfirmed-${turn.turnIndex}`} pending={turn} live={false} />
      ))}
      {pending !== null && <PendingRows pending={pending} live />}
    </ol>
  );
}

interface BubbleProps {
  kind: ThreadItem["kind"];
  text: string;
  time?: string | undefined;
  /** True only for a row that arrives live in this view: it fades and rises in once.
   * Rows read from the transcript never do, so nothing moves when the thread reloads. */
  entering?: boolean;
  children?: ReactNode;
}

function Bubble({ kind, text, time, entering, children }: BubbleProps) {
  return (
    <li className={`message message-${kind}${entering === true ? " message-enter" : ""}`}>
      <p className="message-label">
        {LABELS[kind]}
        {time !== undefined && <span className="message-time"> · {formatDateTime(time)}</span>}
      </p>
      <p className="message-text">{text}</p>
      {children}
    </li>
  );
}

function stepText(step: LiveStep): string {
  if (!step.done) {
    return `Checking ${step.name}…`;
  }
  return step.ok === true ? `Checked ${step.name}` : `${step.name} failed`;
}

/** The turn in flight: the message at once, each tool step as it starts and ends, then the
 * reply. The full trace replaces this when the transcript is read. A finished turn whose
 * transcript could not be read (`live` false) keeps the same rows, without the live status. */
function PendingRows({ pending, live }: { pending: PendingTurn; live: boolean }) {
  return (
    <>
      <Bubble kind="user" text={pending.text} entering={live} />
      {(live || pending.steps.length > 0) && (
        <li className={live ? "live-steps live-steps-enter" : "live-steps"}>
          <ul role={live ? "status" : undefined} aria-label={live ? "Agent progress" : "Tools used"}>
            {pending.steps.map((step, index) => (
              <li key={`${step.callId}-${index}`}>{stepText(step)}</li>
            ))}
            {live && pending.reply === null && pending.steps.every((step) => step.done) && <li>Thinking…</li>}
          </ul>
        </li>
      )}
      {pending.reply !== null && <Bubble kind="assistant" text={pending.reply} entering={live} />}
    </>
  );
}
