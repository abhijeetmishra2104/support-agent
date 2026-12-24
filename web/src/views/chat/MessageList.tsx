import type { ReactNode } from "react";
import { HarborMark } from "../../components/HarborMark.tsx";
import type { SidePanelControl } from "../../hooks/useSidePanel.ts";
import { safeToolName, summariseTurn } from "../../lib/stepTitles.ts";
import type { ThreadItem, TurnTrace } from "../../lib/turns.ts";
import { formatDateTime } from "../../lib/time.ts";
import { EscalationBanner } from "./EscalationBanner.tsx";
import { StepsPill } from "./StepsPill.tsx";
import type { LiveStep, PendingTurn, UsedMemory } from "./useChatSession.ts";

const LABELS: Record<ThreadItem["kind"], string> = {
  user: "You",
  assistant: "Harbor",
  human: "Support team",
};

/** Where the handoff callout goes: under the reply of the turn that handed over. */
export interface EscalationPlacement {
  ticketId: number | null;
  turnIndex: number | null;
}

interface MessageListProps {
  items: ThreadItem[];
  traces: ReadonlyMap<number, TurnTrace>;
  memories: ReadonlyMap<number, UsedMemory[]>;
  pending: PendingTurn | null;
  /** Finished turns whose transcript could not be read: shown as streamed, no longer live. */
  unconfirmed: readonly PendingTurn[];
  conversationId: number | null;
  panel: SidePanelControl;
  /** Set while the conversation has an open ticket and a turn recorded the handoff. */
  escalation: EscalationPlacement | null;
}

const NO_MEMORIES: readonly UsedMemory[] = [];

/**
 * The thread. The customer writes on the right in a soft bubble; Harbor answers on the
 * left as plain text beside its mark, and the support team beside a person. Under each
 * of Harbor's replies a pill says what it did and opens the steps in the side panel. A
 * turn that ended without a reply (an error) still gets its pill, after the customer's
 * message, so no tool call is hidden.
 */
export function MessageList({
  items,
  traces,
  memories,
  pending,
  unconfirmed,
  conversationId,
  panel,
  escalation,
}: MessageListProps) {
  const memoriesFor = (turnIndex: number): readonly UsedMemory[] => memories.get(turnIndex) ?? NO_MEMORIES;
  // The last reply of each turn carries the turn's pill and, for the handoff turn, the callout.
  const lastReply = new Map<number, number>();
  items.forEach((item, index) => {
    if (item.kind === "assistant" && item.turnIndex !== null) {
      lastReply.set(item.turnIndex, index);
    }
  });
  const hasOrphanRow = (turn: number): boolean =>
    !lastReply.has(turn) && (traces.has(turn) || memoriesFor(turn).length > 0) && pending?.turnIndex !== turn;
  const calloutTurn = escalation?.turnIndex ?? null;
  const calloutPlaced = calloutTurn !== null && (lastReply.has(calloutTurn) || hasOrphanRow(calloutTurn));

  if (items.length === 0 && pending === null && unconfirmed.length === 0 && escalation === null) {
    return null;
  }

  const callout = escalation === null ? null : <EscalationBanner ticketId={escalation.ticketId} />;

  function pillFor(turn: number): ReactNode {
    const summary = summariseTurn(traces.get(turn), memoriesFor(turn).length);
    if (summary === null || conversationId === null) {
      return null;
    }
    return <StepsPill panel={panel} content={{ kind: "steps", conversationId, turnIndex: turn }} summary={summary} />;
  }

  return (
    <ol className="messages" aria-label="Conversation">
      {items.map((item, index) => {
        const turn = item.turnIndex;
        const key = `${item.kind}-${item.entry.id}`;
        if (item.kind === "assistant" && turn !== null && lastReply.get(turn) === index) {
          return (
            <Message key={key} kind="assistant" text={item.entry.text ?? ""} time={item.entry.created_at}>
              {pillFor(turn)}
              {calloutTurn === turn && callout}
            </Message>
          );
        }
        const message = <Message key={key} kind={item.kind} text={item.entry.text ?? ""} time={item.entry.created_at} />;
        if (item.kind !== "user" || turn === null || !hasOrphanRow(turn)) {
          return message;
        }
        return [
          message,
          <li key={`orphan-${item.entry.id}`} className="message message-orphan">
            <span className="message-avatar" aria-hidden="true" />
            <div className="message-body">
              <p className="message-label">No reply for this message</p>
              {pillFor(turn)}
              {calloutTurn === turn && callout}
            </div>
          </li>,
        ];
      })}
      {unconfirmed.map((turn) => (
        <PendingRows key={`unconfirmed-${turn.turnIndex}`} pending={turn} live={false} />
      ))}
      {pending !== null && <PendingRows pending={pending} live />}
      {escalation !== null && !calloutPlaced && <li className="message message-callout">{callout}</li>}
    </ol>
  );
}

interface MessageProps {
  kind: ThreadItem["kind"];
  text: string;
  time?: string | undefined;
  /** True only for a row that arrives live in this view: it fades and rises in once.
   * Rows read from the transcript never do, so nothing moves when the thread reloads. */
  entering?: boolean;
  children?: ReactNode;
}

function Avatar({ kind }: { kind: ThreadItem["kind"] }) {
  if (kind === "assistant") {
    return (
      <span className="message-avatar">
        <HarborMark labelled={false} />
      </span>
    );
  }
  return (
    <span className="message-avatar message-avatar-person" aria-hidden="true">
      <svg focusable="false" viewBox="0 0 16 16" width="16" height="16" className="icon">
        <circle cx="8" cy="5.5" r="2.5" />
        <path d="M3.5 13.5c.6-2.4 2.4-3.8 4.5-3.8s3.9 1.4 4.5 3.8" />
      </svg>
    </span>
  );
}

function Message({ kind, text, time, entering, children }: MessageProps) {
  const className = `message message-${kind}${entering === true ? " message-enter" : ""}`;
  const stamp = time === undefined ? null : formatDateTime(time);
  if (kind === "user") {
    // The customer's own messages need no name on screen; it stays for screen readers.
    return (
      <li className={className}>
        <p className="message-label">
          <span className="visually-hidden">{LABELS.user}</span>
          {stamp !== null && (
            <span className="message-time">
              <span className="visually-hidden"> · </span>
              {stamp}
            </span>
          )}
        </p>
        <p className="message-text">{text}</p>
      </li>
    );
  }
  return (
    <li className={className}>
      <Avatar kind={kind} />
      <div className="message-body">
        <p className="message-label">
          <span className="message-sender">{LABELS[kind]}</span>
          {stamp !== null && <span className="message-time"> · {stamp}</span>}
        </p>
        <p className="message-text">{text}</p>
        {children}
      </div>
    </li>
  );
}

/** The streamed tool name is written by the model, so it is shown only when it is a plain
 * tool name; anything else reads "an unknown tool". */
function stepText(step: LiveStep): string {
  const name = safeToolName(step.name);
  if (!step.done) {
    return `Checking ${name}…`;
  }
  return step.ok === true ? `Checked ${name}` : `${name} failed`;
}

function stepState(step: LiveStep): string {
  if (!step.done) {
    return "running";
  }
  return step.ok === true ? "ok" : "failed";
}

/** The turn in flight: the message at once, each tool step as it starts and ends, then the
 * reply. The pill replaces the steps when the transcript is read. A finished turn whose
 * transcript could not be read (`live` false) keeps the same rows, without the live status. */
function PendingRows({ pending, live }: { pending: PendingTurn; live: boolean }) {
  return (
    <>
      <Message kind="user" text={pending.text} entering={live} />
      {(live || pending.steps.length > 0) && (
        <li className={live ? "live-steps live-steps-enter" : "live-steps"}>
          {/* Harbor's mark beside its work until the reply, which then carries it. */}
          <span className="message-avatar">{pending.reply === null && <HarborMark labelled={false} />}</span>
          <ul role={live ? "status" : undefined} aria-label={live ? "Agent progress" : "Tools used"}>
            {pending.steps.map((step, index) => (
              <li key={`${step.callId}-${index}`} data-state={stepState(step)}>
                {stepText(step)}
              </li>
            ))}
            {live && pending.reply === null && pending.steps.every((step) => step.done) && (
              <li data-state="thinking">Thinking…</li>
            )}
          </ul>
        </li>
      )}
      {pending.reply !== null && <Message kind="assistant" text={pending.reply} entering={live} />}
    </>
  );
}
