import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { ApiError, errorMessage, agentApi } from "../../api/client.ts";
import type { Ticket } from "../../api/types.ts";
import { ErrorMessage, Loading } from "../../components/Status.tsx";
import { usePolling } from "../../hooks/usePolling.ts";
import { codeWords, prettyJson } from "../../lib/format.ts";
import { asList, asNumber, asText, isRecord } from "../../lib/guards.ts";
import { formatAge, formatDateTime } from "../../lib/time.ts";
import { parseToolOutput } from "../../lib/turns.ts";
import { HandoffSummary } from "./HandoffSummary.tsx";

export const TICKET_POLL_MS = 5_000;
const MAX_REPLY_LENGTH = 5000;

interface TicketDetailProps {
  ticketId: number;
  /** Called after a reply or close, so the list can refresh. */
  onChanged: () => void;
}

interface Override {
  ticket: Ticket;
  basedOn: Ticket | undefined;
}

/** True when the body lacks a part every ticket has: a store at another version, say. The
 * parts that are there are still shown. */
function isIncomplete(ticket: Ticket): boolean {
  const parts: unknown[] = [ticket.transcript, ticket.replies, ticket.notes];
  return parts.some((part) => !Array.isArray(part)) || ticket.handoff === undefined;
}

function updatedTime(ticket: Ticket): number {
  const time = Date.parse(ticket.updated_at);
  return Number.isNaN(time) ? 0 : time;
}

/**
 * Picks what to show: the ticket returned by the last reply or close, until a poll brings a
 * copy at least as new. Without this, a poll that left before the reply was saved would
 * hide the reply until the next one.
 */
function shownTicket(polled: Ticket | undefined, override: Override | null): Ticket | undefined {
  if (override === null) {
    return polled;
  }
  if (polled === undefined || override.basedOn === polled || updatedTime(override.ticket) > updatedTime(polled)) {
    return override.ticket;
  }
  return polled;
}

export function TicketDetail({ ticketId, onChanged }: TicketDetailProps) {
  const [override, setOverride] = useState<Override | null>(null);
  // Polling stops once the ticket is closed, here or already when opened: closing is final,
  // so there is nothing left to wait for. The component is keyed by ticket, so this resets.
  const [closed, setClosed] = useState(false);
  const polled = usePolling(() => agentApi.getTicket(ticketId), closed ? null : TICKET_POLL_MS, String(ticketId));
  const [draft, setDraft] = useState("");
  const [action, setAction] = useState<"reply" | "close" | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const replyId = useId();
  const replyHintId = useId();
  const ticket = shownTicket(polled.data, override);
  // Updated while rendering rather than in an effect, which would cost an extra render.
  if (!closed && ticket?.status === "closed") {
    setClosed(true);
  }

  // The ticket was just picked: start reading at its heading (on a phone, this also
  // scrolls the detail into view below the list).
  useEffect(() => {
    headingRef.current?.focus();
  }, []);

  async function run(kind: "reply" | "close", request: () => Promise<Ticket>): Promise<boolean> {
    const basedOn = polled.data;
    setAction(kind);
    setActionError(null);
    try {
      const updated = await request();
      setOverride({ ticket: updated, basedOn });
      onChanged();
      return true;
    } catch (error: unknown) {
      setActionError(errorMessage(error));
      if (error instanceof ApiError && error.code === "ticket_closed") {
        polled.refresh();
      }
      return false;
    } finally {
      setAction(null);
    }
  }

  async function sendReply(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const body = draft.trim();
    if (body === "" || action !== null) {
      return;
    }
    if (await run("reply", () => agentApi.replyToTicket(ticketId, body))) {
      setDraft("");
    }
  }

  return (
    <article className="ticket-detail" aria-labelledby={`ticket-${ticketId}-heading`}>
      <h2 id={`ticket-${ticketId}-heading`} ref={headingRef} tabIndex={-1} className="ticket-heading">
        Ticket #{ticketId}
      </h2>
      {ticket === undefined && polled.loading && <Loading>Loading the ticket…</Loading>}
      {polled.error !== null && (
        <ErrorMessage
          message={`${ticket === undefined ? "The ticket could not be loaded." : "The ticket could not be refreshed."} ${errorMessage(polled.error)}`}
          onRetry={polled.refresh}
        />
      )}
      {ticket !== undefined && (
        <>
          <TicketFacts ticket={ticket} />
          {isIncomplete(ticket) && (
            <ErrorMessage message="Part of this ticket came back in an unexpected shape, so some sections may be missing." />
          )}
          <HandoffSummary handoff={ticket.handoff} summary={ticket.summary} />
          <TicketTranscript entries={ticket.transcript} />
          <TicketReplies ticket={ticket} />

          {actionError !== null && <ErrorMessage message={actionError} />}
          {ticket.status === "open" ? (
            <form className="composer reply-form" onSubmit={(event) => void sendReply(event)}>
              <label htmlFor={replyId} className="visually-hidden">
                Reply to the customer
              </label>
              <textarea
                id={replyId}
                value={draft}
                rows={3}
                maxLength={MAX_REPLY_LENGTH}
                placeholder="Write a reply to the customer…"
                aria-describedby={replyHintId}
                onChange={(event) => setDraft(event.target.value)}
              />
              <div className="composer-row">
                <p id={replyHintId} className="composer-hint">
                  The reply appears in the customer's chat.
                </p>
                <button
                  type="button"
                  className="quiet"
                  disabled={action !== null}
                  onClick={() => void run("close", () => agentApi.closeTicket(ticketId))}
                >
                  {action === "close" ? "Closing…" : "Close ticket"}
                </button>
                <button type="submit" className="primary" disabled={action !== null || draft.trim() === ""}>
                  {action === "reply" ? "Sending…" : "Send reply"}
                </button>
              </div>
            </form>
          ) : (
            <p className="status status-ok" role="status">
              This ticket is closed{ticket.closed_at !== null ? ` (${formatDateTime(ticket.closed_at)})` : ""}. The
              agent can act on the customer's requests again.
            </p>
          )}
        </>
      )}
    </article>
  );
}

function TicketFacts({ ticket }: { ticket: Ticket }) {
  return (
    <>
      <p className="ticket-meta">
        <span className={`badge ticket-${ticket.status}`}>{ticket.status}</span> Customer #{ticket.customer_id}
        {ticket.order_id !== null && <> · order {ticket.order_id}</>} · opened {formatAge(ticket.created_at)}
      </p>
      <p className="ticket-reason-line text">{codeWords(ticket.reason)}</p>
    </>
  );
}

const ENTRY_LABELS: Record<string, string> = {
  user: "Customer",
  assistant: "Harbor",
  human: "Support team",
};

/** The conversation as it was when the ticket was opened or last noted. */
function TicketTranscript({ entries: raw }: { entries: unknown }) {
  const headingId = useId();
  const entries = asList(raw);
  return (
    <section className="ticket-transcript" aria-labelledby={headingId}>
      <h3 id={headingId} className="small-heading">
        Transcript
      </h3>
      {entries.length === 0 ? (
        <p className="hint">No transcript was attached.</p>
      ) : (
        <ol className="transcript-entries">
          {entries.map((entry, index) => (
            <TranscriptRow key={index} entry={entry} />
          ))}
        </ol>
      )}
    </section>
  );
}

/** One snapshot entry. Every field is checked before use: an entry of the wrong shape shows
 * a placeholder or is skipped, and never takes the view down. */
function TranscriptRow({ entry }: { entry: unknown }) {
  if (!isRecord(entry)) {
    return null;
  }
  const kind = asText(entry.kind);
  switch (kind) {
    case "omitted": {
      const count = asNumber(entry.count);
      return (
        <li className="transcript-omitted">Older steps omitted from this snapshot: {count ?? "some"}.</li>
      );
    }
    case "user":
    case "assistant":
    case "human": {
      const text = asText(entry.text);
      return (
        <li className={`transcript-entry transcript-${kind}`}>
          <p className="message-label">{ENTRY_LABELS[kind]}</p>
          {text === null ? (
            <p className="hint">This message is in an unexpected format and is not shown.</p>
          ) : (
            <p className="message-text">{text}</p>
          )}
        </li>
      );
    }
    case "tool_call":
      return (
        <li className="transcript-entry transcript-tool">
          <details className="details transcript-tool-details">
            <summary>
              Tool call <code>{asText(entry.tool_name) ?? ""}</code>
            </summary>
            <pre>{prettyJson(asText(entry.arguments) ?? "")}</pre>
          </details>
        </li>
      );
    case "tool_result": {
      const output = asText(entry.output);
      const decision = parseToolOutput(output).decision;
      return (
        <li className="transcript-entry transcript-tool">
          <details className="details transcript-tool-details">
            <summary>
              Tool result <code>{asText(entry.tool_name) ?? ""}</code>
              {decision !== null && (
                <>
                  {" "}
                  <span className={`badge decision decision-${decision}`}>{decision}</span>
                </>
              )}
            </summary>
            <pre>{prettyJson(output ?? "")}</pre>
          </details>
        </li>
      );
    }
    case "handoff": {
      // The snapshot is taken before the ticket exists, so it carries no ticket number; the
      // ticket is the one on screen. The trigger says why the agent handed off.
      const trigger = asText(entry.trigger);
      return (
        <li className="transcript-entry transcript-handoff">
          Escalation{trigger !== null && <> ({trigger.replace(/_/g, " ")})</>}
        </li>
      );
    }
    default:
      // The store keeps whatever JSON it was sent; kinds this UI does not know are skipped.
      return null;
  }
}

interface Message {
  key: string;
  body: string;
  createdAt: string | null;
}

/** Replies and notes with a readable body; any other entry is skipped. */
function messages(raw: unknown, prefix: string): Message[] {
  return asList(raw).flatMap((item, index) => {
    if (!isRecord(item)) {
      return [];
    }
    const body = asText(item.body);
    const id = asNumber(item.id);
    return body === null ? [] : [{ key: `${prefix}-${id ?? `at-${index}`}`, body, createdAt: asText(item.created_at) }];
  });
}

function stamp(createdAt: string | null): string {
  return createdAt === null ? "" : ` · ${formatDateTime(createdAt)}`;
}

function TicketReplies({ ticket }: { ticket: Ticket }) {
  const headingId = useId();
  const replies = messages(ticket.replies, "reply");
  const notes = messages(ticket.notes, "note");
  return (
    <section className="ticket-replies" aria-labelledby={headingId}>
      <h3 id={headingId} className="small-heading">
        Replies and notes
      </h3>
      {replies.length === 0 && notes.length === 0 && <p className="hint">No replies or notes yet.</p>}
      {replies.length > 0 && (
        <ol className="transcript-entries">
          {replies.map((reply) => (
            <li key={reply.key} className="transcript-entry transcript-human">
              <p className="message-label">Reply{stamp(reply.createdAt)}</p>
              <p className="message-text">{reply.body}</p>
            </li>
          ))}
        </ol>
      )}
      {notes.length > 0 && (
        <ol className="transcript-entries">
          {notes.map((note) => (
            <li key={note.key} className="transcript-entry transcript-note">
              <p className="message-label">Note from the agent{stamp(note.createdAt)}</p>
              <p className="message-text">{note.body}</p>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
