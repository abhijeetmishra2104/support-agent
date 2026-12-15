import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { ApiError, errorMessage, storeApi } from "../../api/client.ts";
import type { Ticket, TicketTranscriptEntry } from "../../api/types.ts";
import { ErrorMessage, Loading } from "../../components/Status.tsx";
import { usePolling } from "../../hooks/usePolling.ts";
import { prettyJson } from "../../lib/format.ts";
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
  const polled = usePolling(() => storeApi.getTicket(ticketId), TICKET_POLL_MS, String(ticketId));
  const [override, setOverride] = useState<Override | null>(null);
  const [draft, setDraft] = useState("");
  const [action, setAction] = useState<"reply" | "close" | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const replyId = useId();
  const ticket = shownTicket(polled.data, override);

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
    if (await run("reply", () => storeApi.replyToTicket(ticketId, body))) {
      setDraft("");
    }
  }

  return (
    <article className="panel ticket-detail" aria-labelledby={`ticket-${ticketId}-heading`}>
      <h2 id={`ticket-${ticketId}-heading`} ref={headingRef} tabIndex={-1} className="panel-heading">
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
          <HandoffSummary handoff={ticket.handoff} summary={ticket.summary} />
          <TicketTranscript entries={ticket.transcript} />
          <TicketReplies ticket={ticket} />

          {actionError !== null && <ErrorMessage message={actionError} />}
          {ticket.status === "open" ? (
            <div className="ticket-actions">
              <form className="reply-form" onSubmit={(event) => void sendReply(event)}>
                <label htmlFor={replyId}>Reply to the customer</label>
                <textarea
                  id={replyId}
                  value={draft}
                  rows={3}
                  maxLength={MAX_REPLY_LENGTH}
                  onChange={(event) => setDraft(event.target.value)}
                />
                <p className="hint">The reply appears in the customer's chat.</p>
                <div className="toolbar">
                  <button type="submit" className="primary" disabled={action !== null || draft.trim() === ""}>
                    {action === "reply" ? "Sending…" : "Send reply"}
                  </button>
                  <button
                    type="button"
                    disabled={action !== null}
                    onClick={() => void run("close", () => storeApi.closeTicket(ticketId))}
                  >
                    {action === "close" ? "Closing…" : "Close ticket"}
                  </button>
                </div>
              </form>
            </div>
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
      <p className="ticket-reason-line">
        <span className={`badge ticket-${ticket.status}`}>{ticket.status}</span>{" "}
        <span className="text">{ticket.reason}</span>
      </p>
      <p className="hint">
        Customer #{ticket.customer_id}
        {ticket.order_id !== null && <> · order {ticket.order_id}</>} · opened {formatAge(ticket.created_at)}
      </p>
    </>
  );
}

const ENTRY_LABELS: Record<string, string> = {
  user: "Customer",
  assistant: "Agent",
  human: "Support team",
};

/** The conversation as it was when the ticket was opened or last noted. */
function TicketTranscript({ entries }: { entries: TicketTranscriptEntry[] }) {
  const headingId = useId();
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

function TranscriptRow({ entry }: { entry: TicketTranscriptEntry }) {
  switch (entry.kind) {
    case "omitted":
      return (
        <li className="transcript-omitted">
          Older steps omitted from this snapshot: {entry.count ?? "some"}.
        </li>
      );
    case "user":
    case "assistant":
    case "human":
      return (
        <li className={`transcript-entry transcript-${entry.kind}`}>
          <p className="message-label">{ENTRY_LABELS[entry.kind]}</p>
          <p className="message-text">{entry.text ?? ""}</p>
        </li>
      );
    case "tool_call":
      return (
        <li className="transcript-entry transcript-tool">
          <p className="message-label">
            Tool call <code>{entry.tool_name ?? ""}</code>
          </p>
          <pre>{prettyJson(entry.arguments ?? "")}</pre>
        </li>
      );
    case "tool_result": {
      const decision = parseToolOutput(entry.output ?? null).decision;
      return (
        <li className="transcript-entry transcript-tool">
          <p className="message-label">
            Tool result <code>{entry.tool_name ?? ""}</code>
            {decision !== null && (
              <>
                {" "}
                <span className={`badge decision decision-${decision}`}>{decision}</span>
              </>
            )}
          </p>
          <pre>{prettyJson(entry.output ?? "")}</pre>
        </li>
      );
    }
    case "handoff":
      return (
        <li className="transcript-entry transcript-handoff">
          Escalated to ticket #{entry.ticket_id ?? "?"}
          {entry.trigger !== undefined && <> ({entry.trigger.replace(/_/g, " ")})</>}
        </li>
      );
    default:
      // The store keeps whatever JSON it was sent; kinds this UI does not know are skipped.
      return null;
  }
}

function TicketReplies({ ticket }: { ticket: Ticket }) {
  const headingId = useId();
  return (
    <section className="ticket-replies" aria-labelledby={headingId}>
      <h3 id={headingId} className="small-heading">
        Replies and notes
      </h3>
      {ticket.replies.length === 0 && ticket.notes.length === 0 && <p className="hint">No replies or notes yet.</p>}
      {ticket.replies.length > 0 && (
        <ol className="transcript-entries">
          {ticket.replies.map((reply) => (
            <li key={`reply-${reply.id}`} className="transcript-entry transcript-human">
              <p className="message-label">Reply · {formatDateTime(reply.created_at)}</p>
              <p className="message-text">{reply.body}</p>
            </li>
          ))}
        </ol>
      )}
      {ticket.notes.length > 0 && (
        <ol className="transcript-entries">
          {ticket.notes.map((note) => (
            <li key={`note-${note.id}`} className="transcript-entry transcript-note">
              <p className="message-label">Note from the agent · {formatDateTime(note.created_at)}</p>
              <p className="message-text">{note.body}</p>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
