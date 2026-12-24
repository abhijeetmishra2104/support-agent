import { useId } from "react";
import { errorMessage } from "../../api/client.ts";
import type { TicketSummary } from "../../api/types.ts";
import { Empty, ErrorMessage, Loading } from "../../components/Status.tsx";
import type { PollResult } from "../../hooks/usePolling.ts";
import { codeWords } from "../../lib/format.ts";
import { formatAge } from "../../lib/time.ts";

interface TicketListProps {
  tickets: PollResult<TicketSummary[]>;
  selectedId: number | null;
  onSelect: (ticketId: number) => void;
}

function createdTime(ticket: TicketSummary): number {
  const time = Date.parse(ticket.created_at);
  return Number.isNaN(time) ? 0 : time;
}

/** Open tickets first, the newest first within each group: the ones waiting on a person
 * are always at the top. */
export function sortTickets(tickets: readonly TicketSummary[]): TicketSummary[] {
  return [...tickets].sort((a, b) => {
    const open = Number(b.status === "open") - Number(a.status === "open");
    return open !== 0 ? open : createdTime(b) - createdTime(a);
  });
}

/** A neutral person, since the ticket list carries no customer name. */
function PersonGlyph() {
  return (
    <span className="ticket-avatar" aria-hidden="true">
      <svg focusable="false" viewBox="0 0 16 16" width="16" height="16" className="icon">
        <circle cx="8" cy="5.5" r="2.5" />
        <path d="M3.5 13.5c.6-2.4 2.4-3.8 4.5-3.8s3.9 1.4 4.5 3.8" />
      </svg>
    </span>
  );
}

export function TicketList({ tickets, selectedId, onSelect }: TicketListProps) {
  const headingId = useId();
  const list = tickets.data;
  const open = list?.filter((ticket) => ticket.status === "open").length ?? 0;
  return (
    <section className="ticket-list" aria-labelledby={headingId}>
      <div className="ticket-list-head">
        <h2 id={headingId} className="ticket-list-title">
          Tickets
        </h2>
        {list !== undefined && list.length > 0 && <span className="ticket-count">{open} open</span>}
      </div>
      {tickets.loading && <Loading>Loading tickets…</Loading>}
      {tickets.error !== null && (
        <ErrorMessage message={`Tickets could not be loaded. ${errorMessage(tickets.error)}`} onRetry={tickets.refresh} />
      )}
      {list !== undefined && list.length === 0 && (
        <Empty>No tickets yet. Conversations the agent escalates appear here.</Empty>
      )}
      {list !== undefined && list.length > 0 && (
        <ul className="ticket-items">
          {sortTickets(list).map((ticket) => (
            <li key={ticket.id}>
              <button
                type="button"
                className="ticket-card"
                aria-current={ticket.id === selectedId ? "true" : undefined}
                onClick={() => onSelect(ticket.id)}
              >
                <PersonGlyph />
                <span className="ticket-customer">Customer #{ticket.customer_id}</span>{" "}
                <span className="ticket-age">{formatAge(ticket.created_at)}</span>{" "}
                <span className="ticket-preview">
                  Ticket #{ticket.id}
                  {ticket.order_id !== null && <> · order {ticket.order_id}</>} ·{" "}
                  <span className={`ticket-status ticket-status-${ticket.status}`}>{ticket.status}</span>
                </span>{" "}
                <span className="ticket-reason">{codeWords(ticket.reason)}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
