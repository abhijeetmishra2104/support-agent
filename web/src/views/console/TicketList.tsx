import { useId } from "react";
import { errorMessage } from "../../api/client.ts";
import type { TicketSummary } from "../../api/types.ts";
import { Empty, ErrorMessage, Loading } from "../../components/Status.tsx";
import type { PollResult } from "../../hooks/usePolling.ts";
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

export function TicketList({ tickets, selectedId, onSelect }: TicketListProps) {
  const headingId = useId();
  const list = tickets.data;
  return (
    <section className="panel ticket-list" aria-labelledby={headingId}>
      <h2 id={headingId} className="panel-heading">
        Tickets
      </h2>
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
                className="ticket-item"
                aria-current={ticket.id === selectedId ? "true" : undefined}
                onClick={() => onSelect(ticket.id)}
              >
                <span className="ticket-item-head">
                  <span className="ticket-number">Ticket #{ticket.id}</span>{" "}
                  <span className={`badge ticket-${ticket.status}`}>{ticket.status}</span>
                </span>
                <span className="ticket-reason">{ticket.reason}</span>
                <span className="hint">
                  Customer #{ticket.customer_id}
                  {ticket.order_id !== null && <> · order {ticket.order_id}</>} · {formatAge(ticket.created_at)}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
