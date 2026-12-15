import { useState } from "react";
import { storeApi } from "../../api/client.ts";
import { Empty } from "../../components/Status.tsx";
import { ViewHeading } from "../../components/ViewHeading.tsx";
import { usePolling } from "../../hooks/usePolling.ts";
import { TicketDetail } from "./TicketDetail.tsx";
import { TicketList } from "./TicketList.tsx";

export const TICKET_LIST_POLL_MS = 5_000;

interface ConsoleViewProps {
  focusHeading: boolean;
}

/** Where a person answers escalated tickets. Talks only to the store, so it keeps working
 * when the agent API is down. */
export function ConsoleView({ focusHeading }: ConsoleViewProps) {
  const tickets = usePolling(() => storeApi.listTickets(), TICKET_LIST_POLL_MS);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const hasTickets = (tickets.data?.length ?? 0) > 0;

  return (
    <section className="view" aria-labelledby="view-heading">
      <ViewHeading focusOnMount={focusHeading}>Console</ViewHeading>
      <div className="console-layout">
        <TicketList tickets={tickets} selectedId={selectedId} onSelect={setSelectedId} />
        {selectedId !== null ? (
          <TicketDetail key={selectedId} ticketId={selectedId} onChanged={tickets.refresh} />
        ) : (
          hasTickets && <Empty>Pick a ticket to read the agent's summary and reply.</Empty>
        )}
      </div>
    </section>
  );
}
