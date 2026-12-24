import { useState } from "react";
import { agentApi } from "../../api/client.ts";
import { Empty } from "../../components/Status.tsx";
import { ViewHeading } from "../../components/ViewHeading.tsx";
import { usePolling } from "../../hooks/usePolling.ts";
import { TicketDetail } from "./TicketDetail.tsx";
import { TicketList } from "./TicketList.tsx";
import { UsagePanel } from "./UsagePanel.tsx";

export const TICKET_LIST_POLL_MS = 5_000;

interface ConsoleViewProps {
  focusHeading: boolean;
}

/** Where a staff member answers escalated tickets and sees the demo's usage. It reads and
 * writes them through the agent's console and admin routes, which need a staff session; the
 * store answers only the agent. */
export function ConsoleView({ focusHeading }: ConsoleViewProps) {
  const tickets = usePolling(() => agentApi.listTickets(), TICKET_LIST_POLL_MS);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const hasTickets = (tickets.data?.length ?? 0) > 0;

  return (
    <section className="view view-console" aria-labelledby="view-heading">
      <ViewHeading focusOnMount={focusHeading}>Console</ViewHeading>
      <UsagePanel />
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
