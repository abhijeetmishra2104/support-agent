import { useState } from "react";
import { agentApi } from "../../api/client.ts";
import { SidePanel } from "../../components/SidePanel.tsx";
import { Empty } from "../../components/Status.tsx";
import { ViewHeading } from "../../components/ViewHeading.tsx";
import { usePolling } from "../../hooks/usePolling.ts";
import type { SidePanelControl } from "../../hooks/useSidePanel.ts";
import { TicketDetail } from "./TicketDetail.tsx";
import { TicketList } from "./TicketList.tsx";
import { UsageContent, useUsage } from "./UsagePanel.tsx";

export const TICKET_LIST_POLL_MS = 5_000;

interface ConsoleViewProps {
  focusHeading: boolean;
  panel: SidePanelControl;
}

/** Where a staff member answers escalated tickets and sees the demo's usage: the ticket
 * cards on the left, the open ticket as a reading column, usage in the side panel. It reads
 * and writes them through the agent's console and admin routes, which need a staff
 * session; the store answers only the agent. */
export function ConsoleView({ focusHeading, panel }: ConsoleViewProps) {
  const usage = useUsage();
  const tickets = usePolling(() => agentApi.listTickets(), TICKET_LIST_POLL_MS);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const hasTickets = (tickets.data?.length ?? 0) > 0;

  return (
    <section className="view view-console" aria-labelledby="view-heading">
      <ViewHeading focusOnMount={focusHeading} visuallyHidden>
        Console
      </ViewHeading>
      <div className="console">
        <TicketList tickets={tickets} selectedId={selectedId} onSelect={setSelectedId} />
        <div className="console-reading">
          {selectedId !== null ? (
            <TicketDetail key={selectedId} ticketId={selectedId} onChanged={tickets.refresh} />
          ) : (
            <div className="console-placeholder">
              <span className="placeholder-glyph" aria-hidden="true">
                <svg focusable="false" viewBox="0 0 16 16" width="16" height="16" className="icon">
                  <path d="M2.5 4.5h11v7h-11zM2.5 4.5l5.5 4 5.5-4" />
                </svg>
              </span>
              {hasTickets ? (
                <Empty>Pick a ticket to read the agent's summary and reply.</Empty>
              ) : (
                tickets.data !== undefined && (
                  <p className="hint">When Harbor hands a conversation over, its summary and transcript open here.</p>
                )
              )}
            </div>
          )}
        </div>
      </div>
      {panel.content?.kind === "usage" && (
        <SidePanel title="Usage" open={panel.open} contentKey="usage" onClose={panel.close}>
          <UsageContent usage={usage} />
        </SidePanel>
      )}
    </section>
  );
}
