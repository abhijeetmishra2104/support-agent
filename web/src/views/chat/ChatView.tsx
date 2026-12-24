import { useEffect, useRef } from "react";
import { agentApi } from "../../api/client.ts";
import { HarborMark } from "../../components/HarborMark.tsx";
import { Empty, ErrorMessage, Loading } from "../../components/Status.tsx";
import { SidePanel } from "../../components/SidePanel.tsx";
import { ViewHeading } from "../../components/ViewHeading.tsx";
import { usePolling } from "../../hooks/usePolling.ts";
import type { SidePanelControl } from "../../hooks/useSidePanel.ts";
import { plural } from "../../lib/format.ts";
import { buildThread, type ThreadItem, type TurnTrace } from "../../lib/turns.ts";
import { Composer } from "./Composer.tsx";
import { EscalationBanner } from "./EscalationBanner.tsx";
import { MessageList } from "./MessageList.tsx";
import { OrdersContent } from "./OrdersPanel.tsx";
import { StepsContent } from "./StepsContent.tsx";
import { Suggestions } from "./Suggestions.tsx";
import type { ChatSession, EndState } from "./useChatSession.ts";

interface ChatViewProps {
  focusHeading: boolean;
  /** The signed-in customer. */
  customerId: number;
  /** Owned by App, so the thread outlives this view. */
  session: ChatSession;
  panel: SidePanelControl;
}

export function ChatView({ focusHeading, customerId, session, panel }: ChatViewProps) {
  // Orders are read once per customer and again after each turn, since a turn can refund
  // or change an order. The agent serves them, for the signed-in customer only.
  const orders = usePolling(() => agentApi.listOrders(customerId), null, String(customerId));
  const { refresh: refreshOrders } = orders;
  const turnsFinished = session.turnsFinished;
  const seenTurns = useRef(turnsFinished);
  useEffect(() => {
    // Only turns that finish while the view is open; on mount the first load is enough.
    if (turnsFinished !== seenTurns.current) {
      seenTurns.current = turnsFinished;
      refreshOrders();
    }
  }, [turnsFinished, refreshOrders]);

  const { items, traces } = buildThread(session.transcript?.messages ?? []);
  const conversationId = session.conversation?.id ?? null;
  const content = panel.content;
  const stepsTurn =
    content?.kind === "steps" && content.conversationId === conversationId ? content.turnIndex : null;

  return (
    <section className="view view-chat" aria-labelledby="view-heading">
      <ViewHeading focusOnMount={focusHeading} visuallyHidden>
        Chat
      </ViewHeading>
      <ChatThread customerId={customerId} session={session} panel={panel} items={items} traces={traces} />
      {/* One panel element for steps and orders, so switching swaps what it shows instead
          of replaying the slide-in. It is rendered whenever it holds either, even a
          previous conversation's steps (then empty), so the openers' aria-controls always
          name an element on the page. */}
      {(content?.kind === "steps" || content?.kind === "orders") && (
        <SidePanel
          title={content.kind === "orders" ? "Orders" : "What Harbor did"}
          open={panel.open}
          contentKey={content.kind === "orders" ? "orders" : stepsTurn === null ? "steps-none" : `steps-${stepsTurn}`}
          onClose={panel.close}
        >
          {content.kind === "orders" ? (
            <OrdersContent orders={orders} />
          ) : (
            stepsTurn !== null && (
              <StepsContent trace={traces.get(stepsTurn)} memories={session.memories.get(stepsTurn) ?? []} />
            )
          )}
        </SidePanel>
      )}
    </section>
  );
}

/** The latest turn that recorded a handoff, whose reply carries the callout; null when
 * none did (the callout then follows the thread). */
function handoffTurn(traces: ReadonlyMap<number, TurnTrace>): number | null {
  let latest: number | null = null;
  for (const [turnIndex, trace] of traces) {
    if (trace.handoffs.length > 0 && (latest === null || turnIndex > latest)) {
      latest = turnIndex;
    }
  }
  return latest;
}

interface ChatThreadProps {
  customerId: number;
  session: ChatSession;
  panel: SidePanelControl;
  items: ThreadItem[];
  traces: ReadonlyMap<number, TurnTrace>;
}

function ChatThread({ customerId, session, panel, items, traces }: ChatThreadProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const { conversation, transcript, streaming, ended, end, draft, setDraft } = session;
  const active = conversation !== null && !ended;
  const escalated = transcript?.status === "escalated";
  const calloutTurn = escalated ? handoffTurn(traces) : null;

  // Focus the composer when a conversation starts, so typing can begin straight away. Not
  // on mount: coming back to this view, focus belongs to the heading.
  const conversationId = conversation?.id;
  const focusedFor = useRef(conversationId);
  useEffect(() => {
    if (conversationId !== undefined && conversationId !== focusedFor.current) {
      textareaRef.current?.focus();
    }
    focusedFor.current = conversationId;
  }, [conversationId]);

  return (
    <div className="chat column">
      <div className="chat-thread">
        {session.starting && <Loading>Starting a conversation…</Loading>}
        {conversation === null && !session.starting && session.error === null && (
          <div className="chat-welcome">
            <HarborMark labelled={false} className="welcome-mark" />
            <p className="welcome-title">How can Harbor help?</p>
            <Empty>Press New conversation to chat with the agent as this customer.</Empty>
          </div>
        )}
        {conversation !== null &&
          !session.starting &&
          items.length === 0 &&
          session.pending === null &&
          session.unconfirmed.length === 0 &&
          session.error === null && (
            <div className="chat-welcome">
              <HarborMark labelled={false} className="welcome-mark" />
              <p className="welcome-title">How can Harbor help?</p>
              <p className="hint welcome-hint">Pick a suggestion below or write your own message.</p>
            </div>
          )}
        {transcript?.human_replies_complete === false && (
          <p className="note">The store could not be reached, so human replies may be missing.</p>
        )}

        <MessageList
          items={items}
          traces={traces}
          memories={session.memories}
          pending={session.pending}
          unconfirmed={session.unconfirmed}
          conversationId={conversation?.id ?? null}
          panel={panel}
          escalation={escalated && calloutTurn !== null ? { ticketId: transcript.ticket_id, turnIndex: calloutTurn } : null}
        />
        {escalated && calloutTurn === null && <EscalationBanner ticketId={transcript.ticket_id} />}

        {session.error !== null && <ErrorMessage message={session.error} />}
        {session.pollError !== null && <ErrorMessage message={session.pollError} />}
        <EndStatus end={end} />
      </div>

      <div className="chat-dock">
        {active && (
          <Suggestions
            customerId={customerId}
            onPick={(suggestion) => {
              setDraft(suggestion.text);
              textareaRef.current?.focus();
            }}
          />
        )}
        <Composer
          value={draft}
          onChange={setDraft}
          onSend={() => void session.sendDraft()}
          enabled={active}
          busy={streaming}
          textareaRef={textareaRef}
        />
      </div>
    </div>
  );
}

function EndStatus({ end }: { end: EndState }) {
  switch (end.phase) {
    case "idle":
      return null;
    case "saving":
      return <Loading>Saving memories… this can take a minute.</Loading>;
    case "failed":
      return <ErrorMessage message={`The conversation could not be ended. ${end.message}`} />;
    case "done": {
      const { result } = end;
      if (result.extraction === "failed") {
        return <ErrorMessage message="The conversation ended, but its memories could not be saved." />;
      }
      const saved =
        result.memories.length === 0
          ? "No new memories saved."
          : `${plural(result.memories.length, "memory", "memories")} saved. Open Memory to see them.`;
      return (
        <p className="status status-ok" role="status">
          Conversation ended{result.already_ended ? " earlier" : ""}. {saved}
        </p>
      );
    }
  }
}
