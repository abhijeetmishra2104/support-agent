import { useEffect, useRef } from "react";
import { agentApi } from "../../api/client.ts";
import { Empty, ErrorMessage, Loading } from "../../components/Status.tsx";
import { ViewHeading } from "../../components/ViewHeading.tsx";
import { usePolling } from "../../hooks/usePolling.ts";
import { plural } from "../../lib/format.ts";
import { buildThread } from "../../lib/turns.ts";
import { Composer } from "./Composer.tsx";
import { EscalationBanner } from "./EscalationBanner.tsx";
import { MessageList } from "./MessageList.tsx";
import { OrdersPanel } from "./OrdersPanel.tsx";
import { Suggestions } from "./Suggestions.tsx";
import type { ChatSession, EndState } from "./useChatSession.ts";

interface ChatViewProps {
  focusHeading: boolean;
  /** The signed-in customer. */
  customerId: number;
  /** Owned by App, so the thread outlives this view. */
  session: ChatSession;
}

export function ChatView({ focusHeading, customerId, session }: ChatViewProps) {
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

  return (
    <section className="view view-chat" aria-labelledby="view-heading">
      <ViewHeading focusOnMount={focusHeading}>Chat</ViewHeading>
      <div className="chat-layout">
        <ChatThread customerId={customerId} session={session} />
        <OrdersPanel orders={orders} />
      </div>
    </section>
  );
}

function ChatThread({ customerId, session }: { customerId: number; session: ChatSession }) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const { conversation, transcript, streaming, ended, end, draft, setDraft } = session;
  const active = conversation !== null && !ended;
  const { items, traces } = buildThread(transcript?.messages ?? []);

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
    <div className="chat-main">
      <div className="toolbar">
        <button type="button" className="primary" onClick={() => void session.start()} disabled={session.starting}>
          New conversation
        </button>
        {conversation !== null && (
          <>
            <span className="hint">Conversation #{conversation.id}</span>
            {!ended && (
              <button
                type="button"
                onClick={() => void session.finish()}
                disabled={streaming || end.phase === "saving"}
              >
                End conversation
              </button>
            )}
          </>
        )}
      </div>

      {session.starting && <Loading>Starting a conversation…</Loading>}
      {conversation === null && !session.starting && session.error === null && (
        <Empty>Press New conversation to chat with the agent as this customer.</Empty>
      )}
      {transcript?.status === "escalated" && <EscalationBanner ticketId={transcript.ticket_id} />}
      {transcript?.human_replies_complete === false && (
        <p className="note">The store could not be reached, so human replies may be missing.</p>
      )}

      <MessageList
        items={items}
        traces={traces}
        memories={session.memories}
        pending={session.pending}
        unconfirmed={session.unconfirmed}
      />

      {session.error !== null && <ErrorMessage message={session.error} />}
      {session.pollError !== null && <ErrorMessage message={session.pollError} />}
      <EndStatus end={end} />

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
