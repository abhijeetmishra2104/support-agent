import { useCallback, useEffect, useRef, useState } from "react";
import { storeApi } from "../../api/client.ts";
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
import { useChatSession, type EndState } from "./useChatSession.ts";

interface ChatViewProps {
  focusHeading: boolean;
  customerId: number;
}

export function ChatView({ focusHeading, customerId }: ChatViewProps) {
  // Orders are read once per customer and again after each turn, since a turn can refund
  // or change an order.
  const orders = usePolling(() => storeApi.listOrders(customerId), null, String(customerId));
  return (
    <section className="view" aria-labelledby="view-heading">
      <ViewHeading focusOnMount={focusHeading}>Chat</ViewHeading>
      <div className="chat-layout">
        {/* Keyed by customer: a new customer gets a fresh thread, and the old one's
            in-flight requests are aborted on unmount. */}
        <ChatSession key={customerId} customerId={customerId} onTurnFinished={orders.refresh} />
        <OrdersPanel orders={orders} />
      </div>
    </section>
  );
}

interface ChatSessionProps {
  customerId: number;
  onTurnFinished: () => void;
}

function ChatSession({ customerId, onTurnFinished }: ChatSessionProps) {
  const session = useChatSession(customerId, onTurnFinished);
  const [draft, setDraft] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const { conversation, transcript, streaming, ended, end } = session;
  const active = conversation !== null && !ended;
  const { items, traces } = buildThread(transcript?.messages ?? []);

  // Focus the composer once a conversation starts, so typing can begin straight away.
  const conversationId = conversation?.id;
  useEffect(() => {
    if (conversationId !== undefined) {
      textareaRef.current?.focus();
    }
  }, [conversationId]);

  const { send } = session;
  const sendDraft = useCallback(async () => {
    const text = draft.trim();
    if (text === "") {
      return;
    }
    setDraft("");
    const accepted = await send(text);
    if (!accepted) {
      // Refused before it was saved: give the text back rather than lose it.
      setDraft((current) => (current === "" ? text : current));
    }
  }, [draft, send]);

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

      <MessageList items={items} traces={traces} memories={session.memories} pending={session.pending} />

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
        onSend={() => void sendDraft()}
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
