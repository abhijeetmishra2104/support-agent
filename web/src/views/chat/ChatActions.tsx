import { PanelButton } from "../../components/PanelButton.tsx";
import type { SidePanelControl } from "../../hooks/useSidePanel.ts";
import type { ChatSession } from "./useChatSession.ts";

interface ChatActionsProps {
  session: ChatSession;
  panel: SidePanelControl;
}

/** The Chat view's buttons in the top bar: which conversation is open, ending it,
 * starting another, and the customer's orders. */
export function ChatActions({ session, panel }: ChatActionsProps) {
  const { conversation, ended, streaming, end } = session;

  function startNew(): void {
    // The steps on show belong to the conversation being left.
    if (panel.open && panel.content?.kind === "steps") {
      panel.close();
    }
    void session.start();
  }

  return (
    <>
      {conversation !== null && (
        <span className="conversation-number">
          Conversation <span className="number">#{conversation.id}</span>
        </span>
      )}
      {conversation !== null && !ended && (
        <button
          type="button"
          className="quiet"
          onClick={() => void session.finish()}
          disabled={streaming || end.phase === "saving"}
        >
          End conversation
        </button>
      )}
      <button
        type="button"
        className={conversation === null ? "primary" : undefined}
        onClick={startNew}
        disabled={session.starting}
      >
        New conversation
      </button>
      <PanelButton panel={panel} content={{ kind: "orders" }}>
        Orders
      </PanelButton>
    </>
  );
}
