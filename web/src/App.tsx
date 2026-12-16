import { useCallback, useState } from "react";
import { CustomerPicker } from "./components/CustomerPicker.tsx";
import { ServiceStatus } from "./components/ServiceStatus.tsx";
import { TopBar } from "./components/TopBar.tsx";
import { ViewErrorBoundary } from "./components/ViewErrorBoundary.tsx";
import { useHashView, VIEWS, type View } from "./hooks/useHashView.ts";
import { ChatView } from "./views/chat/ChatView.tsx";
import { useChatSession } from "./views/chat/useChatSession.ts";
import { ConsoleView } from "./views/console/ConsoleView.tsx";
import { MemoryView } from "./views/memory/MemoryView.tsx";

// The seeded demo customer with the over-limit refund and address change scenarios.
const DEFAULT_CUSTOMER_ID = 1;

export function App() {
  const [view, navigate] = useHashView();
  const [customerId, setCustomerId] = useState(DEFAULT_CUSTOMER_ID);
  // Held here, not in the Chat view, so the conversation survives a visit to the Console.
  const chat = useChatSession(customerId);
  // Focus follows a view switch the user made, but not the first render: on page load
  // the browser's own starting point is kept.
  const [switched, setSwitched] = useState(false);
  const selectView = useCallback(
    (next: View) => {
      setSwitched(true);
      navigate(next);
    },
    [navigate],
  );

  return (
    <div className="app">
      <TopBar views={VIEWS} current={view} onSelect={selectView}>
        <CustomerPicker value={customerId} onChange={setCustomerId} />
      </TopBar>
      <ServiceStatus />
      <main className="main">
        <ViewErrorBoundary resetKey={`${view}-${customerId}`}>
          {view === "chat" && <ChatView focusHeading={switched} customerId={customerId} session={chat} />}
          {view === "console" && <ConsoleView focusHeading={switched} />}
          {view === "memory" && <MemoryView focusHeading={switched} customerId={customerId} />}
        </ViewErrorBoundary>
      </main>
    </div>
  );
}
