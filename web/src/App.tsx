import { useCallback, useState } from "react";
import { TopBar } from "./components/TopBar.tsx";
import { useHashView, VIEWS, type View } from "./hooks/useHashView.ts";
import { ChatView } from "./views/chat/ChatView.tsx";
import { ConsoleView } from "./views/console/ConsoleView.tsx";
import { MemoryView } from "./views/memory/MemoryView.tsx";

export function App() {
  const [view, navigate] = useHashView();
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
      <TopBar views={VIEWS} current={view} onSelect={selectView} />
      <main className="main">
        {view === "chat" && <ChatView focusHeading={switched} />}
        {view === "console" && <ConsoleView focusHeading={switched} />}
        {view === "memory" && <MemoryView focusHeading={switched} />}
      </main>
    </div>
  );
}
