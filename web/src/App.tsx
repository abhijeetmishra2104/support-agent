import { useCallback, useState } from "react";
import { errorMessage } from "./api/client.ts";
import type { SessionRole } from "./api/types.ts";
import { useAuth } from "./auth/useAuth.ts";
import { ServiceStatus } from "./components/ServiceStatus.tsx";
import { ErrorMessage, Loading } from "./components/Status.tsx";
import { TopBar, type SignedInAs } from "./components/TopBar.tsx";
import { ViewErrorBoundary } from "./components/ViewErrorBoundary.tsx";
import { ViewHeading } from "./components/ViewHeading.tsx";
import { useHashView, VIEWS, type View } from "./hooks/useHashView.ts";
import { ChatView } from "./views/chat/ChatView.tsx";
import { useChatSession } from "./views/chat/useChatSession.ts";
import { ConsoleView } from "./views/console/ConsoleView.tsx";
import { MemoryView } from "./views/memory/MemoryView.tsx";
import { SignInView } from "./views/signin/SignInView.tsx";

const TITLES: Record<View, string> = {
  chat: "Chat",
  console: "Console",
  memory: "Memory",
};

/** Chat and Memory need a customer session; the Console needs a staff session. */
function roleFor(view: View): SessionRole {
  return view === "console" ? "staff" : "customer";
}

export function App() {
  const [view, navigate] = useHashView();
  const auth = useAuth();
  const role = roleFor(view);
  const account = auth[role];
  const customerId = auth.customer?.id ?? null;
  // Held here, not in the Chat view, so the conversation survives a visit to the Console.
  // An expired session keeps the unsent draft for the same customer's next sign-in.
  const chat = useChatSession(customerId, auth.expired.customer);
  // Focus follows a view switch or a sign-in the user made, but not the first render: on
  // page load the browser's own starting point is kept.
  const [switched, setSwitched] = useState(false);
  const [signingOut, setSigningOut] = useState(false);
  const [signOutError, setSignOutError] = useState<string | null>(null);

  const selectView = useCallback(
    (next: View) => {
      setSwitched(true);
      setSignOutError(null);
      navigate(next);
    },
    [navigate],
  );

  async function signIn(email: string, password: string): Promise<void> {
    await auth.signIn(role, email, password);
    setSwitched(true);
    setSignOutError(null);
  }

  async function signOut(): Promise<void> {
    setSigningOut(true);
    setSignOutError(null);
    try {
      await auth.signOut(role);
    } catch (error: unknown) {
      setSignOutError(`You could not be signed out. ${errorMessage(error)}`);
    } finally {
      setSigningOut(false);
    }
  }

  const signedIn: SignedInAs | null =
    account === null
      ? null
      : {
          name: account.name,
          roleLabel: role === "staff" ? "staff" : null,
          signingOut,
          onSignOut: () => void signOut(),
        };

  function content() {
    if (auth.phase !== "ready") {
      return (
        <section className="view" aria-labelledby="view-heading">
          <ViewHeading focusOnMount={switched}>{TITLES[view]}</ViewHeading>
          {auth.phase === "checking" ? (
            <Loading>Checking who is signed in…</Loading>
          ) : (
            <ErrorMessage
              message={`Could not check who is signed in. ${auth.checkError ?? ""}`}
              onRetry={auth.retry}
            />
          )}
        </section>
      );
    }
    if (account === null) {
      return (
        <SignInView
          key={role}
          role={role}
          focusHeading={switched}
          expired={auth.expired[role]}
          draftKept={role === "customer" && chat.draftKept}
          onSignIn={signIn}
        />
      );
    }
    switch (view) {
      case "chat":
        return <ChatView focusHeading={switched} customerId={account.id} session={chat} />;
      case "console":
        return <ConsoleView focusHeading={switched} />;
      case "memory":
        return <MemoryView focusHeading={switched} customerId={account.id} />;
    }
  }

  return (
    <div className="app">
      <TopBar views={VIEWS} current={view} onSelect={selectView} signedIn={signedIn} />
      <ServiceStatus />
      <main className="main">
        {signOutError !== null && <ErrorMessage message={signOutError} />}
        <ViewErrorBoundary resetKey={`${view}-${role}-${account?.id ?? "nobody"}`}>{content()}</ViewErrorBoundary>
      </main>
    </div>
  );
}
