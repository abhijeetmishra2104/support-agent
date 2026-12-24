import { useId, useRef, useState, type FormEvent } from "react";
import { errorMessage } from "../../api/client.ts";
import type { SessionRole } from "../../api/types.ts";
import { HarborMark } from "../../components/HarborMark.tsx";
import { ErrorMessage } from "../../components/Status.tsx";
import { ViewHeading } from "../../components/ViewHeading.tsx";
import { demoAccountsFor, type DemoAccount } from "./demoAccounts.ts";

const TITLES: Record<SessionRole, string> = {
  customer: "Sign in",
  staff: "Staff sign-in",
};

const TAGLINE = "Sorted, or handed to a person.";

const PURPOSES: Record<SessionRole, string> = {
  customer: "Sign in as a customer to chat with the agent and see what it remembers about you.",
  staff: "The console is for the store's staff. Sign in with a staff account to answer escalated tickets.",
};

interface SignInViewProps {
  role: SessionRole;
  focusHeading: boolean;
  /** The server ended this role's session, so the page says why it is back. */
  expired: boolean;
  /** An unsent chat message is being kept for the same customer. */
  draftKept: boolean;
  /** Rejects with the server's error, which is shown as it is. */
  onSignIn: (email: string, password: string) => Promise<unknown>;
}

/** The sign-in form for one role, with the demo accounts that role can use. */
export function SignInView({ role, focusHeading, expired, draftKept, onSignIn }: SignInViewProps) {
  const emailId = useId();
  const passwordId = useId();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const submitRef = useRef<HTMLButtonElement>(null);

  async function submit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (busy) {
      return;
    }
    if (email.trim() === "" || password === "") {
      setError("Enter an email and a password.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await onSignIn(email, password);
      // On success this view unmounts: nothing more to set.
    } catch (failure: unknown) {
      // The server's message only: it never echoes what was typed.
      setError(errorMessage(failure));
      setBusy(false);
    }
  }

  function fillIn(account: DemoAccount): void {
    setEmail(account.email);
    setPassword(account.password);
    setError(null);
    submitRef.current?.focus();
  }

  return (
    <section className="view sign-in" aria-labelledby="view-heading">
      {/* The one place the mark stands for the brand on its own, so here it is named. */}
      <div className="sign-in-brand">
        <HarborMark labelled />
        <p className="tagline">{TAGLINE}</p>
      </div>
      <ViewHeading focusOnMount={focusHeading}>{TITLES[role]}</ViewHeading>
      {expired ? (
        <p className="status status-warn" role="status">
          Your session has expired. Please sign in again.
          {draftKept && " The message you were writing is kept and comes back when you do."}
        </p>
      ) : (
        <p className="hint">{PURPOSES[role]}</p>
      )}
      <div className="sign-in-layout">
        <form className="panel sign-in-form" onSubmit={(event) => void submit(event)} noValidate>
          <label htmlFor={emailId}>Email</label>
          <input
            id={emailId}
            type="email"
            autoComplete="username"
            spellCheck={false}
            required
            value={email}
            onChange={(event) => setEmail(event.target.value)}
          />
          <label htmlFor={passwordId}>Password</label>
          <input
            id={passwordId}
            type="password"
            autoComplete="current-password"
            required
            maxLength={128}
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
          {error !== null && <ErrorMessage message={error} />}
          <button type="submit" className="primary" ref={submitRef} disabled={busy}>
            {busy ? "Signing in…" : "Sign in"}
          </button>
        </form>
        <DemoAccounts role={role} onUse={fillIn} />
      </div>
    </section>
  );
}

function DemoAccounts({ role, onUse }: { role: SessionRole; onUse: (account: DemoAccount) => void }) {
  const headingId = useId();
  return (
    <section className="panel demo-accounts" aria-labelledby={headingId}>
      <h2 id={headingId} className="panel-heading">
        Demo accounts
      </h2>
      <p className="hint">These are public demo accounts with made-up data.</p>
      <ul className="demo-account-list">
        {demoAccountsFor(role).map((account) => (
          <li key={account.email} className="demo-account">
            <p className="demo-account-name">{account.name}</p>
            <dl className="facts">
              <dt>Email</dt>
              <dd>
                <code>{account.email}</code>
              </dd>
              <dt>Password</dt>
              <dd>
                <code>{account.password}</code>
              </dd>
            </dl>
            {account.note !== undefined && <p className="hint">{account.note}</p>}
            <button type="button" onClick={() => onUse(account)}>
              Use {account.name}
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
