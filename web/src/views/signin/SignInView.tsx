import { useId, useState, type FormEvent } from "react";
import { errorMessage } from "../../api/client.ts";
import type { SessionRole } from "../../api/types.ts";
import { HarborMark } from "../../components/HarborMark.tsx";
import { ErrorMessage } from "../../components/Status.tsx";
import { ViewHeading } from "../../components/ViewHeading.tsx";
import { initials } from "../../lib/format.ts";
import { demoAccountsFor, type DemoAccount } from "./demoAccounts.ts";

const HEADINGS: Record<SessionRole, string> = {
  customer: "Help with your orders, any time",
  staff: "Answer what Harbor hands over",
};

const LEADS: Record<SessionRole, string> = {
  customer: "Ask about an order, a refund or your address, and Harbor brings in a person when it needs one.",
  staff: "Read what Harbor handed over, then reply to the customer or close the ticket.",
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

/** Which sign-in is in flight: the form's, or a demo tile's (by email). One at a time. */
type Busy = { kind: "form" } | { kind: "tile"; email: string } | null;

/**
 * The sign-in page for one role. Each demo account is a tile that signs in with one press,
 * through the same call as the form; the email-and-password form sits in a disclosure
 * below, closed until it is opened, a sign-in fails or the session expired, so a message
 * about it is always visible.
 */
export function SignInView({ role, focusHeading, expired, draftKept, onSignIn }: SignInViewProps) {
  const emailId = useId();
  const passwordId = useId();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState<Busy>(null);
  const [error, setError] = useState<string | null>(null);
  const [formOpen, setFormOpen] = useState(expired);

  async function attempt(next: NonNullable<Busy>, address: string, secret: string): Promise<void> {
    setBusy(next);
    setError(null);
    try {
      await onSignIn(address, secret);
      // On success this view unmounts: nothing more to set.
    } catch (failure: unknown) {
      // The server's message only: it never echoes what was typed.
      setError(errorMessage(failure));
      setFormOpen(true);
      setBusy(null);
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (busy !== null) {
      return;
    }
    if (email.trim() === "" || password === "") {
      setError("Enter an email and a password.");
      return;
    }
    await attempt({ kind: "form" }, email, password);
  }

  function signInWith(account: DemoAccount): void {
    if (busy !== null) {
      return;
    }
    void attempt({ kind: "tile", email: account.email }, account.email, account.password);
  }

  return (
    <section className="view sign-in" aria-labelledby="view-heading">
      <div className="sign-in-box">
        {/* The one place the mark stands for the brand on its own, so here it is named. */}
        <HarborMark labelled className="sign-in-mark" />
        <ViewHeading focusOnMount={focusHeading}>{HEADINGS[role]}</ViewHeading>
        <p className="sign-in-lead">{LEADS[role]}</p>
        {expired && (
          <p className="status status-warn" role="status">
            Your session has expired. Please sign in again.
            {draftKept && " The message you were writing is kept and comes back when you do."}
          </p>
        )}

        <ul className="tiles">
          {demoAccountsFor(role).map((account) => (
            <li key={account.email}>
              <DemoTile
                account={account}
                busy={busy?.kind === "tile" && busy.email === account.email}
                unavailable={busy !== null}
                onUse={() => signInWith(account)}
              />
            </li>
          ))}
        </ul>
        {/* aria-busy on the pressed tile is not read out, so the wait is announced here. The
            region stays on the page, empty when idle, so a change to it is noticed. */}
        <p className="visually-hidden" role="status">
          {busy?.kind === "tile" ? "Signing in…" : ""}
        </p>
        <p className="sign-in-note">These are public demo accounts with made-up data.</p>

        <details className="sign-in-details" open={formOpen} onToggle={(event) => setFormOpen(event.currentTarget.open)}>
          <summary>Sign in with email and password</summary>
          <form className="sign-in-form" onSubmit={(event) => void submit(event)} noValidate>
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
            <button type="submit" className="primary" disabled={busy !== null}>
              {busy?.kind === "form" ? "Signing in…" : "Sign in"}
            </button>
          </form>
        </details>
      </div>
    </section>
  );
}

interface DemoTileProps {
  account: DemoAccount;
  busy: boolean;
  /** Any sign-in is in flight. Not `disabled`, so focus stays on the pressed tile. */
  unavailable: boolean;
  onUse: () => void;
}

function DemoTile({ account, busy, unavailable, onUse }: DemoTileProps) {
  const nameId = useId();
  const descriptionId = useId();
  return (
    <button
      type="button"
      className="tile"
      aria-labelledby={nameId}
      aria-describedby={descriptionId}
      aria-disabled={unavailable ? true : undefined}
      aria-busy={busy ? true : undefined}
      onClick={onUse}
    >
      <span className="avatar" data-role={account.role === "staff" ? "staff" : undefined} aria-hidden="true">
        {initials(account.name)}
      </span>
      <span className="tile-text">
        <span id={nameId} className="tile-name">
          Continue as {account.name}
        </span>
        <span id={descriptionId} className="tile-description">
          {account.description}
        </span>
      </span>
      <span className="tile-end">
        {busy ? (
          "Signing in…"
        ) : (
          <svg aria-hidden="true" focusable="false" viewBox="0 0 16 16" width="16" height="16" className="icon">
            <path d="M3 8h10M9 4l4 4-4 4" />
          </svg>
        )}
      </span>
    </button>
  );
}
