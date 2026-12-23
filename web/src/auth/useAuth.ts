import { useCallback, useEffect, useState } from "react";
import { agentApi, errorMessage, onSignedOut } from "../api/client.ts";
import type { Account, SessionRole } from "../api/types.ts";

/** checking: asking the agent who is signed in; failed: that question got no answer. */
export type AuthPhase = "checking" | "ready" | "failed";

export interface AuthState {
  phase: AuthPhase;
  /** Who each session cookie belongs to. The cookies themselves are HttpOnly: the page only
   * ever learns this from the agent's answers. */
  customer: Account | null;
  staff: Account | null;
  /** True when the server ended the role's session (expired or refused cookie), as opposed
   * to Sign out or never having signed in. Cleared by the next sign-in. */
  expired: Record<SessionRole, boolean>;
  /** Why the first check failed, when phase is "failed". */
  checkError: string | null;
}

export interface Auth extends AuthState {
  /** Rejects with the server's ApiError (wrong credentials, rate limit) for the form to show. */
  signIn: (role: SessionRole, email: string, password: string) => Promise<Account>;
  /** Rejects if the agent could not clear the cookie; the session is then kept. */
  signOut: (role: SessionRole) => Promise<void>;
  /** Asks the agent again after a failed first check. */
  retry: () => void;
}

const INITIAL: AuthState = {
  phase: "checking",
  customer: null,
  staff: null,
  expired: { customer: false, staff: false },
  checkError: null,
};

/**
 * The customer and staff sessions. On load it asks the agent who is signed in; afterwards
 * it changes on sign-in, on sign-out, and when any request reports that the server refused
 * a session (onSignedOut), which is how an expired cookie shows up.
 */
export function useAuth(): Auth {
  const [state, setState] = useState<AuthState>(INITIAL);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let current = true;
    agentApi.me().then(
      (me) => {
        if (current) {
          setState((previous) => ({ ...previous, phase: "ready", customer: me.customer, staff: me.staff, checkError: null }));
        }
      },
      (error: unknown) => {
        if (current) {
          setState((previous) => ({ ...previous, phase: "failed", checkError: errorMessage(error) }));
        }
      },
    );
    return () => {
      current = false;
    };
  }, [attempt]);

  useEffect(
    () =>
      onSignedOut((role) => {
        // Only a session the page believed in can expire. A late refusal of a request made
        // before Sign out is not news.
        setState((previous) =>
          previous[role] === null ? previous : { ...previous, [role]: null, expired: { ...previous.expired, [role]: true } },
        );
      }),
    [],
  );

  const signIn = useCallback(async (role: SessionRole, email: string, password: string): Promise<Account> => {
    const account =
      role === "customer" ? await agentApi.signIn(email, password) : await agentApi.staffSignIn(email, password);
    setState((previous) => ({
      ...previous,
      phase: "ready",
      checkError: null,
      [role]: account,
      expired: { ...previous.expired, [role]: false },
    }));
    return account;
  }, []);

  const signOut = useCallback(async (role: SessionRole): Promise<void> => {
    await (role === "customer" ? agentApi.signOut() : agentApi.staffSignOut());
    setState((previous) => ({ ...previous, [role]: null, expired: { ...previous.expired, [role]: false } }));
  }, []);

  const retry = useCallback(() => {
    setState(INITIAL);
    setAttempt((value) => value + 1);
  }, []);

  return { ...state, signIn, signOut, retry };
}
