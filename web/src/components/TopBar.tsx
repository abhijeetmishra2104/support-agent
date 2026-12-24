import type { ReactNode } from "react";
import type { View } from "../hooks/useHashView.ts";
import { initials } from "../lib/format.ts";
import { HarborMark } from "./HarborMark.tsx";

const LABELS: Record<View, string> = {
  chat: "Chat",
  console: "Console",
  memory: "Memory",
};

/** Who is signed in for the open view, and how to sign them out. */
export interface SignedInAs {
  name: string;
  /** Said after the name, so a staff member can tell the two sessions apart. */
  roleLabel: string | null;
  signingOut: boolean;
  onSignOut: () => void;
}

interface TopBarProps {
  views: readonly View[];
  current: View;
  onSelect: (view: View) => void;
  /** Null while nobody is signed in for the open view. */
  signedIn: SignedInAs | null;
  /** The open view's own buttons (conversation actions, Orders, Usage), or null. */
  actions: ReactNode;
}

/**
 * The Harbor wordmark, the views as a segmented control, the open view's actions and the
 * signed-in account. The segments are buttons that change the hash, with aria-current
 * marking the open view. The wordmark stays a <p>, so each view keeps its own h1, and its
 * mark is hidden because the word "Harbor" is beside it. The avatar's initials are hidden
 * too: the full name is there for assistive technology instead.
 */
export function TopBar({ views, current, onSelect, signedIn, actions }: TopBarProps) {
  return (
    <header className="top-bar">
      <p className="brand">
        <HarborMark labelled={false} />
        <span className="wordmark" translate="no">
          Harbor
        </span>
      </p>
      <nav aria-label="Views" className="top-bar-nav">
        <ul className="segmented">
          {views.map((view) => (
            <li key={view}>
              <button
                type="button"
                className="segment"
                aria-current={view === current ? "page" : undefined}
                onClick={() => onSelect(view)}
              >
                {LABELS[view]}
              </button>
            </li>
          ))}
        </ul>
      </nav>
      <div className="top-bar-end">
        {actions !== null && actions !== undefined && <div className="top-bar-actions">{actions}</div>}
        {signedIn !== null && (
          <div className="account">
            <span className="avatar" data-role={signedIn.roleLabel === null ? undefined : "staff"} aria-hidden="true">
              {initials(signedIn.name)}
            </span>
            <span className="visually-hidden">
              Signed in as <strong className="text">{signedIn.name}</strong>
              {signedIn.roleLabel !== null && <> ({signedIn.roleLabel})</>}
            </span>
            <button
              type="button"
              className="icon-button"
              title="Sign out"
              onClick={signedIn.onSignOut}
              disabled={signedIn.signingOut}
            >
              <svg aria-hidden="true" focusable="false" viewBox="0 0 16 16" width="16" height="16" className="icon">
                <path d="M6.5 2.5h-3v11h3M10 5l3 3-3 3M13 8H6.5" />
              </svg>
              <span className="visually-hidden">{signedIn.signingOut ? "Signing out…" : "Sign out"}</span>
            </button>
          </div>
        )}
      </div>
    </header>
  );
}
