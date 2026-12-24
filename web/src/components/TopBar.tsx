import type { View } from "../hooks/useHashView.ts";
import { HarborMark } from "./HarborMark.tsx";

const LABELS: Record<View, string> = {
  chat: "Chat",
  console: "Console",
  memory: "Memory",
};

/** Who is signed in for the open view, and how to sign them out. */
export interface SignedInAs {
  name: string;
  /** Shown after the name, so a staff member can tell the two sessions apart. */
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
}

/** The Harbor wordmark, view tabs and the signed-in account. The tabs are buttons that
 * change the hash, with aria-current marking the open view. The wordmark stays a <p>, so
 * each view keeps its own h1, and its mark is hidden because the word "Harbor" is beside
 * it. */
export function TopBar({ views, current, onSelect, signedIn }: TopBarProps) {
  return (
    <header className="top-bar">
      <p className="app-title">
        <HarborMark labelled={false} />{" "}
        <span className="wordmark" translate="no">
          Harbor
        </span>{" "}
        <span className="wordmark-label">Support</span>
      </p>
      <nav aria-label="Views">
        <ul className="tabs">
          {views.map((view) => (
            <li key={view}>
              <button
                type="button"
                className="tab"
                aria-current={view === current ? "page" : undefined}
                onClick={() => onSelect(view)}
              >
                {LABELS[view]}
              </button>
            </li>
          ))}
        </ul>
      </nav>
      {signedIn !== null && (
        <div className="top-bar-extra signed-in">
          <p className="signed-in-as">
            Signed in as <strong className="text">{signedIn.name}</strong>
            {signedIn.roleLabel !== null && <> ({signedIn.roleLabel})</>}
          </p>
          <button type="button" onClick={signedIn.onSignOut} disabled={signedIn.signingOut}>
            {signedIn.signingOut ? "Signing out…" : "Sign out"}
          </button>
        </div>
      )}
    </header>
  );
}
