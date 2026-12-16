import type { ReactNode } from "react";
import type { View } from "../hooks/useHashView.ts";

const LABELS: Record<View, string> = {
  chat: "Chat",
  console: "Console",
  memory: "Memory",
};

interface TopBarProps {
  views: readonly View[];
  current: View;
  onSelect: (view: View) => void;
  /** The customer picker and anything else that sits beside the tabs. */
  children?: ReactNode;
}

/** App title, view tabs and the customer picker. The tabs are buttons that change the
 * hash, with aria-current marking the open view. */
export function TopBar({ views, current, onSelect, children }: TopBarProps) {
  return (
    <header className="top-bar">
      <p className="app-title">Support agent demo</p>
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
      {children !== undefined && <div className="top-bar-extra">{children}</div>}
    </header>
  );
}
