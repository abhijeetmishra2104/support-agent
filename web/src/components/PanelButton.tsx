import type { ReactNode } from "react";
import { SIDE_PANEL_ID, type PanelContent, type SidePanelControl } from "../hooks/useSidePanel.ts";

interface PanelButtonProps {
  panel: SidePanelControl;
  content: PanelContent;
  className?: string;
  children: ReactNode;
}

/** A button that opens the side panel on one content, and closes it if that content is
 * already showing. It reports whether its content is the one on show. */
export function PanelButton({ panel, content, className, children }: PanelButtonProps) {
  return (
    <button
      type="button"
      className={className}
      aria-expanded={panel.isShowing(content)}
      aria-controls={panel.content !== null ? SIDE_PANEL_ID : undefined}
      onClick={(event) => panel.toggle(content, event.currentTarget)}
    >
      {children}
    </button>
  );
}
