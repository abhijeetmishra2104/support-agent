import { useEffect, useId, useRef, type ReactNode } from "react";
import { SIDE_PANEL_ID } from "../hooks/useSidePanel.ts";

interface SidePanelProps {
  title: string;
  open: boolean;
  /** Changes when the panel shows something else, so focus moves to the new heading. */
  contentKey: string;
  onClose: () => void;
  children: ReactNode;
}

/**
 * The panel on the right: a reply's steps, the orders or the usage figures. It stays
 * mounted while closed (inert and hidden from assistive technology) so it can slide out;
 * opening moves focus to its heading, and Escape or Close shuts it. On narrow screens it
 * overlays the page, and tapping the backdrop closes it.
 */
export function SidePanel({ title, open, contentKey, onClose, children }: SidePanelProps) {
  const headingId = useId();
  const headingRef = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    if (open) {
      headingRef.current?.focus();
    }
  }, [open, contentKey]);

  useEffect(() => {
    if (!open) {
      return undefined;
    }
    function onKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape" && !event.isComposing) {
        onClose();
      }
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const state = open ? "true" : "false";
  return (
    <>
      <div className="side-panel-backdrop" data-open={state} aria-hidden="true" onClick={onClose} />
      <section
        id={SIDE_PANEL_ID}
        className="side-panel"
        data-open={state}
        aria-labelledby={headingId}
        inert={!open}
        aria-hidden={open ? undefined : true}
      >
        <div className="side-panel-head">
          <h2 id={headingId} ref={headingRef} tabIndex={-1} className="side-panel-title">
            {title}
          </h2>
          <button type="button" className="icon-button" onClick={onClose}>
            <svg aria-hidden="true" focusable="false" viewBox="0 0 16 16" width="16" height="16" className="icon">
              <path d="M4 4l8 8M12 4l-8 8" />
            </svg>
            <span className="visually-hidden">Close</span>
          </button>
        </div>
        <div className="side-panel-body">{children}</div>
      </section>
    </>
  );
}
