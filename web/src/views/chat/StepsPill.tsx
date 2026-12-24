import { PanelButton } from "../../components/PanelButton.tsx";
import type { PanelContent, SidePanelControl } from "../../hooks/useSidePanel.ts";
import type { TurnSummary } from "../../lib/stepTitles.ts";

interface StepsPillProps {
  panel: SidePanelControl;
  content: PanelContent;
  summary: TurnSummary;
}

/** One quiet line under a reply saying what Harbor did, with a coloured pip per step. The
 * words carry the meaning (the pips are decoration); pressing it opens the steps. */
export function StepsPill({ panel, content, summary }: StepsPillProps) {
  return (
    <PanelButton panel={panel} content={content} className="steps-pill">
      {summary.outcomes.length > 0 && (
        <span className="pips" aria-hidden="true">
          {summary.outcomes.map((outcome, index) => (
            <span key={index} className="pip" data-outcome={outcome} />
          ))}
        </span>
      )}
      <span className="steps-pill-text">{summary.text}</span>
      <svg aria-hidden="true" focusable="false" viewBox="0 0 16 16" width="16" height="16" className="icon chevron">
        <path d="M6 4l4 4-4 4" />
      </svg>
    </PanelButton>
  );
}
