import { useId } from "react";
import { SUGGESTIONS, SUGGESTIONS_CUSTOMER_ID, type Suggestion } from "./suggestionList.ts";

interface SuggestionsProps {
  customerId: number;
  /** Puts the text in the composer. It does not send: the person reads it first. */
  onPick: (suggestion: Suggestion) => void;
}

export function Suggestions({ customerId, onPick }: SuggestionsProps) {
  const headingId = useId();
  return (
    <section className="suggestions" aria-labelledby={headingId}>
      <h2 id={headingId} className="visually-hidden">
        Things to try
      </h2>
      {customerId !== SUGGESTIONS_CUSTOMER_ID && (
        <p className="hint suggestions-hint">These examples use the first demo customer's orders.</p>
      )}
      <ul className="chips">
        {SUGGESTIONS.map((suggestion) => (
          <li key={suggestion.label}>
            <button type="button" className="chip" title={suggestion.text} onClick={() => onPick(suggestion)}>
              {suggestion.label}
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
