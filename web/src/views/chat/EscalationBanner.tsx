interface EscalationBannerProps {
  ticketId: number | null;
}

/** Shown under the reply that handed the conversation over, while its ticket is open. A
 * status region, so screen readers announce it without moving focus. */
export function EscalationBanner({ ticketId }: EscalationBannerProps) {
  return (
    <p className="handoff-callout" role="status">
      <svg aria-hidden="true" focusable="false" viewBox="0 0 16 16" width="16" height="16" className="icon">
        <circle cx="8" cy="5.5" r="2.5" />
        <path d="M3.5 13.5c.6-2.4 2.4-3.8 4.5-3.8s3.9 1.4 4.5 3.8" />
      </svg>
      <span>
        <strong>Passed to a person: ticket #{ticketId ?? "?"}</strong>. Replies from the support team will appear
        in this chat.
      </span>
    </p>
  );
}
