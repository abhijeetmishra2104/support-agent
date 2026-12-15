interface EscalationBannerProps {
  ticketId: number | null;
}

/** Shown while the conversation has an open ticket. A status region, so screen readers
 * announce it without moving focus. */
export function EscalationBanner({ ticketId }: EscalationBannerProps) {
  return (
    <p className="banner" role="status">
      <strong>Passed to a person: ticket #{ticketId ?? "?"}</strong>. Replies from the support
      team will appear in this chat.
    </p>
  );
}
