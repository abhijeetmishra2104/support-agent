import { agentApi, errorMessage } from "../../api/client.ts";
import type { DailyLimit, UsageSummary, UsageWindow } from "../../api/types.ts";
import { ErrorMessage, Loading } from "../../components/Status.tsx";
import { usePolling, type PollResult } from "../../hooks/usePolling.ts";
import { formatPercent, formatUsd } from "../../lib/format.ts";
import { formatDateTime } from "../../lib/time.ts";

/** The figures change slowly and each read queries the database, so once a minute. */
export const USAGE_POLL_MS = 60_000;

// A cost the price table cannot work out is shown as unknown, never as $0.00, which would
// look like a free day.
const UNKNOWN_COST = "unknown (a model has no price)";

function cost(value: number | null): string {
  return value === null ? UNKNOWN_COST : formatUsd(value);
}

const FIGURES: ReadonlyArray<readonly [label: string, value: (window: UsageWindow) => string]> = [
  ["Conversations started", (w) => String(w.conversations_started)],
  ["Messages", (w) => String(w.messages)],
  ["Model calls", (w) => String(w.model_calls)],
  ["Model errors", (w) => String(w.model_errors)],
  ["Cost", (w) => cost(w.cost_usd)],
  ["Refused by the rate limit", (w) => String(w.refused_rate_limit)],
  ["Refused by the spending limit", (w) => String(w.refused_spending_limit)],
  ["Tickets opened", (w) => String(w.tickets_opened)],
];

/** One sentence on today's spend against the daily limit, and whether the demo is paused. */
function limitLine(limit: DailyLimit | null): string {
  if (limit === null) {
    return "No daily cost limit is set.";
  }
  const used =
    limit.used_usd === null
      ? `Today's cost against the ${formatUsd(limit.limit_usd)} daily limit is ${UNKNOWN_COST}.`
      : `${formatUsd(limit.used_usd)} of ${formatUsd(limit.limit_usd)} used today` +
        (limit.used_fraction === null ? "." : ` (${formatPercent(limit.used_fraction)}).`);
  return limit.paused ? `${used} The demo is paused until midnight UTC.` : used;
}

function UsageFigures({ usage }: { usage: UsageSummary }) {
  return (
    <>
      <table className="usage-table">
        <thead>
          <tr>
            <th scope="col">Figure</th>
            <th scope="col">Today (UTC)</th>
            <th scope="col">Last 7 days</th>
          </tr>
        </thead>
        <tbody>
          {FIGURES.map(([label, value]) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              <td>{value(usage.today)}</td>
              <td>{value(usage.last_7_days)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className={usage.daily_limit?.paused === true ? "usage-limit usage-paused" : "usage-limit"}>
        {limitLine(usage.daily_limit)}
      </p>
      <p className="hint">
        {usage.refusal_counts_note} Counting since{" "}
        <time dateTime={usage.refusal_counts_since}>{formatDateTime(usage.refusal_counts_since)}</time>.
      </p>
    </>
  );
}

/**
 * Staff-only figures from the agent's GET /admin/usage: activity, model calls, cost and
 * refusals for today and the last 7 days, and the daily cost limit. Polled by the console
 * whether or not the panel is open, so a 401 still signs the staff member out through the
 * client, like any console route.
 */
export function useUsage(): PollResult<UsageSummary> {
  return usePolling(() => agentApi.getUsage(), USAGE_POLL_MS);
}

/** The usage figures, shown in the side panel. A failed refresh keeps the last figures on
 * screen under the error. */
export function UsageContent({ usage }: { usage: PollResult<UsageSummary> }) {
  return (
    <div className="usage">
      {usage.error !== null && <ErrorMessage message={errorMessage(usage.error)} onRetry={usage.refresh} />}
      {usage.data !== undefined ? (
        <UsageFigures usage={usage.data} />
      ) : (
        usage.error === null && <Loading>Loading usage figures…</Loading>
      )}
    </div>
  );
}
