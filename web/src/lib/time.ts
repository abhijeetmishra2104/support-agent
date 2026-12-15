// Dates from both APIs are ISO 8601 strings in UTC. They are shown in the viewer's time
// zone; a string that is not a date is shown as it came rather than as "Invalid Date".

const MINUTE_MS = 60_000;
const HOUR_MS = 60 * MINUTE_MS;
const DAY_MS = 24 * HOUR_MS;

const DATE_TIME = new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeStyle: "short" });
const DATE_ONLY = new Intl.DateTimeFormat("en-GB", { dateStyle: "medium" });

function parse(iso: string): Date | null {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? null : date;
}

/** "15 Dec 2026, 14:05". */
export function formatDateTime(iso: string): string {
  const date = parse(iso);
  return date === null ? iso : DATE_TIME.format(date);
}

/** "15 Dec 2026". */
export function formatDate(iso: string): string {
  const date = parse(iso);
  return date === null ? iso : DATE_ONLY.format(date);
}

/** How long ago: "just now", "5 min ago", "3 h ago", "2 d ago". A time in the future
 * (a clock slightly ahead) counts as just now. */
export function formatAge(iso: string, now: number = Date.now()): string {
  const date = parse(iso);
  if (date === null) {
    return iso;
  }
  const elapsed = now - date.getTime();
  if (elapsed < MINUTE_MS) {
    return "just now";
  }
  if (elapsed < HOUR_MS) {
    return `${Math.floor(elapsed / MINUTE_MS)} min ago`;
  }
  if (elapsed < DAY_MS) {
    return `${Math.floor(elapsed / HOUR_MS)} h ago`;
  }
  return `${Math.floor(elapsed / DAY_MS)} d ago`;
}
