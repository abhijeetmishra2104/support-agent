// Small display helpers shared by the views. They return strings that React renders as
// text; nothing here builds markup.

const MONEY = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });

/** 24999 -> "$249.99". */
export function formatMoney(cents: number): string {
  return MONEY.format(cents / 100);
}

/**
 * Tool arguments and outputs are JSON strings written by the model or the tools. Valid JSON
 * is re-indented so a person can read it; anything else is shown exactly as it came, so a
 * malformed call is visible rather than hidden.
 */
export function prettyJson(raw: string): string {
  try {
    return JSON.stringify(JSON.parse(raw), null, 2);
  } catch {
    return raw;
  }
}

/** "1 memory", "2 memories". */
export function plural(count: number, one: string, many: string): string {
  return `${count} ${count === 1 ? one : many}`;
}

// Costs per call are fractions of a cent, so up to four decimals are kept: "$0.0123".
const USD = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  minimumFractionDigits: 2,
  maximumFractionDigits: 4,
});

/** 1.5 -> "$1.50", 0.0123 -> "$0.0123". Dollars, not cents (unlike formatMoney). */
export function formatUsd(dollars: number): string {
  return USD.format(dollars);
}

/** 0.25 -> "25%", rounded to a whole percent. */
export function formatPercent(fraction: number): string {
  return `${Math.round(fraction * 100)}%`;
}
