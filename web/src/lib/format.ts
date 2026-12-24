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

/** "Uma Patel" -> "UP", "Store staff" -> "SS", "Cher" -> "C": the first letter of the
 * first and last words, for an avatar. Whole characters, so an emoji or an accented letter
 * is never cut in half; "?" when the name has no letters to take. */
export function initials(name: string): string {
  const words = name.trim().split(/\s+/).filter((word) => word !== "");
  const first = words[0];
  if (first === undefined) {
    return "?";
  }
  const last = words.length > 1 ? words[words.length - 1] : undefined;
  const letters = [first, last].flatMap((word) => (word === undefined ? [] : [Array.from(word)[0] ?? ""]));
  const result = letters.join("").toUpperCase();
  return result === "" ? "?" : result;
}

/** "refund_over_limit" -> "refund over limit": a stored code read as words. */
export function codeWords(code: string): string {
  return code.replace(/_/g, " ");
}
