// The store keeps ticket snapshots and handoffs as the JSON it was sent, so their fields are
// checked at the point of display rather than trusted to match the documented types.

/** True for a plain object (not null, not an array). */
export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** `value` when it is a string, otherwise null: never "[object Object]" or "null" on screen. */
export function asText(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

/** `value` when it is a finite number, otherwise null. */
export function asNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** `value` when it is an array, otherwise an empty one. */
export function asList(value: unknown): readonly unknown[] {
  return Array.isArray(value) ? value : [];
}
