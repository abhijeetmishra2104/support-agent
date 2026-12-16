import { describe, expect, it } from "vitest";
import { formatAge, formatDate, formatDateTime } from "./time.ts";

const BASE = Date.parse("2026-12-15T12:00:00Z");
const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;

function ago(ms: number): string {
  return new Date(BASE - ms).toISOString();
}

describe("formatDate", () => {
  it("shows day, short month and year", () => {
    // Noon UTC falls on the same calendar day in almost every time zone.
    expect(formatDate("2026-12-15T12:00:00Z")).toBe("15 Dec 2026");
  });

  it("returns a string that is not a date unchanged", () => {
    expect(formatDate("not a date")).toBe("not a date");
  });
});

describe("formatDateTime", () => {
  it("shows the date and a time of day", () => {
    const text = formatDateTime("2026-12-15T12:00:00Z");
    expect(text).toContain("Dec 2026");
    expect(text).toMatch(/\d{1,2}:\d{2}/);
  });

  it("returns a string that is not a date unchanged", () => {
    expect(formatDateTime("<b>x</b>")).toBe("<b>x</b>");
  });
});

describe("formatAge", () => {
  it.each([
    [0, "just now"],
    [MINUTE - 1, "just now"],
    [MINUTE, "1 min ago"],
    [5 * MINUTE, "5 min ago"],
    [HOUR - 1, "59 min ago"],
    [HOUR, "1 h ago"],
    [3 * HOUR, "3 h ago"],
    [DAY - 1, "23 h ago"],
    [DAY, "1 d ago"],
    [2 * DAY + HOUR, "2 d ago"],
  ])("shows %i ms ago as %s", (elapsed, expected) => {
    expect(formatAge(ago(elapsed), BASE)).toBe(expected);
  });

  it("counts a time in the future as just now", () => {
    expect(formatAge(ago(-5 * MINUTE), BASE)).toBe("just now");
  });

  it("returns a string that is not a date unchanged", () => {
    expect(formatAge("yesterday-ish", BASE)).toBe("yesterday-ish");
  });

  it("measures from the current time by default", () => {
    expect(formatAge(new Date(Date.now() - 2 * HOUR).toISOString())).toBe("2 h ago");
  });
});
