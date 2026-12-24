// Feature 21: the display helpers behind the top bar's initials avatar and the ticket
// cards' reason in words.

import { describe, expect, it } from "vitest";
import { codeWords, initials } from "./format.ts";

describe("initials", () => {
  it.each([
    ["Ada Lovelace", "AL"],
    ["Sam Staff", "SS"],
    ["Store staff", "SS"],
    ["Cher", "C"],
    ["Mary Ann Smith", "MS"],
    ["ada lovelace", "AL"],
    ["  Ada   Lovelace  ", "AL"],
    ["Élodie Durand", "ÉD"],
    ["ægir ölsen", "ÆÖ"],
    ["李 小龙", "李小"],
    ["😀 Smile", "😀S"],
  ])("gives %j the initials %j", (name, expected) => {
    expect(initials(name)).toBe(expected);
  });

  it("never splits a character made of two UTF-16 units", () => {
    const result = initials("𝒜da 𝒱ane");
    expect(Array.from(result)).toEqual(["𝒜", "𝒱"]);
  });

  it.each(["", "   ", "\t\n"])("gives ? for a name with no letters to use (%j)", (name) => {
    expect(initials(name)).toBe("?");
  });

  it("keeps at most two characters", () => {
    for (const name of ["A B C D", "Ada Lovelace Byron King", "😀 😀 😀"]) {
      expect(Array.from(initials(name)).length).toBeLessThanOrEqual(2);
    }
  });

  it("returns plain text for a name holding markup", () => {
    expect(initials("<b>x</b> <script>")).toBe("<<");
  });
});

describe("codeWords", () => {
  it.each([
    ["model_requested", "model requested"],
    ["policy_requires_escalation", "policy requires escalation"],
    ["refund_above_agent_limit", "refund above agent limit"],
    ["plain", "plain"],
    ["Refund above the limit", "Refund above the limit"],
    ["", ""],
  ])("turns %j into %j", (code, expected) => {
    expect(codeWords(code)).toBe(expected);
  });

  it("replaces every underscore", () => {
    expect(codeWords("a_b_c")).not.toContain("_");
  });
});
