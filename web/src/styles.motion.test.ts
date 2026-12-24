// Features 20 and 21: motion in styles.css stays calm and short. Only cheap properties
// transition, nothing runs longer than 300 ms, hover movement is limited to fine pointers,
// entrances apply only to rows that arrive live and to the opening side panel, the panel
// leaves faster than it enters, and reduced motion removes movement.

import { describe, expect, it } from "vitest";
import css from "./styles.css?raw";
import {
  type CssRule,
  declared,
  describeRule,
  inContext,
  parseMs,
  readStylesheet,
  resolveVars,
  splitTopLevel,
  stripComments,
  varNames,
} from "./test/css.ts";

const ALLOWED_TRANSITION_PROPERTIES = new Set([
  "transform",
  "opacity",
  "color",
  "background-color",
  "border-color",
  "box-shadow",
]);
const MAX_DURATION_MS = 300;
const TIMING_KEYWORDS = new Set(["ease", "linear", "ease-in", "ease-out", "ease-in-out", "step-start", "step-end"]);
const HOVER_MEDIA = /\(\s*hover\s*:\s*hover\s*\)[\s\S]*\(\s*pointer\s*:\s*fine\s*\)/;
const REDUCED_MOTION = /prefers-reduced-motion\s*:\s*reduce/;
const ENTERING = [".message-enter", ".live-steps-enter li", ".handoff-callout"];
const PANEL_OPEN = '.side-panel[data-open="true"]';
const PANEL_CLOSED = '.side-panel[data-open="false"]';

function sheet(): { rules: CssRule[]; tokens: Map<string, string> } {
  return readStylesheet(css);
}

interface TransitionItem {
  rule: CssRule;
  text: string;
  /** The transitioned property, or "all" when the item names none. */
  property: string;
  /** Every time in the item (duration and delay), resolved, in ms. */
  timesMs: number[];
  /** The time parts as written, before var() is followed. */
  writtenTimes: string[];
  writtenEasings: string[];
}

function isTimingFunction(part: string): boolean {
  return TIMING_KEYWORDS.has(part) || /^(cubic-bezier|steps|linear)\(/.test(part);
}

/** Every item of every `transition` shorthand, split on top-level commas. */
function transitionItems(rules: CssRule[], tokens: ReadonlyMap<string, string>): TransitionItem[] {
  const items: TransitionItem[] = [];
  for (const rule of rules) {
    for (const declaration of rule.declarations) {
      if (declaration.property !== "transition") {
        continue;
      }
      for (const text of splitTopLevel(declaration.value, ",")) {
        const parts = splitTopLevel(text, " ");
        let property = "all";
        const timesMs: number[] = [];
        const writtenTimes: string[] = [];
        const writtenEasings: string[] = [];
        for (const part of parts) {
          const resolved = resolveVars(part, tokens);
          const ms = parseMs(resolved);
          if (ms !== null) {
            timesMs.push(ms);
            writtenTimes.push(part);
          } else if (isTimingFunction(resolved)) {
            writtenEasings.push(part);
          } else if (/^[a-z-]+$/i.test(part)) {
            property = part.toLowerCase();
          }
        }
        items.push({ rule, text, property, timesMs, writtenTimes, writtenEasings });
      }
    }
  }
  return items;
}

describe("transitions", () => {
  it("never transitions all", () => {
    const { rules, tokens } = sheet();
    const offenders = [
      ...transitionItems(rules, tokens)
        .filter((item) => item.property === "all" && item.text !== "none")
        .map((item) => `${describeRule(item.rule)} { transition: ${item.text} }`),
      ...rules.flatMap((rule) =>
        rule.declarations
          .filter((d) => d.property === "transition-property" && splitTopLevel(d.value, ",").includes("all"))
          .map((d) => `${describeRule(rule)} { transition-property: ${d.value} }`),
      ),
    ];
    expect(offenders).toEqual([]);
  });

  it("transitions only transform, opacity, color, background-color, border-color and box-shadow", () => {
    const { rules, tokens } = sheet();
    const items = transitionItems(rules, tokens).filter((item) => item.text !== "none");
    expect(items.length, "the stylesheet has no transitions at all").toBeGreaterThan(0);
    const offenders = items
      .filter((item) => !ALLOWED_TRANSITION_PROPERTIES.has(item.property))
      .map((item) => `${describeRule(item.rule)}: ${item.text}`);
    const longhands = rules.flatMap((rule) =>
      rule.declarations
        .filter((d) => d.property === "transition-property")
        .flatMap((d) => splitTopLevel(d.value, ","))
        .filter((property) => !ALLOWED_TRANSITION_PROPERTIES.has(property) && property !== "none")
        .map((property) => `${describeRule(rule)}: transition-property ${property}`),
    );
    expect([...offenders, ...longhands]).toEqual([]);
  });

  it("gives every transition a duration of 300 ms or less", () => {
    const { rules, tokens } = sheet();
    for (const item of transitionItems(rules, tokens).filter((i) => i.text !== "none")) {
      expect(item.timesMs.length, `${describeRule(item.rule)}: ${item.text} has no duration`).toBeGreaterThan(0);
      for (const ms of item.timesMs) {
        expect(ms, `${describeRule(item.rule)}: ${item.text}`).toBeLessThanOrEqual(MAX_DURATION_MS);
      }
    }
    for (const rule of rules) {
      for (const d of rule.declarations.filter((x) => x.property === "transition-duration" || x.property === "transition-delay")) {
        for (const part of splitTopLevel(d.value, ",")) {
          const ms = parseMs(resolveVars(part, tokens));
          expect(ms, `${describeRule(rule)} { ${d.property}: ${d.value} }`).not.toBeNull();
          expect(ms ?? 0).toBeLessThanOrEqual(MAX_DURATION_MS);
        }
      }
    }
  });

  it("takes every transition's duration and easing from a token", () => {
    const { rules, tokens } = sheet();
    for (const item of transitionItems(rules, tokens).filter((i) => i.text !== "none")) {
      for (const part of [...item.writtenTimes, ...item.writtenEasings]) {
        expect(part, `${describeRule(item.rule)}: ${item.text}`).toMatch(/^var\(--(duration|ease)-[a-z0-9-]+\)$/);
      }
    }
  });

  it("keeps every duration token at 300 ms or less, at the root and under reduced motion", () => {
    const { rules } = sheet();
    const durations = rules.flatMap((rule) =>
      rule.declarations.filter((d) => d.property.startsWith("--duration-")).map((d) => ({ rule, d })),
    );
    expect(durations.length).toBeGreaterThan(0);
    for (const { rule, d } of durations) {
      const ms = parseMs(d.value);
      expect(ms, `${describeRule(rule)} { ${d.property}: ${d.value} }`).not.toBeNull();
      expect(ms ?? 0, `${d.property}`).toBeLessThanOrEqual(MAX_DURATION_MS);
    }
  });

  it("keeps the press quick and the entrance about 200 ms", () => {
    const { tokens } = sheet();
    const press = parseMs(tokens.get("--duration-press") ?? "");
    const enter = parseMs(tokens.get("--duration-enter") ?? "");
    expect(press, "--duration-press").not.toBeNull();
    expect(press ?? 0).toBeLessThanOrEqual(160);
    expect(enter, "--duration-enter").not.toBeNull();
    expect(enter ?? 0).toBeGreaterThanOrEqual(150);
    expect(enter ?? 0).toBeLessThanOrEqual(250);
  });

  it("uses no keyframe animation", () => {
    const { rules } = sheet();
    expect(stripComments(css)).not.toMatch(/@keyframes/i);
    const animated = rules.flatMap((rule) =>
      rule.declarations
        .filter((d) => d.property === "animation" || d.property.startsWith("animation-"))
        .map((d) => `${describeRule(rule)} { ${d.property}: ${d.value} }`),
    );
    expect(animated).toEqual([]);
  });
});

describe("hover", () => {
  it("puts every :hover rule inside (hover: hover) and (pointer: fine)", () => {
    const { rules } = sheet();
    const hoverRules = rules.filter((rule) => rule.selector.includes(":hover"));
    expect(hoverRules.length, "the stylesheet has no hover rules").toBeGreaterThan(0);
    const outside = hoverRules.filter((rule) => !inContext(rule, HOVER_MEDIA)).map(describeRule);
    expect(outside).toEqual([]);
  });

  it("never moves or scales anything on hover", () => {
    const { rules } = sheet();
    const moving = rules
      .filter((rule) => rule.selector.includes(":hover"))
      .flatMap((rule) =>
        rule.declarations
          .filter((d) => ["transform", "translate", "scale", "rotate"].includes(d.property))
          .map((d) => `${describeRule(rule)} { ${d.property}: ${d.value} }`),
      );
    expect(moving).toEqual([]);
  });
});

describe("press", () => {
  it("sets the press scale to 0.97", () => {
    const { tokens } = sheet();
    expect(Number(tokens.get("--press-scale"))).toBe(0.97);
  });

  it("scales a pressed button with the press token, except when disabled or keyboard-focused", () => {
    const { rules } = sheet();
    const press = rules.filter(
      (rule) => rule.selector.includes(":active") && declared(rule, "transform") !== undefined,
    );
    expect(press.length, "no :active rule sets a transform").toBeGreaterThan(0);
    for (const rule of press) {
      for (const selector of rule.selectors.filter((s) => s.includes(":active"))) {
        expect(selector, describeRule(rule)).toContain(":not(:disabled)");
        expect(selector, describeRule(rule)).toContain(":not(:focus-visible)");
      }
      expect(declared(rule, "transform")?.replace(/\s+/g, "")).toBe("scale(var(--press-scale))");
    }
    expect(press.some((rule) => rule.selectors.some((s) => s.startsWith("button:active")))).toBe(true);
  });
});

describe("entrances", () => {
  function startingStyleRules(rules: CssRule[]): CssRule[] {
    return rules.filter((rule) => inContext(rule, /^@starting-style\b/));
  }

  it("starts only live messages, live steps, the handoff callout and the open panel from a starting style", () => {
    const { rules } = sheet();
    const selectors = new Set(startingStyleRules(rules).flatMap((rule) => rule.selectors));
    expect([...selectors].sort()).toEqual([...ENTERING, PANEL_OPEN].sort());
  });

  it("starts each entrance transparent and moved by the entrance distance", () => {
    const { rules } = sheet();
    const starting = startingStyleRules(rules);
    for (const selector of ENTERING) {
      const own = starting.filter((rule) => rule.selectors.includes(selector));
      expect(own.length, `no @starting-style for ${selector}`).toBeGreaterThan(0);
      const opacity = own.map((rule) => declared(rule, "opacity")).filter((v) => v !== undefined).at(-1);
      const transform = own.map((rule) => declared(rule, "transform")).filter((v) => v !== undefined).at(-1);
      expect(opacity, selector).toBe("0");
      expect(varNames(transform ?? ""), `${selector} transform ${transform ?? "(none)"}`).toContain("--enter-distance");
    }
  });

  it("transitions opacity and transform on each entering element", () => {
    const { rules, tokens } = sheet();
    const items = transitionItems(rules, tokens).filter((item) => !inContext(item.rule, /^@starting-style\b/));
    for (const selector of ENTERING) {
      const own = items.filter((item) => item.rule.selectors.includes(selector)).map((item) => item.property);
      expect(own, selector).toContain("opacity");
      expect(own, selector).toContain("transform");
    }
  });
});

describe("the side panel", () => {
  /** Transition items of rules (outside @starting-style) whose selector list holds `selector`. */
  function itemsFor(rules: CssRule[], tokens: ReadonlyMap<string, string>, selector: string): TransitionItem[] {
    return transitionItems(rules, tokens).filter(
      (item) => !inContext(item.rule, /^@starting-style\b/) && item.rule.selectors.includes(selector),
    );
  }

  function lastDeclared(rules: CssRule[], selector: string, property: string): string | undefined {
    return rules
      .filter((rule) => !inContext(rule, /^@starting-style\b/) && rule.selectors.includes(selector))
      .map((rule) => declared(rule, property))
      .filter((value) => value !== undefined)
      .at(-1);
  }

  it("starts the opening panel transparent and moved by the panel distance", () => {
    const { rules } = sheet();
    const own = rules.filter((rule) => inContext(rule, /^@starting-style\b/) && rule.selectors.includes(PANEL_OPEN));
    expect(own.length, `no @starting-style for ${PANEL_OPEN}`).toBeGreaterThan(0);
    const opacity = own.map((rule) => declared(rule, "opacity")).filter((v) => v !== undefined).at(-1);
    const transform = own.map((rule) => declared(rule, "transform")).filter((v) => v !== undefined).at(-1);
    expect(opacity).toBe("0");
    expect(varNames(transform ?? ""), `transform ${transform ?? "(none)"}`).toContain("--panel-distance");
  });

  it("slides in on the panel-enter duration with a strong ease-out, moving opacity and transform", () => {
    const { rules, tokens } = sheet();
    const items = itemsFor(rules, tokens, ".side-panel");
    for (const property of ["opacity", "transform"]) {
      const own = items.filter((item) => item.property === property);
      expect(own.length, `.side-panel does not transition ${property}`).toBeGreaterThan(0);
      for (const item of own) {
        expect(item.writtenTimes, item.text).toContain("var(--duration-panel-enter)");
        expect(item.writtenEasings, item.text).toContain("var(--ease-out)");
      }
    }
  });

  it("leaves on the shorter panel-exit duration, moving opacity and transform", () => {
    const { rules, tokens } = sheet();
    const items = itemsFor(rules, tokens, PANEL_CLOSED);
    for (const property of ["opacity", "transform"]) {
      const own = items.filter((item) => item.property === property);
      expect(own.length, `${PANEL_CLOSED} does not transition ${property}`).toBeGreaterThan(0);
      for (const item of own) {
        expect(item.writtenTimes, item.text).toContain("var(--duration-panel-exit)");
        expect(item.writtenEasings, item.text).toContain("var(--ease-exit)");
      }
    }
  });

  it("hides the closed panel: transparent, moved by the panel distance, not clickable", () => {
    const { rules } = sheet();
    expect(lastDeclared(rules, PANEL_CLOSED, "opacity")).toBe("0");
    expect(varNames(lastDeclared(rules, PANEL_CLOSED, "transform") ?? "")).toContain("--panel-distance");
    expect(lastDeclared(rules, PANEL_CLOSED, "pointer-events")).toBe("none");
  });

  it("enters in about 240 ms and leaves faster, in about 180 ms", () => {
    const { tokens } = sheet();
    const enter = parseMs(tokens.get("--duration-panel-enter") ?? "");
    const exit = parseMs(tokens.get("--duration-panel-exit") ?? "");
    expect(enter, "--duration-panel-enter").not.toBeNull();
    expect(exit, "--duration-panel-exit").not.toBeNull();
    expect(enter ?? 0).toBeGreaterThanOrEqual(200);
    expect(enter ?? 0).toBeLessThanOrEqual(260);
    expect(exit ?? 0).toBeGreaterThanOrEqual(150);
    expect(exit ?? 0).toBeLessThanOrEqual(200);
    expect(exit ?? 0).toBeLessThan(enter ?? 0);
  });

  it("uses a cubic-bezier ease-out and exit easing from tokens", () => {
    const { tokens } = sheet();
    expect(resolveVars(tokens.get("--ease-out") ?? "", tokens).replace(/\s+/g, "")).toBe("cubic-bezier(0.23,1,0.32,1)");
    const exit = resolveVars(tokens.get("--ease-exit") ?? "", tokens);
    expect(exit, "--ease-exit is not set").not.toBe("");
    expect(isTimingFunction(exit), `--ease-exit is ${exit}`).toBe(true);
  });

  it("fades the backdrop with opacity alone", () => {
    const { rules, tokens } = sheet();
    const items = transitionItems(rules, tokens).filter(
      (item) => item.text !== "none" && item.rule.selectors.some((s) => s.startsWith(".side-panel-backdrop")),
    );
    expect(items.length, "the backdrop has no transition").toBeGreaterThan(0);
    expect(items.map((item) => item.property).filter((property) => property !== "opacity")).toEqual([]);
  });
});

describe("reduced motion", () => {
  function reducedRootDeclarations(rules: CssRule[]): Map<string, string> {
    const values = new Map<string, string>();
    for (const rule of rules) {
      if (inContext(rule, REDUCED_MOTION) && rule.selectors.includes(":root")) {
        for (const d of rule.declarations) {
          values.set(d.property, d.value);
        }
      }
    }
    return values;
  }

  it("has a prefers-reduced-motion: reduce block", () => {
    const { rules } = sheet();
    expect(rules.some((rule) => inContext(rule, REDUCED_MOTION))).toBe(true);
  });

  it("turns the press scale off and the entrance distance to zero", () => {
    const { rules } = sheet();
    const reduced = reducedRootDeclarations(rules);
    expect(Number(reduced.get("--press-scale"))).toBe(1);
    expect(["0", "0px"]).toContain(reduced.get("--enter-distance"));
  });

  it("stops the side panel sliding", () => {
    const { rules } = sheet();
    const reduced = reducedRootDeclarations(rules);
    expect(["0", "0px"]).toContain(reduced.get("--panel-distance"));
  });
});

describe("long text", () => {
  it.each(["p", "li", "td", "dd", "pre", "code", "summary", ".text"])("still wraps anywhere inside %s", (selector) => {
    const { rules } = sheet();
    const wraps = rules.some(
      (rule) =>
        rule.context.length === 0 &&
        rule.selectors.includes(selector) &&
        declared(rule, "overflow-wrap") === "anywhere",
    );
    expect(wraps).toBe(true);
  });
});
