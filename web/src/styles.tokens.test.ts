// Features 20 and 21: the colour tokens pass WCAG contrast where they are used, the
// decoration-only grey never colours text, and the component rules take colours, type
// sizes, radii and spacing only from tokens.

import { describe, expect, it } from "vitest";
import css from "./styles.css?raw";
import { contrastRatio, isHex6 } from "./test/contrast.ts";
import {
  type CssRule,
  declared,
  describeRule,
  inContext,
  isRootRule,
  parsePx,
  readStylesheet,
  resolveVars,
  splitTopLevel,
  varNames,
} from "./test/css.ts";

const AA_TEXT = 4.5;
const AA_NON_TEXT = 3;

const HOVER_MEDIA = /\(\s*hover\s*:\s*hover\s*\)[\s\S]*\(\s*pointer\s*:\s*fine\s*\)/;

function sheet(): { rules: CssRule[]; tokens: Map<string, string> } {
  return readStylesheet(css);
}

/** The token's value with var() references followed, as a 6-digit hex colour. */
function colour(tokens: ReadonlyMap<string, string>, name: string): string {
  const raw = tokens.get(name);
  expect(raw, `${name} is not set on :root`).toBeDefined();
  const value = resolveVars(raw ?? "", tokens);
  expect(isHex6(value), `${name} resolves to ${value}, not a 6-digit hex colour`).toBe(true);
  return value;
}

const FIXED_NON_STATUS_BACKGROUNDS = ["--color-bg", "--color-surface", "--color-sunken"];

/** The surface colours text sits on: the three page surfaces and every status tint. */
function backgroundTokens(tokens: ReadonlyMap<string, string>): string[] {
  const tints = Array.from(tokens.keys()).filter((name) => /^--color-.+-bg$/.test(name));
  return [...FIXED_NON_STATUS_BACKGROUNDS, ...tints];
}

function expectContrast(tokens: ReadonlyMap<string, string>, fg: string, bg: string, minimum: number): void {
  const ratio = contrastRatio(colour(tokens, fg), colour(tokens, bg));
  expect(ratio, `${fg} on ${bg} is ${ratio.toFixed(2)}:1, below ${minimum}:1`).toBeGreaterThanOrEqual(minimum);
}

/** Removes :not(...) parts, so `button.primary:hover:not(:disabled)` reads as `button.primary:hover`. */
function withoutNot(selector: string): string {
  let out = selector;
  let previous = "";
  while (previous !== out) {
    previous = out;
    out = out.replace(/:not\([^()]*(?:\([^()]*\)[^()]*)*\)/g, "");
  }
  return out.trim();
}

/** The colour a declaration value names, resolved: `background` may be a shorthand. */
function colourIn(value: string, tokens: ReadonlyMap<string, string>): string | undefined {
  return splitTopLevel(resolveVars(value, tokens), " ").find((part) => isHex6(part));
}

function primaryButtonColours(
  rules: CssRule[],
  tokens: ReadonlyMap<string, string>,
  hover: boolean,
): { text: string | undefined; fill: string | undefined } {
  let text: string | undefined;
  let fill: string | undefined;
  const apply = (rule: CssRule): void => {
    const color = declared(rule, "color");
    const background = declared(rule, "background-color") ?? declared(rule, "background");
    if (color !== undefined) {
      text = colourIn(color, tokens);
    }
    if (background !== undefined) {
      fill = colourIn(background, tokens);
    }
  };
  for (const rule of rules) {
    if (rule.context.length === 0 && rule.selectors.includes("button.primary")) {
      apply(rule);
    }
  }
  if (hover) {
    for (const rule of rules) {
      if (inContext(rule, HOVER_MEDIA) && rule.selectors.some((s) => withoutNot(s) === "button.primary:hover")) {
        apply(rule);
      }
    }
  }
  return { text, fill };
}

describe("the contrast helper", () => {
  it("gives the WCAG ratios for known pairs", () => {
    expect(contrastRatio("#000000", "#FFFFFF")).toBeCloseTo(21, 5);
    expect(contrastRatio("#FFFFFF", "#FFFFFF")).toBeCloseTo(1, 5);
    expect(contrastRatio("#777777", "#FFFFFF")).toBeCloseTo(4.48, 2);
    expect(contrastRatio("#FFFFFF", "#777777")).toBeCloseTo(contrastRatio("#777777", "#FFFFFF"), 10);
  });
});

describe("the stylesheet", () => {
  it("is read in full, with a :root token block", () => {
    const { tokens } = sheet();
    expect(tokens.size).toBeGreaterThan(20);
  });
});

describe("palette tokens", () => {
  it.each([
    ["--color-bg", "#FBFAF8"],
    ["--color-surface", "#FFFFFF"],
    ["--color-sunken", "#F1EFEB"],
    ["--color-bubble-bg", "#EFEDE8"],
    ["--color-rule", "#ECEAE6"],
    ["--color-decor", "#A8A49C"],
    ["--color-border-strong", "#8A857D"],
    ["--color-ink", "#1C1B19"],
    ["--color-ink-secondary", "#44413C"],
    ["--color-ink-muted", "#6E6A63"],
    ["--color-accent", "#1F6F5C"],
    ["--color-focus", "#1F6F5C"],
    ["--color-accent-hover", "#185A4A"],
    ["--color-accent-bg", "#E6EFEA"],
    ["--color-on-accent", "#FFFFFF"],
    ["--color-glow-bg", "#E3EFE9"],
    ["--color-backdrop", "#1C1B19"],
    ["--color-success", "#2E6B47"],
    ["--color-success-bg", "#E6F2EB"],
    ["--color-error", "#A3352A"],
    ["--color-error-bg", "#FBEAE7"],
    ["--color-warning", "#6B4E16"],
    ["--color-warning-bg", "#FFF8EC"],
    ["--color-warning-border", "#F3E3C3"],
  ])("sets %s to the spec's %s", (name, hex) => {
    const { tokens } = sheet();
    expect(colour(tokens, name).toUpperCase()).toBe(hex);
  });

  it("gives every colour token a 6-digit hex value", () => {
    const { tokens } = sheet();
    const names = Array.from(tokens.keys()).filter((name) => name.startsWith("--color-"));
    expect(names.length).toBeGreaterThanOrEqual(10);
    for (const name of names) {
      colour(tokens, name);
    }
  });

  it("has a background tint for each status colour", () => {
    const { tokens } = sheet();
    for (const status of ["error", "warning", "success"]) {
      colour(tokens, `--color-${status}`);
      colour(tokens, `--color-${status}-bg`);
    }
  });
});

describe("text contrast (WCAG AA)", () => {
  it.each(["--color-ink", "--color-ink-secondary", "--color-ink-muted"])(
    "keeps %s at 4.5:1 or more on every background",
    (fg) => {
      const { tokens } = sheet();
      const backgrounds = backgroundTokens(tokens);
      for (const bg of ["--color-bubble-bg", "--color-accent-bg", "--color-glow-bg", "--color-warning-bg"]) {
        expect(backgrounds, `${bg} is not checked as a background`).toContain(bg);
      }
      for (const bg of backgrounds) {
        expectContrast(tokens, fg, bg, AA_TEXT);
      }
    },
  );

  it("keeps the green accent used as text at 4.5:1 or more on every background", () => {
    const { tokens } = sheet();
    for (const bg of backgroundTokens(tokens)) {
      expectContrast(tokens, "--color-accent", bg, AA_TEXT);
    }
  });

  it("keeps white on the accent and on its hover shade at 4.5:1 or more", () => {
    const { tokens } = sheet();
    expectContrast(tokens, "--color-on-accent", "--color-accent", AA_TEXT);
    expectContrast(tokens, "--color-on-accent", "--color-accent-hover", AA_TEXT);
  });

  it("keeps the handoff callout's text at 4.5:1 or more on the callout", () => {
    const { tokens } = sheet();
    expectContrast(tokens, "--color-warning", "--color-warning-bg", AA_TEXT);
  });

  it.each(["error", "warning", "success"])("keeps the %s text at 4.5:1 or more on its tint, the page and a panel", (status) => {
    const { tokens } = sheet();
    for (const bg of [`--color-${status}-bg`, "--color-bg", "--color-surface"]) {
      expectContrast(tokens, `--color-${status}`, bg, AA_TEXT);
    }
  });

  it("keeps the primary button's text at 4.5:1 or more on its fill", () => {
    const { rules, tokens } = sheet();
    const { text, fill } = primaryButtonColours(rules, tokens, false);
    expect(text, "button.primary sets no color").toBeDefined();
    expect(fill, "button.primary sets no background colour").toBeDefined();
    expect(contrastRatio(text ?? "#000000", fill ?? "#000000")).toBeGreaterThanOrEqual(AA_TEXT);
  });

  it("keeps the primary button's text at 4.5:1 or more on its hover fill", () => {
    const { rules, tokens } = sheet();
    const hoverRules = rules.filter(
      (rule) => inContext(rule, HOVER_MEDIA) && rule.selectors.some((s) => withoutNot(s) === "button.primary:hover"),
    );
    expect(hoverRules.length, "no button.primary:hover rule inside (hover: hover) and (pointer: fine)").toBeGreaterThan(0);
    const { text, fill } = primaryButtonColours(rules, tokens, true);
    expect(contrastRatio(text ?? "#000000", fill ?? "#000000")).toBeGreaterThanOrEqual(AA_TEXT);
  });
});

describe("the decoration-only grey", () => {
  /** Properties that set the colour of text, including placeholders. */
  const TEXT_COLOUR_PROPERTIES = new Set(["color", "-webkit-text-fill-color"]);

  it("is never the colour of text or a placeholder", () => {
    const { rules, tokens } = sheet();
    const decor = colour(tokens, "--color-decor").toUpperCase();
    const offenders = rules
      .filter((rule) => !isRootRule(rule))
      .flatMap((rule) =>
        rule.declarations
          .filter((d) => TEXT_COLOUR_PROPERTIES.has(d.property))
          .filter(
            (d) => varNames(d.value).includes("--color-decor") || colourIn(d.value, tokens)?.toUpperCase() === decor,
          )
          .map((d) => `${describeRule(rule)} { ${d.property}: ${d.value} }`),
      );
    expect(offenders).toEqual([]);
  });

  it("is not the value of any text colour token", () => {
    const { tokens } = sheet();
    const decor = colour(tokens, "--color-decor").toUpperCase();
    for (const name of ["--color-ink", "--color-ink-secondary", "--color-ink-muted"]) {
      expect(colour(tokens, name).toUpperCase(), name).not.toBe(decor);
    }
  });
});

describe("non-text contrast", () => {
  it("keeps the green accent at 3:1 or more on the page and on panels", () => {
    const { tokens } = sheet();
    for (const bg of ["--color-bg", "--color-surface"]) {
      expectContrast(tokens, "--color-accent", bg, AA_NON_TEXT);
    }
  });

  it("keeps control borders at 3:1 or more on the page and on panels", () => {
    const { tokens } = sheet();
    for (const bg of ["--color-bg", "--color-surface"]) {
      expectContrast(tokens, "--color-border-strong", bg, AA_NON_TEXT);
    }
  });
});

describe("type and size", () => {
  const SERIF_FAMILIES = /^(?:serif|ui-serif|georgia|times|times new roman|iowan old style|charter|palatino|palatino linotype|cambria|book antiqua|source serif pro|source serif 4)$/i;

  it("uses no serif face anywhere", () => {
    const { rules, tokens } = sheet();
    const offenders = rules.flatMap((rule) =>
      rule.declarations
        .filter((d) => d.property === "font-family" || d.property === "font" || /^--font-/.test(d.property))
        .filter((d) =>
          splitTopLevel(resolveVars(d.value, tokens), ",")
            .map((family) => family.replace(/^["']|["']$/g, "").trim())
            .some((family) => SERIF_FAMILIES.test(family)),
        )
        .map((d) => `${describeRule(rule)} { ${d.property}: ${d.value} }`),
    );
    expect(offenders).toEqual([]);
  });

  it("keeps every font weight at 650 or below", () => {
    const { rules, tokens } = sheet();
    const offenders = rules.flatMap((rule) =>
      rule.declarations
        .filter((d) => d.property === "font-weight" || /^--weight-/.test(d.property))
        .filter((d) => {
          const value = resolveVars(d.value, tokens);
          if (value === "bold" || value === "bolder") {
            return true;
          }
          const weight = Number(value);
          return Number.isFinite(weight) && weight > 650;
        })
        .map((d) => `${describeRule(rule)} { ${d.property}: ${d.value} }`),
    );
    expect(offenders).toEqual([]);
  });

  it("makes controls at least 40 px high", () => {
    const { tokens } = sheet();
    const raw = resolveVars(tokens.get("--control-height") ?? "", tokens);
    const rem = /^(\d*\.?\d+)rem$/.exec(raw);
    const px = rem === null ? parsePx(raw) : Number(rem[1]) * 16;
    expect(px, `--control-height is ${raw === "" ? "not set" : raw}`).not.toBeNull();
    expect(px ?? 0).toBeGreaterThanOrEqual(40);
  });
});

describe("forced colours", () => {
  const FORCED = /forced-colors\s*:\s*active/;

  function forcedRules(rules: CssRule[], selectorPart: string): CssRule[] {
    return rules.filter((rule) => inContext(rule, FORCED) && rule.selectors.some((s) => s.includes(selectorPart)));
  }

  function mentions(rule: CssRule, keyword: string): boolean {
    return rule.declarations.some((d) => new RegExp(`\\b${keyword}\\b`).test(d.value));
  }

  it("marks the current view in the segmented control with Highlight", () => {
    const { rules } = sheet();
    const own = forcedRules(rules, '.segment[aria-current="page"]');
    expect(own.some((rule) => mentions(rule, "Highlight")), "no forced-colours rule for the current segment").toBe(true);
  });

  it("marks the selected ticket with Highlight", () => {
    const { rules } = sheet();
    const own = forcedRules(rules, '[aria-current="true"]');
    expect(own.some((rule) => mentions(rule, "Highlight")), "no forced-colours rule for the selected ticket").toBe(true);
  });

  it("draws the open side panel's edge in CanvasText", () => {
    const { rules } = sheet();
    const own = forcedRules(rules, ".side-panel");
    const edge = own.some((rule) =>
      rule.declarations.some((d) => /^border(-left|-inline-start)?$/.test(d.property) && /\bCanvasText\b/.test(d.value)),
    );
    expect(edge, "no forced-colours border in CanvasText on .side-panel").toBe(true);
  });
});

describe("focus ring", () => {
  function focusRules(rules: CssRule[]): CssRule[] {
    return rules.filter(
      (rule) =>
        rule.selectors.some((s) => s.includes(":focus-visible") && !s.includes(":not(:focus-visible)")) &&
        rule.declarations.some((d) => d.property.startsWith("outline")),
    );
  }

  /** The ring's colour and width from `outline` or the longhands. */
  function ring(rule: CssRule, tokens: ReadonlyMap<string, string>): { color?: string; width?: number; none: boolean } {
    const result: { color?: string; width?: number; none: boolean } = { none: false };
    const outline = declared(rule, "outline");
    if (outline !== undefined) {
      const parts = splitTopLevel(resolveVars(outline, tokens), " ");
      result.none = parts.includes("none") || parts.includes("0");
      const hex = parts.find((part) => isHex6(part));
      if (hex !== undefined) {
        result.color = hex;
      }
      const width = parts.map((part) => parsePx(part)).find((px) => px !== null);
      if (width !== undefined && width !== null) {
        result.width = width;
      }
    }
    const color = declared(rule, "outline-color");
    if (color !== undefined) {
      result.color = resolveVars(color, tokens);
    }
    const width = declared(rule, "outline-width");
    if (width !== undefined) {
      result.width = parsePx(resolveVars(width, tokens)) ?? Number.NaN;
    }
    const style = declared(rule, "outline-style");
    if (style !== undefined && style.trim() === "none") {
      result.none = true;
    }
    return result;
  }

  it("draws a 2px ring with an offset on every :focus-visible element", () => {
    const { rules, tokens } = sheet();
    const base = rules.filter((rule) => rule.context.length === 0 && rule.selectors.includes(":focus-visible"));
    expect(base.length, "no top-level :focus-visible rule").toBeGreaterThan(0);
    const last = base.at(-1) as CssRule;
    const { width, color, none } = ring(last, tokens);
    expect(none).toBe(false);
    expect(color, ":focus-visible sets no outline colour").toBeDefined();
    expect(width).toBe(2);
    const offset = declared(last, "outline-offset");
    expect(offset, ":focus-visible sets no outline-offset").toBeDefined();
    const px = parsePx(resolveVars(offset ?? "", tokens));
    expect(px).not.toBeNull();
    expect(px).not.toBe(0);
  });

  it("never removes the ring for a :focus-visible element", () => {
    const { rules, tokens } = sheet();
    for (const rule of focusRules(rules)) {
      expect(ring(rule, tokens).none, describeRule(rule)).toBe(false);
    }
  });

  it("keeps every ring 2px wide and at 3:1 or more on every background", () => {
    const { rules, tokens } = sheet();
    const all = focusRules(rules);
    expect(all.length).toBeGreaterThan(0);
    for (const rule of all) {
      const { color, width } = ring(rule, tokens);
      if (width !== undefined) {
        expect(width, `${describeRule(rule)} ring width`).toBe(2);
      }
      if (color !== undefined) {
        expect(isHex6(color), `${describeRule(rule)} ring colour ${color}`).toBe(true);
        for (const bg of backgroundTokens(tokens)) {
          const ratio = contrastRatio(color, colour(tokens, bg));
          expect(ratio, `${describeRule(rule)} ring on ${bg}: ${ratio.toFixed(2)}:1`).toBeGreaterThanOrEqual(AA_NON_TEXT);
        }
      }
    }
  });
});

describe("component rules use only tokens", () => {
  /** Rules other than the :root token blocks (top level or inside a media query). */
  function componentRules(rules: CssRule[]): CssRule[] {
    return rules.filter((rule) => !isRootRule(rule));
  }

  const COLOUR_LITERAL = /#[0-9a-f]{3,8}\b|\b(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch|color|color-mix)\(|\b(?:white|black)\b/i;

  it("writes no colour literal outside :root", () => {
    const { rules } = sheet();
    const offenders = componentRules(rules).flatMap((rule) =>
      rule.declarations
        .filter((d) => !d.property.startsWith("--") && COLOUR_LITERAL.test(d.value))
        .map((d) => `${describeRule(rule)} { ${d.property}: ${d.value} }`),
    );
    expect(offenders).toEqual([]);
  });

  it("takes every font size from a --text-* token", () => {
    const { rules } = sheet();
    const offenders = componentRules(rules).flatMap((rule) =>
      rule.declarations
        .filter((d) => d.property === "font-size" && !/^var\(--text-[a-z0-9-]+\)$/.test(d.value) && d.value !== "inherit")
        .map((d) => `${describeRule(rule)} { font-size: ${d.value} }`),
    );
    expect(offenders).toEqual([]);
  });

  it("takes every radius from a --radius-* token", () => {
    const { rules } = sheet();
    const offenders = componentRules(rules).flatMap((rule) =>
      rule.declarations
        .filter((d) => /^border(-[a-z]+)*-radius$/.test(d.property))
        .filter((d) => !splitTopLevel(d.value, " ").every((part) => part === "0" || /^var\(--radius-[a-z0-9-]+\)$/.test(part)))
        .map((d) => `${describeRule(rule)} { ${d.property}: ${d.value} }`),
    );
    expect(offenders).toEqual([]);
  });

  /** One part of a margin, padding or gap: a --space-* token, 0, auto, or calc() of those. */
  function isSpacingPart(part: string): boolean {
    if (part === "0" || part === "auto" || /^var\(--space-[a-z0-9-]+\)$/.test(part)) {
      return true;
    }
    const calc = /^calc\((.*)\)$/.exec(part);
    if (calc === null) {
      return false;
    }
    const rest = (calc[1] ?? "").replace(/var\(--space-[a-z0-9-]+\)/g, "");
    // Only operators, plain numbers and parentheses may remain once the tokens are taken out.
    return /^[\s\d.()+\-*/]*$/.test(rest);
  }

  it("takes every margin, padding and gap from a --space-* token", () => {
    const { rules } = sheet();
    const spacing = /^(margin|padding)(-(top|right|bottom|left|block|inline)(-(start|end))?)?$|^(row-|column-)?gap$/;
    const offenders = componentRules(rules).flatMap((rule) =>
      rule.declarations
        .filter((d) => spacing.test(d.property))
        .filter((d) => !splitTopLevel(d.value, " ").every(isSpacingPart))
        .map((d) => `${describeRule(rule)} { ${d.property}: ${d.value} }`),
    );
    expect(offenders).toEqual([]);
  });
});
