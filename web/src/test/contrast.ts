// WCAG 2.x contrast, for checking the colour tokens in styles.css.
// https://www.w3.org/TR/WCAG22/#dfn-relative-luminance

const HEX6 = /^#([0-9a-f]{6})$/i;

export function isHex6(value: string): boolean {
  return HEX6.test(value.trim());
}

function channels(hex: string): [number, number, number] {
  const match = HEX6.exec(hex.trim());
  if (match === null || match[1] === undefined) {
    throw new Error(`not a 6-digit hex colour: ${hex}`);
  }
  const digits = match[1];
  return [0, 2, 4].map((start) => parseInt(digits.slice(start, start + 2), 16) / 255) as [number, number, number];
}

function linear(channel: number): number {
  return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
}

export function relativeLuminance(hex: string): number {
  const [r, g, b] = channels(hex).map(linear) as [number, number, number];
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** The contrast ratio of two colours, from 1 to 21, whichever is lighter. */
export function contrastRatio(a: string, b: string): number {
  const la = relativeLuminance(a);
  const lb = relativeLuminance(b);
  const [light, dark] = la >= lb ? [la, lb] : [lb, la];
  return (light + 0.05) / (dark + 0.05);
}
