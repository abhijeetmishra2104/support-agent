import { describe, expect, it } from "vitest";
import { ALLOWED_HOSTS_ERROR, parseAllowedHosts } from "./allowedHosts";

describe("parseAllowedHosts", () => {
  it("returns the listed host names, trimmed, lower-cased and without empties", () => {
    expect(parseAllowedHosts(" demo.example.com, ,Support-Box ,,192.168.1.20 ")).toEqual([
      "demo.example.com",
      "support-box",
      "192.168.1.20",
    ]);
  });

  it("drops repeated names", () => {
    expect(parseAllowedHosts("a.example.com,A.example.com")).toEqual(["a.example.com"]);
  });

  it.each([undefined, "", "   ", " , ,, "])(
    "keeps vite's default host check when the value is %j",
    (value) => {
      expect(parseAllowedHosts(value)).toBeUndefined();
    },
  );

  it.each([
    ["a wildcard", "*"],
    ["a wildcard subdomain", "*.example.com"],
    ["a port", "demo.example.com:5173"],
    ["a scheme", "https://demo.example.com"],
    ["a path", "demo.example.com/app"],
    ["a space inside a name", "demo example.com"],
    ["a leading dot", ".example.com"],
    ["a trailing dot", "example.com."],
    ["an empty label", "demo..example.com"],
    ["a hyphen at a label edge", "-demo.example.com"],
    ["an IPv6 address", "::1"],
    ["one bad name among good ones", "demo.example.com,bad host"],
    ["a name that is too long", `${"a".repeat(63)}.`.repeat(4) + "com"],
  ])("refuses %s", (_label, value) => {
    expect(() => parseAllowedHosts(value)).toThrow(ALLOWED_HOSTS_ERROR);
  });

  it("names the variable but does not repeat its value in the error", () => {
    const value = "secret-looking-value:1234";
    let message = "";
    try {
      parseAllowedHosts(value);
    } catch (error) {
      message = (error as Error).message;
    }
    expect(message).toContain("ALLOWED_HOSTS");
    expect(message).not.toContain("secret-looking-value");
    expect(message).not.toContain("1234");
  });
});
