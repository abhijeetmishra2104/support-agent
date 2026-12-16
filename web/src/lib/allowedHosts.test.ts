import { describe, expect, it } from "vitest";
import { ALLOWED_HOSTS_ERROR, MAX_ALLOWED_HOSTS, parseAllowedHosts } from "./allowedHosts";

const hostList = (count: number): string =>
  Array.from({ length: count }, (_, i) => `host${i}.example.com`).join(",");

describe("parseAllowedHosts", () => {
  it("returns the listed host names and IPv4 addresses, trimmed and lower-cased", () => {
    expect(parseAllowedHosts(" demo.example.com,Support-Box , 192.168.1.20 ")).toEqual([
      "demo.example.com",
      "support-box",
      "192.168.1.20",
    ]);
  });

  it("drops repeated names", () => {
    expect(parseAllowedHosts("a.example.com,A.example.com")).toEqual(["a.example.com"]);
  });

  it.each([undefined, "", "   ", "\t\n"])(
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
    ["an empty entry between names", "a.example.com,,b.example.com"],
    ["a blank entry between names", "a.example.com, ,b.example.com"],
    ["a trailing comma", "demo.example.com,"],
    ["a leading comma", ",demo.example.com"],
    ["only commas", ","],
    ["only commas and spaces", " , ,, "],
    ["more than the maximum number of names", hostList(MAX_ALLOWED_HOSTS + 1)],
    [
      "too many names even when they repeat",
      Array(MAX_ALLOWED_HOSTS + 1)
        .fill("a.example.com")
        .join(","),
    ],
  ])("refuses %s", (_label, value) => {
    expect(() => parseAllowedHosts(value)).toThrow(ALLOWED_HOSTS_ERROR);
  });

  it("accepts exactly the maximum number of names", () => {
    expect(parseAllowedHosts(hostList(MAX_ALLOWED_HOSTS))).toHaveLength(MAX_ALLOWED_HOSTS);
  });

  it("allows at most 20 names, as the store and the agent do", () => {
    expect(MAX_ALLOWED_HOSTS).toBe(20);
  });

  it.each([
    ["a bad name", "secret-looking-value:1234"],
    ["an empty entry", "secret-looking-value,,other-1234"],
  ])("names the variable but does not repeat the value in the error for %s", (_label, value) => {
    expect(() => parseAllowedHosts(value)).toThrow(/ALLOWED_HOSTS/);
    let message = "";
    try {
      parseAllowedHosts(value);
    } catch (error) {
      message = (error as Error).message;
    }
    expect(message).not.toContain("secret-looking-value");
    expect(message).not.toContain("1234");
  });
});
