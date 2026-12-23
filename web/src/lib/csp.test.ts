import { describe, expect, it } from "vitest";
import { DEFAULT_AGENT_API_URL, DEFAULT_STORE_API_URL, contentSecurityPolicy, originOf } from "./csp.ts";

// The policy vite preview has sent since feature 09. The production web server must send
// exactly this, so any change to it is a deliberate one.
const DEFAULT_POLICY =
  "default-src 'self'; connect-src 'self' http://localhost:8001 http://localhost:8000; " +
  "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'";

describe("contentSecurityPolicy", () => {
  it("is the policy vite preview sends for the default API origins", () => {
    const agent = originOf("VITE_AGENT_API_URL", undefined, DEFAULT_AGENT_API_URL);
    const store = originOf("VITE_STORE_API_URL", undefined, DEFAULT_STORE_API_URL);
    expect(contentSecurityPolicy([agent, store])).toBe(DEFAULT_POLICY);
  });

  it("lists each connect origin after 'self', in order", () => {
    expect(contentSecurityPolicy(["https://agent.example", "https://store.example"])).toContain(
      "connect-src 'self' https://agent.example https://store.example;",
    );
  });
});

describe("originOf", () => {
  it("keeps the default ports the compose file publishes", () => {
    expect(DEFAULT_AGENT_API_URL).toBe("http://localhost:8001");
    expect(DEFAULT_STORE_API_URL).toBe("http://localhost:8000");
  });

  it.each([undefined, "", "   "])("falls back when the value is %j", (value) => {
    expect(originOf("VITE_AGENT_API_URL", value, "http://localhost:8001")).toBe("http://localhost:8001");
  });

  it("keeps only the origin, so a path, query or extra directive never reaches the policy", () => {
    expect(originOf("X", " https://chat.example:8443/api/v1?x=1#y ", "http://localhost")).toBe(
      "https://chat.example:8443",
    );
    expect(originOf("X", "http://a.example/;script-src *", "http://localhost")).toBe("http://a.example");
  });

  it.each(["javascript:alert(1)", "data:text/html,hi", "ftp://files.example", "ws://agent.example", "localhost:8001"])(
    "refuses %j, which is not http or https",
    (value) => {
      expect(() => originOf("VITE_AGENT_API_URL", value, "http://localhost:8001")).toThrow(
        "VITE_AGENT_API_URL must use http or https",
      );
    },
  );

  it.each(["/api", "not a url", "http://"])("refuses %j, which is not an absolute URL", (value) => {
    expect(() => originOf("VITE_STORE_API_URL", value, "http://localhost:8000")).toThrow(
      "VITE_STORE_API_URL must be an absolute http(s) URL",
    );
  });

  it("never echoes the value it refuses", () => {
    const secret = "javascript:canary-value-123";
    expect(() => originOf("X", secret, "http://localhost")).toThrow(/^X must use http or https$/);
  });
});
