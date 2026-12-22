// The production web server's config is rendered at image build time from the same
// settings vite preview reads: the two API URLs (for the Content-Security-Policy) and
// ALLOWED_HOSTS (for server_name). Anything that could widen what nginx answers to, or
// write a directive into its config, must stop the build instead.

import { describe, expect, it } from "vitest";
import { ALLOWED_HOSTS_ERROR, MAX_ALLOWED_HOSTS } from "./allowedHosts.ts";
import { DEFAULT_AGENT_API_URL, DEFAULT_STORE_API_URL, contentSecurityPolicy } from "./csp.ts";
import { BASE_SERVER_NAMES, nginxValues, renderTemplate, serverNames, type NginxSettings } from "./nginxConfig.ts";

const DEFAULT_POLICY = contentSecurityPolicy([DEFAULT_AGENT_API_URL, DEFAULT_STORE_API_URL]);

function settings(fields: Partial<NginxSettings> = {}): NginxSettings {
  return { agentApiUrl: undefined, storeApiUrl: undefined, allowedHosts: undefined, ...fields };
}

const hostList = (count: number): string =>
  Array.from({ length: count }, (_, i) => `host${i}.example.com`).join(",");

describe("serverNames", () => {
  it("always answers to localhost and 127.0.0.1", () => {
    expect(BASE_SERVER_NAMES).toEqual(["localhost", "127.0.0.1"]);
  });

  it.each([undefined, "", "   "])("is just the base names when ALLOWED_HOSTS is %j", (value) => {
    expect(serverNames(value)).toEqual(["localhost", "127.0.0.1"]);
  });

  it("adds the listed names after the base ones, lower-cased and without repeats", () => {
    expect(serverNames("A.example, b.example,a.example")).toEqual([
      "localhost",
      "127.0.0.1",
      "a.example",
      "b.example",
    ]);
  });

  it("does not repeat a base name that is also listed", () => {
    expect(serverNames("LOCALHOST,127.0.0.1,chat.example")).toEqual(["localhost", "127.0.0.1", "chat.example"]);
  });

  it("accepts the most names ALLOWED_HOSTS may list", () => {
    expect(serverNames(hostList(MAX_ALLOWED_HOSTS))).toHaveLength(BASE_SERVER_NAMES.length + MAX_ALLOWED_HOSTS);
  });

  it.each([
    ["a wildcard subdomain", "*.example"],
    ["a bare wildcard", "*"],
    ["a port", "a:80"],
    ["an empty entry", "a,,b"],
    ["a trailing comma", "a.example,"],
    ["a scheme", "https://x"],
    ["vite's leading-dot form", ".example.com"],
    ["one name too many", hostList(MAX_ALLOWED_HOSTS + 1)],
    ["an nginx directive", "chat.example; return 200"],
    ["a line break", "chat.example\nlisten 80"],
    ["a space inside a name", "chat example"],
  ])("refuses %s with the shared message", (_label, value) => {
    expect(() => serverNames(value)).toThrow(ALLOWED_HOSTS_ERROR);
  });

  it("never echoes the value it refuses", () => {
    let message = "";
    try {
      serverNames("canary-host-123:80");
    } catch (error: unknown) {
      message = error instanceof Error ? error.message : String(error);
    }
    expect(message).toBe(ALLOWED_HOSTS_ERROR);
    expect(message).not.toContain("canary-host-123");
  });
});

describe("nginxValues", () => {
  it("gives exactly the two values the templates use", () => {
    expect(Object.keys(nginxValues(settings())).sort()).toEqual(["CONTENT_SECURITY_POLICY", "SERVER_NAMES"]);
  });

  it("uses the base names and vite preview's policy when nothing is set", () => {
    expect(nginxValues(settings())).toEqual({
      SERVER_NAMES: "localhost 127.0.0.1",
      CONTENT_SECURITY_POLICY: DEFAULT_POLICY,
    });
  });

  it("treats blank URLs as unset, as vite does", () => {
    expect(nginxValues(settings({ agentApiUrl: "  ", storeApiUrl: "" })).CONTENT_SECURITY_POLICY).toBe(
      DEFAULT_POLICY,
    );
  });

  it("joins the server names with spaces for server_name", () => {
    expect(nginxValues(settings({ allowedHosts: "A.example, b.example,a.example" })).SERVER_NAMES).toBe(
      "localhost 127.0.0.1 a.example b.example",
    );
  });

  it("lets the page call only the origins of the two API URLs, paths and queries stripped", () => {
    const values = nginxValues(
      settings({
        agentApiUrl: "https://chat.example/agent/v1/",
        storeApiUrl: "https://store.example:8443/api?debug=1",
      }),
    );
    expect(values.CONTENT_SECURITY_POLICY).toBe(
      contentSecurityPolicy(["https://chat.example", "https://store.example:8443"]),
    );
    expect(values.CONTENT_SECURITY_POLICY).not.toContain("/agent");
    expect(values.CONTENT_SECURITY_POLICY).not.toContain("debug");
  });

  it("keeps a policy that is safe inside nginx's double-quoted header value", () => {
    const policy = nginxValues(settings({ agentApiUrl: 'http://a.example/";add_header X 1;"' }))
      .CONTENT_SECURITY_POLICY;
    expect(policy).not.toMatch(/["\n\r\\$]/);
    expect(policy).toBe(contentSecurityPolicy(["http://a.example", DEFAULT_STORE_API_URL]));
  });

  it("refuses an agent URL that is not http or https, naming the variable", () => {
    expect(() => nginxValues(settings({ agentApiUrl: "javascript:alert(1)" }))).toThrow(
      "VITE_AGENT_API_URL must use http or https",
    );
  });

  it("refuses a store URL that is not an absolute URL, naming the variable", () => {
    expect(() => nginxValues(settings({ storeApiUrl: "/store" }))).toThrow(
      "VITE_STORE_API_URL must be an absolute http(s) URL",
    );
  });

  it("refuses a bad ALLOWED_HOSTS with the shared message", () => {
    expect(() => nginxValues(settings({ allowedHosts: "*.example" }))).toThrow(ALLOWED_HOSTS_ERROR);
  });
});

describe("renderTemplate", () => {
  it("replaces every occurrence of each @NAME@ token", () => {
    expect(renderTemplate("a @X@ b @X@ c @Y_Z@;", { X: "1", Y_Z: "two" })).toBe("a 1 b 1 c two;");
  });

  it("leaves a template with no tokens as it is", () => {
    expect(renderTemplate("server_tokens off;\n", {})).toBe("server_tokens off;\n");
  });

  it("inserts a value literally, even one that looks like a replacement pattern", () => {
    expect(renderTemplate("x @A@ y", { A: "$& $1 $$ $`" })).toBe("x $& $1 $$ $` y");
  });

  it("refuses a token it has no value for, naming the token", () => {
    expect(() => renderTemplate("server_name @SERVER_NAMES@;", { SERVER_NAME: "localhost" })).toThrow(
      /SERVER_NAMES/,
    );
  });

  it("refuses to leave a token behind, even one a value brought in", () => {
    expect(() => renderTemplate("a @A@ b", { A: "@B@", B: "never" })).toThrow();
  });
});

describe("the nginx templates", () => {
  // Imported when each test runs, so a missing template fails only these tests.
  async function rendered(name: "default.conf" | "security-headers.conf"): Promise<string> {
    const template =
      name === "default.conf"
        ? (await import("../../nginx/default.conf.template?raw")).default
        : (await import("../../nginx/security-headers.conf.template?raw")).default;
    return renderTemplate(template, nginxValues(settings({ allowedHosts: "chat.example" })));
  }

  it("names the configured hosts in server_name and leaves no token behind", async () => {
    const config = await rendered("default.conf");
    expect(config).toContain("server_name localhost 127.0.0.1 chat.example;");
    expect(config).not.toContain("@");
  });

  it("sends vite preview's policy and the other security headers on every response", async () => {
    const headers = await rendered("security-headers.conf");
    expect(headers).toContain(`add_header Content-Security-Policy "${DEFAULT_POLICY}" always;`);
    expect(headers).toContain('add_header X-Content-Type-Options "nosniff" always;');
    expect(headers).toContain('add_header Referrer-Policy "no-referrer" always;');
    expect(headers).not.toContain("@");
  });
});
