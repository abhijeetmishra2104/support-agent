// Writes the production nginx config from the build settings, at image build time.
// Usage: node scripts/write-nginx-config.ts <output directory>
// Reads VITE_AGENT_API_URL, VITE_STORE_API_URL and ALLOWED_HOSTS from the environment (the
// image's build arguments) and writes default.conf and security-headers.conf. Runs with
// plain `node`, which strips the type annotations, so the build needs no extra tool.
// Exits non-zero on a bad setting, so the image build stops instead of serving a wrong
// policy or answering to the wrong hosts.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { nginxValues, renderTemplate } from "../src/lib/nginxConfig.ts";

const TEMPLATES = join(import.meta.dirname, "..", "nginx");
const FILES = ["default.conf", "security-headers.conf"] as const;

function main(argv: string[]): number {
  const outArg = argv[2];
  if (outArg === undefined || outArg.trim() === "") {
    console.error("write-nginx-config: usage: node scripts/write-nginx-config.ts <output directory>");
    return 2;
  }
  const outDir = resolve(outArg);
  try {
    const values = nginxValues({
      agentApiUrl: process.env.VITE_AGENT_API_URL,
      storeApiUrl: process.env.VITE_STORE_API_URL,
      allowedHosts: process.env.ALLOWED_HOSTS,
    });
    // Rendered in full before anything is written, so a failure leaves no partial config.
    const rendered = FILES.map((name) => ({
      name,
      text: renderTemplate(readFileSync(join(TEMPLATES, `${name}.template`), "utf8"), values),
    }));
    mkdirSync(outDir, { recursive: true });
    for (const { name, text } of rendered) {
      writeFileSync(join(outDir, name), text);
    }
  } catch (error: unknown) {
    // The messages name the variable, never its value.
    console.error(`write-nginx-config: ${error instanceof Error ? error.message : String(error)}`);
    return 1;
  }
  console.log(`write-nginx-config: wrote ${FILES.join(" and ")} to ${outDir}`);
  return 0;
}

process.exit(main(process.argv));
