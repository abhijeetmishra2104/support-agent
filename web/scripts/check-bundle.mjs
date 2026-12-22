// Fails the build if anything secret-looking reached the production bundle. The browser
// never needs a key or a database address: it calls the two APIs, which hold those.
// Run after `npm run build`: node scripts/check-bundle.mjs [dist directory]

import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";

const PATTERNS = [
  // OpenAI-style keys. The lookbehind skips words that merely end in "sk-" (task-, disk-).
  { name: "API key (sk-...)", regex: /(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}/ },
  { name: "OPENAI_API_KEY", regex: /OPENAI_API_KEY/ },
  { name: "OPENAI_BASE_URL", regex: /OPENAI_BASE_URL/ },
  { name: "database URL scheme", regex: /postgresql\+psycopg/ },
  { name: "DATABASE_URL", regex: /DATABASE_URL/ },
  { name: "bearer token", regex: /Bearer / },
  // The store's service token and the cookie-signing secret live in the two APIs only. The
  // dev values are fixed strings, so their prefixes are checked as well as the names.
  { name: "STORE_SERVICE_TOKEN", regex: /STORE_SERVICE_TOKEN/ },
  { name: "SESSION_SECRET", regex: /SESSION_SECRET/ },
  { name: "dev service token", regex: /dev-store-service-token/ },
  { name: "dev session secret", regex: /dev-session-secret/ },
];

function filesUnder(directory) {
  const files = [];
  for (const name of readdirSync(directory)) {
    const path = join(directory, name);
    if (statSync(path).isDirectory()) {
      files.push(...filesUnder(path));
    } else {
      files.push(path);
    }
  }
  return files;
}

const dist = resolve(process.argv[2] ?? join(import.meta.dirname, "..", "dist"));
let files;
try {
  files = filesUnder(dist);
} catch {
  console.error(`check-bundle: ${dist} not found. Run npm run build first.`);
  process.exit(1);
}
if (files.length === 0) {
  console.error(`check-bundle: ${dist} is empty. Run npm run build first.`);
  process.exit(1);
}

const findings = [];
for (const file of files) {
  const text = readFileSync(file, "latin1");
  for (const { name, regex } of PATTERNS) {
    if (regex.test(text)) {
      // Name the file and the kind of match, never the matched text: it may be a real key.
      findings.push(`${relative(dist, file)}: ${name}`);
    }
  }
}

if (findings.length > 0) {
  console.error("check-bundle: possible secrets in the bundle:");
  for (const finding of findings) {
    console.error(`  ${finding}`);
  }
  process.exit(1);
}
console.log(`check-bundle: ${files.length} files checked, no secrets found.`);
