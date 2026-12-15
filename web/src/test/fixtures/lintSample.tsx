// A stand-in path for htmlInjectionLint.test.ts. Typed linting only lints files the
// tsconfig covers, so the test lints its samples as if they were this file's text. The
// samples themselves are never written here, so `npm run lint` and `tsc -b` stay clean,
// and nothing imports this file, so the build does not include it.
export {};
