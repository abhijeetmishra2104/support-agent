import js from "@eslint/js";
import { defineConfig, globalIgnores } from "eslint/config";
import reactHooks from "eslint-plugin-react-hooks";
import globals from "globals";
import tseslint from "typescript-eslint";

// Customer, agent and memory text must reach the page as text. These are the ways it
// could be turned into markup instead.
const HTML_INJECTION_BANS = [
  {
    selector: "JSXAttribute[name.name='dangerouslySetInnerHTML']",
    message: "Render text as text: dangerouslySetInnerHTML is not allowed.",
  },
  {
    selector: "MemberExpression[property.name=/^(innerHTML|outerHTML)$/]",
    message: "Use textContent: innerHTML and outerHTML are not allowed.",
  },
  {
    selector: "MemberExpression[property.value=/^(innerHTML|outerHTML)$/]",
    message: "Use textContent: innerHTML and outerHTML are not allowed.",
  },
  {
    selector: "CallExpression[callee.property.name='insertAdjacentHTML']",
    message: "insertAdjacentHTML is not allowed.",
  },
  {
    selector: "CallExpression[callee.object.name='document'][callee.property.name=/^write(ln)?$/]",
    message: "document.write is not allowed.",
  },
  {
    // Catches the prop built as an object and spread in: {...{ dangerouslySetInnerHTML }},
    // with the key written as a name or as a string.
    selector: "Property[key.name='dangerouslySetInnerHTML']",
    message: "Render text as text: dangerouslySetInnerHTML is not allowed.",
  },
  {
    selector: "Property[key.value='dangerouslySetInnerHTML']",
    message: "Render text as text: dangerouslySetInnerHTML is not allowed.",
  },
  {
    // The same properties reached through an object instead: a props object spread into
    // JSX ({...{ href: url }}) or Object.assign(el, { innerHTML: html }).
    selector: "Property[key.name=/^(innerHTML|outerHTML|href|src|srcdoc)$/i]",
    message: "Markup and URL properties may not be set from an object.",
  },
  {
    selector: "Property[key.value=/^(innerHTML|outerHTML|href|src|srcdoc)$/i]",
    message: "Markup and URL properties may not be set from an object.",
  },
  {
    // A computed URL could carry javascript: or, for srcDoc, a whole page of markup. React
    // passes unknown casings (srcdoc) straight to the DOM, so the match ignores case.
    selector: "JSXAttribute[name.name=/^(href|src|srcdoc|action|formaction)$/i] > JSXExpressionContainer",
    message: "Use a fixed string for URL and document attributes, not an expression.",
  },
  {
    selector: "CallExpression[callee.property.name=/^(setHTMLUnsafe|createContextualFragment|parseFromString)$/]",
    message: "Parsing strings as HTML is not allowed.",
  },
  {
    selector: "NewExpression[callee.name='DOMParser']",
    message: "DOMParser is not allowed: render text as text.",
  },
  {
    // new window.DOMParser() and the like.
    selector: "NewExpression[callee.property.name='DOMParser']",
    message: "DOMParser is not allowed: render text as text.",
  },
];

export default defineConfig([
  globalIgnores(["dist", "node_modules"]),
  {
    files: ["**/*.{js,mjs}"],
    extends: [js.configs.recommended],
    languageOptions: { globals: globals.node },
    rules: { "no-restricted-syntax": ["error", ...HTML_INJECTION_BANS] },
  },
  {
    files: ["**/*.{ts,tsx}"],
    extends: [
      js.configs.recommended,
      tseslint.configs.recommendedTypeChecked,
      reactHooks.configs.flat.recommended,
    ],
    languageOptions: {
      globals: globals.browser,
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
    rules: {
      "no-restricted-syntax": ["error", ...HTML_INJECTION_BANS],
      "@typescript-eslint/no-unused-vars": ["error", { argsIgnorePattern: "^_" }],
    },
  },
]);
