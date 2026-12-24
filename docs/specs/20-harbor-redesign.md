# Feature: Harbor redesign of the web UI

Owner: `frontend-builder` (`web/`). Security review: required (the chat renders customer, agent, tool and memory text).

## What it does

The web UI gets a coherent visual identity for the mock store, "Harbor": a light editorial look with a small SVG logo, a design-token stylesheet, a clear type scale, calm motion and stronger accessibility. Customers, staff and anyone watching the demo recording see a help desk that looks intentional; nothing the UI does changes.

## Brand

- **Name and idea.** Harbor: the place where things are brought in safely and handed over. It matches what the agent does: sort the problem out, or hand it to a person.
- **Mark.** An abstract "H" drawn in SVG: two upright posts (the quay) joined by a crossbar drawn as a slightly curved mooring line. One mark, used at every size (top bar, sign-in, favicon). It has an accessible name ("Harbor") where it stands for the brand and is hidden from assistive technology where text next to it already says "Harbor".
- **Wordmark.** "Harbor" set in the serif heading face; "Support" as a small muted label next to it in the top bar.
- **Tagline** (sign-in only): "Sorted, or handed to a person." Short, true to policy, promises no outcome.
- **Voice.** Labels stay plain and short. No marketing copy inside the app.

## Visual system

- **Palette** (one accent carries the system):
  - ivory background `#F6F2EA`, raised surface `#FFFDF8`, sunken surface `#EFE9DE`
  - ink text `#17233B`, muted text a darker ink-grey that passes WCAG AA on every background it is used on
  - rule/border a warm grey
  - coral accent `#E2553A` for non-text accents (the mark's line, the current tab, the selected ticket, the escalation banner's rule); a darker coral of the same hue, `#B83A22`, for coral text and the primary button's fill, because no text colour in the palette reaches 4.5:1 on `#E2553A` (ivory 3.75:1, ink 4.17:1)
  - status colours (error, warning, success) muted to sit in the palette, each passing AA for its text
- **Type.** Headings and the wordmark use a system serif stack (`ui-serif, "New York", "Iowan Old Style", Georgia, serif`); body uses the system sans stack; the agent trace, tool names, ids and amounts in the console use a system monospace stack (`ui-monospace, "SF Mono", Menlo, monospace`) with tabular numbers. A modular scale of 1.25 above body size, with 0.875 and 0.75 steps below it so hints and badges stay legible, defined as tokens; no font files are added.
- **Layout.** A centred reading column for chat and memory, a two-pane layout for the console (ticket list, ticket detail) that stacks on narrow screens. Generous whitespace, thin rules instead of heavy boxes, 8-point spacing tokens, one radius token family.
- **Tokens.** All colours, type sizes, spacing, radii, shadows, durations and easings are CSS custom properties in one place at the top of `web/src/styles.css`; component rules use only tokens.

## Behaviour

- Every screen keeps its current function, content and order of controls: sign-in (with the demo accounts), the customer chat (suggestions, messages, per-reply trace, escalation banner, orders panel, composer), the Memory tab, the staff console (ticket list, ticket detail, handoff summary, staff reply) and the Usage panel, plus the service status and error states.
- The only text changes: the app title "Support agent demo" becomes the Harbor wordmark (with "Support" label) and the document title becomes "Harbor support"; the sign-in view gains the tagline. The README still describes the project as a support agent for a mock store.
- **Motion** (CSS only, transitions not keyframes for anything that can be re-triggered):
  - buttons scale to 0.97 on press (about 140 ms, strong ease-out);
  - rows that arrive live in this view (the customer's own message, streamed steps, the streamed reply) and the escalation banner enter with opacity plus a small upward translate (about 200 ms ease-out); rows loaded from the transcript, including support-team replies that arrive by polling, appear without movement, so nothing re-animates when the view is shown again;
  - hover effects only under `(hover: hover) and (pointer: fine)`;
  - nothing animates on keyboard-driven actions such as sending with Enter beyond the new message's own entrance, and no animation exceeds 300 ms;
  - under `prefers-reduced-motion: reduce` movement is removed and only short opacity changes remain;
  - no `transition: all`; only `transform`, `opacity`, `color`, `background-color`, `border-color` and `box-shadow` are transitioned.
- **Accessibility:** visible focus ring on every interactive element (`:focus-visible`, coral or ink, 2 px with offset), touch targets at least 40 px high, colour never the only signal of state (status text or icon too), existing ARIA roles, labels and live regions kept as they are.
- **Failure states** (services down, errors, empty lists, loading) are restyled with the same tokens and keep their text.

## Constraints

- No new dependencies (no animation library, no font packages, no CSS framework). The content security policy (`web/src/lib/csp.ts`, the nginx config) is unchanged: the logo is inline SVG, the favicon is an SVG file served from the same origin, nothing loads from the network.
- Customer, agent, tool and memory text stays rendered as plain text exactly as today; the redesign adds no `dangerouslySetInnerHTML`, no markdown rendering and no new way for that text to become markup or styles.
- No behaviour, API call, polling, routing or state change. Component structure may change only as needed for layout (for example a wrapper element or a class name).

## Acceptance criteria

- [ ] `npm --prefix web run lint && npm --prefix web run typecheck && npm --prefix web run test && npm --prefix web run build && npm --prefix web run check:bundle` all pass. Existing tests change only where the spec changes text (app title, document title) or where a test pins a class name the layout had to change; each such change is listed in its commit body.
- [ ] A unit test reads the colour tokens from `web/src/styles.css` and checks WCAG contrast: body and muted text at least 4.5:1 on every background token they are used on, the accent-as-text token at least 4.5:1 on the backgrounds, button text at least 4.5:1 on the primary button, focus ring at least 3:1 against its background.
- [ ] A unit test checks `web/src/styles.css`: no `transition: all` / `transition-property: all`, every `transition` lists only allowed properties, no duration above 300 ms, and a `prefers-reduced-motion: reduce` block exists; hover rules that move or scale anything sit inside `(hover: hover) and (pointer: fine)`.
- [ ] A unit test renders the top bar and the sign-in view: the Harbor mark has an accessible name exactly once per view (or is hidden next to the visible word "Harbor"), the document title is "Harbor support", and the tagline appears on sign-in.
- [ ] The existing plain-text tests (`web/src/plainText.test.tsx`) and the CSP and nginx tests pass unchanged.
- [ ] A review against the Web Interface Guidelines (the `web-design-guidelines` checklist) leaves no unaddressed finding in the changed files, and the 21st `check` review has no unaddressed must-fix finding; anything deliberately not fixed is listed with a reason in the walkthrough.
- [ ] Manual (user): the screens look right in the browser at desktop and phone widths, and the demo recording is made on the redesigned UI.

## Out of scope

- Dark mode (a token set makes it possible later).
- Any change to the agent, the store API, the evals or the demo accounts.
- Marketing pages, a landing page or brand assets beyond the mark, the favicon and the wordmark.

## Metrics

No eval metric: the web UI does not take part in the eval runs, so no eval run is needed (and none is to be made: the month's GPU budget is spent). Bundle size should stay within about 10% of today's build.

## Open questions

None. Direction ("light editorial") and the name ("Harbor") were chosen by the user on 2026-12-24.
