# Walkthrough: the conversation-first redesign of the web UI (feature 21)

## What it does

Feature 20 gave the web UI a name (Harbor) and a token-driven stylesheet, but the look read as generic: an editorial serif, a coral accent, the agent's trace as a block of text under every reply. This feature rebuilds the screens around the conversation, the way a modern assistant or messenger looks:

- **One calm chat column** (680 px) with the customer's messages in soft bubbles on the right, Harbor's replies as plain text on the left with the mark as avatar, a large rounded composer at the bottom and the suggestions as quiet chips above it.
- **"What Harbor did" in one line.** Under each reply that used tools or notes, a pill summarises the turn in plain words ("Looked up order 1002 · handed to a person") with one coloured pip per step. Pressing it opens a side panel with the full steps as a timeline: plain-language title, the policy's reason when there is one, the tool name, and the raw arguments and result behind a native "Details" disclosure, then the notes used, then any handoff.
- **One side panel** on the right for a reply's steps, the customer's orders (from "Orders" in the top bar) and the staff usage figures (from "Usage"). It slides in and out, closes with Escape or ✕, and gives focus back to the button that opened it.
- **A top bar** with the mark and wordmark on the left, a segmented control (Chat, Memory, Console) in the exact centre, the view's actions on the right (conversation number, End and New conversation, Orders; or Usage), then an initials avatar and an icon Sign out.
- **One-press sign-in.** The demo accounts are large tiles ("Continue as Uma Patel"); pressing one signs in with that account through the same call as the form. The email-and-password form sits in a disclosure under the tiles and opens by itself when a sign-in fails or the session expired.
- **A staff console** with ticket cards on the left and the ticket as a reading column: an amber "Why Harbor handed this over" callout, fact cards, the Checked and Tried lists as small timelines, the transcript (tool rows folded), and a reply box in the composer's style.
- **A warm, quiet palette** with one deep green accent (`#1F6F5C`), one sans face, large radii, soft shadows only where something floats, and motion that follows a few strict rules (below).

What did not change: every API call, the polling, the hash routing, the session handling and what is stored. Customer, agent, tool and memory text is still rendered as plain text, never as markup. The one deliberate behaviour change is the one-press demo tile.

## How the code flows

### Tokens and styles

`web/src/styles.css` is still the only stylesheet. Its `:root` block holds every colour, type size, space, radius, shadow, size, duration and easing; the rules below use only those tokens. `styles.tokens.test.ts` and `styles.motion.test.ts` parse the file and fail on a literal colour, an off-scale font size, radius or space, a transition on a property other than transform, opacity, color, background-color, border-color or box-shadow, a duration over 300 ms, a hover rule outside `(hover: hover) and (pointer: fine)`, or a press that does not use `scale(var(--press-scale))`. They also check contrast: every text colour against every background token, the focus ring at 3:1, and that the decoration grey (`--color-decor`) is never a text colour.

### The side panel

1. `web/src/hooks/useSidePanel.ts` holds the panel state: what it shows (`steps` for one conversation and turn, `orders` or `usage`), whether it is open, and the element that opened it. App owns it, so a top-bar button and a pill in the thread share one panel. It resets while rendering when the view, role or account changes, so every view loads with the panel closed.
2. `web/src/components/PanelButton.tsx` is every opener: a button with `aria-expanded` (true only while its own content is showing) and `aria-controls` naming the panel, which toggles the panel on its content.
3. `web/src/components/SidePanel.tsx` is the region itself: a labelled `<section id="side-panel">` with a visible heading and a Close button. It stays mounted when closed, with `inert` and `aria-hidden`, so it can slide out; its heading takes focus when it opens or its content changes; a document Escape listener (ignoring IME composition) closes it.
4. The views render the panel, not App: `ChatView` renders one `SidePanel` whose title and body follow the content kind (steps or orders), and `ConsoleView` renders the usage one. Data and polling stay in the views that already had them (`usePolling` for orders, `useUsage` for the figures).
5. Closing returns focus to the opener only when focus was in the panel or nowhere (Escape while typing in the composer leaves the caret alone); if the opener is gone, focus goes to the view's heading.

### The chat

1. `web/src/views/chat/ChatView.tsx` builds the thread with `buildThread` (unchanged, in `lib/turns.ts`), finds the turn that handed over, and renders `ChatThread` (welcome block, `MessageList`, banners, then the sticky `.chat-dock` with `Suggestions` and `Composer`) and the side panel.
2. `web/src/views/chat/MessageList.tsx` renders the rows. The last reply of each turn gets a `StepsPill`, and the handoff turn's reply also gets the amber callout (`EscalationBanner`). While a turn streams, the live steps row shows Harbor's mark and "Checking get_order…"; the streamed tool name is shown only if it is a plain tool name (`safeToolName`), otherwise "an unknown tool".
3. `web/src/lib/stepTitles.ts` turns a step into words. `stepOutcome` decides ok, refused, failed or escalate (no result counts as failed; a Denied or MustEscalate decision outranks the ok flag). `stepTitle` looks the tool up in the fixed `TITLES` table with `Object.hasOwn`; the only value taken from a step is a positive integer `order_id`. `stepMarker` is the pip and timeline-dot colour (a successful handoff is amber). `summariseTurn` joins the titles for the pill and adds "handed to a person" when the turn recorded a handoff that no escalate step already announced.
4. `web/src/views/chat/StepsPill.tsx` is a `PanelButton` with the summary and pips; `StepsContent.tsx` is the panel body. It shows a reason line only for a Denied or MustEscalate decision (a failed lookup's error message stays inside Details with the raw result), then the notes used, then the handoff lines.
5. `web/src/views/chat/ChatActions.tsx` is the chat's top-bar cluster. New conversation closes an open steps panel first, since its steps belong to the old conversation.

### Sign-in

`web/src/views/signin/SignInView.tsx` lists `demoAccountsFor(role)` as `DemoTile` buttons. A tile is named by its "Continue as …" line and described by its one-line description; while any sign-in is in flight every tile is `aria-disabled` (not `disabled`, so focus stays put) and the pressed one is `aria-busy` and shows "Signing in…", which a visually hidden `role="status"` line also announces. The tiles and the form share one busy state and one error; a failure opens the `<details>` form so the message is visible. `demoAccounts.ts` gained a `description` per account; its literals stay flat because `tests/unit/test_demo_accounts.py` parses them.

### The console

`ConsoleView.tsx` lays out `TicketList` (cards: person glyph, "Customer #N", age, "Ticket #T · order O · status", reason in words) and a reading column with `TicketDetail` or a placeholder. `HandoffSummary.tsx` renders the stored handoff. Its values come from stored JSON, so word tables are read only by their own keys (`Object.hasOwn`, or a `switch` for decisions), an unknown decision shows no words and no code chip, a check found as "error: …" gets the failed dot, and an attempt "not done" is failed even when the policy allowed it, matching the chat's outcome rules.

### Top bar

`web/src/components/TopBar.tsx` is a three-column grid (`minmax(0, 1fr) auto minmax(0, 1fr)`), so the segmented control is centred whatever the sides hold. Below 1280 px the view actions move to a second row; below 700 px the bar becomes three rows (brand and account, the views across the width, the actions) and scrolls away with the page. `--top-bar-offset` says how far the sticky bar reaches down, and the panel, the ticket list and `scroll-padding-top` all use it.

## Motion

- Presses scale to 0.97 in 140 ms with a strong ease-out, on pointer presses only (`:active:not(:disabled):not(:focus-visible)`).
- The panel enters in 240 ms and leaves in 180 ms, both on strong ease-out curves (`--ease-out`, `--ease-exit`); leaving is faster because the person has already decided.
- Live rows (the customer's message, the streamed steps, the reply, the handoff callout) and the opening panel start from `@starting-style`, so they animate once on arrival and never on a re-render or a polled update.
- Hover changes colour only, and only where a mouse can hover. Reduced motion sets the press scale to 1 and the distances to 0 and shortens the fades.
- The transitions list exact properties; there is no `transition: all` and no keyframe animation.

## Decisions and rejected alternatives

- **Panel state in App, panel rendered inside the views.** App owns the state because openers live both in the top bar and in the thread. The views render the panel because they own the data (orders polling, usage polling, the thread's traces). Rejected: rendering the panel in App, which would have pulled the views' polling up into App and changed when it runs.
- **The panel stays mounted and inert when closed**, so it can slide out with its content still in it. Rejected: unmounting on close (no exit motion) and keeping it visible but off-screen without `inert` (it would stay in the tab order).
- **One panel element for steps and orders.** Switching swaps the content in place, so it does not replay the slide-in. The panel is rendered whenever it holds steps or orders, even a previous conversation's steps (then empty), so every opener's `aria-controls` names an element on the page.
- **Titles from a fixed table.** Nothing the model or a tool wrote goes into a title, so a prompt-injected tool name cannot put words in the pill. Rejected: titling steps from tool names or results.
- **The tile is part of the SVG mark**, not a CSS background, so Windows High Contrast (which drops backgrounds) still draws it.
- **`--color-border-strong` for text inputs** (3.51:1 on the page) so fields stay visible (WCAG 1.4.11), while other borders stay hairline.
- **The panel's room.** From 1000 px the open panel pushes the content left, but on the chat only below 1500 px: from there the centred column already clears the panel, so the conversation keeps its place.
- **The bundle limit is read as the whole bundle.** Total +11.3% raw and +7.7% gzip against feature 20 (290.96 kB to 323.72 kB raw, 86.96 kB to 93.68 kB gzip), while the CSS alone grew about 84% (22.56 kB to 41.44 kB raw), for the full token set, the panel, narrow-screen and forced-colour rules and touch-target extensions.

## Deliberate departures and items not fixed

- **Sign out is an icon button** with a visually hidden name and a `title`, so the top bar fits the actions on one row at 1280 px.
- **The conversation number is visually hidden at 1280–1439 px and on phones** (still read by screen readers), for the same reason; between 700 and 1279 px it is visible on the actions row.
- **The console transcript folds tool calls and results into closed `<details>`** (87dfddb): the raw JSON pushed the conversation itself off the screen. The spec said the detail keeps what it shows; everything is still there, one click away.
- **No focus trap and no `aria-modal` on the narrow overlay.** The panel is a complementary region, not a dialog; Escape and Close always work and focus returns to the opener.
- **The backdrop is an `aria-hidden` div with a click handler** (the 21st `check` flagged it as an interactive div). It is a pointer convenience only; keyboard users have Escape and Close, and a focusable backdrop would add a meaningless tab stop.
- **Errors that arrive while the panel is closed sit in an `aria-hidden` subtree** (the closed panel is inert), so they are not announced until it opens. The panel holds read-only views of data whose errors also show in the view.
- **Focus moves to visually hidden view headings** on a view switch, so screen-reader users start at the view's name; programmatically focused headings draw no ring because they are not controls.
- **Agent replies show markdown symbols literally** (`**Item**`): the plain-text rule forbids rendering model text as markup.

## Interview questions

1. **Why can't a malicious tool result change what the pill says?**
   Titles come only from the fixed table, keyed by tool name with `Object.hasOwn`; the one value read from a step is a positive integer `order_id`. An unknown tool is named only if it matches `^[a-z0-9_]{1,64}$`, and everything else is rendered as React text, never as HTML.
2. **How does focus behave when the panel opens and closes?**
   Opening focuses the panel's heading (it has `tabIndex={-1}`). Closing returns focus to the button that opened it, but only if focus was inside the panel or on the body; if that button is gone, focus goes to the view heading.
3. **How do you animate a panel out if React removes it on close?**
   I don't remove it: it stays mounted with `data-open="false"`, `inert` and `aria-hidden`, and a transition on transform and opacity runs. The entrance uses `@starting-style`, so no keyframes are needed.
4. **Why did a `"__proto__"` decision crash the console, and how was it fixed?**
   `TABLE[value]` with a string from stored JSON reaches `Object.prototype` for keys like `__proto__` or `constructor`, and rendering an object throws. Lookups now use `Object.hasOwn` or a `switch`, and unknown values show no words.
5. **How do you keep the stylesheet honest with dozens of tokens?**
   Vitest parses `styles.css`: colour, size, space and radius must come from tokens, contrast is computed for every text and background pair, and motion is limited to listed properties, durations and gated hover. A palette change is one edit that the tests recheck.
