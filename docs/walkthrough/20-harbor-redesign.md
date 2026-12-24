# Walkthrough: the Harbor redesign of the web UI (feature 20)

## What it does

Before this feature the web UI worked but had no visual identity: the top bar said "Support agent demo", the styles were a loose set of colours and sizes written where they were needed, and nothing tied the sign-in view, the chat, the Memory tab and the staff console together. The demo recording is the first thing most people see of the project, so it should look like a help desk someone designed on purpose.

After this feature:

- **The store has a name and a mark.** It is called Harbor. A small SVG mark sits in the top bar next to the word "Harbor" and a "Support" label, a larger copy opens the sign-in view above the tagline "Sorted, or handed to a person.", and the same mark on an ivory tile is the favicon. The document title is "Harbor support".
- **One stylesheet, driven by tokens.** Every colour, type size, space, radius, shadow, width, duration and easing is a CSS custom property in the `:root` block at the top of `web/src/styles.css`. The rules below it use only those tokens, and tests enforce that.
- **A light editorial look.** Ivory page, raised panels with hairline rules instead of heavy boxes, a serif for headings and the wordmark, the system sans for body text, a monospace with tabular numbers for ids, amounts and the agent trace, and a single coral accent.
- **Calm motion.** Buttons give a small press, rows that arrive live in the chat fade and rise in once, hover changes colour only and only where a mouse can hover, and reduced motion removes all movement.
- **Stronger accessibility.** Every text colour passes WCAG AA on every background it can sit on (checked by a test), a 2 px focus ring with an offset on everything focusable, 40 px controls, and the current tab and the selected ticket stay visible in forced-colours mode.

Nothing the UI does changed: no API call, polling, routing, state or control order. The only text changes are the wordmark in place of the old title, the document title and the tagline. Customer, agent, tool and memory text is still rendered as plain text exactly as before.

## Brand

- **Name: Harbor.** A harbour is where things are brought in safely and handed over. That is what the agent does: it sorts the problem out, or it hands the conversation to a person. The name says that without promising anything.
- **The mark** (`web/src/components/HarborMark.tsx`). An abstract "H": two upright posts (the quay) in ink, joined by a crossbar drawn as a slightly curved mooring line in coral. It is one shape at every size, drawn in a 32 by 32 view box with a path and two rounded rectangles, so it stays crisp in a 16 px favicon and at 56 px on sign-in. The line is drawn first so the posts cover its rounded ends.
- **Wordmark.** "Harbor" in the serif heading face, with "Support" as a small muted upper-case label after a hairline. It has `translate="no"` so a page translator does not turn the brand name into a common noun.
- **Tagline** (sign-in only): "Sorted, or handed to a person." It is short, true to the support policy (the agent either resolves the request or escalates it) and promises no outcome, the same rule the handoff replies follow.
- **Why invent a brand at all.** "Support agent demo" described the project, not the store. A store with a name makes the demo read as a real help desk, and a mark gives the favicon and the sign-in view something to show. Nothing beyond the mark, the favicon and the wordmark was made: no landing page and no marketing copy inside the app.

## Visual system

### Colour tokens

| Token | Value | Used for |
|---|---|---|
| `--color-bg` | `#F6F2EA` | the ivory page |
| `--color-surface` | `#FFFDF8` | raised panels, buttons, fields |
| `--color-sunken` | `#EFE9DE` | wells, the selected ticket, disabled controls |
| `--color-ink` | `#17233B` | body text and headings |
| `--color-ink-muted` | `#545C6B` | hints, labels, disabled text |
| `--color-accent` | `#E2553A` | coral shapes only |
| `--color-accent-strong` | `#B83A22` | coral text, the primary button's fill, the focus ring |
| `--color-accent-strong-hover` | `#9F311C` | the primary button's hover fill |
| `--color-on-accent` | `#FFFDF8` | text on the primary button |
| `--color-rule` | `#DDD5C7` | hairlines (decoration only) |
| `--color-border-strong` | `#8C8577` | control borders |
| `--color-error`, `-warning`, `-success` | `#9B2C2C`, `#7A5300`, `#2F6B3F` | status text, each with a `-bg` tint |

Contrast, computed by the WCAG formula (the lowest figure over the six backgrounds: page, panel, sunken and the three status tints):

- Ink: 12.72:1 at worst (15.42:1 on a panel).
- Muted ink: 5.46:1 at worst (6.62:1 on a panel).
- Coral text (`#B83A22`): 4.65:1 at worst, 5.13:1 on the page, 5.63:1 on a panel.
- Primary button: ivory text on `#B83A22` is 5.63:1, and 7.05:1 on the hover fill.
- Status text on its own tint: error 6.11:1, warning 5.59:1, success 5.30:1 (higher on the page and on panels).
- Focus ring (`#B83A22`): 4.65:1 at worst, above the 3:1 non-text minimum.
- Coral accent as a shape: 3.36:1 on the page and 3.69:1 on a panel, above 3:1.
- Control borders (`#8C8577`): 3.28:1 on the page and 3.60:1 on a panel.

### The coral split

The brand coral `#E2553A` is bright and warm, and it is what makes the mark and the current tab read as Harbor. It cannot carry text: ivory on it is 3.75:1 and ink 4.17:1, both under the 4.5:1 AA minimum for body text. So the coral has two tokens. `--color-accent` marks shapes only: the mark's line, the current tab's underline, the selected ticket's bar and the escalation banner's left rule, where 3:1 is the bar and it clears it. `--color-accent-strong`, a darker coral of the same hue, is used wherever coral meets text: coral words, the primary button's fill under ivory text, and the focus ring. The alternative, darkening the one coral until text passes, would have turned the accent brown everywhere, including the mark.

### Type

- Faces: a system serif stack (`ui-serif, "New York", "Iowan Old Style", Georgia, serif`) for headings and the wordmark, the system sans stack for body, and a system monospace stack (`ui-monospace, "SF Mono", Menlo, monospace`) with tabular numbers for ids, amounts and the trace. No font files: nothing to download, nothing loaded from the network, no change to the content security policy, and no dependency.
- Scale: 1.25 above body size (`--text-md` 1rem, `--text-lg` 1.25rem, `--text-xl` 1.5625rem, `--text-2xl` 1.953rem), with `--text-sm` 0.875rem and `--text-xs` 0.75rem below it so hints and badges stay legible.
- Line heights, weights and tracking are tokens as well (`--leading-*`, `--weight-*`, `--tracking-*`).

### Space and shape

Spacing tokens on a 4 and 8 px grid (`--space-1` to `--space-16`), three radii plus a pill, one soft shadow for raised panels, and layout widths (`--page-max`, `--measure` for the reading column, `--rail` for the orders, `--pane` for the ticket list, and the sign-in and usage-table widths). The chat is a reading column with the orders as a narrow rail beside it; the console is two panes (ticket list, ticket detail) under the usage panel; both stack into one column at phone widths.

## How the code flows from file to file

**`web/src/styles.css`: tokens, then rules.** The `:root` block at the top holds every token. Below it come the base rules (box sizing, body, headings, long-text wrapping), buttons and fields, the focus ring, the hover block, the mark, the layout, the shared pieces (panels, badges, status messages) and one section per view: sign-in, chat, orders rail, console, memory. The stylesheet ends with the entrances, the reduced-motion block and the forced-colours block. Components use class names only; no component sets an inline style.

**`web/src/components/HarborMark.tsx` (new): the mark.** It exports `MARK_VIEWBOX` and `MARK_LINE_PATH` so the brand test can check the favicon draws the same shape. A `labelled` prop decides how assistive technology sees it: `labelled` makes it `role="img"` with the name "Harbor" (sign-in, where it stands for the brand on its own); otherwise it is `aria-hidden`, because the word "Harbor" is right beside it and a screen reader would say the name twice. The posts use `fill="currentColor"` and take ink from `.harbor-mark`; the line takes coral from `.harbor-mark-line`. The size comes from `--mark-size`, which the sign-in view overrides locally.

**`web/src/components/TopBar.tsx`: the wordmark.** The old `<p>Support agent demo</p>` becomes a `<p>` holding the hidden mark, "Harbor" and the "Support" label. It stays a paragraph, not a heading, so each view keeps its own `h1`.

**`web/src/views/signin/SignInView.tsx`: brand and tagline.** A `.sign-in-brand` block above the heading holds the labelled mark and the tagline. The form, the demo accounts and their order are unchanged.

**`web/src/views/chat/MessageList.tsx`: the entrance class.** `Bubble` takes an `entering` flag and adds `message-enter` when it is true. `PendingRows` passes `entering={live}` for the customer's message and the streamed reply, and gives the steps list `live-steps-enter` while it streams. Rows built from the stored transcript never get the class. The class is what the stylesheet's `@starting-style` rule targets, so only those rows animate.

**The view sections** (`ChatView.tsx`, `MemoryView.tsx`, `ConsoleView.tsx`) gain a second class (`view-chat`, `view-memory`, `view-console`) so each view can set its own width and layout. No markup moved.

**`web/public/favicon.svg` (new) and `web/index.html`.** The favicon repeats the mark by hand on an ivory rounded tile, with its colours written as literals (a static file cannot read CSS variables). `index.html` links it as `image/svg+xml` from the same origin, sets `theme-color` to the ivory and the title to "Harbor support".

**`web/vite.config.ts`: Vitest reads the stylesheet.** The two stylesheet tests import `styles.css?raw`. By default Vitest replaces every CSS import with an empty string, so `test.css.include` lists `styles.css` to hand the tests the real text.

**`web/src/test/css.ts` and `web/src/test/contrast.ts` (new test helpers).** A small parser that reads the stylesheet into rules (selectors, declarations and the at-rules around them), collects the `:root` tokens, follows `var()` references and splits values; and the WCAG relative-luminance contrast formula.

## Motion, and why

All motion is CSS transitions, never keyframes, and every duration and easing is a token.

- **Press feedback.** `button:active:not(:disabled):not(:focus-visible)` scales to `--press-scale` (0.97) over `--duration-press` (140 ms) with a strong ease-out (`cubic-bezier(0.23, 1, 0.32, 1)`). A press that answers the pointer makes a button feel solid. It skips keyboard presses: a button pressed with Enter or Space is `:focus-visible`, and keyboard users repeat presses quickly, so a jiggle on every key would be noise.
- **Entrances only on live rows.** The customer's own message, the streamed tool steps, the streamed reply and the escalation banner fade in and rise `--enter-distance` (6 px) over `--duration-enter` (200 ms). The start state lives in `@starting-style`, so the browser runs the transition once, when the element is first rendered, and never again on a re-render. Rows loaded from the transcript (including support-team replies that arrive by polling) have no entrance class, so reloading the thread or coming back from the Memory tab does not replay a wall of animation. Browsers without `@starting-style` simply show the rows without the entrance.
- **Never inside the trace's `<details>`.** Content inside `<details>` is rendered again on every open, so an entrance there would replay each time.
- **Hover is gated and colour-only.** Every `:hover` rule sits inside `@media (hover: hover) and (pointer: fine)`, so a tap on a phone does not leave a button stuck in its hover colour, and no hover rule moves or scales anything.
- **Only cheap properties.** Transitions list `transform`, `opacity`, `color`, `background-color`, `border-color` and `box-shadow` by name; never `all`, and nothing that triggers layout. Nothing runs longer than 300 ms.
- **Reduced motion zeroes the tokens.** Under `prefers-reduced-motion: reduce` the `:root` block sets `--press-scale: 1`, `--enter-distance: 0px` and a shorter `--duration-enter` (150 ms). Because every rule reads those tokens, movement disappears everywhere at once and only a short fade remains, with no second set of rules to keep in step.

## Accessibility

- Every text colour clears 4.5:1 on every background token it can sit on, and the focus ring, the coral shapes and control borders clear 3:1 (figures above). Hairlines are decoration only and do not need to.
- `:focus-visible` draws a 2 px ring in `#B83A22` with a 2 px offset on every focusable element. Headings that take focus from script on a view switch show the ring only for keyboard focus, and the heading is as wide as its text so the ring hugs the words.
- Buttons and fields are at least 40 px high (`--control-height`).
- State is never shown by colour alone: the current tab is also semibold and has `aria-current="page"`, the selected ticket has `aria-current="true"`, and status badges carry words.
- Forced colours (Windows High Contrast): box shadows are dropped and backgrounds repainted, which would erase the current tab's underline and the selected ticket's fill and bar, so a `@media (forced-colors: active)` block gives them a 2 px border in the system colour `Highlight`.
- Disabled buttons use muted text (and, for the primary button, a sunken fill and a grey border) rather than lowered opacity, so a disabled Send reads as unavailable rather than as a paler coral button.
- Long unbroken text wraps anywhere inside paragraphs, list items, cells and code, so a pasted id or URL cannot push the layout sideways on a phone.
- The mark is named once per view where it stands alone and hidden where the word "Harbor" sits next to it. Existing roles, labels and live regions are unchanged.

## Tests

Four new test files; no existing test was changed.

- `web/src/styles.tokens.test.ts`: the palette tokens hold the spec's values and every colour token is a 6-digit hex; ink, muted ink and coral text reach 4.5:1 on every background token; each status colour reaches 4.5:1 on its tint, the page and a panel; the primary button's text reaches 4.5:1 on its fill and on its hover fill (the hover rule must sit inside the fine-pointer query); the coral accent and control borders reach 3:1; the base `:focus-visible` rule draws a 2 px ring with a non-zero offset, no focus rule removes the ring, and every ring colour reaches 3:1 on every background; outside `:root` no rule writes a colour literal, and every font size, radius, margin, padding and gap comes from its token family. System colour keywords such as `Highlight` are not literals, so the forced-colours block passes.
- `web/src/styles.motion.test.ts`: no `transition: all`; only the six allowed properties are transitioned; every duration is 300 ms or less and comes from a token, at the root and under reduced motion; the press is at most 160 ms and the entrance between 150 and 250 ms; no keyframes; every `:hover` rule is inside `(hover: hover) and (pointer: fine)` and none moves or scales; the press scale is 0.97 and every `:active` transform skips disabled and keyboard-focused buttons; exactly the live message, live steps and banner start from a `@starting-style` that is transparent and moved by the entrance distance; reduced motion sets the press scale to 1 and the distance to 0; long text still wraps.
- `web/src/brand.test.tsx`: on every signed-in view the top bar shows "Harbor" with the "Support" label, hides its mark and shows no tagline, and the old title is gone; on both sign-in views the mark is named exactly once inside the page, the top bar's mark stays hidden and the tagline appears once; the sign-in mark draws the same shape as the top bar's; `index.html` is titled "Harbor support" and links the SVG favicon from the same origin; the favicon draws the same line and posts as the mark and holds no script, style, embedded image, foreign object or link; the sign-in view, the chat and the console render no inline style or image.
- `web/src/views/chat/entrance.test.tsx`: while a turn streams, the customer's message, the tool steps and the reply carry the entrance class; once the transcript is read the rows drop it; a finished turn whose transcript could not be read shows no entrance; the chat shown again after the Memory view has none; a support-team reply found by polling never has one.

The existing plain-text, CSP and nginx tests pass unchanged. The full web check runs 473 tests in 22 files.

## Reviews

- The code review and the security review both accepted with no must-fix finding. The security review confirmed that customer, agent, tool and memory text is still rendered as text, that no `dangerouslySetInnerHTML`, markdown or inline style was added, and that the CSP and the nginx config are unchanged.
- The 21st `check` review of the mark and the top bar found nothing.
- The reviewers' smaller findings were fixed in separate commits: the current tab and the selected ticket now stay visible in forced colours; a hovered ticket is tinted with the page colour, lighter than the selected ticket's sunken fill, so hovering a row never makes it look open; the orders rail scrolls with the page instead of sticking with its own scroll area, so no order can be cut off mid-line and there is no extra scroller to reach by keyboard; disabled buttons look muted instead of faded; and the remaining literal widths and letter-spacings moved into tokens.

## Deliberately not fixed

The review against the Web Interface Guidelines raised these; each was left with a reason, because the spec allows no new control, behaviour or text change beyond the brand:

- **No skip link.** It would be a new control. The top bar holds the wordmark, three tabs and the account, so a keyboard user reaches the view's content in a few presses, and each view switch moves focus to the view's heading already.
- **The tabs are buttons, not links.** They change the hash from a click handler, as before. Turning them into links would change behaviour (middle-click, open in new tab, the history entries) and the keyboard tests.
- **Sentence case kept.** Title case for buttons and headings would be a text change across every screen, which the spec rules out.
- **Deleting a single memory stays immediate.** Only "Delete all" asks for confirmation. Adding a confirmation or an undo to the single delete is a behaviour change.
- **The selected ticket is not in the URL.** Reloading the console reopens the list without a ticket open. Putting the ticket in the hash is a routing change.
- **The escalation banner and still-streaming rows replay their entrance when you return to Chat.** The view is rendered again on return, so `@starting-style` fires for those few elements. Stopping it needs state that remembers what has been shown, and the spec allows no state change; finished rows from the transcript do not replay.
- **A message sent with Enter still gets its 200 ms entrance.** The spec keeps the new message's own entrance on keyboard actions; the motion is subtle and tells the user the message went.
- **The mark's mooring line takes its colour only from CSS.** The path has no `stroke` attribute, so if the stylesheet failed to load the mark would show only its two posts. The stylesheet is bundled with the app, and writing a colour in the component would put a literal outside the tokens.

## Bundle size

Measured on `web/dist/assets` with `gzip -9`, before the feature (main) and after the last fix:

| File | Before, raw | Before, gzip | After, raw | After, gzip |
|---|---|---|---|---|
| JavaScript | 267,330 | 81,320 | 268,400 | 81,467 |
| CSS | 9,707 | 2,513 | 22,562 | 4,528 |
| Total | 277,037 | 83,833 | 290,962 | 85,995 |

The total grew 5.0% raw and 2.6% gzipped, inside the spec's "about 10%". The stylesheet itself grew to 2.3 times its size, because it now holds the full token set and a section for every view; the JavaScript grew by about 1 KB (the mark and the entrance flag). The favicon adds a separate 339-byte file.

## Results

No eval run. The web UI takes no part in the eval runs, so the agent's measured quality cannot change, and the month's GPU budget is spent.

## Five questions an interviewer might ask

1. **Why two coral tokens instead of one?** No text colour in the palette reaches 4.5:1 on the brand coral `#E2553A` (ivory 3.75:1, ink 4.17:1). So the bright coral only marks shapes, where 3:1 is the bar and it reaches 3.36:1 on the page, and a darker coral of the same hue, `#B83A22`, carries text and the primary button (5.63:1 for ivory on it). Darkening the single coral would have dulled the mark and every accent.
2. **How do you stop someone adding a stray colour or size later?** Tests read `styles.css` as text, parse it and fail on any colour literal, font size, radius or spacing outside the token families, check every colour token's contrast on every background, and check every transition's property and duration. A palette change is one edit in `:root`, and the tests recheck it.
3. **Why `@starting-style` instead of a keyframe animation for the entrances?** A keyframe animation runs whenever the element is mounted with the class, so React re-rendering a list could replay it. A transition from `@starting-style` runs once, when the element first appears. Combined with putting the class only on rows that arrive live, reloaded transcript rows never move. Browsers without support just show the rows.
4. **How does reduced motion work without a second set of rules?** Every movement reads a token: the press scale, the entrance distance and the durations. The reduced-motion block resets those tokens on `:root` (scale 1, distance 0, a shorter fade), so every rule loses its movement at once and nothing can be forgotten.
5. **Why does the press skip `:focus-visible`?** A pointer press benefits from a little physical feedback. A keyboard press on a focused button is `:focus-visible`, often repeated, and the focus ring already shows which button is active, so scaling it on every Enter or Space would only be noise. The selector `button:active:not(:disabled):not(:focus-visible)` keeps it to pointer presses, and a test pins it.
