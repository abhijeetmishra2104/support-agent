# Feature: Conversation-first redesign of the web UI

Owner: `frontend-builder` (`web/`). Security review: required (the chat renders customer, agent, tool and memory text, and the sign-in view changes).

## What it does

The web UI is rebuilt around the conversation, like a modern messenger or assistant: one calm, centred chat column, a large rounded composer, and the agent's work summarised in one line under each reply that opens a side panel with the full steps. The look moves from the light editorial style of feature 20 to a warm, quiet product style with a deep green accent. Customers, staff and anyone watching the demo see a help desk that feels like a finished product; the agent, the store API and every API call stay as they are.

## Direction

Chosen by the user on 2026-12-24 from three mockups (workspace, conversation first, operator). It replaces the feature 20 look; the Harbor name and the idea of the mark stay.

## Visual system

- **Palette** (one accent):
  - background `#FBFAF8`, surface `#FFFFFF`, soft surface `#F1EFEB` (segmented control, customer bubble `#EFEDE8`), rule `#ECEAE6`
  - ink `#1C1B19`, secondary ink `#44413C`, muted `#6E6A63` (5.16:1 on the background, 4.6:1 on the customer bubble); a lighter grey `#A8A49C` only for non-text decoration (rules, step pips, disabled borders), never for text or placeholders
  - accent deep green `#1F6F5C` (primary buttons, the send button, the mark tile, the selected tab's text, focus ring); white on it is 6.02:1
  - handoff callout: surface `#FFF8EC`, border `#F3E3C3`, text `#6B4E16` (7.3:1)
  - status: success green, refused/failed red, needs-a-person amber, each with an AA text colour and always paired with words
- **Type.** One system sans stack for everything (no serif); headings 600–650 weight with slightly negative tracking; body 14.5–15 px; a system monospace stack only for tool names, ids and the raw details. Tabular numbers for amounts and counts.
- **Shape.** Large radii (composer and tiles about 16–22 px, chips fully rounded), hairline borders, soft layered shadows only on the composer, tiles and the open panel.
- **Tokens.** Every colour, size, space, radius, shadow, duration and easing stays a CSS custom property in the one `:root` block at the top of `web/src/styles.css`; component rules use only tokens (as feature 20 enforced).

## Brand

- **Mark.** A rounded-square tile in the accent with the white glyph inside: two upright posts joined low by a curved mooring line. One mark at every size (top bar, sign-in, agent avatar, favicon). Accessible name "Harbor" where it stands alone; hidden from assistive technology next to the visible word "Harbor".
- **Wordmark.** "Harbor" in the sans face, semibold, next to the tile in the top bar. The "Support" label and the serif wordmark go.
- **Agent name.** Agent replies are labelled "Harbor"; replies from staff stay labelled as the support team.

## Layout and behaviour

### Top bar (every screen)

- Left: the mark and wordmark. Centre: a segmented control with the three views (Chat, Memory, Console) that keeps today's navigation semantics (`aria-current` on the current view, keyboard reachable, same hash routing). Right: view-specific actions (see below), then the signed-in person as an initials avatar with their name available to assistive technology, and "Sign out".
- The visible page titles ("Chat", "Memory", "Console") are removed from the layout, but each view keeps its heading element for focus management and screen readers (visually hidden). Sign-in and the console's ticket detail keep visible headings.

### Customer chat

- One centred column, about 680 px wide. The customer's messages sit on the right in a soft bubble; agent replies sit on the left as plain text with the mark as avatar and the name "Harbor"; support-team replies keep their own label and a distinct avatar. Timestamps stay available.
- **What Harbor did.** Under each agent reply that used tools or memories, one quiet pill summarises the turn in plain language, for example "Looked up order 1002 · tried a refund · handed to a person", with one small coloured pip per step (green ok, red refused or failed, amber needs a person). It is a button; it opens the side panel on that reply's steps. A reply with no tools and no memories shows no pill.
- **Plain-language step titles** come from a fixed table keyed by tool name, outcome and policy decision; nothing the model wrote is put into a title. The order id is used only when the step's arguments hold a positive integer `order_id`.

  | Tool | ok | refused or failed | must escalate |
  |---|---|---|---|
  | `list_orders` | Looked at the orders | Couldn't load the orders | — |
  | `get_order` | Looked up order N (or "an order") | Couldn't find that order | — |
  | `get_customer` | Looked up the account | Couldn't load the account | — |
  | `create_refund` | Made a refund | Tried a refund (refused) | Tried a refund (needs a person) |
  | `change_shipping_address` | Changed the address | Tried to change the address (refused) | Tried to change the address (needs a person) |
  | `escalate_to_human` | Handed to a person | Couldn't hand over | — |
  | `search_memory` | Checked what it remembers | Couldn't check its notes | — |
  | `forget_memory` | Forgot a note | Couldn't forget the note | — |
  | anything else | the raw tool name | the raw tool name (failed) | the raw tool name (needs a person) |

  "Refused" is a `Denied` policy decision; "failed" is a result that is not ok or not readable; a step with no result recorded counts as failed. A handoff recorded on the turn adds "handed to a person" to the summary if no `escalate_to_human` step already did.
- **Handoff callout.** The existing escalation banner becomes a warm amber callout under the reply; its text is unchanged.
- **Composer.** A large rounded box at the bottom of the column with the send button as a round accent button (accessible name "Send"); the existing hint ("Enter sends, Shift+Enter starts a new line") and character count stay, in muted text. The suggestions sit just above it as quiet rounded chips and keep their behaviour.
- **Conversation actions.** "New conversation" and "End conversation" move to the top bar's right side on the Chat view as quiet buttons, with the conversation number shown next to them in muted text. An "Orders" button sits there too.

### Side panel

- One panel on the right, about 380 px wide, used for: a reply's steps (from its pill), the customer's orders (Chat view, from "Orders"), and the usage figures (Console view, from "Usage"). Only one thing is shown at a time; opening another replaces it. It is closed when a view first loads.
- It is a labelled region with a visible heading and a close button ("Close", ✕). Opening moves focus to its heading; closing (button or Escape) returns focus to the control that opened it. The control that opened it reports its state (`aria-expanded`, and `aria-controls` pointing at the panel).
- At widths below about 1000 px the panel overlays the content from the right edge at full height with a light backdrop; tapping the backdrop closes it.
- **Steps content.** Heading "What Harbor did", a muted line with the step count and how many notes were used. A vertical timeline: each step shows its plain-language title, a muted line (the policy reason if there is one, otherwise nothing), the tool name in monospace, and a native disclosure "Details" holding the arguments and result as today (pretty JSON, plain text). Then the notes used (type, text, where they came from) and any handoff ("Handed to a person · ticket #N", with the trigger in words).
- **Orders content.** The same order data and fields as today's orders panel, as compact rows: order number, a status label with a coloured dot and the word, dates and total.
- **Usage content.** The same figures and limit line as today's usage panel.

### Memory view

- The same centred column. Each note is a row or card with its type as a small label, its text, its date and a quiet "Delete" button; "Delete all" with its confirmation step stays. Empty, loading and error states keep their text.

### Sign-in

- Centred on the background with a faint accent glow at the top: the mark tile (labelled "Harbor"), a heading and one line of lead text. Customer sign-in heading "Help with your orders, any time"; staff sign-in heading "Answer what Harbor hands over". Each lead line says in one sentence what the view is for.
- **Demo accounts** become large tiles, "Continue as Uma Patel" (and each other demo account for that role) with one muted line saying who it is. Pressing a tile signs in with that demo account straight away (same credentials and the same sign-in call as typing them), showing a busy state on the tile and the same error message as the form on failure. A short line under the tiles says these are public demo accounts with made-up data.
- Under the tiles, "Sign in with email and password" is a native disclosure that reveals today's form (labels, autocomplete attributes, error handling unchanged). It is closed by default and opens automatically when a sign-in fails or the session expired, so the message is visible.
- The expired-session notice and the "your draft was kept" notice stay, restyled.

### Staff console

- Two panes: a ticket list on the left (about 360 px) and the ticket detail as a centred reading column. List rows are rounded cards with an initials avatar, the customer's name, the age, a one-line preview and the reason in words; the selected row is raised. Selection, keyboard use and polling stay as today.
- The detail starts with a visible heading for the ticket, a muted meta line, then the handoff summary as an amber callout ("Why Harbor handed this over") followed by the existing facts and the "Checked" and "Tried" lists styled like the steps timeline (same pips and words). The transcript and the staff reply box follow; the reply box uses the rounded composer style. All existing actions stay.
- "Usage" in the top bar opens the usage figures in the side panel.

### Motion

- CSS only; transitions, not keyframes, for anything that can be re-triggered; no `transition: all`; only `transform`, `opacity`, `color`, `background-color`, `border-color` and `box-shadow` transition; nothing above 300 ms.
- Buttons, chips, tiles and the pill scale to 0.97 on press. The side panel slides in from the right with opacity (about 240 ms, strong ease-out) and leaves faster (about 180 ms). Live rows enter as in feature 20 (the customer's own message, streamed steps, the streamed reply, the handoff callout); transcript rows appear without movement.
- Hover effects only under `(hover: hover) and (pointer: fine)`. Under `prefers-reduced-motion: reduce` movement is removed and only short opacity changes remain.

### Failure states

- Services down, errors, empty lists and loading keep their text and live regions, restyled with the new tokens.

## Constraints

- No new dependencies. The content security policy (`web/src/lib/csp.ts`, the nginx config) is unchanged; the mark is inline SVG and the favicon an SVG served from the same origin; nothing loads from the network.
- Customer, agent, tool and memory text stays plain text exactly as today: no `dangerouslySetInnerHTML`, no markdown rendering, no new way for that text to become markup, styles or URLs. Step titles come only from the fixed table.
- No change to API calls, polling, routing, session handling or what is stored. The one deliberate behaviour change is the one-press demo tile on sign-in.
- Accessibility: visible `:focus-visible` ring on every interactive element; touch targets at least 40 px high; colour never the only signal; existing ARIA roles, labels and live regions kept; Windows High Contrast keeps the current tab, the selected ticket and the open panel visible.

## Acceptance criteria

- [ ] `npm --prefix web run lint && npm --prefix web run typecheck && npm --prefix web run test && npm --prefix web run build && npm --prefix web run check:bundle` all pass. Existing tests change only where this spec changes text, structure or the sign-in flow; each such change is listed in its commit body. No test is weakened.
- [ ] The contrast test checks the new tokens: body, secondary and muted text at least 4.5:1 on every background token they are used on; white on the accent and the callout text on the callout at least 4.5:1; the focus ring at least 3:1 against its backgrounds; the decoration-only grey is not used for text.
- [ ] The motion test still passes against the new stylesheet (allowed properties, no duration above 300 ms, reduced-motion block, hover gating), and the side panel's enter and exit transitions are covered.
- [ ] A unit test covers the step-title table: every row, the order id rule (positive integer only; anything else gives "an order"), unknown tools, a step with no result, and the handoff added from the turn; titles never contain text from tool output or the model.
- [ ] Unit tests for the side panel: the pill opens the steps of its own reply, "Orders" and "Usage" open their content, only one content shows at a time, focus moves to the panel heading and back to the opener on close, Escape and the close button close it, and `aria-expanded` follows.
- [ ] Unit tests for sign-in: a demo tile signs in with that account's credentials through the existing sign-in call, shows a busy state, and on failure shows the error and opens the email-and-password form; the form still works on its own.
- [ ] A unit test renders the top bar: the three views in a segmented control with `aria-current` on the current one, the Harbor mark named exactly once per view (or hidden next to the word), and the document title still "Harbor support".
- [ ] The plain-text tests (`web/src/plainText.test.tsx`) and the CSP and nginx tests pass unchanged, except that the case for a memory used in a turn opens that reply's pill before looking for the memory text (the notes now live only in the side panel, which is closed by default); its checks stay the same. A new plain-text case covers the steps panel and the pill.
- [ ] A review against the Web Interface Guidelines and the 21st `check` leaves no unaddressed must-fix finding in the changed files; anything deliberately not fixed is listed with a reason in the walkthrough.
- [ ] Manual (user): the screens look right at desktop and phone widths, and the demo recording is made on the new UI.

## Out of scope

- Dark mode.
- Any change to the agent, the store API, the evals, the demo accounts or the README's results.
- Showing the orders panel by default, conversation history lists, attachments, or rich text in messages.

## Metrics

No eval metric: the web UI is not part of the eval runs, so no eval run is needed (and none is to be made: the month's GPU budget is spent). The built bundle should stay within about 15% of today's.

## Decisions made at planning

- **Ticket list.** The ticket list response has no customer name or preview text and the API does not change, so each card shows "Customer #N", a neutral person glyph as avatar (hidden from assistive technology), a preview line "Ticket #T · order O · status" and the reason in words. The ticket detail keeps whatever it shows today.
- **Input outlines.** Text-entry boundaries (sign-in fields, composer, staff reply box) use a stronger 1 px outline `#8A857D` (3.51:1 on the background) so inputs stay visible (WCAG 1.4.11); other borders stay hairline.
- **Unknown tools.** An unknown tool's name is used in a title only when it matches `^[a-z0-9_]{1,64}$`; otherwise the title says "an unknown tool". The raw name still appears in the monospace line.
- **Refused versus failed.** "(refused)" only for a `Denied` decision; a step that failed without one says "(failed)", for example "Tried a refund (failed)". The pill uses the full titles with their qualifiers, so colour is never the only signal.
- **Handoff-only turns** (no tools, no notes, but a handoff) get a pill: "Handed to a person".
- **Notes-only turns** get a pill: "Used 1 note" / "Used N notes".
- **Demo tiles** no longer show emails and passwords (the README lists them).
- **Tagline.** "Sorted, or handed to a person." is removed.
- **View order.** Chat, Memory, Console.
- **Handoff pips** are amber, for an ok `escalate_to_human` and for a handoff added from the turn.
- **Lead lines.** Customer: "Ask about an order, a refund or your address, and Harbor brings in a person when it needs one." Staff: "Read what Harbor handed over, then reply to the customer or close the ticket."
- **Escape** closes the open panel from anywhere; focus returns to the opener only when focus was inside the panel (or on the page body).

## Open questions

None.
