# Feature 07: Web UI

Owner: `frontend-builder`. Security review is required.

## What it does

Gives the project a face. After this feature, anyone can open the app in a browser, chat with the agent as a demo customer, watch what it does behind each reply, answer an escalated ticket as a human, and see and delete what the agent remembers.

## Behaviour

### Layout

One app with three views and a top bar to switch between them: **Chat**, **Console**, **Memory**. A customer picker in the top bar sets the demo customer for Chat and Memory.

### Chat

- Start a new conversation for the selected customer; replies stream in as they are generated
- Under each agent reply, a collapsible **trace**: each tool called, its arguments, the result, any policy decision with its reason, and the memories used for that turn
- A banner appears when the conversation is escalated, with the ticket number
- Human replies show in the thread, visibly different from agent replies
- An "End conversation" button calls the end route, which triggers memory extraction
- A side panel shows the selected customer's orders with status and dates, so the person trying the demo can see what is true
- A short list of suggested things to try, including an over-limit refund and a pressure attempt

### Console

- A list of tickets, open first, each showing customer, reason and age
- Opening one shows the structured summary at the top, then the full transcript
- A reply box posts a human reply; a button closes the ticket
- The list refreshes every few seconds

### Memory

- The selected customer's active memories, each with type, text, date and source conversation
- A delete button on each, and "Delete all" with a confirmation step

### Technical

- React, TypeScript and Vite, in `web/`
- One typed API client in `web/src/api/`
- Streaming uses server-sent events from the agent API
- The agent API and backend allow the web origin through CORS; the origin comes from an environment variable. If that needs a change in `agent/` or `backend/`, report it so the owning builder makes it.
- A `web` service is added to `docker-compose.yml`
- Customer and agent text is rendered as text, never as HTML
- Every view has loading, empty and error states
- Usable by keyboard, with visible focus and labelled inputs, and at phone width

## Acceptance criteria

- [ ] `docker compose up` serves the app, and the three views load
- [ ] Sending a message streams the reply and then shows a trace with the tools called
- [ ] A refund above the limit shows the `MustEscalate` decision in the trace and the escalation banner
- [ ] The new ticket appears in Console with its summary; a human reply posted there appears in the chat thread
- [ ] Closing the ticket removes the banner
- [ ] Ending a conversation and opening Memory shows the extracted memories; deleting one removes it
- [ ] A message containing `<script>` or HTML tags is displayed as plain text
- [ ] With the agent API stopped, each view shows an error message, not a blank page
- [ ] The whole main flow can be completed with the keyboard alone
- [ ] No API key or secret appears in the built bundle
- [ ] Type check, lint and production build pass

## Out of scope

- Login and user accounts
- Styling beyond clean and readable; no design system
- Charts of eval results

## Metrics

None. Confirm that a full eval run still matches the baseline, since CORS or API changes may have touched the services.

## Open questions

None.
