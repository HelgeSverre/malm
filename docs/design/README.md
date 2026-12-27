# malm app design

Design handoff for the Swift app in `app/`. It covers three surfaces: the Monitor view, the Chat view and the menu bar popover. Monitor matters most, because malm is an inference engine. Chat is for convenience and testing.

All numbers in the images are sample data.

## Files

| Path | Use |
|---|---|
| `prototype/*.html` | Working prototype and the source of truth for size, color and behavior. Open it in a browser; no build or server is needed. |
| `prototype/states.js` | Every named state. Add `#state-name` to a page URL to open one. |
| `png/` | Each state at 2x |
| `svg/` | Each state as vectors with real text. Text uses the macOS system fonts, so view these on a Mac. |
| `icons/` | `mark`, `monitor`, `chat`, `copy`, `power`, `wifi`, `down`, `file`, `attach`, `more`, `search`, `history`, `up`, `x`, `plus`, `stop`, `play` and `logo-embers` |

`prototype/runtime.js` only makes the HTML pages work. Do not port it.

## Rules

- Show only numbers the engine reports or the app can measure. Never fill a gap with an invented value; show `–`.
- No benchmarks, test prompts or mentions of other clients.
- No colored left border on anything, including the selected row.
- Draw the dropdown chevron so its right inset matches the text inset and it is vertically centered. Do not ship the native arrow.
- Dots are a fine texture inside the bars and the logo. Do not use them elsewhere.
- Dark only. A light theme has not been designed.

## Layout

| Part | Size in points |
|---|---|
| Window | 1200 × 860 default, 900 × 700 minimum |
| Header | 52 high, 17 side padding, holds the traffic lights |
| Status line | 29 high, at the bottom of the window |
| Right column | 245 wide, 215 when the window is 970 or narrower. 18 padding, 13 when narrow. |
| Monitor content | 22 side padding, 15 when narrow |
| Chat messages and composer | 760 wide at most, centered |
| Menu bar popover | 285 wide |

In the narrow window, Copy API URL shows its icon only. The right column and the chat log scroll on their own; the composer stays in place.

## Colors

| Token | Value | Use |
|---|---|---|
| background | `#090909` | Main content |
| chrome | `#101010` | Header, status line, popover |
| column | `#0E0E0E` | Right column |
| control | `#171717` | Buttons and dropdowns in the header and right column |
| menu | `#181818` | Engine menu; border `#393736` |
| composer | `#121212` | Message box; border `#34312E` |
| line | `#262524` | Dividers |
| control border | `#2C2B2B` | Buttons |
| text | `#E8E6E3` | Main text |
| muted | `#898784` | Labels |
| faint | `#777572` | Sub-labels and notes |
| accent | `#FF8B43` | Active tab, selected metric, Send, Start engine |
| accent text | `#FF9656` | Active tab label |
| selected row | `#211811` | Fill; border `#312219` |
| user message | `#241B15` | Fill; border `#3B2B20`; text `#F0DFD1` |
| thinking selected | `#42291A` | Fill; text `#FFAC75` |
| ready | `#59C893` | Status dot |
| busy | `#FF8B43` | Status dot, pulsing. Hold it still under Reduce Motion. |
| stopped | `#6E6C69` | Status dot |
| failed | `#E5534B` | Status dot; message text `#FF8F73` |

Chart gradient, bottom to top: `#70251B` at 0, `#C24420` at 0.41, `#F77A2F` at 0.82, `#FFB45E` at 1. It spans 0 to 78% of the chart height and is shared by all bars, so a taller bar reaches a lighter color. Do not restart it for each bar.

Dot mask on the bars: 2.6 pt squares on a 3.5 pt grid, 0.5 corner radius, in the chart's 1008 × 210 space. Small charts use 1.7 on 2.25. A SwiftUI `Canvas` can draw the bars and the mask in one pass.

## Type

System font for words, monospaced system font for values. All changing digits are tabular.

| Use | Size and weight |
|---|---|
| Large metric | 25, weight 550, tracking -1 |
| Right column headline number | 27, weight 550, tracking -1 |
| Popover number | 29, weight 550, tracking -1.2 |
| Units after a number | 11 mono |
| Section title | 12, weight 550 |
| Right column heading | 10, weight 550, uppercase, tracking 1 |
| Body, buttons, labels | 11 to 12 |
| Chat messages | 13, line height 1.62 |
| Table values | 11 mono |
| Status line, sub-labels | 10 mono |

Corner radius: controls 6, dropdowns 5, menu 9, composer 10, popover 12, bars in meters 2. User messages use 10 with a 3 bottom-right corner.

## Behavior

### Header, on both views
- The model button and the `···` button open the same engine menu: status, view links, Copy API URL, and Stop engine or Start engine.
- The model button's label becomes `Stopped`, `Loading 3 s` or `Not running`.
- Shortcuts: ⌘1 Monitor, ⌘2 Chat, ⌘⇧C copy the API URL. The prototype shows these but does not bind them.

### Monitor
- Click a metric to chart it. Click a bar or a row to select that request. The metric row and the right column then show that request, and the sub-labels change from `Last request` to `Request #71`.
- Cache hits always says `Since start`, because the engine counts it from launch.
- The dashed line is the average of the requests on screen.
- Fixed chart scales: decode and prefill 0–100 tok/s, first token 0–6 s, drafts accepted 0–100%, cache hits 0–20%. If a value passes the top, raise the scale; the prototype clips it.
- The filter matches request number, time and decode speed.
- The prototype lists 10 rows. The app should scroll the full list.
- When the engine stops, keep the request history on screen. Clear only memory and the session totals.

### Chat
- Return sends. Shift+Return adds a line. The message box grows with the text up to 260, then scrolls.
- Thinking has Off, Low, High and Max. Send them as `off`, `low`, `high` and `xhigh`.
- A reply moves through `Reading prompt`, `Thinking` and `Writing reply`. The same words appear in the status line. Send becomes Stop.
- Finished thinking collapses to `Thought for 0.45 s · 31 tokens` and can be expanded.
- Before sending, show the estimated prompt size and the wait: tokens ÷ last prefill speed.
- Files: text files only, by button or by dropping them on the composer. Paste their contents into the message sent to the engine. Reject images with the message in `image-rejected`.
- Disable Send when the text is empty, the engine is not ready, or the estimate reaches 8,192 tokens.
- Show `Raise to 2,048` when thinking is High or Max and the reply limit is below 2,048.

### Menu bar
- The icon has no label when idle, and `Busy` during a reply. Do not show a live speed there; the engine cannot report one mid-reply.
- `Loading` and `Engine did not start` reuse the stopped layout.

## Where each number comes from

`GET /v1/stats` is the only stats source. Checked against `server.blood` at commit `2bb43e4`.

| Shown | Source |
|---|---|
| Decode, Prefill | `decode_tok_s`, `prefill_tok_s` |
| First token | `ttft_ms` ÷ 1000 |
| Drafts accepted | `mtp_accept_rate` × 100 |
| Cache hits | `engram_hit_rate` × 100 |
| Output tokens of a request | Change in `total_tokens` |
| Prompt tokens of a request | `prefill_tok_s` × `ttft_ms` ÷ 1000, rounded |
| Reading prompt | First token time |
| Writing reply | Output tokens ÷ decode speed |
| Context (Monitor) | Prompt + output tokens, of 8,192 |
| Session requests, tokens written | `total_requests`, `total_tokens` |
| Memory limit | `working_set_mib` |
| Model, Backend, GPU, Vision, Version | `model`, `backend`, `gpu_name`, `vision_ready`, `version` |
| Request time | When the app saw the request finish |
| Uptime | Measured by the app from the moment it starts the engine |
| Chat token counts while streaming | Count of stream chunks |

## Work needed outside the views

| Need | Detail |
|---|---|
| Memory in use | Not in `/v1/stats`. Add a field from `metal_allocated_bytes`. Until then show `–`. |
| Request history | The engine keeps only the last request. The app can add a row when `total_requests` grows, but if it grows by more than 1 between polls, the earlier requests are lost. A list of recent requests from the engine fixes this. |
| Engram cache size | Not in `/v1/stats`. `256 MiB` in the images is a sample. Add a field or hide the row. |
| Recent chats | The app saves no chats today. It needs storage. |
| Last cold start time | The app must measure and save it. Hide that sentence until it has a value. |
| Uptime for an engine the app did not start | Unknown. Show `–`. |

## Traps in the current code

- The engine serves one connection at a time, so `/v1/stats` does not answer during a reply. `refreshStats()` times out after 1.5 s and sets `isConnected = false`, which would show a busy engine as stopped. Treat a timeout as busy. Treat a refused connection as stopped.
- `MalmStore.send` computes tok/s as chunks ÷ total time, including the wait for the first token. Time decode from the first token, then use `decode_tok_s` when the reply ends.
- `MalmStore.send` does not send `max_tokens`, `temperature` or `top_p`. The Generation controls need them. The engine replaces a `max_tokens` above 4,096 with 512.
- Drafting is off above temperature 0. `mtp_accept_rate` then keeps its old value, so show `Off` for those chat replies.
- `finish_reason` is always `stop`, even when the reply limit cut the text. Compare the token count with the limit to detect that.
- The current app accepts images. This design rejects them while `vision_ready` is false.

## Not designed

- The Settings window. Keep the current one and apply the colors above.
- A light theme.
- A reply that fails partway, for example when the engine exits. Suggested: keep the text, and show the error where `Stopped` appears in `reply-stopped`.

## States

### Monitor

| State | What it shows | Files | Open live |
|---|---|---|---|
| `ready` | Default. Latest request selected, decode chart, 48 requests | [PNG](png/monitor-ready.png), [SVG](svg/monitor-ready.svg) | [#ready](prototype/monitor.html#ready) |
| `metric-prefill` | Chart switched to prefill | [PNG](png/monitor-metric-prefill.png), [SVG](svg/monitor-metric-prefill.svg) | [#metric-prefill](prototype/monitor.html#metric-prefill) |
| `metric-first-token` | Chart switched to first token | [PNG](png/monitor-metric-first-token.png), [SVG](svg/monitor-metric-first-token.svg) | [#metric-first-token](prototype/monitor.html#metric-first-token) |
| `metric-drafts` | Chart switched to drafts accepted | [PNG](png/monitor-metric-drafts.png), [SVG](svg/monitor-metric-drafts.svg) | [#metric-drafts](prototype/monitor.html#metric-drafts) |
| `metric-cache` | Chart switched to cache hits | [PNG](png/monitor-metric-cache.png), [SVG](svg/monitor-metric-cache.svg) | [#metric-cache](prototype/monitor.html#metric-cache) |
| `range-24` | Last 24 requests | [PNG](png/monitor-range-24.png), [SVG](svg/monitor-range-24.svg) | [#range-24](prototype/monitor.html#range-24) |
| `range-96` | Last 96 requests | [PNG](png/monitor-range-96.png), [SVG](svg/monitor-range-96.svg) | [#range-96](prototype/monitor.html#range-96) |
| `request-selected` | An older request selected from the chart or table | [PNG](png/monitor-request-selected.png), [SVG](svg/monitor-request-selected.svg) | [#request-selected](prototype/monitor.html#request-selected) |
| `bar-hover` | Pointer over a bar: value tooltip | [PNG](png/monitor-bar-hover.png), [SVG](svg/monitor-bar-hover.svg) | [#bar-hover](prototype/monitor.html#bar-hover) |
| `filter` | Request list filtered | [PNG](png/monitor-filter.png), [SVG](svg/monitor-filter.svg) | [#filter](prototype/monitor.html#filter) |
| `filter-empty` | Filter without matches | [PNG](png/monitor-filter-empty.png), [SVG](svg/monitor-filter-empty.svg) | [#filter-empty](prototype/monitor.html#filter-empty) |
| `engine-menu` | Engine menu open, engine running | [PNG](png/monitor-engine-menu.png), [SVG](svg/monitor-engine-menu.svg) | [#engine-menu](prototype/monitor.html#engine-menu) |
| `copied` | Toast after Copy API URL | [PNG](png/monitor-copied.png), [SVG](svg/monitor-copied.svg) | [#copied](prototype/monitor.html#copied) |
| `answering` | Engine is busy with a request | [PNG](png/monitor-answering.png), [SVG](svg/monitor-answering.svg) | [#answering](prototype/monitor.html#answering) |
| `no-requests` | Engine running, nothing sent yet | [PNG](png/monitor-no-requests.png), [SVG](svg/monitor-no-requests.svg) | [#no-requests](prototype/monitor.html#no-requests) |
| `stopped` | Engine stopped | [PNG](png/monitor-stopped.png), [SVG](svg/monitor-stopped.svg) | [#stopped](prototype/monitor.html#stopped) |
| `stopped-menu` | Engine menu open, engine stopped | [PNG](png/monitor-stopped-menu.png), [SVG](svg/monitor-stopped-menu.svg) | [#stopped-menu](prototype/monitor.html#stopped-menu) |
| `loading` | Model loading | [PNG](png/monitor-loading.png), [SVG](svg/monitor-loading.svg) | [#loading](prototype/monitor.html#loading) |
| `failed-menu` | Engine did not start, menu open | [PNG](png/monitor-failed-menu.png), [SVG](svg/monitor-failed-menu.svg) | [#failed-menu](prototype/monitor.html#failed-menu) |
| `narrow` | Narrow window, 900 × 700 | [PNG](png/monitor-narrow.png), [SVG](svg/monitor-narrow.svg) | resize the window |

### Chat

| State | What it shows | Files | Open live |
|---|---|---|---|
| `ready` | Default. Draft with one attached file | [PNG](png/chat-ready.png), [SVG](svg/chat-ready.svg) | [#ready](prototype/chat.html#ready) |
| `empty` | New chat | [PNG](png/chat-empty.png), [SVG](svg/chat-empty.svg) | [#empty](prototype/chat.html#empty) |
| `reading-prompt` | Reply started, no token yet | [PNG](png/chat-reading-prompt.png), [SVG](svg/chat-reading-prompt.svg) | [#reading-prompt](prototype/chat.html#reading-prompt) |
| `thinking` | Thinking tokens arriving | [PNG](png/chat-thinking.png), [SVG](svg/chat-thinking.svg) | [#thinking](prototype/chat.html#thinking) |
| `writing` | Reply text arriving | [PNG](png/chat-writing.png), [SVG](svg/chat-writing.svg) | [#writing](prototype/chat.html#writing) |
| `thought-open` | Finished reply with its thinking expanded | [PNG](png/chat-thought-open.png), [SVG](svg/chat-thought-open.svg) | [#thought-open](prototype/chat.html#thought-open) |
| `reply-stopped` | Reply stopped by the user | [PNG](png/chat-reply-stopped.png), [SVG](svg/chat-reply-stopped.svg) | [#reply-stopped](prototype/chat.html#reply-stopped) |
| `history` | Recent chats open | [PNG](png/chat-history.png), [SVG](svg/chat-history.svg) | [#history](prototype/chat.html#history) |
| `image-rejected` | An image was attached and refused | [PNG](png/chat-image-rejected.png), [SVG](svg/chat-image-rejected.svg) | [#image-rejected](prototype/chat.html#image-rejected) |
| `over-context` | Draft and files exceed the context. Send is disabled | [PNG](png/chat-over-context.png), [SVG](svg/chat-over-context.svg) | [#over-context](prototype/chat.html#over-context) |
| `drag-over` | A file is dragged over the composer | [PNG](png/chat-drag-over.png), [SVG](svg/chat-drag-over.svg) | [#drag-over](prototype/chat.html#drag-over) |
| `sampled` | Temperature above 0, reply limit raised, thinking at Max | [PNG](png/chat-sampled.png), [SVG](svg/chat-sampled.svg) | [#sampled](prototype/chat.html#sampled) |
| `thinking-off` | Thinking off | [PNG](png/chat-thinking-off.png), [SVG](svg/chat-thinking-off.svg) | [#thinking-off](prototype/chat.html#thinking-off) |
| `system-prompt` | System prompt filled in | [PNG](png/chat-system-prompt.png), [SVG](svg/chat-system-prompt.svg) | [#system-prompt](prototype/chat.html#system-prompt) |
| `engine-menu` | Engine menu open during a chat | [PNG](png/chat-engine-menu.png), [SVG](svg/chat-engine-menu.svg) | [#engine-menu](prototype/chat.html#engine-menu) |
| `stopped` | Engine stopped. Send is disabled | [PNG](png/chat-stopped.png), [SVG](svg/chat-stopped.svg) | [#stopped](prototype/chat.html#stopped) |
| `loading` | Model loading. Send is disabled | [PNG](png/chat-loading.png), [SVG](svg/chat-loading.svg) | [#loading](prototype/chat.html#loading) |
| `narrow` | Narrow window, 900 × 700 | [PNG](png/chat-narrow.png), [SVG](svg/chat-narrow.svg) | resize the window |

### Menu bar

| State | What it shows | Files | Open live |
|---|---|---|---|
| `overview` | Answering, ready and stopped side by side | [PNG](png/menu-bar-overview.png), [SVG](svg/menu-bar-overview.svg) | [#overview](prototype/menu-bar.html#overview) |
| `answering` | Engine busy | [PNG](png/menu-bar-answering.png), [SVG](svg/menu-bar-answering.svg) | [#answering](prototype/menu-bar.html#answering) |
| `ready` | Engine idle | [PNG](png/menu-bar-ready.png), [SVG](svg/menu-bar-ready.svg) | [#ready](prototype/menu-bar.html#ready) |
| `stopped` | Engine stopped | [PNG](png/menu-bar-stopped.png), [SVG](svg/menu-bar-stopped.svg) | [#stopped](prototype/menu-bar.html#stopped) |
| `loading` | Model loading | [PNG](png/menu-bar-loading.png), [SVG](svg/menu-bar-loading.svg) | [#loading](prototype/menu-bar.html#loading) |
| `failed` | Engine did not start | [PNG](png/menu-bar-failed.png), [SVG](svg/menu-bar-failed.svg) | [#failed](prototype/menu-bar.html#failed) |
