---
status: accepted
---

# Local OpenAI-compatible HTTP API powering a Swift menubar and chat app

The `malm` Blood engine exposes a local OpenAI-compatible HTTP API (`http://127.0.0.1:7420/v1`: `/v1/chat/completions`, `/v1/models`) alongside a live telemetry endpoint (`/v1/stats` SSE) reporting tok/s, TTFT, wired Metal memory, Engram cache hit rate, and MTP acceptance rate.

A native Swift macOS app (`app/`, bundle ID `no.helgesverre.malm`, signed with Liseth Solutions AS Developer ID) will sit in the menubar to display live engine status/throughput and host the primary chat UI over this same local API. Keeping the protocol OpenAI-compatible means OpenCode, `pi.dev`, and CLI tools can also connect to `malm` with zero extra server code.
