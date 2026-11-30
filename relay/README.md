# Xerxes Zero-Knowledge E2EE Cloudflare Worker Relay

Remote-control Xerxes from your phone over 5G/Wi-Fi with **no VPS, no SSH server, and no Tailscale**.

This tiny Cloudflare Worker + SQLite Durable Object serves the Xerxes Mobile PWA and routes **end-to-end encrypted (AES-256-GCM)** frames between your machine (`xerxes rc`) and your phone.

## Security Model

- **Zero-knowledge relay**: Cloudflare never receives your `roomKey`, Hub session/refresh tokens, cookies, transcripts, diffs, or approvals.
- **QR `#fragment` key handoff**: The pairing link uses `#r1.<roomId>.<roomKey>.<pairingId>.<code>`. Browsers never send URL fragments to the server, and the PWA clears the hash immediately on boot.
- **Forward-secret authenticated handshake (`xerxes-e2ee-v1`)**:
  - Every WebSocket connection performs an ephemeral **ECDH P-256** key exchange bound with the 256-bit pre-shared `roomKey` via **HKDF-SHA-256**.
  - Client `hello` is authenticated with `HMAC-SHA-256(roomKey, ...)` before ECDH so unauthorized visitors are dropped immediately.
  - Both peers verify transcript-bound tags (`sVerify` / `cVerify`) before any application traffic flows.
  - Every frame is encrypted with directional **AES-256-GCM** keys, strictly monotonic 64-bit sequence numbers, deterministic 96-bit nonces, and AAD binding `(roomId, direction, seq)`.
- **Anti-hijack host pinning**: On first host connection to `/relay/v1/host/:roomId`, the Durable Object stores `SHA-256(hostSecret)` in SQLite storage and refuses any other host secret with `403 Forbidden`.
- **Full Hub v1 isolation**: Your local Hub stays bound strictly to `127.0.0.1`, enforcing `HUB_METHODS` allowlists, per-device revocable tokens, comparison codes, and signed `hub_auth` envelopes to your local daemon.

## Deploy Your Own Free Relay (~30 seconds, no custom domain needed)

Works on the **Cloudflare Workers Free Plan** (SQLite Durable Objects + WebSocket Hibernation incur `$0` idle duration cost and include a free permanent `https://xerxes-rc-relay.<your-subdomain>.workers.dev` HTTPS origin):

```sh
# 1. Build the Xerxes Mobile PWA static bundle
bun run --cwd xerxes build:mobile

# 2. Deploy the Worker + Durable Object + Mobile PWA assets
cd relay
bunx wrangler login   # once
bunx wrangler deploy
```

Wrangler prints your permanent HTTPS URL (e.g. `https://xerxes-rc-relay.<you>.workers.dev`).

## Connect Your Machine & Pair Your Phone

```sh
# First time (saves the relay origin for future runs):
xerxes rc --relay https://xerxes-rc-relay.<you>.workers.dev

# Every time after that:
xerxes rc
```

Scan the printed QR code with your phone (or use **Share → Add to Home Screen** for a permanent PWA icon). Because your room credentials are persisted locally in `~/.xerxes/hub/relay.json` (`0600`), paired phones reconnect automatically after Mac restarts or Wi-Fi/5G switches.

### Useful flags & Multi-Mode Hub

- `xerxes rc --no-confirm` — activate newly scanned phones immediately without typing the 6-digit code
- `xerxes rc --rotate` — mint a new room id & E2EE key (invalidates previously paired phones)
- `xerxes rc --local-relay` — start an embedded local test relay on `127.0.0.1` for offline dev testing
- `xerxes hub setup --relay https://... [--local]` — install an always-on background Hub service using the E2EE relay (no Tailscale needed; supports `xerxes hub link` for multi-machine fleets & shared lesson sync)
- `xerxes hub setup --tailscale --relay https://...` (or `xerxes hub relay enable https://... && xerxes hub restart`) — **Dual mode**: run Tailscale Serve AND the E2EE Cloudflare relay simultaneously on the same multi-machine Hub
- `xerxes hub pair --relay` — generate an E2EE relay pairing link for a running Hub (or plain `xerxes hub pair` on Relay-only Hubs)
- `xerxes hub relay status | disable | rotate` — inspect, detach, or rotate the E2EE relay without affecting Tailscale
