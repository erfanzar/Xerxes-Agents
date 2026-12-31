// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { signInLogo } from './signInLogo.js' with { type: 'macro' }

const logo = signInLogo()
const css = `
:root {
  color-scheme: light dark;
  --canvas:#111214; --surface:#191a1d; --line:#303135; --ink:#f6f6f7;
  --muted:#b6b7be; --quiet:#a3a5ae; --good:#7edab0; --attention:#f3be8c; --progress:#a8b7fc;
  font: 100%/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
  -webkit-font-smoothing:antialiased;
}
@media (prefers-color-scheme:light) {
  :root { --canvas:#f5f5f6; --surface:#fff; --line:#e4e4e8; --ink:#1a1b20;
    --muted:#52545e; --quiet:#62646d; --good:#096342; --attention:#8b4517; --progress:#424f9c; }
}
* { box-sizing:border-box }
body { margin:0; color:var(--ink); background:var(--canvas); display:grid; place-items:center;
  min-height:100vh; min-height:100svh; padding:clamp(1rem, 5vw, 3rem); }
main { width:min(100%, 30rem); min-width:0; padding:clamp(1.45rem, 5vw, 2.5rem);
  border:1px solid var(--line); border-radius:1.5rem; background:var(--surface); overflow-wrap:anywhere; }
header { display:flex; align-items:center; gap:.68rem; font-size:1.2rem; letter-spacing:-.04em; font-weight:500; }
img { display:block; border-radius:24%; width:2.5rem; height:2.5rem; }
h1 { margin:2rem 0 .7rem; font-size:clamp(1.65rem, 5vw, 2rem); letter-spacing:-.04em;
  line-height:1.16; font-weight:400; text-wrap:balance; }
p { margin:0; color:var(--muted); text-wrap:pretty; }
footer { margin-top:1.85rem; padding-top:1.15rem; border-top:1px solid var(--line); display:flex;
  align-items:center; gap:.6rem; color:var(--quiet); font-size:.875rem; }
footer:before { content:""; flex:none; width:.5rem; height:.5rem; background:currentColor; border-radius:50%; }
.good footer { color:var(--good) } .attention footer { color:var(--attention) }
.checking footer { color:var(--progress) }
.checking footer:before { background:none; border:2px solid currentColor; border-right-color:transparent; }
@media (prefers-reduced-motion:no-preference) {
  .checking footer:before { animation:turn 1s linear infinite }
  @keyframes turn { to { transform:rotate(1turn) } }
}
.checking:has(+ section) { display:none }
`

const headers = {
  'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer',
  'X-Content-Type-Options': 'nosniff', 'X-Frame-Options': 'DENY',
  'Content-Security-Policy': `default-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'; img-src data:; style-src 'sha256-${createHash('sha256').update(css).digest('base64')}'`,
}

type Handoff = 'received' | 'invalid' | 'denied' | 'failed'
export type ConnectorSignInResult = 'connected' | 'unconfirmed' | 'failed' | 'empty' | 'unavailable' | 'rejected' | 'expired' | 'vault' | 'settings'

function begin(name: string): string {
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>${name} · Xerxes</title><link rel="icon" href="data:,"><style>${css}</style></head>
<body><main><header><img src="data:image/png;base64,${logo}" width="40" height="40" alt="">Xerxes</header>
<div role="status" aria-live="polite" aria-atomic="true">`
}
const end = '</div></main></body></html>'

// Only static copy and escaped, locally chosen names. Callback parameters are never page content.
function panel(name: string, state: Handoff | 'checking' | ConnectorSignInResult): string {
  const [tone, title, detail, note] = {
    received: ['neutral', 'Return to Xerxes', `Check your ${name} sign-in status before continuing.`, 'You can close this tab'],
    denied: ['attention', `${name} access wasn’t granted`, 'Return to Xerxes and try again if you want to grant access.', 'Access denied'],
    invalid: ['attention', 'We couldn’t verify this sign-in', `Start a new ${name} sign-in from Xerxes.`, 'Invalid or expired request'],
    failed: ['attention', `${name} sign-in didn’t finish`, 'Return to Xerxes to check your sign-in and try again.', 'Sign-in not confirmed'],
    checking: ['checking', `Checking ${name} access`, 'Xerxes is verifying access and checking which tools are available. You can follow progress in Plugins.', 'Connecting'],
    connected: ['good', `${name} is connected`, `Return to Xerxes to use ${name} tools in your next private chat message.`, 'You can close this tab'],
    unconfirmed: ['neutral', 'Sign-in not confirmed', `Check ${name} in Plugins before starting another sign-in.`, 'Return to Xerxes'],
    empty: ['attention', `${name} returned no tools`, 'Check your workspace permissions, then try again in Plugins.', 'Connection not saved'],
    unavailable: ['attention', `Couldn’t reach ${name}`, 'Check your connection, then try again in Plugins.', 'Service unavailable'],
    rejected: ['attention', `${name} rejected access`, 'Check your account and permissions, then reconnect in Plugins.', 'Access not verified'],
    expired: ['attention', `${name} access expired`, 'Return to Plugins and reconnect your account.', 'Sign-in required'],
    vault: ['attention', 'Couldn’t update the credential store', 'Unlock your system credential store, then try again in Plugins.', 'Return to Xerxes'],
    settings: ['attention', 'Couldn’t save this connection', `Refresh Plugins and check your ${name} settings before trying again.`, 'Return to Xerxes'],
  }[state]
  return `<section class="${tone}"><h1>${title}</h1><p>${detail}</p><footer>${note}</footer></section>`
}

/** A callback that cannot observe persistence must hand off rather than promise success. */
export function signInPage(provider: string, state: Handoff, status = 200): Response {
  const name = Bun.escapeHTML(provider)
  return new Response(begin(name) + panel(name, state) + end, { status, headers })
}

/** Deliver progress immediately, then replace it in the same response. No script, status URL or
 * second request. The browser's lifetime and deadline never cancel the actual installation. */
export function connectorSignInPage(provider: string, result: Promise<ConnectorSignInResult>, timeoutMs = 30_000): Response {
  const name = Bun.escapeHTML(provider), encoder = new TextEncoder()
  let timer: ReturnType<typeof setTimeout> | undefined
  const dispose = () => { clearTimeout(timer); timer = undefined }
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(begin(name) + panel(name, 'checking')))
      const finish = (state: ConnectorSignInResult) => {
        if (timer === undefined) return
        dispose()
        controller.enqueue(encoder.encode(panel(name, state) + end))
        controller.close()
      }
      const fallback = () => finish('unconfirmed')
      timer = setTimeout(fallback, timeoutMs)
      timer.unref?.()
      void result.then(finish, fallback)
    },
    cancel: dispose,
  })
  return new Response(body, { headers })
}
