// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, createHmac, randomBytes, timingSafeEqual } from 'node:crypto'
import { readBoundedText, SlackHttp, type SlackFetch } from '../hub/slack/http.js'
import { parseUserGrant, SlackOAuthState } from '../hub/slack/oauth.js'
import { matches, record } from '../hub/slack/wire.js'

const START = '/v1/slack/start', AUTHORIZE = '/v1/slack/authorize', CALLBACK = '/v1/slack/callback', REDEEM = '/v1/slack/redeem'
const TTL_MS = 10 * 60_000, WINDOW_MS = 60_000, MAX_FLOWS = 256, MAX_BODY = 1024, MAX_EXCHANGES = 8
const DIGEST = /^[A-Za-z0-9_-]{42}[AEIMQUYcgkosw048]$/u, VERIFIER = /^[A-Za-z0-9._~-]{43,128}$/u, CODE = /^[\x21-\x7e]{1,2048}$/u
interface Grant { access_token: string; team_id: string; user_id: string; scope: string }
type Phase = { type: 'pair'; code: string } | { type: 'slack'; browser: string; state: string; oauth: SlackOAuthState; authorizeUrl: string }
  | { type: 'exchange' | 'denied'; browser: string } | { type: 'review' | 'ready'; browser: string; grant: Grant }
interface Flow { readonly challenge: string; readonly expires: number; phase: Phase }

const HEADERS = { 'cache-control': 'no-store', 'referrer-policy': 'no-referrer', 'x-content-type-options': 'nosniff', 'content-security-policy': "default-src 'none'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'", 'x-frame-options': 'DENY' }
const json = (data: object, status = 200, extra?: Record<string, string>): Response => Response.json(data, { status, headers: { ...HEADERS, ...extra } })
const esc = (v: string): string => v.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#39;')
const page = (content: string, status = 200, extra?: Record<string, string>): Response => new Response(
  `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Connect Slack to Xerxes</title><main><h1>Connect Slack to Xerxes</h1>${content}</main></html>`,
  { status, headers: { ...HEADERS, 'content-type': 'text/html; charset=utf-8', ...extra } },
)
const invalid = (): Response => page('<p>This Slack authorization is invalid or expired. Return to Xerxes and start again.</p>', 400)
const rand = (n: number): string => randomBytes(n).toString('base64url')
const sha = (v: string): string => createHash('sha256').update(v).digest('base64url')
const eq = (a: string, b: string): boolean => a.length === b.length && timingSafeEqual(Buffer.from(a), Buffer.from(b))
const browserPath = (id: string): string => `${AUTHORIZE}?id=${id}`
const redirect = (location: string): Response => new Response(null, { status: 303, headers: { ...HEADERS, location } })
const cookie = (id: string, val: string, maxAge: number): string => `__Host-xerxes-slack-${id}=${val}; Secure; HttpOnly; SameSite=Lax; Path=/; Max-Age=${maxAge}`
const contentType = (req: Request): string | undefined => req.headers.get('content-type')?.split(';')[0]?.trim().toLowerCase()
const readBody = (req: Request): Promise<string | undefined> => readBoundedText(req.body, null, MAX_BODY).catch(() => undefined)

async function jsonBody(req: Request, keys: readonly string[]): Promise<Record<string, unknown> | undefined> {
  if (contentType(req) !== 'application/json' || req.headers.has('origin')) return undefined
  const raw = await readBody(req); if (raw === undefined) return undefined
  try { const d = record(JSON.parse(raw)); if (d && Object.keys(d).length === keys.length && keys.every(k => Object.hasOwn(d, k))) return d } catch { /* malformed */ }
  return undefined
}

export interface SlackBrokerOptions {
  readonly publicOrigin: string; readonly clientId: string; readonly clientSecret: string
  readonly enrollmentToken: string; readonly fetch: SlackFetch; readonly now?: () => number
}

export function createSlackBroker(options: SlackBrokerOptions): { handle(request: Request): Promise<Response>; sweep(): void } {
  let publicUrl: URL
  try { publicUrl = new URL(options.publicOrigin); if (publicUrl.protocol !== 'https:' || ![publicUrl.origin, `${publicUrl.origin}/`].includes(options.publicOrigin)) throw new Error() }
  catch { throw new Error('Slack broker requires a canonical public HTTPS origin.') }
  if (!matches(options.enrollmentToken, DIGEST)) throw new Error('Slack broker requires a valid enrollment token.')
  const enrolled = sha(options.enrollmentToken), origin = publicUrl.origin, now = options.now ?? Date.now
  const config = { clientId: options.clientId, clientSecret: options.clientSecret, redirectUri: `${origin}${CALLBACK}` }
  new SlackOAuthState(config, now)
  const slack = new SlackHttp(options.fetch, 10_000), key = randomBytes(32), flows = new Map<string, Flow>(), states = new Map<string, string>()
  let exchanges = 0, windowEnd = 0, requests = 0, starts = 0

  const drop = (id: string, f: Flow): void => { if (f.phase.type === 'slack') states.delete(f.phase.state); flows.delete(id) }
  const sweep = (): void => { const t = now(); for (const [id, f] of flows) if (f.expires <= t) drop(id, f) }
  const active = (id: string): Flow | undefined => { const f = flows.get(id); if (!f || f.expires > now()) return f; drop(id, f); return undefined }
  const sign = (id: string, nonce: string): string => createHmac('sha256', key).update(`${id}.${nonce}`).digest('base64url')
  const browser = (req: Request, id: string): string | undefined => {
    const name = `__Host-xerxes-slack-${id}=`, vals = req.headers.get('cookie')?.split(';').map(p => p.trim()).filter(p => p.startsWith(name))
    if (vals?.length !== 1) return undefined
    const [nonce, mac, extra] = vals[0]?.slice(name.length).split('.') ?? []
    return extra === undefined && matches(nonce, DIGEST) && matches(mac, DIGEST) && eq(sign(id, nonce), mac) ? nonce : undefined
  }

  async function start(req: Request): Promise<Response> {
    const data = await jsonBody(req, ['challenge'])
    if (!matches(data?.challenge, DIGEST)) return json({ error: 'invalid_request' }, 400)
    sweep(); if (flows.size >= MAX_FLOWS) return json({ error: 'busy' }, 429, { 'retry-after': '60' })
    const id = rand(32), code = rand(16)
    flows.set(id, { challenge: data.challenge, expires: now() + TTL_MS, phase: { type: 'pair', code: sha(code) } })
    return json({ id, browser_url: `${origin}${browserPath(id)}`, pairing_code: code })
  }

  async function authorize(req: Request, url: URL): Promise<Response> {
    const ids = url.searchParams.getAll('id'), id = ids[0]
    if (ids.length !== 1 || !matches(id, DIGEST)) return invalid()
    const nonce = browser(req, id)
    if (req.method === 'GET') {
      const f = active(id); if (!f) return invalid(); const ph = f.phase
      if (ph.type === 'pair') {
        const fresh = rand(32)
        return page(`<p>Paste the pairing code shown in Xerxes Desktop. Do not use a code sent by someone else.</p><form method="post" action="${browserPath(id)}"><label>Pairing code <input name="code" required maxlength="22" autocomplete="off" autocapitalize="off" spellcheck="false"></label><button>Continue to Slack</button></form>`,
          200, { 'referrer-policy': 'same-origin', ...(nonce === undefined ? { 'set-cookie': cookie(id, `${fresh}.${sign(id, fresh)}`, Math.max(1, Math.ceil((f.expires - now()) / 1000))) } : {}) })
      }
      if (ph.browser !== nonce) return invalid()
      if (ph.type === 'slack') return page(`<p><a rel="noreferrer" href="${esc(ph.authorizeUrl)}">Continue to Slack</a></p>`)
      if (ph.type === 'review') {
        return page(`<p>Slack authorized workspace <strong>${esc(ph.grant.team_id)}</strong> and user <strong>${esc(ph.grant.user_id)}</strong>. Verify these IDs before connecting this Slack account to Xerxes.</p><form method="post" action="${browserPath(id)}"><button name="decision" value="approve">Connect this account</button> <button name="decision" value="deny">Reject</button></form>`, 200, { 'referrer-policy': 'same-origin' })
      }
      return page(ph.type === 'denied' ? '<p>Slack authorization was not completed. Return to Xerxes.</p>' : ph.type === 'ready' ? '<p>Account approved. Return to Xerxes.</p>' : '<p>Slack authorization is in progress.</p>')
    }
    if (req.headers.get('origin') !== origin || contentType(req) !== 'application/x-www-form-urlencoded' || !nonce) return invalid()
    const raw = await readBody(req), f = active(id); if (raw === undefined || !f) return invalid()
    const form = new URLSearchParams(raw), ph = f.phase; if (form.size !== 1) return invalid()
    if (ph.type === 'pair') {
      const code = form.get('code')?.trim()
      if (!matches(code, /^[A-Za-z0-9_-]{22}$/u) || !eq(sha(code), ph.code)) return invalid()
      const oauth = new SlackOAuthState(config, now), { authorizeUrl } = oauth.begin(nonce), state = new URL(authorizeUrl).searchParams.get('state')
      if (!state) return invalid()
      f.phase = { type: 'slack', browser: nonce, state, oauth, authorizeUrl }; states.set(state, id); return redirect(browserPath(id))
    }
    const decision = form.get('decision')
    if (ph.type !== 'review' || ph.browser !== nonce || (decision !== 'approve' && decision !== 'deny')) return invalid()
    f.phase = decision === 'approve' ? { ...ph, type: 'ready' } : { type: 'denied', browser: nonce }
    return page(decision === 'approve' ? '<p>Account approved. Return to Xerxes.</p>' : '<p>Account rejected. Return to Xerxes.</p>', 200, { 'set-cookie': cookie(id, '', 0) })
  }

  async function callback(req: Request, url: URL): Promise<Response> {
    const supplied = url.searchParams.getAll('state'), state = supplied[0]
    if (supplied.length !== 1 || !matches(state, DIGEST)) return invalid()
    const id = states.get(state), f = id === undefined ? undefined : active(id), ph = f?.phase
    if (id === undefined || !f || ph?.type !== 'slack' || browser(req, id) !== ph.browser) return invalid()
    const codes = url.searchParams.getAll('code'), code = codes[0], ok = !url.searchParams.has('error') && codes.length === 1 && matches(code, CODE)
    if (ok && exchanges >= MAX_EXCHANGES) return page('<p>The Slack broker is busy. Retry this page shortly.</p>', 429, { 'retry-after': '2' })
    states.delete(state); f.phase = { type: 'denied', browser: ph.browser }
    if (!ok) return redirect(browserPath(id))
    f.phase = { type: 'exchange', browser: ph.browser }; exchanges++
    try {
      const ex = ph.oauth.consume(ph.browser, { state, code })
      const data = await slack.request('oauth.v2.access', ex.authorization, ex.body, req.signal)
      if (active(id) !== f) return invalid()
      const { account, token } = parseUserGrant(data), scope = record(data.authed_user)?.scope
      if (typeof scope !== 'string' || scope.length > 256) throw new Error()
      const v = await slack.request('auth.test', `Bearer ${token}`, {}, req.signal)
      if (v.team_id !== account.teamId || v.user_id !== account.userId) throw new Error()
      if (active(id) !== f) return invalid()
      f.phase = { type: 'review', browser: ph.browser, grant: { access_token: token, team_id: account.teamId, user_id: account.userId, scope } }
    } catch { f.phase = { type: 'denied', browser: ph.browser } } finally { exchanges-- }
    return redirect(browserPath(id))
  }

  async function redeem(req: Request): Promise<Response> {
    const data = await jsonBody(req, ['id', 'verifier'])
    if (!matches(data?.id, DIGEST) || !matches(data?.verifier, VERIFIER)) return json({ error: 'invalid_request' }, 400)
    const f = active(data.id)
    if (!f || !eq(f.challenge, sha(data.verifier))) return json({ status: 'expired' })
    if (f.phase.type === 'denied') { drop(data.id, f); return json({ status: 'denied' }) }
    if (f.phase.type !== 'ready') return json({ status: 'pending' })
    const { grant } = f.phase; drop(data.id, f); return json({ status: 'ready', ...grant })
  }

  return {
    sweep,
    async handle(req) {
      if (req.url.length > 8192 || (req.headers.get('cookie')?.length ?? 0) > 8192) return json({ error: 'invalid_request' }, 400)
      if (req.headers.get('host') !== publicUrl.host) return json({ error: 'not_found' }, 404)
      const url = new URL(req.url), path = url.pathname
      const allow = path === AUTHORIZE ? 'GET, POST' : path === CALLBACK ? 'GET' : path === START || path === REDEEM ? 'POST' : undefined
      if (!allow) return json({ error: 'not_found' }, 404)
      if (!allow.split(', ').includes(req.method)) return json({ error: 'method_not_allowed' }, 405, { allow })
      const time = now(); if (time >= windowEnd) { windowEnd = time + WINDOW_MS; requests = 0; starts = 0 }
      const retryAfter = (): Record<string, string> => ({ 'retry-after': String(Math.max(1, Math.ceil((windowEnd - time) / 1000))) })
      if (++requests > 2048) return json({ error: 'rate_limited' }, 429, retryAfter())
      if (path === START) {
        const auth = req.headers.get('authorization') ?? '', cred = auth.slice(7)
        if (!auth.startsWith('Bearer ') || !matches(cred, DIGEST) || !eq(sha(cred), enrolled)) return json({ error: 'unauthorized' }, 401, { 'www-authenticate': 'Bearer' })
        if (++starts > 128) return json({ error: 'rate_limited' }, 429, retryAfter())
      }
      return path === START ? start(req) : path === REDEEM ? redeem(req) : path === AUTHORIZE ? authorize(req, url) : callback(req, url)
    },
  }
}
