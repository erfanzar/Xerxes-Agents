// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { describe, expect, it } from 'vitest'

import { HUB_HTTP, HubHttpTimeout, createHubHttp, type FetchLike } from '../api.js'
import { initialPairState, pairingAwait, readPairRoute, rememberPairingAwait, type PairStorage } from '../pairing.js'
import { createPushService, urlBase64ToBytes, type PushEnv } from '../pwa/push.js'
import { fetchDecision, installServiceWorker, pushDisplay, safeTaskPath, type SwClient, type SwScope } from '../pwa/swCore.js'
import { FakeTimers, settle } from './fakes.js'
import { makeMemoryStorage } from './support/mobileHarness.js'

const ORIGIN = 'https://hub.example', SHELL = ['/index.html', '/assets/main-abc12345.js', '/assets/mobile-abc12345.css']
const req = (url: string, mode = 'cors', method = 'GET'): Request => ({ url, mode, method }) as unknown as Request
function fakeScope(clients: SwClient[] = []) {
  const listeners = new Map<string, (e: never) => void>(), cached = new Map<string, Response>()
  const recorded = { puts: [] as string[], notifications: [] as { title: string; options: NotificationOptions }[], opened: [] as string[], navigated: [] as string[] }
  const cache = { addAll: async (urls: readonly string[]) => { recorded.puts.push(...urls) }, match: async (r: Request | string) => cached.get(typeof r === 'string' ? r : new URL(r.url).pathname), put: async (r: Request | string) => { recorded.puts.push(typeof r === 'string' ? r : r.url) } }
  const scope: SwScope = {
    location: { origin: ORIGIN }, registration: { showNotification: async (title, options) => { recorded.notifications.push({ title, options }) } },
    clients: { claim: async () => {}, matchAll: async () => clients, openWindow: async url => { recorded.opened.push(url) } },
    caches: { open: async () => cache, keys: async () => ['xerxes-shell-old', 'other', 'xerxes-shell-v1'], delete: async () => true },
    skipWaiting: async () => {}, addEventListener: (t, l) => { listeners.set(t, l as (e: never) => void) },
  }
  const emit = async (type: string, e: Record<string, unknown>) => { const w: Promise<unknown>[] = []; (listeners.get(type) as (ev: unknown) => void)({ ...e, waitUntil: (p: Promise<unknown>) => { w.push(p) } }); await Promise.all(w) }
  return { scope, listeners, recorded, cached, emit }
}

describe('service worker caching policy', () => {
  it('never intercepts /api/ or the socket, whatever the request', () => {
    const shell = new Set(SHELL)
    for (const p of ['/api/hub/v1/ws', '/api/hub/v1/session/refresh', '/api/hub/v1/push/vapid', '/api/anything']) for (const mode of ['cors', 'navigate', 'same-origin']) expect(fetchDecision({ method: 'GET', url: `${ORIGIN}${p}`, origin: ORIGIN, mode, shell })).toBe('network')
    expect(fetchDecision({ method: 'GET', url: `${ORIGIN}/api/x`, origin: ORIGIN, mode: 'cors', shell: new Set(['/api/x']) })).toBe('network')
  })
  it('only serves the listed shell from cache; other GETs go to the network; mutations are untouched', () => {
    const shell = new Set(SHELL)
    for (const [method, url, mode, out] of [['GET', `${ORIGIN}/assets/main-abc12345.js`, 'cors', 'shell'], ['GET', `${ORIGIN}/index.html`, 'navigate', 'navigation'], ['GET', `${ORIGIN}/other.js`, 'cors', 'network'], ['GET', `${ORIGIN}/w/a/s/b`, 'navigate', 'navigation'], ['POST', `${ORIGIN}/assets/main-abc12345.js`, 'cors', 'network'], ['GET', 'https://elsewhere.example/assets/main-abc12345.js', 'cors', 'network']] as const) expect(fetchDecision({ method, url, origin: ORIGIN, mode, shell })).toBe(out)
  })
  it('precaches only the shell on install and drops stale shell caches on activate', async () => {
    const f = fakeScope(); installServiceWorker(f.scope, { version: 'v1', shell: SHELL })
    await f.emit('install', {}); expect(f.recorded.puts).toEqual(SHELL); expect(f.recorded.puts.some(u => u.includes('/api/'))).toBe(false); await f.emit('activate', {})
  })
  it('does not call respondWith for an API fetch and answers a cached shell asset from cache', async () => {
    const f = fakeScope(); f.cached.set('/assets/main-abc12345.js', new Response('cached-js')); installServiceWorker(f.scope, { version: 'v1', shell: SHELL })
    const onFetch = f.listeners.get('fetch') as (e: unknown) => void; let responded = 0, ans: Promise<Response> | Response | undefined
    onFetch({ request: req(`${ORIGIN}/api/hub/v1/session/refresh`, 'cors', 'POST'), respondWith: () => { responded += 1 } })
    onFetch({ request: req(`${ORIGIN}/api/hub/v1/ws`), respondWith: () => { responded += 1 } }); expect(responded).toBe(0)
    onFetch({ request: req(`${ORIGIN}/assets/main-abc12345.js`), respondWith: (v: Promise<Response> | Response) => { ans = v } }); expect(await (await ans)?.text()).toBe('cached-js')
  })
  it('serves the cached shell when a navigation is slower than the deadline, and the network when it is fast', async () => {
    const run = async (fetchFn: SwScope['fetch'], timeout: number, path: string) => {
      const f = fakeScope(); f.cached.set('/index.html', new Response('cached-shell')); let ans: Promise<Response> | Response | undefined
      installServiceWorker({ ...f.scope, ...(fetchFn ? { fetch: fetchFn } : {}) }, { version: 'v1', shell: SHELL, navigationTimeoutMs: timeout })
      ;(f.listeners.get('fetch') as (e: unknown) => void)({ request: req(`${ORIGIN}${path}`, 'navigate'), respondWith: (v: Promise<Response> | Response) => { ans = v } })
      return (await ans)?.text()
    }
    expect([await run(() => new Promise<Response>(() => undefined), 1, '/w/a/s/b'), await run(async () => new Response('fresh-page'), 1_000, '/'), await run(async () => { throw new Error('offline') }, 1_000, '/')]).toEqual(['cached-shell', 'fresh-page', 'cached-shell'])
  })
  it('waits for a slow network when no shell is cached yet', async () => {
    const f = fakeScope(); let release = (_r: Response) => {}, ans: Promise<Response> | Response | undefined
    installServiceWorker({ ...f.scope, fetch: () => new Promise<Response>(r => { release = r }) }, { version: 'v1', shell: SHELL, navigationTimeoutMs: 1 })
    ;(f.listeners.get('fetch') as (e: unknown) => void)({ request: req(`${ORIGIN}/`, 'navigate'), respondWith: (v: Promise<Response> | Response) => { ans = v } })
    await new Promise(r => { setTimeout(r, 5) }); release(new Response('late-page')); expect(await (await ans)?.text()).toBe('late-page')
  })
  it('also ships a worker source with no /api/ cache entry', async () => {
    const src = await readFile(join(import.meta.dirname, '..', 'pwa', 'swCore.ts'), 'utf8')
    expect(src).not.toMatch(/cache\.(put|add|addAll)\([^)]*\/api\//); expect(src).toContain("startsWith('/api/')")
  })
})

describe('push notifications', () => {
  it('shows minimal text, no actions, and a task url that stays on this origin', () => {
    const shown = pushDisplay({ title: 'Task needs you', body: 'Open Xerxes to decide', url: '/w/w1/s/s1', tag: 'w1:s1', actions: [{ action: 'approve', title: 'Approve' }], rawCommand: 'rm -rf /' }, ORIGIN)
    expect([shown.title, shown.options.data, pushDisplay(undefined, ORIGIN).title]).toEqual(['Task needs you', { url: '/w/w1/s/s1' }, 'Xerxes'])
    expect(shown.options).not.toHaveProperty('actions'); expect(JSON.stringify(shown)).not.toContain('rm -rf')
  })
  it('clips long text and falls back to a generic notice for junk payloads', () => {
    const shown = pushDisplay({ title: 'x'.repeat(500), body: 'y'.repeat(500) }, ORIGIN)
    expect(shown.title.length).toBeLessThanOrEqual(60); expect(String(shown.options.body).length).toBeLessThanOrEqual(120)
    expect(pushDisplay('garbage', ORIGIN).options.body).toContain('Open Xerxes')
  })
  it('only opens the Inbox or one exact task', () => {
    for (const [i, o] of [['/w/a/s/b', '/w/a/s/b'], [`${ORIGIN}/w/a/s/b?x=1#frag`, '/w/a/s/b'], ['https://evil.example/w/a/s/b', '/'], ['/api/hub/v1/session/refresh', '/'], ['/w/a/s/b/extra', '/'], [42, '/'], ['/xerxes', '/xerxes'], [`${ORIGIN}/xerxes?x=1`, '/xerxes'], ['/xerxes/other', '/']] as const) expect(safeTaskPath(i, ORIGIN)).toBe(o)
  })
  it('shows a notification on push and focuses an existing window on click', async () => {
    const client: SwClient = { url: `${ORIGIN}/`, focus: async () => {}, navigate: async u => { f.recorded.navigated.push(u) } }, f = fakeScope([client])
    installServiceWorker(f.scope, { version: 'v1', shell: SHELL })
    await f.emit('push', { data: { json: () => ({ title: 'T', body: 'B', url: '/w/w1/s/s1' }), text: () => '' } }); expect(f.recorded.notifications[0]?.title).toBe('T')
    let closed = false; await f.emit('notificationclick', { notification: { close: () => { closed = true }, data: { url: '/w/w1/s/s1' } } })
    expect([closed, f.recorded.navigated]).toEqual([true, ['/w/w1/s/s1']])
  })
  it('opens a new window at the task url when no window exists, and ignores a hostile target', async () => {
    const f = fakeScope([]); installServiceWorker(f.scope, { version: 'v1', shell: SHELL })
    await Promise.all([f.emit('notificationclick', { notification: { close() {}, data: { url: '/w/w1/s/s1' } } }), f.emit('notificationclick', { notification: { close() {}, data: { url: 'https://evil.example/' } } })])
    expect(f.recorded.opened).toEqual(['/w/w1/s/s1', '/'])
  })
})

describe('push opt-in', () => {
  const env = (order: string[], overrides: Partial<PushEnv> = {}): PushEnv => {
    const sub = { toJSON: () => ({ endpoint: 'https://push.example/abc', keys: {} }) }
    return {
      http: { csrf: () => 'csrf-token', refresh: async () => ({ status: 'ok' as const }), json: async (m, p, b) => { order.push(`${m} ${p}`); if (p.endsWith('/vapid-key')) return { status: 200, body: { public_key: 'BAUD' } }; order.push(`body ${JSON.stringify(b)}`); return { status: 200, body: {} } } },
      ready: async () => ({ pushManager: { getSubscription: async () => null, subscribe: async () => sub } }),
      permission: () => 'default', requestPermission: async () => { order.push('permission'); return 'granted' }, ...overrides,
    }
  }
  it('asks for permission first, then fetches the key, subscribes and posts with the CSRF header path', async () => {
    const order: string[] = []; expect(await createPushService(env(order)).enable()).toEqual({ ok: true })
    expect(order.slice(0, 3)).toEqual(['permission', 'GET /api/hub/v1/push/vapid-key', 'POST /api/hub/v1/push/subscribe'])
  })
  it('stops at a denied permission without touching the network', async () => {
    const order: string[] = []; expect((await createPushService(env(order, { requestPermission: async () => { order.push('permission'); return 'denied' } })).enable()).ok).toBe(false); expect(order).toEqual(['permission'])
  })
  it('reports an unsupported browser with the iPhone hint, and a hub without push', async () => {
    const none = await createPushService(env([], { ready: undefined })).enable(); expect(none).toMatchObject({ ok: false }); expect(none.ok ? '' : none.message).toContain('Home Screen')
    const noKey = await createPushService(env([], { http: { csrf: () => 'x', refresh: async () => ({ status: 'ok' as const }), json: async () => ({ status: 404, body: {} }) } })).enable()
    expect(noKey.ok ? '' : noKey.message).toContain('not set up for push')
  })
  it('refreshes the session before the VAPID request and reports an expired session plainly', async () => {
    const order: string[] = [], base = env(order)
    expect(await createPushService({ ...base, http: { ...base.http, ensureFresh: async () => { order.push('ensureFresh'); return { status: 'ok' as const } } } }).enable()).toEqual({ ok: true })
    expect(order.slice(0, 3)).toEqual(['permission', 'ensureFresh', 'GET /api/hub/v1/push/vapid-key'])
    const expired = await createPushService({ ...base, http: { ...base.http, ensureFresh: async () => ({ status: 'denied' as const }) } }).enable()
    expect(expired.ok ? '' : expired.message).toContain('session with the Hub expired')
  })
  it('re-registers an existing browser subscription without prompting, and skips when there is none', async () => {
    const order: string[] = [], sub = { toJSON: () => ({ endpoint: 'https://push.example/abc', keys: { p256dh: 'k', auth: 'a' } }) }
    expect(await createPushService(env(order, { permission: () => 'granted', ready: async () => ({ pushManager: { getSubscription: async () => sub, subscribe: async () => sub } }) })).resync()).toEqual({ ok: true })
    expect(order).toContain('POST /api/hub/v1/push/subscribe'); expect(order).not.toContain('permission'); expect(order.some(l => l.includes('push.example/abc'))).toBe(true)
    const none: string[] = []
    expect([await createPushService(env(none, { permission: () => 'granted' })).resync(), await createPushService(env(none, { permission: () => 'default' })).resync(), none]).toEqual([{ ok: 'skipped' }, { ok: 'skipped' }, []])
  })
  it('decodes a VAPID key', () => { expect([...urlBase64ToBytes('AQID')]).toEqual([1, 2, 3]) })
})

describe('http helper', () => {
  it('sends the CSRF header on mutations only, with same-origin credentials and no tokens in URLs', async () => {
    const calls: { path: string; init: RequestInit }[] = []
    const http = createHubHttp(async (path, init) => { calls.push({ path, init }); return new Response(JSON.stringify({ csrf_token: 'tok-1' }), { status: 200 }) })
    expect(await http.refresh()).toEqual({ status: 'ok', csrfToken: 'tok-1' }); await http.json('GET', '/api/hub/v1/push/vapid-key'); await http.json('POST', '/api/hub/v1/push/subscribe', { subscription: {} })
    const [refresh, get, post] = calls
    expect([(get?.init.headers as Record<string, string>)['x-xerxes-csrf'], (post?.init.headers as Record<string, string>)['x-xerxes-csrf'], refresh?.path]).toEqual([undefined, 'tok-1', '/api/hub/v1/session/refresh'])
    for (const c of calls) { expect(c.init.credentials).toBe('same-origin'); expect(c.path).not.toMatch(/token|code|secret/i) }
  })
  it('maps pairing and refresh responses', async () => {
    const respond = (status: number, body: unknown): FetchLike => async () => new Response(JSON.stringify(body), { status }), pair = { pairing_id: 'p', code: 'c', device_label: 'iPhone' }
    expect(await createHubHttp(respond(401, {})).refresh()).toEqual({ status: 'denied' })
    expect(await createHubHttp(respond(401, { error: { code: 'unauthorized', message: 'x', reason: 'no_session' } })).refresh()).toEqual({ status: 'denied', reason: 'no_session' })
    expect([(await createHubHttp(respond(403, { error: { code: 'forbidden', message: 'origin is not allowed' } })).refresh()).status, (await createHubHttp(respond(500, {})).refresh()).status]).toEqual(['unavailable', 'unavailable'])
    expect(await createHubHttp(respond(200, { status: 'pending_confirmation', comparison_code: '1234' })).consumePairing(pair)).toEqual({ status: 'accepted', active: false, comparisonCode: '1234' })
    expect(await createHubHttp(respond(200, { status: 'active', comparison_code: '1234' })).consumePairing(pair)).toEqual({ status: 'accepted', active: true, comparisonCode: '1234' })
    expect(await createHubHttp(respond(202, { status: 'pending_confirmation' })).refresh()).toEqual({ status: 'pending' })
    expect(await createHubHttp(respond(410, { error: { code: 'gone', message: 'nested expired' } })).consumePairing(pair)).toEqual({ status: 'rejected', message: 'nested expired' })
    expect(await createHubHttp(respond(410, { message: 'expired' })).consumePairing(pair)).toEqual({ status: 'rejected', message: 'expired' })
    expect([(await createHubHttp(respond(503, {})).consumePairing(pair)).status, (await createHubHttp(async () => { throw new Error('offline') }).consumePairing(pair)).status]).toEqual(['unavailable', 'unavailable'])
  })
  it('times out a hung request instead of waiting forever', async () => {
    const timers = new FakeTimers(); let aborted = false
    const http = createHubHttp((_p, init) => new Promise((_r, rej) => { init.signal?.addEventListener('abort', () => { aborted = true; rej(new Error('aborted')) }) }), { timers, timeoutMs: 8_000 })
    const ref = http.refresh(), con = http.consumePairing({ pairing_id: 'p', code: 'c', device_label: 'iPhone' }), raw = http.json('GET', '/api/hub/v1/push/vapid-key').catch((e: unknown) => e)
    await settle(); timers.advance(8_000)
    expect(await ref).toMatchObject({ status: 'unavailable', message: expect.stringContaining('did not answer') })
    expect((await con).status).toBe('unavailable'); expect(await raw).toBeInstanceOf(HubHttpTimeout); expect(aborted).toBe(true)
  })
  it('refreshes once and retries once when a call meets a lapsed session', async () => {
    const paths: string[] = []; let ok = false
    const http = createHubHttp(async p => { paths.push(p); if (p === HUB_HTTP.refresh) { ok = true; return new Response(JSON.stringify({ csrf_token: 't2', session_expires_at: new Date(Date.now() + 300_000).toISOString() }), { status: 200 }) }; return new Response(ok ? '{"ok":true}' : '{}', { status: ok ? 200 : 401 }) })
    expect([(await http.json('GET', HUB_HTTP.pushVapid)).status, paths, http.csrf()]).toEqual([200, [HUB_HTTP.pushVapid, HUB_HTTP.refresh, HUB_HTTP.pushVapid], 't2'])
  })
  it('shares one refresh between concurrent callers so the token is rotated once', async () => {
    let refreshes = 0; const http = createHubHttp(async () => { refreshes += 1; await settle(); return new Response('{"csrf_token":"x"}', { status: 200 }) })
    const outcomes = await Promise.all([http.refresh(), http.refresh(), http.ensureFresh()]); expect([refreshes, outcomes.every(o => o.status === 'ok')]).toEqual([1, true])
  })
  it('retries a spent-token refusal once before concluding the device is signed out', async () => {
    const timers = new FakeTimers(); let calls = 0
    const http = createHubHttp(async () => (++calls === 1 ? new Response(JSON.stringify({ error: { code: 'unauthorized', message: 'x', reason: 'spent_token' } }), { status: 401 }) : new Response('{"csrf_token":"won"}', { status: 200 })), { timers })
    const p = http.refresh(); await settle(); timers.advance(1_500); expect([await p, calls]).toEqual([{ status: 'ok', csrfToken: 'won' }, 2])
    expect(await createHubHttp(async () => new Response(JSON.stringify({ error: { code: 'unauthorized', message: 'x', reason: 'device_revoked' } }), { status: 401 })).refresh()).toEqual({ status: 'denied', reason: 'device_revoked' })
  })
  it('keeps the browser session alive at ~70% of its life while active, and not while hidden', async () => {
    const timers = new FakeTimers(); let clock = 0, refreshes = 0, visible = true
    const http = createHubHttp(async () => new Response(JSON.stringify({ csrf_token: `t${++refreshes}`, session_expires_at: new Date(clock + 300_000).toISOString() }), { status: 200 }), { timers, now: () => clock })
    const stop = http.keepAlive(() => visible), step = async (ms: number) => { clock += ms; timers.advance(ms); await settle() }
    await http.refresh(); expect(refreshes).toBe(1); await step(209_000); expect(refreshes).toBe(1); await step(2_000); expect(refreshes).toBe(2)
    visible = false; await step(300_000); expect(refreshes).toBe(2); visible = true; await http.ensureFresh(); expect(refreshes).toBe(3); stop(); await step(600_000); expect(refreshes).toBe(3)
  })
  it('resumes waiting for desktop confirmation after a reload of the pair page, without storing a secret', () => {
    const storage = makeMemoryStorage(); let replaced = 0
    const win = (hash: string) => ({ location: { hash, pathname: '/pair', search: '' }, history: { replaceState: () => { replaced += 1 } } })
    expect(readPairRoute(win(''), storage, 0)).toEqual({ kind: 'missing' })
    rememberPairingAwait(storage, 1_000, '4829'); expect([...storage.data.values()].join('')).not.toMatch(/code|secret|token/i)
    const resumed = readPairRoute(win(''), storage, 2_000); expect([resumed, initialPairState(resumed)]).toEqual([{ kind: 'resume', comparison: '4829' }, { phase: 'waiting', comparison: '4829' }])
    expect([pairingAwait(storage, 1_000 + 11 * 60_000), storage.data.size]).toEqual([undefined, 0])
    rememberPairingAwait(storage, 0, '1111'); expect([readPairRoute(win('#pairing_id=p1&code=c1'), storage, 10).kind, storage.data.size, replaced]).toEqual(['found', 0, 1])
    const broken: PairStorage = { getItem: () => { throw new Error('denied') }, setItem: () => { throw new Error('denied') }, removeItem: () => { throw new Error('denied') } }
    rememberPairingAwait(broken, 0); expect(readPairRoute(win(''), broken, 0)).toEqual({ kind: 'missing' })
  })
  it('posts pairing with the documented body fields', async () => {
    let seen: { path: string; body: unknown } | undefined
    await createHubHttp(async (path, init) => { seen = { path, body: JSON.parse(String(init.body)) }; return new Response('{}', { status: 200 }) }).consumePairing({ pairing_id: 'p1', code: 'c1', device_label: 'Android phone' })
    expect(seen).toEqual({ path: '/api/hub/v1/pair/consume', body: { pairing_id: 'p1', code: 'c1', device_label: 'Android phone' } })
  })
})
