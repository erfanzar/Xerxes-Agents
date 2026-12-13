// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHmac, timingSafeEqual } from 'node:crypto'

const MAX_BODY_BYTES = 64 * 1024, BODY_TIMEOUT_MS = 5_000, MAX_ACTIVE_REQUESTS = 32, REPLAY_WINDOW_SECONDS = 300, MAX_REPLAY_IDS = 4_096
const NAME_PATTERN = /^[a-zA-Z0-9_-]{1,64}$/, DELIVERY_PATTERN = /^[A-Za-z0-9_-]{1,128}$/
const UTF8_STRICT = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })

export interface WebhookMonitorSource {
  list(): readonly { readonly name: string }[]
  open(name: string, onEvent: (event: { readonly text: string; readonly identity: string }) => void, onError: (error: unknown) => void, signal?: AbortSignal): Promise<{ readonly name: string; readonly close: () => void }>
}
interface SourceConfig { readonly name: string; readonly secret: string }
interface Subscriber { readonly onEvent: (event: { readonly text: string; readonly identity: string }) => void; readonly onError: (error: unknown) => void; readonly cleanup: () => void }
class BodyLimitError extends Error {}
class BodyTimeoutError extends Error {}
class BodyCancelledError extends Error {}

export class WebhookMonitorHub implements WebhookMonitorSource {
  private readonly sourceConfigs: readonly SourceConfig[]
  private readonly sourceByName = new Map<string, SourceConfig>()
  private readonly subscribers = new Map<string, Set<Subscriber>>()
  private readonly replay = new Map<string, Map<string, number>>()
  private readonly host: string; private readonly port: number
  private server: Bun.Server<unknown> | undefined; private activeRequests = 0; private stopping = false
  private readonly pendingRequests = new Set<AbortController>()

  constructor(options: { sources: readonly { name: string; secret: string }[]; host?: string; port?: number }) {
    if (options.sources.length < 1 || options.sources.length > 64) throw new Error('Webhook monitor sources must contain between 1 and 64 sources')
    const configs: SourceConfig[] = []
    for (const s of options.sources) {
      if (!NAME_PATTERN.test(s.name)) throw new Error(`Invalid webhook monitor name: ${s.name}`)
      if (this.sourceByName.has(s.name)) throw new Error(`Duplicate webhook monitor name: ${s.name}`)
      if (Buffer.byteLength(s.secret, 'utf8') < 32) throw new Error(`Webhook monitor secret is too short: ${s.name}`)
      const c = Object.freeze({ name: s.name, secret: s.secret })
      configs.push(c); this.sourceByName.set(c.name, c); this.subscribers.set(c.name, new Set()); this.replay.set(c.name, new Map())
    }
    this.sourceConfigs = Object.freeze(configs); this.host = options.host ?? '127.0.0.1'; this.port = options.port ?? 0
    if (!Number.isInteger(this.port) || this.port < 0 || this.port > 65_535) throw new Error('Webhook monitor port must be an integer from 0 to 65535')
  }

  list(): readonly { readonly name: string }[] { return this.sourceConfigs.map(s => Object.freeze({ name: s.name })) }
  get url(): URL | undefined { return this.server?.url }
  start(): void { if (!this.server) { this.stopping = false; this.server = Bun.serve<unknown>({ hostname: this.host, port: this.port, maxRequestBodySize: MAX_BODY_BYTES, fetch: req => this.handle(req) }) } }

  async stop(): Promise<void> {
    if (this.stopping) return
    this.stopping = true
    for (const c of this.pendingRequests) c.abort(new Error('Webhook monitor hub stopped'))
    this.pendingRequests.clear()
    for (const [name, watchers] of this.subscribers) {
      const snap = [...watchers]; watchers.clear(); this.subscribers.set(name, new Set())
      for (const w of snap) { w.cleanup(); safeError(w.onError, new Error(`Webhook monitor source closed: ${name}`)) }
    }
    const server = this.server; this.server = undefined
    if (server) await server.stop(true)
  }

  async open(name: string, onEvent: Subscriber['onEvent'], onError: Subscriber['onError'], signal?: AbortSignal): Promise<{ readonly name: string; readonly close: () => void }> {
    if (signal?.aborted) throw signal.reason ?? new Error('Webhook monitor was aborted before opening')
    if (this.stopping) throw new Error('Webhook monitor hub is stopped')
    const source = this.sourceByName.get(name), watchers = this.subscribers.get(name)
    if (!source || !watchers) throw new Error(`Unknown webhook monitor source: ${name}`)
    let closed = false
    const close = (): void => { if (!closed) { closed = true; watchers.delete(watcher); signal?.removeEventListener('abort', close) } }
    const watcher: Subscriber = { onEvent, onError, cleanup: () => signal?.removeEventListener('abort', close) }
    watchers.add(watcher); signal?.addEventListener('abort', close, { once: true })
    if (signal?.aborted) close()
    return Object.freeze({ name: source.name, close })
  }

  async handle(request: Request): Promise<Response> {
    if (request.signal.aborted) return json({ error: 'request cancelled' }, 400)
    if (request.method !== 'POST') return json({ error: 'method not allowed' }, 405)
    const route = parseRoute(request.url)
    if (route === undefined) return json({ error: 'malformed monitor path' }, 400)
    const source = this.sourceByName.get(route)
    if (!source) return json({ error: 'unknown monitor' }, 404)
    const watchers = this.subscribers.get(route)
    if (!watchers || !watchers.size) return json({ error: 'monitor has no active watcher' }, 410)
    if (this.stopping) return json({ error: 'monitor hub is stopped' }, 503)
    if (this.activeRequests >= MAX_ACTIVE_REQUESTS) return json({ error: 'too many active requests' }, 429)
    const enc = request.headers.get('content-encoding'), len = request.headers.get('content-length')
    if (enc && enc.trim().toLowerCase() !== 'identity') return json({ error: 'content compression is not supported' }, 400)
    if (len !== null && (!/^\d+$/.test(len) || !Number.isSafeInteger(Number(len)))) return json({ error: 'invalid content length' }, 400)
    if (len !== null && Number(len) > MAX_BODY_BYTES) return json({ error: 'request body too large' }, 413)

    this.activeRequests++
    const controller = new AbortController(); this.pendingRequests.add(controller)
    try {
      const tsHeader = request.headers.get('x-xerxes-timestamp'), deliveryId = request.headers.get('x-xerxes-delivery-id'), sig = request.headers.get('x-xerxes-signature')
      if (!tsHeader || !deliveryId || !sig) return json({ error: 'authentication headers required' }, 401)
      if (!/^[-]?\d+$/.test(tsHeader) || !Number.isSafeInteger(Number(tsHeader))) return json({ error: 'invalid timestamp' }, 400)
      const ts = Number(tsHeader)
      if (Math.abs(Math.floor(Date.now() / 1_000) - ts) > REPLAY_WINDOW_SECONDS) return json({ error: 'stale timestamp' }, 401)
      if (!DELIVERY_PATTERN.test(deliveryId)) return json({ error: 'invalid delivery id' }, 400)
      if (!/^sha256=[0-9a-f]{64}$/i.test(sig)) return json({ error: 'malformed signature' }, 400)
      const body = await readBody(request, controller.signal)
      const expected = createHmac('sha256', source.secret).update(`${tsHeader}.${deliveryId}.`).update(body).digest(), supplied = Buffer.from(sig.slice(7), 'hex')
      if (supplied.byteLength !== expected.byteLength || !timingSafeEqual(supplied, expected)) return json({ error: 'invalid signature' }, 401)
      const cache = this.replay.get(route)
      if (!cache) return json({ error: 'unknown monitor' }, 404)
      const now = Math.floor(Date.now() / 1_000)
      if (Math.abs(now - ts) > REPLAY_WINDOW_SECONDS) return json({ error: 'stale timestamp' }, 401)
      let text: string; try { text = UTF8_STRICT.decode(body) } catch { return json({ error: 'body is not valid UTF-8' }, 400) }
      if (this.stopping) return json({ error: 'monitor hub stopped' }, 503)
      if (this.subscribers.get(route) !== watchers || !watchers.size) return json({ error: 'monitor has no active watcher' }, 410)
      for (const [id, seenAt] of cache) if (Math.abs(now - seenAt) > REPLAY_WINDOW_SECONDS) cache.delete(id)
      if (cache.has(deliveryId)) return json({ accepted: true, duplicate: true }, 200)
      if (cache.size >= MAX_REPLAY_IDS) return json({ error: 'replay cache at capacity' }, 429)
      cache.set(deliveryId, ts)
      const event = { text, identity: deliveryId }
      for (const w of [...watchers]) {
        if (this.stopping || this.subscribers.get(route) !== watchers) break
        if (watchers.has(w)) try { w.onEvent(event) } catch (err) { safeError(w.onError, err) }
      }
      return json({ accepted: true, duplicate: false }, 202)
    } catch (error) {
      if (controller.signal.aborted || this.stopping) return json({ error: 'monitor hub stopped' }, 503)
      if (error instanceof BodyLimitError) return json({ error: error.message }, 413)
      if (error instanceof BodyTimeoutError) return json({ error: error.message }, 408)
      return json({ error: 'malformed request' }, 400)
    } finally { this.pendingRequests.delete(controller); this.activeRequests-- }
  }
}

async function readBody(request: Request, signal: AbortSignal): Promise<Uint8Array> {
  if (!request.body) return new Uint8Array()
  const reader = request.body.getReader(), buf = new Uint8Array(MAX_BODY_BYTES), startedAt = Date.now()
  let size = 0, reads = 0, cancelled: 'timeout' | 'abort' | undefined, resolveCancel!: (k: 'timeout' | 'abort') => void
  const cancellation = new Promise<'timeout' | 'abort'>(r => { resolveCancel = r })
  const cancel = (k: 'timeout' | 'abort'): void => { if (cancelled === undefined) { cancelled = k; resolveCancel(k); void reader.cancel().catch(() => undefined) } }
  const onAbort = (): void => cancel('abort'), onTimeout = (): void => cancel('timeout')
  signal.addEventListener('abort', onAbort, { once: true }); request.signal.addEventListener('abort', onAbort, { once: true })
  if (signal.aborted || request.signal.aborted) onAbort()
  const timer = setTimeout(onTimeout, BODY_TIMEOUT_MS); timer.unref?.()
  try {
    for (;;) {
      if (++reads > 65_537 || Date.now() - startedAt >= BODY_TIMEOUT_MS) { cancel('timeout'); throw new BodyTimeoutError('request body read timed out') }
      const raced = await Promise.race([reader.read().then(result => ({ ok: true as const, result }), error => ({ ok: false as const, error })), cancellation])
      if (cancelled !== undefined || typeof raced === 'string') throw (cancelled ?? raced) === 'timeout' ? new BodyTimeoutError('request body read timed out') : new BodyCancelledError('request body read cancelled')
      if (!raced.ok) throw raced.error
      if (raced.result.done) break
      const chunk = raced.result.value
      if ((size += chunk.byteLength) > MAX_BODY_BYTES) { cancel('abort'); throw new BodyLimitError('request body too large') }
      if (chunk.byteLength > 0) buf.set(chunk, size - chunk.byteLength)
    }
  } finally { clearTimeout(timer); signal.removeEventListener('abort', onAbort); request.signal.removeEventListener('abort', onAbort); try { reader.releaseLock() } catch {} }
  return buf.slice(0, size)
}

function parseRoute(value: string): string | undefined {
  try { const p = new URL(value).pathname.split('/'); return p.length === 3 && p[1] === 'monitors' && p[2] ? decodeURIComponent(p[2]) : undefined } catch { return undefined }
}
const json = (v: unknown, status: number): Response => Response.json(v, { status })
const safeError = (cb: (e: unknown) => void, e: unknown): void => { try { cb(e) } catch {} }
