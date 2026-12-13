// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isPlainObject, rec, str } from '../client/wireSchema.js'

export const HUB_HTTP = Object.freeze({
  refresh: '/api/hub/v1/session/refresh', pairConsume: '/api/hub/v1/pair/consume',
  pushVapid: '/api/hub/v1/push/vapid-key', pushSubscribe: '/api/hub/v1/push/subscribe',
})

export type FetchLike = (input: string, init: RequestInit) => Promise<Response>
export interface HttpResult { readonly status: number; readonly body: Readonly<Record<string, unknown>> }
export type RefreshOutcome =
  | { readonly status: 'ok'; readonly csrfToken?: string }
  | { readonly status: 'pending' }
  | { readonly status: 'denied'; readonly reason?: string }
  | { readonly status: 'unavailable'; readonly message: string }
export type ConsumeOutcome =
  | { readonly status: 'accepted'; readonly active: boolean; readonly comparisonCode?: string }
  | { readonly status: 'rejected'; readonly message: string }
  | { readonly status: 'unavailable'; readonly message: string }
export interface PairingBody { readonly pairing_id: string; readonly code: string; readonly device_label: string }
export interface HubHttp {
  csrf(): string | undefined; refresh(): Promise<RefreshOutcome>; consumePairing(body: PairingBody): Promise<ConsumeOutcome>
  json(method: 'GET' | 'POST' | 'DELETE', path: string, body?: Readonly<Record<string, unknown>>): Promise<HttpResult>
  ensureFresh(marginMs?: number): Promise<RefreshOutcome>; sessionExpiresAt(): number | undefined; keepAlive(active: () => boolean): () => void
}
export interface HubHttpTimers { setTimeout(callback: () => void, ms: number): unknown; clearTimeout(handle: unknown): void }
export interface HubHttpOptions { readonly timeoutMs?: number; readonly now?: () => number; readonly timers?: HubHttpTimers }

export class HubHttpTimeout extends Error {
  constructor() { super('The Hub did not answer. Check the connection and try again.'); this.name = 'HubHttpTimeout' }
}

const DEFAULT_TIMEOUT_MS = 8_000, DEFAULT_SESSION_MS = 5 * 60_000, KEEPALIVE_FRACTION = 0.7, KEEPALIVE_RETRY_MS = 30_000, RACE_RETRY_MS = 1_500
const RACE_REFUSALS: ReadonlySet<string> = new Set(['spent_token', 'race'])
const defaultTimers: HubHttpTimers = { setTimeout: (cb, ms) => globalThis.setTimeout(cb, ms), clearTimeout: h => globalThis.clearTimeout(h as ReturnType<typeof setTimeout>) }

async function readBody(response: Response): Promise<Readonly<Record<string, unknown>>> {
  const text = await response.text()
  if (!text) return {}
  try { const v: unknown = JSON.parse(text); return isPlainObject(v) ? v : {} } catch { return {} }
}

const messageOf = (body: Readonly<Record<string, unknown>>, fallback: string): string => str(rec(body.error).message) ?? str(body.message) ?? fallback
const staleCsrf = (result: HttpResult): boolean => result.status === 403 && /csrf/i.test(messageOf(result.body, ''))
const sessionLifetime = (value: unknown, now: number): number => {
  const rem = (typeof value === 'string' ? Date.parse(value) : Number.NaN) - now
  return Number.isFinite(rem) && rem > 0 ? Math.min(rem, DEFAULT_SESSION_MS) : DEFAULT_SESSION_MS
}

export function createHubHttp(fetchFn: FetchLike, options: HubHttpOptions = {}): HubHttp {
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS, now = options.now ?? (() => Date.now()), timers = options.timers ?? defaultTimers
  let csrfToken: string | undefined, expiresAt: number | undefined, lifetimeMs = DEFAULT_SESSION_MS, inflight: Promise<RefreshOutcome> | undefined
  const sessionListeners = new Set<() => void>()

  async function send(method: 'GET' | 'POST' | 'DELETE', path: string, body?: Readonly<Record<string, unknown>>): Promise<HttpResult> {
    const headers: Record<string, string> = { accept: 'application/json' }
    if (body !== undefined) headers['content-type'] = 'application/json'
    if (method !== 'GET' && csrfToken !== undefined) headers['x-xerxes-csrf'] = csrfToken
    const controller = new AbortController()
    let timer: unknown
    const deadline = new Promise<never>((_r, reject) => { timer = timers.setTimeout(() => { reject(new HubHttpTimeout()); controller.abort() }, timeoutMs) })
    const attempt = (async (): Promise<HttpResult> => {
      const response = await fetchFn(path, {
        method, headers, credentials: 'same-origin', cache: 'no-store', referrerPolicy: 'no-referrer',
        signal: controller.signal, ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      })
      return { status: response.status, body: await readBody(response) }
    })()
    attempt.catch(() => undefined)
    try { return await Promise.race([attempt, deadline]) } finally { timers.clearTimeout(timer) }
  }

  async function json(method: 'GET' | 'POST' | 'DELETE', path: string, body?: Readonly<Record<string, unknown>>): Promise<HttpResult> {
    const first = await send(method, path, body)
    if (path === HUB_HTTP.refresh || path === HUB_HTTP.pairConsume || (first.status !== 401 && !staleCsrf(first))) return first
    return (await refresh()).status === 'ok' ? send(method, path, body) : first
  }

  async function refreshOnce(retryRace = true): Promise<RefreshOutcome> {
    let result: HttpResult
    try { result = await send('POST', HUB_HTTP.refresh, {}) }
    catch (error) { return { status: 'unavailable', message: error instanceof Error ? error.message : 'Network error' } }
    if (result.status === 401) {
      const err = rec(result.body.error), reason = typeof err.reason === 'string' ? err.reason : undefined
      if (retryRace && reason !== undefined && RACE_REFUSALS.has(reason)) {
        await new Promise<void>(resolve => { timers.setTimeout(resolve, RACE_RETRY_MS) })
        return refreshOnce(false)
      }
      csrfToken = expiresAt = undefined
      return reason === undefined ? { status: 'denied' } : { status: 'denied', reason }
    }
    if (result.status === 403) return { status: 'unavailable', message: messageOf(result.body, 'The Hub refused this request (403). Retrying.') }
    if (result.status === 202) return { status: 'pending' }
    if (result.status >= 200 && result.status < 300) {
      const token = str(result.body.csrf_token), at = now()
      if (token !== undefined) csrfToken = token
      lifetimeMs = sessionLifetime(result.body.session_expires_at, at); expiresAt = at + lifetimeMs
      for (const listener of [...sessionListeners]) listener()
      return token === undefined ? { status: 'ok' } : { status: 'ok', csrfToken: token }
    }
    return { status: 'unavailable', message: messageOf(result.body, `The Hub answered ${result.status}.`) }
  }

  const refresh = (): Promise<RefreshOutcome> => (inflight ??= refreshOnce().finally(() => { inflight = undefined }))

  return {
    csrf: () => csrfToken, json, refresh, sessionExpiresAt: () => expiresAt,
    async ensureFresh(marginMs = 60_000) {
      if (expiresAt !== undefined && expiresAt - now() > marginMs) {
        for (const listener of [...sessionListeners]) listener()
        return csrfToken === undefined ? { status: 'ok' } : { status: 'ok', csrfToken }
      }
      return refresh()
    },
    keepAlive(active) {
      let timer: unknown, stopped = false
      const arm = (ms: number): void => {
        if (timer !== undefined) timers.clearTimeout(timer)
        timer = timers.setTimeout(() => { timer = undefined; void tick() }, Math.max(1_000, ms))
      }
      const armFromSession = (): void => { if (!stopped && expiresAt !== undefined) arm(expiresAt - now() - lifetimeMs * (1 - KEEPALIVE_FRACTION)) }
      const tick = async (): Promise<void> => {
        if (stopped || !active()) return
        const outcome = await refresh()
        if (!stopped && (outcome.status === 'unavailable' || outcome.status === 'pending')) arm(KEEPALIVE_RETRY_MS)
      }
      sessionListeners.add(armFromSession); armFromSession()
      return () => { stopped = true; sessionListeners.delete(armFromSession); if (timer !== undefined) timers.clearTimeout(timer); timer = undefined }
    },
    async consumePairing(body) {
      let result: HttpResult
      try { result = await json('POST', HUB_HTTP.pairConsume, { ...body }) }
      catch (error) { return { status: 'unavailable', message: error instanceof Error ? error.message : 'Network error' } }
      if (result.status >= 200 && result.status < 300) {
        const code = str(result.body.comparison_code), active = result.body.status === 'active'
        return code === undefined ? { status: 'accepted', active } : { status: 'accepted', active, comparisonCode: code }
      }
      if (result.status >= 400 && result.status < 500 && result.status !== 429)
        return { status: 'rejected', message: messageOf(result.body, 'The pairing code was not accepted. Create a new one on the desktop and scan it again.') }
      return { status: 'unavailable', message: messageOf(result.body, `The Hub answered ${result.status}. Try again in a moment.`) }
    },
  }
}
