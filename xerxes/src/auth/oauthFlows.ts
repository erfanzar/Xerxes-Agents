// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { timingSafeEqual } from 'node:crypto'
import { chmod, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { asRecord, finiteNumber } from '../core/parse.js'
import { xerxesHome as defaultXerxesHome } from '../daemon/paths.js'

export type OAuthFetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
export interface OAuthFlowCredential { access: string; refresh: string; expires: number; scope?: string }
export type DeviceCodePollResult<T> =
  | { status: 'pending' } | { status: 'slow_down'; intervalSeconds?: number }
  | { status: 'failed'; message: string } | { status: 'complete'; value: T }
export interface DeviceCodePollOptions<T> {
  readonly intervalSeconds?: number; readonly expiresInSeconds?: number; readonly waitBeforeFirstPoll?: boolean
  readonly poll: () => Promise<DeviceCodePollResult<T>>; readonly signal?: AbortSignal
  readonly sleep?: (ms: number) => Promise<void>; readonly now?: () => number
}
export interface OAuthSessionBaseOptions {
  readonly environment?: Readonly<Record<string, string | undefined>>; readonly fetchImplementation?: OAuthFetch
  readonly xerxesHome?: string; readonly now?: () => number; readonly sleep?: (ms: number) => Promise<void>
}

const CANCEL_MESSAGE = 'Login cancelled', TIMEOUT_MESSAGE = 'Device flow timed out'
const SLOW_DOWN_TIMEOUT_MESSAGE =
  'Device flow timed out after one or more slow_down responses. This is often caused by clock drift in WSL or VM environments. Please sync or restart the VM clock and try again.'
const MIN_POLL_MS = 1_000, DEFAULT_POLL_SECONDS = 5, SLOW_DOWN_INC_MS = 5_000

export const defaultNowSeconds = (): number => Date.now() / 1_000
export const defaultSleep = (ms: number): Promise<void> =>
  new Promise(resolve => { const t = setTimeout(resolve, ms); t.unref?.() })
export const base64Url = (bytes: Uint8Array): string =>
  Buffer.from(bytes).toString('base64').replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/, '')

export async function generatePkceS256(): Promise<{ verifier: string; challenge: string }> {
  const bytes = new Uint8Array(32); crypto.getRandomValues(bytes)
  const verifier = base64Url(bytes)
  return { verifier, challenge: base64Url(new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(verifier)))) }
}

export function constantTimeEquals(left: string, right: string): boolean {
  const a = Buffer.from(left, 'utf8'), b = Buffer.from(right, 'utf8')
  return a.byteLength === b.byteLength && timingSafeEqual(a, b)
}

export function requestDeadline(timeoutMs: number, label: string, signal?: AbortSignal): { readonly dispose: () => void; readonly signal: AbortSignal } {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(new Error(`${label} timed out after ${timeoutMs}ms`)), timeoutMs)
  timer.unref?.()
  const onAbort = () => controller.abort(signal?.reason)
  const dispose = () => { clearTimeout(timer); signal?.removeEventListener('abort', onAbort) }
  if (signal) { if (signal.aborted) controller.abort(signal.reason); else signal.addEventListener('abort', onAbort, { once: true }) }
  return { dispose, signal: controller.signal }
}

export async function abortableSleep(ms: number, signal?: AbortSignal, sleep?: (ms: number) => Promise<void>, cancelMessage = CANCEL_MESSAGE): Promise<void> {
  if (signal?.aborted) throw new Error(cancelMessage)
  if (!signal) { await (sleep ?? defaultSleep)(ms); return }
  let timer: ReturnType<typeof setTimeout> | undefined, onAbort: (() => void) | undefined
  try {
    await new Promise<void>((resolve, reject) => {
      onAbort = () => reject(new Error(cancelMessage))
      signal.addEventListener('abort', onAbort, { once: true })
      if (sleep) void Promise.resolve().then(() => sleep(ms)).then(resolve, reject)
      else { timer = setTimeout(resolve, ms); timer.unref?.() }
    })
  } finally { if (timer !== undefined) clearTimeout(timer); if (onAbort) signal.removeEventListener('abort', onAbort) }
}

export async function pollDeviceCodeFlow<T>(options: DeviceCodePollOptions<T>): Promise<T> {
  const now = options.now ?? defaultNowSeconds, sleep = options.sleep ?? defaultSleep
  const deadline = options.expiresInSeconds !== undefined ? now() + options.expiresInSeconds : Number.POSITIVE_INFINITY
  let intervalMs = Math.max(MIN_POLL_MS, Math.floor((options.intervalSeconds ?? DEFAULT_POLL_SECONDS) * 1_000)), slowDowns = 0
  if (options.waitBeforeFirstPoll && deadline - now() > 0) await abortableSleep(Math.min(intervalMs, (deadline - now()) * 1_000), options.signal, sleep)
  while (now() < deadline) {
    if (options.signal?.aborted) throw new Error(CANCEL_MESSAGE)
    const r = await options.poll()
    if (r.status === 'complete') return r.value
    if (r.status === 'failed') throw new Error(r.message)
    if (r.status === 'slow_down') {
      slowDowns += 1
      intervalMs = r.intervalSeconds !== undefined && Number.isFinite(r.intervalSeconds) && r.intervalSeconds > 0
        ? Math.max(MIN_POLL_MS, Math.floor(r.intervalSeconds * 1_000))
        : Math.max(MIN_POLL_MS, intervalMs + SLOW_DOWN_INC_MS)
    }
    const remainingMs = (deadline - now()) * 1_000
    if (remainingMs <= 0) break
    await abortableSleep(Math.min(intervalMs, remainingMs), options.signal, sleep)
  }
  throw new Error(slowDowns > 0 ? SLOW_DOWN_TIMEOUT_MESSAGE : TIMEOUT_MESSAGE)
}

export async function readJsonObject(response: Response): Promise<Record<string, unknown> | undefined> { try { return asRecord(await response.json()) } catch { return undefined } }
export const stringField = (rec: Record<string, unknown> | undefined, k: string): string | undefined => { const v = rec?.[k]; return typeof v === 'string' && v ? v : undefined }
export const positiveNumberField = (rec: Record<string, unknown> | undefined, k: string): number | undefined => { const v = finiteNumber(rec?.[k]); return v !== undefined && v > 0 ? v : undefined }
export const envFirst = (env: Readonly<Record<string, string | undefined>>, keys: readonly string[]): string | undefined => {
  for (const k of keys) { const v = env[k]?.trim(); if (v) return v }
  return undefined
}

export async function postFormRequest(
  url: string | URL, fields: Record<string, string>,
  options: { readonly fetchImplementation?: OAuthFetch; readonly signal?: AbortSignal; readonly timeoutMs?: number; readonly timeoutLabel?: string; readonly abortMessage?: string } = {},
): Promise<Response> {
  const deadline = options.timeoutMs !== undefined ? requestDeadline(options.timeoutMs, options.timeoutLabel ?? 'OAuth request', options.signal) : undefined
  try {
    return await (options.fetchImplementation ?? fetch)(url, {
      method: 'POST', headers: { Accept: 'application/json', 'Content-Type': 'application/x-www-form-urlencoded' },
      body: new URLSearchParams(fields).toString(),
      ...(deadline ? { signal: deadline.signal } : options.signal ? { signal: options.signal } : {}),
    })
  } catch (error) { if (options.signal?.aborted && options.abortMessage) throw new Error(options.abortMessage); throw error }
  finally { deadline?.dispose() }
}

type BrowserReturn = { kind: 'invalid'; status: 400 | 404 } | { kind: 'denied' | 'failed' } | { kind: 'code'; code: string }

// Only an unambiguous return for this login can claim the listener. OpenRouter uses a
// fresh random callback path instead of a state parameter. Never propagate error text.
export function parseBrowserReturn(request: Request, path: string, expectedState: string | null): BrowserReturn {
  const { pathname, searchParams: params } = new URL(request.url)
  if (pathname !== path) return { kind: 'invalid', status: 404 }
  const invalid = { kind: 'invalid', status: 400 } as const
  if (request.method !== 'GET') return invalid
  if (expectedState !== null && (params.getAll('state').length !== 1 || !constantTimeEquals(params.get('state') ?? '', expectedState))) return invalid
  const codes = params.getAll('code'), errors = params.getAll('error')
  if (errors.length) {
    if (codes.length || errors.length !== 1 || !errors[0]) return invalid
    return { kind: errors[0] === 'access_denied' ? 'denied' : 'failed' }
  }
  return codes.length === 1 && codes[0] ? { kind: 'code', code: codes[0] } : invalid
}

export interface LoopbackCallbackOptions<T> {
  readonly hostname?: string
  readonly port: number
  readonly timeoutMs: number
  readonly signal?: AbortSignal
  readonly forceStop?: boolean
  readonly onTimeout: () => Error
  readonly onAbort: () => Error
  readonly onBound?: (port: number) => void
  readonly fetch: (request: Request, finish: (value: T | undefined, error?: Error) => void, signInPage: typeof import('./signInPage.js').signInPage) => Response | Promise<Response>
}

/** Loopback-only `Bun.serve` lifecycle with timeout, abort handling, and single-settlement cleanup. */
export function runLoopbackCallback<T>(options: LoopbackCallbackOptions<T>): {
  readonly port: number
  readonly result: Promise<T>
  readonly finish: (value: T | undefined, error?: Error) => void
  readonly close: () => void
} {
  let resolveRes!: (value: T) => void, rejectRes!: (error: Error) => void, settled = false
  const result = new Promise<T>((res, rej) => { resolveRes = res; rejectRes = rej })
  let timer: ReturnType<typeof setTimeout> | undefined
  const onAbort = () => finish(undefined, options.onAbort())
  const close = () => {
    if (timer !== undefined) clearTimeout(timer)
    options.signal?.removeEventListener('abort', onAbort)
    void server.stop(options.forceStop ?? true)
  }
  const finish = (value: T | undefined, error?: Error) => {
    if (settled) return
    settled = true; close()
    if (error) rejectRes(error); else resolveRes(value as T)
  }
  const server = Bun.serve({
    hostname: options.hostname ?? '127.0.0.1',
    port: options.port,
    development: false,
    async fetch(req) {
      // The daemon synchronously loads providers even when nobody is signing in. Bun's
      // logo macro must stay out of that require() graph; load it only on a browser return.
      const { signInPage } = await import('./signInPage.js')
      const page = await options.fetch(req, finish, signInPage)
      // A retry listens on the same fixed port. On Bun 1.3.12 a kept-alive connection would still reach this listener.
      page.headers.set('Connection', 'close')
      return page
    },
  })
  const port = Number(server.url.port) || options.port
  timer = setTimeout(() => finish(undefined, options.onTimeout()), options.timeoutMs)
  timer.unref?.()
  options.signal?.addEventListener('abort', onAbort, { once: true })
  if (options.signal?.aborted) onAbort()
  else options.onBound?.(port)
  return { port, result, finish, close }
}

export function awaitWithAbort<T>(flight: Promise<T>, signal?: AbortSignal, fallbackReason?: () => Error): Promise<T> {
  if (!signal) return flight
  const reason = () => signal.reason ?? fallbackReason?.()
  if (signal.aborted) return Promise.reject(reason())
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(reason())
    signal.addEventListener('abort', onAbort, { once: true })
    flight.then(v => { signal.removeEventListener('abort', onAbort); resolve(v) }, (e: unknown) => { signal.removeEventListener('abort', onAbort); reject(e) })
  })
}

export function sharedFlightByKey<T>(
  flights: Map<string, Promise<T>>, key: string, resolve: () => Promise<T>, signal?: AbortSignal, fallbackReason?: () => Error,
): Promise<T> {
  if (signal?.aborted) return Promise.reject(signal.reason ?? fallbackReason?.())
  let flight = flights.get(key)
  if (!flight) {
    const created = resolve(); flights.set(key, created)
    void created.catch(() => undefined).finally(() => { if (flights.get(key) === created) flights.delete(key) })
    flight = created
  }
  return awaitWithAbort(flight, signal, fallbackReason)
}

const credentialFlightsByPath = new Map<string, Promise<OAuthFlowCredential>>()
export const sharedCredentialFlight = (path: string, resolve: () => Promise<OAuthFlowCredential>, signal?: AbortSignal): Promise<OAuthFlowCredential> =>
  sharedFlightByKey(credentialFlightsByPath, path, resolve, signal)

export function parseFlowCredential(record: Record<string, unknown>, requireRefresh = true): OAuthFlowCredential | undefined {
  const access = stringField(record, 'access'), refresh = stringField(record, 'refresh')
  const expires = typeof record.expires === 'number' ? record.expires : undefined
  if (!access || (requireRefresh && !refresh) || expires === undefined) return undefined
  const scope = stringField(record, 'scope')
  return { access, refresh: refresh ?? '', expires, ...(scope ? { scope } : {}) }
}

export async function readOAuthCredentialFile<T = OAuthFlowCredential>(
  path: string,
  parse: (record: Record<string, unknown>) => T | undefined = parseFlowCredential as (record: Record<string, unknown>) => T | undefined,
): Promise<T | undefined> {
  try { const r = asRecord(JSON.parse(await readFile(path, 'utf8'))); return r ? parse(r) : undefined } catch { return undefined }
}

export async function writeOAuthCredentialFile(path: string, credential: unknown): Promise<void> {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 })
  const temp = `${path}.${process.pid}.${crypto.randomUUID()}.tmp`
  try {
    await writeFile(temp, `${JSON.stringify(credential, null, 2)}\n`, { encoding: 'utf8', mode: 0o600, flag: 'wx' })
    await chmod(temp, 0o600); await rename(temp, path)
  } catch (error) { await rm(temp, { force: true }).catch(() => undefined); throw error }
}

export async function removeOAuthCredentialFile(path: string): Promise<boolean> {
  try { await rm(path); return true }
  catch (error) { if ((error as NodeJS.ErrnoException).code === 'ENOENT') return false; throw error }
}

export abstract class OAuthFileSession<T extends { readonly expires: number }> {
  protected readonly environment: Readonly<Record<string, string | undefined>>
  protected readonly fetchImplementation: OAuthFetch | undefined
  protected readonly home: string
  protected readonly now: () => number
  protected readonly sleep: (ms: number) => Promise<void>

  protected constructor(private readonly fileName: string, options: OAuthSessionBaseOptions = {}) {
    this.environment = options.environment ?? process.env
    this.fetchImplementation = options.fetchImplementation
    this.home = options.xerxesHome ?? defaultXerxesHome(this.environment)
    this.now = options.now ?? defaultNowSeconds
    this.sleep = options.sleep ?? defaultSleep
  }

  storedPath(): string { return join(this.home, 'auth', this.fileName) }
  async stored(): Promise<T | undefined> { return readOAuthCredentialFile(this.storedPath(), r => this.parseStored(r)) }
  async logout(): Promise<boolean> { return removeOAuthCredentialFile(this.storedPath()) }
  protected async persist(credential: T): Promise<void> { await writeOAuthCredentialFile(this.storedPath(), credential) }
  protected isExpired(expires: number, skewSeconds: number): boolean { return expires - skewSeconds <= this.now() }
  protected fetchOpt(): { readonly fetchImplementation?: OAuthFetch } { return this.fetchImplementation ? { fetchImplementation: this.fetchImplementation } : {} }
  protected abstract parseStored(record: Record<string, unknown>): T | undefined
}
