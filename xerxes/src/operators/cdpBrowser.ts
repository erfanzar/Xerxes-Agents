// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { constants } from 'node:fs'
import { lstat, mkdir, open } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

import { ClientError, ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import type { BrowserAdapter, BrowserClickRequest, BrowserConnectionStatus, BrowserFindResult, BrowserOpenRequest, BrowserPageObservation, BrowserScreenshotResult } from './browser.js'

const CDP_COMMAND_TIMEOUT = 15_000
const CDP_CONNECT_TIMEOUT = 10_000
const DEFAULT_SCREENSHOT_DIRECTORY = join(tmpdir(), 'xerxes-browser')
const MAX_INSPECTION_LINKS = 200
const MAX_SCREENSHOT_BASE64_CHARS = 50 * 1024 * 1024
const MAX_FIND_PATTERN_CHARS = 256
const MAX_FIND_SUBJECT_CHARS = 1_000_000
const MAX_FIND_ITERATIONS = 10_000
const DECODER = new TextDecoder()

interface CdpPage { readonly refId: string; readonly sessionId: string; readonly targetId: string }
interface CdpResponseError { readonly code?: unknown; readonly data?: unknown; readonly message?: unknown }
interface PendingCommand { readonly reject: (reason?: unknown) => void; readonly resolve: (value: unknown) => void; readonly timer: ReturnType<typeof setTimeout> }

export interface CdpEvent { readonly method: string; readonly params: Readonly<Record<string, unknown>>; readonly sessionId?: string }
export interface CdpConnectionOptions { readonly signal?: AbortSignal; readonly maxMessageBytes?: number; readonly onEvent?: (event: CdpEvent) => void }

export interface CdpConnection {
  close(): void | Promise<void>
  command(method: string, params?: Readonly<Record<string, unknown>>, sessionId?: string): Promise<unknown>
}

export interface CdpConnectionFactory { connect(endpoint: string, options?: CdpConnectionOptions): Promise<CdpConnection> }
export type CdpFetch = (url: string, init?: RequestInit) => Promise<Response>

export interface CdpBrowserAdapterOptions {
  readonly allowedWebSocketHosts?: readonly string[]
  readonly connectionFactory?: CdpConnectionFactory
  readonly fetchImplementation?: CdpFetch
  readonly screenshotDirectory?: string
  readonly sleep?: (milliseconds: number) => Promise<void>
}

export class CdpBrowserAdapter implements BrowserAdapter {
  readonly #connection: CdpConnection
  readonly #displayEndpoint: string
  readonly #pages = new Map<string, CdpPage>()
  readonly #screenshotDirectory: string
  readonly #sleep: (milliseconds: number) => Promise<void>
  #closed = false

  private constructor(connection: CdpConnection, displayEndpoint: string, options: CdpBrowserAdapterOptions) {
    this.#connection = connection
    this.#displayEndpoint = displayEndpoint
    this.#screenshotDirectory = resolve(options.screenshotDirectory ?? DEFAULT_SCREENSHOT_DIRECTORY)
    this.#sleep = options.sleep ?? (ms => Bun.sleep(ms))
  }

  static async connect(endpoint: string, options: CdpBrowserAdapterOptions = {}): Promise<CdpBrowserAdapter> {
    const requested = cdpEndpointUrl(endpoint)
    const wsEndpoint = await resolveCdpWebSocketUrl(requested, options.fetchImplementation ?? defaultFetch, { allowedHosts: options.allowedWebSocketHosts ?? [] })
    const connection = await (options.connectionFactory ?? new BunCdpConnectionFactory()).connect(wsEndpoint)
    try { await connection.command('Browser.getVersion') }
    catch (error) { await connection.close(); throw new ClientError('cdp', 'endpoint did not accept Browser.getVersion', error) }
    return new CdpBrowserAdapter(connection, redactedCdpEndpoint(requested.toString()), options)
  }

  connectionStatus(): BrowserConnectionStatus {
    return Object.freeze({ connected: !this.#closed, endpoint: this.#displayEndpoint, kind: 'cdp' })
  }

  async open(request: BrowserOpenRequest): Promise<BrowserPageObservation> {
    this.assertOpen()
    const refId = request.refId?.trim(), url = request.url?.trim()
    const page = refId ? this.requirePage(refId) : await this.createPage()
    if (url) {
      const resp = rec(await this.command('Page.navigate', { url }, page.sessionId))
      const err = nonEmptyStr(resp.errorText)
      if (err) throw new ClientError('cdp', `navigation failed: ${err}`)
    }
    if (request.waitMs > 0) await this.#sleep(request.waitMs)
    return this.inspect(page)
  }

  async click(request: BrowserClickRequest): Promise<BrowserPageObservation> {
    this.assertOpen()
    const page = this.requirePage(request.refId)
    const sel = request.selector?.trim(), txt = request.text?.trim()
    const expr = sel ? clickSelectorExpression(sel) : txt ? clickTextExpression(txt) : undefined
    if (!expr) throw new ValidationError('browser.click', 'requires selector or text')
    const result = rec(await this.evaluate(page, expr))
    if (result.ok !== true) throw new ValidationError('browser.click', nonEmptyStr(result.reason) || 'target was not found')
    if (request.waitMs > 0) await this.#sleep(request.waitMs)
    return this.inspect(page)
  }

  async find(refId: string, pattern: string): Promise<BrowserFindResult> {
    this.assertOpen()
    const page = this.requirePage(refId)
    assertSafeFindPattern(pattern)
    const result = rec(await this.evaluate(page, findExpression(pattern)))
    if (result.ok !== true) throw new ValidationError('pattern', nonEmptyStr(result.reason) || 'is not a valid regular expression', pattern)
    const matches = (Array.isArray(result.matches) ? result.matches.filter((m): m is string => typeof m === 'string') : []).slice(0, 20)
    if (!Number.isInteger(result.matchCount) || Number(result.matchCount) < 0) throw new ClientError('cdp', 'matchCount was not a non-negative integer')
    return Object.freeze({ refId, pattern, matchCount: Number(result.matchCount), matches: Object.freeze(matches) })
  }

  async screenshot(refId: string, options: { readonly fullPage: boolean; readonly path?: string }): Promise<BrowserScreenshotResult> {
    this.assertOpen()
    const page = this.requirePage(refId)
    const resp = rec(await this.command('Page.captureScreenshot', { format: 'png', captureBeyondViewport: options.fullPage }, page.sessionId))
    const data = nonEmptyStr(resp.data)
    if (!data) throw new ClientError('cdp', 'Page.captureScreenshot returned no PNG data')
    if (data.length > MAX_SCREENSHOT_BASE64_CHARS) throw new ClientError('cdp', `screenshot exceeded the ${MAX_SCREENSHOT_BASE64_CHARS}-character base64 capture limit`)
    const path = this.screenshotPath(refId, options.path)
    await this.prepareScreenshotDirectory(path)
    try {
      const file = await open(path, constants.O_WRONLY | constants.O_CREAT | constants.O_TRUNC | constants.O_NOFOLLOW, 0o600)
      try { await file.writeFile(Buffer.from(data, 'base64')) } finally { await file.close() }
    } catch (error) {
      if ((error as { readonly code?: unknown }).code === 'ELOOP') throw new ClientError('cdp', `screenshot path must not be a symbolic link: ${path}`)
      throw new ClientError('cdp', `could not write screenshot to ${path}`, error)
    }
    return Object.freeze({ refId, path, fullPage: options.fullPage })
  }

  async close(): Promise<void> {
    if (this.#closed) return
    let firstError: unknown
    for (const page of this.#pages.values()) {
      try { await this.command('Target.detachFromTarget', { sessionId: page.sessionId }) } catch (e) { firstError ??= e }
      try { await this.command('Target.closeTarget', { targetId: page.targetId }) } catch (e) { firstError ??= e }
    }
    this.#pages.clear()
    this.#closed = true
    try { await this.#connection.close() } catch (e) { firstError ??= e }
    if (firstError !== undefined) throw new ClientError('cdp', 'could not fully detach browser session', firstError)
  }

  private async createPage(): Promise<CdpPage> {
    const created = rec(await this.command('Target.createTarget', { url: 'about:blank' }))
    const targetId = reqField(created.targetId, 'Target.createTarget targetId')
    let attached: Record<string, unknown>
    try { attached = rec(await this.command('Target.attachToTarget', { targetId, flatten: true })) }
    catch (error) { await this.command('Target.closeTarget', { targetId }).catch(() => undefined); throw error }
    const page = Object.freeze({ refId: `page_${crypto.randomUUID().replaceAll('-', '').slice(0, 10)}`, sessionId: reqField(attached.sessionId, 'Target.attachToTarget sessionId'), targetId })
    this.#pages.set(page.refId, page)
    return page
  }

  private async inspect(page: CdpPage): Promise<BrowserPageObservation> {
    const value = rec(await this.evaluate(page, inspectionExpression()))
    const url = reqField(value.url, 'browser page url')
    const links = (Array.isArray(value.links) ? value.links : [])
      .map(item => nonEmptyStr(rec(item).url))
      .filter((link): link is string => Boolean(link))
      .map((link, id) => Object.freeze({ id, url: link }))
    return Object.freeze({ refId: page.refId, url, title: nonEmptyStr(value.title) || '', contentPreview: nonEmptyStr(value.contentPreview) || '', links: Object.freeze(links) })
  }

  private async evaluate(page: CdpPage, expression: string): Promise<unknown> {
    const resp = rec(await this.command('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, page.sessionId))
    if (resp.exceptionDetails !== undefined) {
      const d = rec(resp.exceptionDetails)
      throw new ClientError('cdp', `page evaluation failed: ${nonEmptyStr(d.text) || nonEmptyStr(rec(d.exception).description) || 'unknown exception'}`)
    }
    const result = rec(resp.result)
    if (!Object.hasOwn(result, 'value')) throw new ClientError('cdp', 'page evaluation returned no serializable value')
    return result.value
  }

  private async command(method: string, params?: Readonly<Record<string, unknown>>, sessionId?: string): Promise<unknown> {
    this.assertOpen()
    return this.#connection.command(method, params, sessionId)
  }

  private requirePage(refId: string): CdpPage {
    const page = this.#pages.get(refId)
    if (!page) throw new ValidationError('ref_id', 'browser page not found', refId)
    return page
  }

  private screenshotPath(refId: string, requested: string | undefined): string {
    const dir = this.#screenshotDirectory
    const candidate = requested?.trim() ? resolve(requested) : join(dir, `${refId.replaceAll(/[^a-zA-Z0-9_-]/g, '_')}.png`)
    const rel = relative(dir, candidate)
    if (!rel || rel === '..' || rel.startsWith(`..${sep}`) || isAbsolute(rel)) {
      throw new ValidationError('path', `must be within the configured screenshot directory: ${dir}`, requested)
    }
    return candidate
  }

  private assertOpen(): void { if (this.#closed) throw new ClientError('cdp', 'browser connection is closed') }

  private async prepareScreenshotDirectory(path: string): Promise<void> {
    await mkdir(this.#screenshotDirectory, { recursive: true, mode: 0o700 })
    await assertRealDirectory(this.#screenshotDirectory)
    const relParent = relative(this.#screenshotDirectory, dirname(path))
    if (!relParent) return
    let current = this.#screenshotDirectory
    for (const part of relParent.split(sep)) {
      current = join(current, part)
      const st = await lstat(current).catch(e => ((e as { readonly code?: unknown }).code === 'ENOENT' ? undefined : Promise.reject(e)))
      if (st) {
        if (!st.isDirectory() || st.isSymbolicLink()) throw new ClientError('cdp', `screenshot directory is not a real directory: ${current}`)
        continue
      }
      await mkdir(current, { mode: 0o700 })
      await assertRealDirectory(current)
    }
  }
}

async function assertRealDirectory(path: string): Promise<void> {
  const st = await lstat(path).catch(() => undefined)
  if (!st?.isDirectory() || st.isSymbolicLink()) throw new ClientError('cdp', `screenshot directory is not a real directory: ${path}`)
}

export async function resolveCdpWebSocketUrl(endpoint: URL, fetchImpl: CdpFetch = defaultFetch, options: { readonly allowedHosts?: readonly string[] } = {}): Promise<string> {
  if (endpoint.protocol === 'ws:' || endpoint.protocol === 'wss:') return endpoint.toString()
  const versionUrl = new URL('/json/version', endpoint)
  let response: Response
  try { response = await fetchImpl(versionUrl.toString(), { redirect: 'error' }) }
  catch (error) { throw new ClientError('cdp', `could not reach ${redactedCdpEndpoint(versionUrl.toString())}`, error) }
  if (!response.ok) throw new ClientError('cdp', `remote debugging endpoint returned HTTP ${response.status}`)
  const wsUrl = nonEmptyStr(rec(await response.json().catch(() => undefined)).webSocketDebuggerUrl)
  if (!wsUrl) throw new ClientError('cdp', 'remote debugging endpoint did not return webSocketDebuggerUrl')
  const resolved = cdpEndpointUrl(wsUrl)
  if (resolved.protocol !== 'ws:' && resolved.protocol !== 'wss:') throw new ClientError('cdp', 'webSocketDebuggerUrl must use ws:// or wss://')
  const resolvedHost = resolved.hostname.toLowerCase()
  const effPort = (u: URL) => u.port || (u.protocol === 'https:' || u.protocol === 'wss:' ? '443' : '80')
  if (!(options.allowedHosts ?? []).some(h => h.trim().toLowerCase() === resolvedHost)
    && (resolvedHost !== endpoint.hostname.toLowerCase() || effPort(resolved) !== effPort(endpoint))) {
    throw new ClientError('cdp', `webSocketDebuggerUrl host ${redactedCdpEndpoint(resolved.toString())} does not match the supplied endpoint host and port; add it to allowedWebSocketHosts to trust it explicitly`)
  }
  return resolved.toString()
}

export function cdpEndpointUrl(value: string): URL {
  const raw = value.trim()
  if (!raw) throw new ValidationError('browser.cdp_url', 'must not be empty', value)
  let endpoint: URL
  try { endpoint = new URL(raw) } catch (error) { throw new ValidationError('browser.cdp_url', 'must be an absolute http(s) or ws(s) URL', value, { cause: error }) }
  if (!['http:', 'https:', 'ws:', 'wss:'].includes(endpoint.protocol)) throw new ValidationError('browser.cdp_url', 'must use http(s) or ws(s)', value)
  if (!endpoint.hostname) throw new ValidationError('browser.cdp_url', 'must include a host', value)
  return endpoint
}

export function redactedCdpEndpoint(value: string): string {
  const u = cdpEndpointUrl(value)
  u.username = ''; u.password = ''; u.search = ''; u.hash = ''
  if (u.protocol === 'http:' || u.protocol === 'https:') u.pathname = ''
  return u.toString().replace(/\/$/, '')
}

export class BunCdpConnectionFactory implements CdpConnectionFactory {
  constructor(private readonly createSocket: (endpoint: string) => WebSocket = endpoint => new WebSocket(endpoint)) {}

  async connect(endpoint: string, options: CdpConnectionOptions = {}): Promise<CdpConnection> {
    options.signal?.throwIfAborted()
    if (options.maxMessageBytes !== undefined && (!Number.isSafeInteger(options.maxMessageBytes) || options.maxMessageBytes < 1 || options.maxMessageBytes > 64 * 1024 * 1024)) {
      throw new ValidationError('browser.cdp_max_message_bytes', 'must be an integer between 1 and 67108864', options.maxMessageBytes)
    }
    const url = cdpEndpointUrl(endpoint)
    if (url.protocol !== 'ws:' && url.protocol !== 'wss:') throw new ValidationError('browser.cdp_url', 'CDP transport must use ws:// or wss://', endpoint)
    return BunCdpConnection.connect(url.toString(), { ...options }, this.createSocket)
  }
}

class BunCdpConnection implements CdpConnection {
  readonly #pending = new Map<number, PendingCommand>()
  #closed = false
  #nextId = 1
  private readonly abort = (): void => { this.fail(new ClientError('cdp', 'caller cancelled browser connection')) }

  private constructor(private readonly socket: WebSocket, private readonly options: CdpConnectionOptions) {
    socket.binaryType = 'arraybuffer'
    socket.addEventListener('message', e => { if (!this.#closed) { try { this.receive(messageText(e.data, options.maxMessageBytes)) } catch (err) { this.fail(err) } } })
    socket.addEventListener('error', e => this.fail(new ClientError('cdp', 'WebSocket error', e)))
    socket.addEventListener('close', e => { if (!this.#closed) this.fail(new ClientError('cdp', `WebSocket closed (${e.code})`)) })
    options.signal?.addEventListener('abort', this.abort, { once: true })
    if (options.signal?.aborted) this.abort()
  }

  static async connect(endpoint: string, options: CdpConnectionOptions, createSocket: (endpoint: string) => WebSocket): Promise<BunCdpConnection> {
    options.signal?.throwIfAborted()
    return new Promise((resolveConn, rejectConn) => {
      let socket: WebSocket
      try { socket = createSocket(endpoint) } catch (err) { rejectConn(new ClientError('cdp', 'could not create WebSocket', err)); return }
      let settled = false
      const cleanup = () => { clearTimeout(timer); options.signal?.removeEventListener('abort', abort) }
      const refuse = (err: Error) => { if (settled) return; settled = true; cleanup(); socket.close(); rejectConn(err) }
      const abort = () => refuse(new ClientError('cdp', 'caller cancelled browser attachment'))
      const timer = setTimeout(() => refuse(new ClientError('cdp', `connection timed out after ${CDP_CONNECT_TIMEOUT}ms`)), CDP_CONNECT_TIMEOUT)
      options.signal?.addEventListener('abort', abort, { once: true })
      if (options.signal?.aborted) abort()
      socket.addEventListener('open', () => { if (settled) return; settled = true; cleanup(); resolveConn(new BunCdpConnection(socket, options)) }, { once: true })
      socket.addEventListener('error', e => refuse(new ClientError('cdp', 'WebSocket could not connect', e)), { once: true })
      socket.addEventListener('close', e => refuse(new ClientError('cdp', `WebSocket closed before opening (${e.code})`)), { once: true })
    })
  }

  command(method: string, params?: Readonly<Record<string, unknown>>, sessionId?: string): Promise<unknown> {
    if (this.#closed || this.socket.readyState !== WebSocket.OPEN) return Promise.reject(new ClientError('cdp', 'WebSocket is not open'))
    const id = this.#nextId++
    const frame = { id, method, ...(params === undefined ? {} : { params }), ...(sessionId === undefined ? {} : { sessionId }) }
    return new Promise((resolveCmd, rejectCmd) => {
      const timer = setTimeout(() => { this.#pending.delete(id); rejectCmd(new ClientError('cdp', `${method} timed out after ${CDP_COMMAND_TIMEOUT}ms`)) }, CDP_COMMAND_TIMEOUT)
      this.#pending.set(id, { resolve: resolveCmd, reject: rejectCmd, timer })
      try { this.socket.send(JSON.stringify(frame)) } catch (err) { clearTimeout(timer); this.#pending.delete(id); rejectCmd(new ClientError('cdp', `could not send ${method}`, err)) }
    })
  }

  close(): void { this.fail(new ClientError('cdp', 'browser connection closed')) }

  private receive(text: string): void {
    if (this.#closed) return
    let raw: unknown
    try { raw = JSON.parse(text) } catch {
      if (this.options.maxMessageBytes !== undefined || this.options.onEvent) throw new ClientError('cdp', 'malformed protocol frame')
      return
    }
    const frame = rec(raw)
    if (this.options.onEvent && frame.method !== undefined) {
      if (typeof frame.method !== 'string' || !frame.method || frame.id !== undefined
        || (frame.sessionId !== undefined && (typeof frame.sessionId !== 'string' || !frame.sessionId))) throw new ClientError('cdp', 'malformed lifecycle routing')
      if (frame.params !== undefined && !isRecord(frame.params)) throw new ClientError('cdp', 'malformed lifecycle event')
      this.options.onEvent({ method: frame.method, params: rec(frame.params), ...(typeof frame.sessionId === 'string' ? { sessionId: frame.sessionId } : {}) })
      return
    }
    if (typeof frame.id !== 'number') return
    const pending = this.#pending.get(frame.id)
    if (!pending) return
    this.#pending.delete(frame.id)
    clearTimeout(pending.timer)
    if (frame.error) {
      const err = rec(frame.error) as CdpResponseError
      const msg = nonEmptyStr(err.message), code = typeof err.code === 'number' ? ` (${err.code})` : ''
      pending.reject(new ClientError('cdp', msg ? `CDP command failed${code}: ${msg}` : `CDP command failed${code}`, frame.error))
      return
    }
    pending.resolve(frame.result ?? {})
  }

  private fail(error: unknown): void {
    if (this.#closed) return
    this.#closed = true
    this.options.signal?.removeEventListener('abort', this.abort)
    this.socket.close()
    const err = error instanceof Error ? error : new ClientError('cdp', String(error))
    for (const p of this.#pending.values()) { clearTimeout(p.timer); p.reject(err) }
    this.#pending.clear()
  }
}

const inspectionExpression = () => `(() => ({ url: String(globalThis.location?.href ?? ''), title: String(document.title ?? ''), contentPreview: String(document.body?.innerText ?? '').slice(0, 2000), links: Array.from(document.querySelectorAll('a[href]')).slice(0, ${MAX_INSPECTION_LINKS}).map((a) => ({ url: String(a.href ?? '') })).filter((l) => Boolean(l.url)) }))()`

const clickSelectorExpression = (selector: string) => `(() => { const t = document.querySelector(${JSON.stringify(selector)}); if (!(t instanceof HTMLElement)) return { ok: false, reason: 'no element matches selector' }; t.click(); return { ok: true }; })()`

const clickTextExpression = (text: string) => `(() => { const s = ${JSON.stringify(text)}; const t = Array.from(document.querySelectorAll('a,button,input[type="button"],input[type="submit"],[role="button"],[onclick]')).find((e) => String((e instanceof HTMLInputElement ? e.value : e.textContent) ?? '').includes(s)); if (!(t instanceof HTMLElement)) return { ok: false, reason: 'no clickable element contains the requested text' }; t.click(); return { ok: true }; })()`

const findExpression = (pattern: string) => `(() => { let re; try { re = new RegExp(${JSON.stringify(pattern)}, 'gi'); } catch (e) { return { ok: false, reason: String(e instanceof Error ? e.message : e) }; } const text = String(document.body?.innerText ?? '').slice(0, ${MAX_FIND_SUBJECT_CHARS}); const matches = []; let matchCount = 0, iterations = 0, m; while (iterations < ${MAX_FIND_ITERATIONS} && (m = re.exec(text)) !== null) { matchCount += 1; if (matches.length < 20) matches.push(String(m[0] ?? '')); iterations += 1; if (m[0] === '') re.lastIndex += 1; } return { ok: true, matchCount, matches, truncated: iterations >= ${MAX_FIND_ITERATIONS} }; })()`

function assertSafeFindPattern(pattern: string): void {
  if (pattern.length > MAX_FIND_PATTERN_CHARS) throw new ValidationError('pattern', `must be at most ${MAX_FIND_PATTERN_CHARS} characters`, pattern)
  const groupStack: boolean[] = []
  let prevDotUnbounded = false
  let i = 0
  const noteQ = () => { if (groupStack.length) groupStack[groupStack.length - 1] = true }
  while (i < pattern.length) {
    const ch = pattern[i] ?? ''
    if (ch === '\\' || ch === '[') {
      i = ch === '\\' ? i + 2 : skipCharClass(pattern, i)
      prevDotUnbounded = false
      const q = readQuantifier(pattern, i)
      if (q) { noteQ(); i = q.next }
      continue
    }
    if (ch === '(') { groupStack.push(false); prevDotUnbounded = false; i += 1; continue }
    if (ch === ')') {
      const hadInner = groupStack.pop() ?? false
      if (hadInner) noteQ()
      i += 1
      const q = readQuantifier(pattern, i)
      if (q) {
        if (hadInner && q.unbounded) throw new ValidationError('pattern', 'must not apply an unbounded quantifier to a group that already contains a quantifier (catastrophic-backtracking risk)', pattern)
        noteQ(); i = q.next
      }
      prevDotUnbounded = false
      continue
    }
    i += 1
    const q = readQuantifier(pattern, i)
    if (q) {
      noteQ()
      if (ch === '.' && q.unbounded) {
        if (prevDotUnbounded) throw new ValidationError('pattern', 'must not place adjacent unbounded wildcard quantifiers (catastrophic-backtracking risk)', pattern)
        prevDotUnbounded = true
      } else prevDotUnbounded = false
      i = q.next
    } else prevDotUnbounded = false
  }
}

function readQuantifier(pattern: string, i: number): { readonly next: number; readonly unbounded: boolean } | undefined {
  const ch = pattern[i]
  if (ch === '*' || ch === '+') return { next: i + 1 + (pattern[i + 1] === '?' ? 1 : 0), unbounded: true }
  if (ch === '?') return { next: i + 1 + (pattern[i + 1] === '?' ? 1 : 0), unbounded: false }
  if (ch === '{') {
    const m = /^\{(\d+)(?:,(\d*))?\}/.exec(pattern.slice(i))
    if (!m) return undefined
    return { next: i + m[0].length + (pattern[i + m[0].length] === '?' ? 1 : 0), unbounded: m[0].includes(',') && m[2] === '' }
  }
  return undefined
}

function skipCharClass(pattern: string, start: number): number {
  let i = start + 1
  if (pattern[i] === '^') i += 1
  if (pattern[i] === ']') i += 1
  while (i < pattern.length && pattern[i] !== ']') i += pattern[i] === '\\' ? 2 : 1
  return Math.min(i + 1, pattern.length)
}

const nonEmptyStr = (v: unknown): string | undefined => (typeof v === 'string' && v.trim() ? v : undefined)
const reqField = (v: unknown, f: string): string => { const t = nonEmptyStr(v); if (!t) throw new ClientError('cdp', `${f} was missing from the CDP response`); return t }
const rec = (v: unknown): Record<string, unknown> => (isRecord(v) ? v : {})

function messageText(value: unknown, maxBytes?: number): string {
  const size = typeof value === 'string' ? Buffer.byteLength(value) : value instanceof ArrayBuffer || ArrayBuffer.isView(value) ? value.byteLength : undefined
  if (size === undefined) throw new ClientError('cdp', 'WebSocket delivered an unsupported frame')
  if (maxBytes !== undefined && size > maxBytes) throw new ClientError('cdp', 'WebSocket frame exceeded the caller byte limit')
  return typeof value === 'string' ? value : DECODER.decode(value as ArrayBuffer | ArrayBufferView)
}

const defaultFetch: CdpFetch = (url, init) => fetch(url, init)
