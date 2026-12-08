// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  BrowserManager,
  type BrowserConnectionStatus,
  type BrowserLink,
  type BrowserPageObservation,
} from '../../../operators/browser.js'
import { redactString } from '../../../security/redact.js'
import { checkUrl, checkUrlDns, type DnsLookup } from '../../../security/urlSafety.js'

const MAX_BROWSER_OUTPUT_BYTES = 32 * 1024
const MAX_PREVIEW_BYTES = 24 * 1024
const MAX_LINKS_RETURNED = 100
const MAX_TYPE_CHARS = 4_000
const MAX_SCROLL_DELTA = 100_000
const DEFAULT_SCROLL_DELTA = 600
const DEFAULT_CDP_PROBE_URL = 'http://127.0.0.1:9222'
const CDP_PROBE_TIMEOUT_MS = 1_500

export const NO_CDP_BROWSER_ERROR =
  'No CDP browser attached. Launch Chrome/Edge with --remote-debugging-port=9222 or set XERXES_BROWSER_CDP_URL=http://127.0.0.1:9222.'

export const BROWSER_ACTIONS = [
  'status',
  'navigate',
  'snapshot',
  'click',
  'type',
  'scroll',
  'links',
  'close',
] as const

export type BrowserActionName = (typeof BROWSER_ACTIONS)[number]

export interface BrowserActionInput {
  readonly action: BrowserActionName
  readonly url?: string
  readonly ref_id?: string
  readonly selector?: string
  readonly text?: string
  readonly link_id?: number
  readonly delta_y?: number
  readonly submit?: boolean
  readonly wait_ms?: number
  readonly cdp_url?: string
}

export interface BrowserPageResult extends BrowserPageObservation {
  readonly links: readonly BrowserLink[]
  readonly refId: string
  readonly title: string
}

export interface BrowserManagerLike {
  connectionStatus(): BrowserConnectionStatus
  connectCdp?(endpoint: string): Promise<BrowserConnectionStatus>
  open(options: { readonly refId?: string; readonly url?: string; readonly waitMs?: number }): Promise<BrowserPageResult>
  click(
    refId: string,
    options: { readonly linkId?: number; readonly selector?: string; readonly text?: string; readonly waitMs?: number },
  ): Promise<BrowserPageResult>
  snapshot?(refId?: string): Promise<BrowserPageResult>
  type?(refId: string, options: { readonly selector?: string; readonly text: string; readonly submit?: boolean }): Promise<BrowserPageResult>
  scroll?(refId: string, deltaY: number): Promise<BrowserPageResult & { readonly scrollY?: number }>
  listPages(): Array<{ readonly refId: string; readonly title: string; readonly url: string }>
  close(): Promise<void>
}

export interface BrowserAbilityOptions {
  readonly cdpUrl?: string
  readonly env?: Readonly<Record<string, string | undefined>>
  readonly manager?: BrowserManagerLike
  readonly dnsLookup?: DnsLookup
  readonly probeFetch?: (url: string, init?: RequestInit) => Promise<Response>
  readonly signal?: AbortSignal
}

export type BrowserAbilityResult = Readonly<Record<string, unknown>>

let sharedDefaultManager: BrowserManager | undefined

function getSharedDefaultManager(): BrowserManager {
  sharedDefaultManager ??= new BrowserManager()
  return sharedDefaultManager
}

function sanitizeText(value: string): string {
  return redactString(value).replace(/\0/g, '')
}

function clipUtf8Bytes(text: string, maxBytes: number): { readonly text: string; readonly truncated: boolean } {
  const clean = sanitizeText(text)
  if (Buffer.byteLength(clean, 'utf8') <= maxBytes) return { text: clean, truncated: false }
  let low = 0
  let high = clean.length
  while (low < high) {
    const mid = Math.ceil((low + high) / 2)
    if (Buffer.byteLength(clean.slice(0, mid), 'utf8') <= maxBytes) low = mid
    else high = mid - 1
  }
  return { text: clean.slice(0, low), truncated: true }
}

function sanitizeLinks(
  links: readonly BrowserLink[],
  maxBytes = MAX_BROWSER_OUTPUT_BYTES - 2048,
): { readonly links: readonly BrowserLink[]; readonly truncated: boolean } {
  const kept: BrowserLink[] = []
  let truncated = links.length > MAX_LINKS_RETURNED
  let usedBytes = 2
  for (const item of links.slice(0, MAX_LINKS_RETURNED)) {
    const cleanUrl = sanitizeText(item.url).slice(0, 1024)
    const entry: BrowserLink = item.id === undefined ? { url: cleanUrl } : { id: item.id, url: cleanUrl }
    const entryBytes = Buffer.byteLength(JSON.stringify(entry), 'utf8') + 2
    if (usedBytes + entryBytes > maxBytes) {
      truncated = true
      break
    }
    usedBytes += entryBytes
    kept.push(entry)
  }
  return { links: kept, truncated }
}

function formatPageObservation(action: BrowserActionName, page: BrowserPageResult, includeLinks = true): BrowserAbilityResult {
  const preview = clipUtf8Bytes(page.contentPreview ?? '', MAX_PREVIEW_BYTES)
  const title = clipUtf8Bytes(page.title, 256).text
  const url = clipUtf8Bytes(page.url, 1024).text
  const baseOverhead = Buffer.byteLength(
    JSON.stringify({ ok: true, available: true, action, ref_id: page.refId, url, title, text: preview.text, truncated: true, untrusted: true }),
    'utf8',
  )
  const remainingForLinks = Math.max(256, MAX_BROWSER_OUTPUT_BYTES - baseOverhead - 256)
  const boundedLinks = includeLinks ? sanitizeLinks(page.links, remainingForLinks) : { links: [], truncated: false }
  return {
    ok: true,
    available: true,
    action,
    ref_id: page.refId,
    url,
    title,
    text: preview.text,
    ...(includeLinks ? { links: boundedLinks.links } : { links_count: page.links.length }),
    truncated: preview.truncated || boundedLinks.truncated,
    untrusted: true,
  }
}

async function assertSafePublicNavigateUrl(rawUrl: string, dnsLookup?: DnsLookup): Promise<string> {
  const trimmed = rawUrl.trim()
  if (trimmed === '' || trimmed.length > 4096 || /[\0\r\n]/.test(trimmed)) {
    throw new Error('Browser navigate requires a non-empty http:// or https:// URL')
  }
  let parsed: URL
  try {
    parsed = new URL(trimmed)
  } catch {
    throw new Error('Browser navigate requires a valid public http:// or https:// URL')
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Browser navigate refused scheme '${parsed.protocol}'; only public http:// and https:// URLs are allowed`)
  }
  const syntaxDecision = checkUrl(trimmed)
  if (!syntaxDecision.allowed) {
    throw new Error(`Browser navigate refused URL: ${syntaxDecision.reason}`)
  }
  const dnsDecision = await checkUrlDns(trimmed, dnsLookup === undefined ? {} : { dnsLookup })
  if (!dnsDecision.allowed) {
    throw new Error(`Browser navigate refused URL: ${dnsDecision.reason}`)
  }
  return trimmed
}

function validateCdpEndpoint(raw: string): string {
  const trimmed = raw.trim()
  if (trimmed === '' || trimmed.length > 512 || /[\0\r\n\s]/.test(trimmed)) {
    throw new Error('Invalid CDP endpoint URL')
  }
  let parsed: URL
  try {
    parsed = new URL(trimmed)
  } catch {
    throw new Error('Invalid CDP endpoint URL')
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:' && parsed.protocol !== 'ws:' && parsed.protocol !== 'wss:') {
    throw new Error(`Unsupported CDP endpoint scheme '${parsed.protocol}'`)
  }
  return parsed.toString().replace(/\/+$/, '')
}

async function probeLoopbackCdp(
  probeFetch: (url: string, init?: RequestInit) => Promise<Response>,
  signal?: AbortSignal,
): Promise<boolean> {
  signal?.throwIfAborted()
  const deadline = AbortSignal.timeout(CDP_PROBE_TIMEOUT_MS)
  const bounded = signal === undefined ? deadline : AbortSignal.any([signal, deadline])
  try {
    const response = await probeFetch(`${DEFAULT_CDP_PROBE_URL}/json/version`, {
      method: 'GET',
      signal: bounded,
    })
    void response.body?.cancel().catch(() => {})
    return response.ok
  } catch (error) {
    if (signal?.aborted) throw error
    return false
  }
}

function resolveRefId(manager: BrowserManagerLike, requestedRefId?: string): string {
  const trimmed = requestedRefId?.trim()
  if (trimmed) return trimmed
  const pages = manager.listPages()
  const latest = pages[pages.length - 1]
  if (latest === undefined) {
    throw new Error('No open browser page; call navigate first or pass ref_id')
  }
  return latest.refId
}

async function ensureConnected(
  manager: BrowserManagerLike,
  explicitCdpUrl: string | undefined,
  probeFetch: (url: string, init?: RequestInit) => Promise<Response>,
  signal?: AbortSignal,
): Promise<BrowserConnectionStatus | undefined> {
  const status = manager.connectionStatus()
  if (status.connected) return status
  if (manager.connectCdp === undefined) return undefined

  let endpoint: string | undefined
  if (explicitCdpUrl !== undefined && explicitCdpUrl.trim() !== '') {
    endpoint = validateCdpEndpoint(explicitCdpUrl)
  } else {
    const reachable = await probeLoopbackCdp(probeFetch, signal)
    if (!reachable) return undefined
    endpoint = DEFAULT_CDP_PROBE_URL
  }

  try {
    return await manager.connectCdp(endpoint)
  } catch (error) {
    if (signal?.aborted) throw error
    return undefined
  }
}

/**
 * Safe CDP browser ability for Superagent.
 * Connects ONLY to an explicitly configured CDP endpoint or reachable loopback
 * debugging port (127.0.0.1:9222); never launches browsers or follows non-public URLs.
 */
export async function superagentBrowserAction(
  input: BrowserActionInput,
  options: BrowserAbilityOptions = {},
): Promise<BrowserAbilityResult> {
  options.signal?.throwIfAborted()
  if (!(BROWSER_ACTIONS as readonly string[]).includes(input.action)) {
    throw new Error(`Unsupported browser action '${String(input.action)}'; allowed: ${BROWSER_ACTIONS.join(', ')}`)
  }

  // Validate navigate URL fail-closed BEFORE probing or touching any CDP browser!
  let safeNavigateUrl: string | undefined
  if (input.action === 'navigate') {
    safeNavigateUrl = await assertSafePublicNavigateUrl(input.url ?? '', options.dnsLookup)
  }

  const env = options.env ?? process.env
  const manager: BrowserManagerLike = options.manager ?? getSharedDefaultManager()
  const probeFetch = options.probeFetch ?? ((url, init) => fetch(url, init))
  const explicitCdpUrl = input.cdp_url?.trim() || options.cdpUrl?.trim() || env.XERXES_BROWSER_CDP_URL?.trim() || undefined

  if (input.action === 'close') {
    const wasConnected = manager.connectionStatus().connected
    await manager.close()
    return {
      ok: true,
      available: wasConnected,
      action: 'close',
      closed: wasConnected,
      untrusted: true,
    }
  }

  const connection = await ensureConnected(manager, explicitCdpUrl, probeFetch, options.signal)
  if (connection === undefined || !connection.connected) {
    return {
      ok: false,
      available: false,
      error: NO_CDP_BROWSER_ERROR,
    }
  }

  if (input.action === 'status') {
    const pages = manager.listPages().slice(0, 50).map(page => ({
      ref_id: page.refId,
      title: clipUtf8Bytes(page.title, 200).text,
      url: clipUtf8Bytes(page.url, 512).text,
    }))
    return {
      ok: true,
      available: true,
      action: 'status',
      connected: connection.connected,
      kind: connection.kind,
      ...(connection.endpoint === undefined ? {} : { endpoint: sanitizeText(connection.endpoint) }),
      pages,
      untrusted: true,
    }
  }

  if (input.action === 'navigate') {
    const refId = input.ref_id?.trim()
    const waitMs = input.wait_ms
    const page = await manager.open({
      url: safeNavigateUrl!,
      ...(refId ? { refId } : {}),
      ...(waitMs === undefined ? {} : { waitMs }),
    })
    return formatPageObservation('navigate', page, true)
  }

  if (input.action === 'snapshot') {
    const refId = resolveRefId(manager, input.ref_id)
    const page = manager.snapshot !== undefined
      ? await manager.snapshot(refId)
      : await manager.open({ refId, waitMs: 0 })
    return formatPageObservation('snapshot', page, false)
  }

  if (input.action === 'links') {
    const refId = resolveRefId(manager, input.ref_id)
    const page = manager.snapshot !== undefined
      ? await manager.snapshot(refId)
      : await manager.open({ refId, waitMs: 0 })
    const bounded = sanitizeLinks(page.links, MAX_BROWSER_OUTPUT_BYTES - 1024)
    return {
      ok: true,
      available: true,
      action: 'links',
      ref_id: page.refId,
      url: clipUtf8Bytes(page.url, 1024).text,
      title: clipUtf8Bytes(page.title, 256).text,
      links: bounded.links,
      truncated: bounded.truncated,
      untrusted: true,
    }
  }

  if (input.action === 'click') {
    const refId = resolveRefId(manager, input.ref_id)
    const page = await manager.click(refId, {
      ...(input.link_id === undefined ? {} : { linkId: input.link_id }),
      ...(input.selector === undefined ? {} : { selector: input.selector }),
      ...(input.text === undefined ? {} : { text: input.text }),
      ...(input.wait_ms === undefined ? {} : { waitMs: input.wait_ms }),
    })
    return formatPageObservation('click', page, true)
  }

  if (input.action === 'type') {
    const text = typeof input.text === 'string' ? input.text : ''
    if (text === '' || text.length > MAX_TYPE_CHARS || /[\0]/.test(text)) {
      throw new Error(`Browser type requires text with 1..${MAX_TYPE_CHARS} characters`)
    }
    const refId = resolveRefId(manager, input.ref_id)
    if (manager.type === undefined) {
      return {
        ok: false,
        available: true,
        action: 'type',
        error: 'Connected browser manager does not support element typing',
      }
    }
    const page = await manager.type(refId, {
      ...(input.selector === undefined ? {} : { selector: input.selector }),
      text,
      ...(input.submit === undefined ? {} : { submit: input.submit }),
    })
    return formatPageObservation('type', page, false)
  }

  if (input.action === 'scroll') {
    const deltaY = input.delta_y ?? DEFAULT_SCROLL_DELTA
    if (!Number.isSafeInteger(deltaY) || deltaY < -MAX_SCROLL_DELTA || deltaY > MAX_SCROLL_DELTA) {
      throw new Error(`delta_y must be an integer between -${MAX_SCROLL_DELTA} and ${MAX_SCROLL_DELTA}`)
    }
    const refId = resolveRefId(manager, input.ref_id)
    if (manager.scroll === undefined) {
      return {
        ok: false,
        available: true,
        action: 'scroll',
        error: 'Connected browser manager does not support scrolling',
      }
    }
    const page = await manager.scroll(refId, deltaY)
    return {
      ...formatPageObservation('scroll', page, false),
      ...(page.scrollY === undefined ? {} : { scroll_y: page.scrollY }),
    }
  }

  throw new Error(`Unsupported browser action '${String(input.action)}'`)
}
