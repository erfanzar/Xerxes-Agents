// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  BrowserManager, type BrowserConnectionStatus, type BrowserLink, type BrowserPageObservation,
} from '../../../operators/browser.js'
import { redactString } from '../../../security/redact.js'
import { checkUrl, checkUrlDns, type DnsLookup } from '../../../security/urlSafety.js'
import { boundedAbort, clipUtf8Bytes } from './storeUtils.js'

const MAX_OUT = 32 * 1024, MAX_PREVIEW = 24 * 1024, MAX_LINKS = 100, MAX_TYPE = 4_000, MAX_SCROLL = 100_000
const DEFAULT_CDP_URL = 'http://127.0.0.1:9222'

export const NO_CDP_BROWSER_ERROR =
  'No CDP browser attached. Launch Chrome/Edge with --remote-debugging-port=9222 or set XERXES_BROWSER_CDP_URL=http://127.0.0.1:9222.'
export const BROWSER_ACTIONS = ['status', 'navigate', 'snapshot', 'click', 'type', 'scroll', 'links', 'close'] as const
export type BrowserActionName = (typeof BROWSER_ACTIONS)[number]

export interface BrowserActionInput {
  readonly action: BrowserActionName; readonly url?: string; readonly ref_id?: string; readonly selector?: string
  readonly text?: string; readonly link_id?: number; readonly delta_y?: number; readonly submit?: boolean
  readonly wait_ms?: number; readonly cdp_url?: string
}
export interface BrowserPageResult extends BrowserPageObservation { readonly links: readonly BrowserLink[]; readonly refId: string; readonly title: string }
export interface BrowserManagerLike {
  connectionStatus(): BrowserConnectionStatus
  connectCdp?(endpoint: string): Promise<BrowserConnectionStatus>
  open(options: { readonly refId?: string; readonly url?: string; readonly waitMs?: number }): Promise<BrowserPageResult>
  click(refId: string, options: { readonly linkId?: number; readonly selector?: string; readonly text?: string; readonly waitMs?: number }): Promise<BrowserPageResult>
  snapshot?(refId?: string): Promise<BrowserPageResult>
  type?(refId: string, options: { readonly selector?: string; readonly text: string; readonly submit?: boolean }): Promise<BrowserPageResult>
  scroll?(refId: string, deltaY: number): Promise<BrowserPageResult & { readonly scrollY?: number }>
  listPages(): Array<{ readonly refId: string; readonly title: string; readonly url: string }>
  close(): Promise<void>
}
export interface BrowserAbilityOptions {
  readonly cdpUrl?: string; readonly env?: Readonly<Record<string, string | undefined>>; readonly manager?: BrowserManagerLike
  readonly dnsLookup?: DnsLookup; readonly probeFetch?: (url: string, init?: RequestInit) => Promise<Response>; readonly signal?: AbortSignal
}
export type BrowserAbilityResult = Readonly<Record<string, unknown>>

let sharedDefaultManager: BrowserManager | undefined
const sanitize = (v: string): string => redactString(v).replace(/\0/g, '')
const clipClean = (v: string, maxBytes: number) => clipUtf8Bytes(sanitize(v), maxBytes)

function sanitizeLinks(links: readonly BrowserLink[], maxBytes = MAX_OUT - 2048) {
  const kept: BrowserLink[] = []
  let truncated = links.length > MAX_LINKS, used = 2
  for (const item of links.slice(0, MAX_LINKS)) {
    const cleanUrl = sanitize(item.url).slice(0, 1024)
    const entry: BrowserLink = item.id === undefined ? { url: cleanUrl } : { id: item.id, url: cleanUrl }
    const bytes = Buffer.byteLength(JSON.stringify(entry), 'utf8') + 2
    if (used + bytes > maxBytes) { truncated = true; break }
    used += bytes; kept.push(entry)
  }
  return { links: kept, truncated }
}

function formatPage(action: BrowserActionName, page: BrowserPageResult, includeLinks = true): BrowserAbilityResult {
  const preview = clipClean(page.contentPreview ?? '', MAX_PREVIEW)
  const title = clipClean(page.title, 256).text, url = clipClean(page.url, 1024).text
  const overhead = Buffer.byteLength(JSON.stringify({ ok: true, available: true, action, ref_id: page.refId, url, title, text: preview.text, truncated: true, untrusted: true }), 'utf8')
  const bounded = includeLinks ? sanitizeLinks(page.links, Math.max(256, MAX_OUT - overhead - 256)) : { links: [], truncated: false }
  return {
    ok: true, available: true, action, ref_id: page.refId, url, title, text: preview.text,
    ...(includeLinks ? { links: bounded.links } : { links_count: page.links.length }),
    truncated: preview.truncated || bounded.truncated, untrusted: true,
  }
}

async function assertPublicNavigateUrl(rawUrl: string, dnsLookup?: DnsLookup): Promise<string> {
  const trimmed = rawUrl.trim()
  if (trimmed === '' || trimmed.length > 4096 || /[\0\r\n]/.test(trimmed)) throw new Error('Browser navigate requires a non-empty http:// or https:// URL')
  let parsed: URL
  try { parsed = new URL(trimmed) } catch { throw new Error('Browser navigate requires a valid public http:// or https:// URL') }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Browser navigate refused scheme '${parsed.protocol}'; only public http:// and https:// URLs are allowed`)
  }
  const syn = checkUrl(trimmed)
  if (!syn.allowed) throw new Error(`Browser navigate refused URL: ${syn.reason}`)
  const dns = await checkUrlDns(trimmed, dnsLookup === undefined ? {} : { dnsLookup })
  if (!dns.allowed) throw new Error(`Browser navigate refused URL: ${dns.reason}`)
  return trimmed
}

function validateCdpEndpoint(raw: string): string {
  const t = raw.trim()
  if (t === '' || t.length > 512 || /[\0\r\n\s]/.test(t)) throw new Error('Invalid CDP endpoint URL')
  let parsed: URL
  try { parsed = new URL(t) } catch { throw new Error('Invalid CDP endpoint URL') }
  if (!['http:', 'https:', 'ws:', 'wss:'].includes(parsed.protocol)) throw new Error(`Unsupported CDP endpoint scheme '${parsed.protocol}'`)
  return parsed.toString().replace(/\/+$/, '')
}

function resolveRefId(manager: BrowserManagerLike, requested?: string): string {
  const t = requested?.trim()
  if (t) return t
  const latest = manager.listPages().at(-1)
  if (latest === undefined) throw new Error('No open browser page; call navigate first or pass ref_id')
  return latest.refId
}

async function ensureConnected(
  manager: BrowserManagerLike, explicitCdp: string | undefined,
  probeFetch: (url: string, init?: RequestInit) => Promise<Response>, signal?: AbortSignal,
): Promise<BrowserConnectionStatus | undefined> {
  const status = manager.connectionStatus()
  if (status.connected) return status
  if (manager.connectCdp === undefined) return undefined
  let endpoint: string
  if (explicitCdp) endpoint = validateCdpEndpoint(explicitCdp)
  else {
    signal?.throwIfAborted()
    try {
      const res = await probeFetch(`${DEFAULT_CDP_URL}/json/version`, { method: 'GET', signal: boundedAbort(signal, 1_500) })
      void res.body?.cancel().catch(() => {})
      if (!res.ok) return undefined
    } catch (e) { if (signal?.aborted) throw e; return undefined }
    endpoint = DEFAULT_CDP_URL
  }
  try { return await manager.connectCdp(endpoint) } catch (e) { if (signal?.aborted) throw e; return undefined }
}

/** Safe CDP browser ability for Superagent. Never spawns browsers or navigates to non-public URLs. */
export async function superagentBrowserAction(input: BrowserActionInput, options: BrowserAbilityOptions = {}): Promise<BrowserAbilityResult> {
  options.signal?.throwIfAborted()
  if (!(BROWSER_ACTIONS as readonly string[]).includes(input.action)) {
    throw new Error(`Unsupported browser action '${String(input.action)}'; allowed: ${BROWSER_ACTIONS.join(', ')}`)
  }
  const safeUrl = input.action === 'navigate' ? await assertPublicNavigateUrl(input.url ?? '', options.dnsLookup) : undefined
  const env = options.env ?? process.env
  const manager: BrowserManagerLike = options.manager ?? (sharedDefaultManager ??= new BrowserManager())
  const probeFetch = options.probeFetch ?? ((url, init) => fetch(url, init))
  const explicitCdp = input.cdp_url?.trim() || options.cdpUrl?.trim() || env.XERXES_BROWSER_CDP_URL?.trim() || undefined

  if (input.action === 'close') {
    const was = manager.connectionStatus().connected
    await manager.close()
    return { ok: true, available: was, action: 'close', closed: was, untrusted: true }
  }
  const conn = await ensureConnected(manager, explicitCdp, probeFetch, options.signal)
  if (!conn?.connected) return { ok: false, available: false, error: NO_CDP_BROWSER_ERROR }

  const readPage = async (refId: string) => manager.snapshot ? await manager.snapshot(refId) : await manager.open({ refId, waitMs: 0 })

  switch (input.action) {
    case 'status':
      return {
        ok: true, available: true, action: 'status', connected: conn.connected, kind: conn.kind,
        ...(conn.endpoint === undefined ? {} : { endpoint: sanitize(conn.endpoint) }),
        pages: manager.listPages().slice(0, 50).map(p => ({ ref_id: p.refId, title: clipClean(p.title, 200).text, url: clipClean(p.url, 512).text })),
        untrusted: true,
      }
    case 'navigate': {
      const refId = input.ref_id?.trim()
      return formatPage('navigate', await manager.open({ url: safeUrl!, ...(refId ? { refId } : {}), ...(input.wait_ms === undefined ? {} : { waitMs: input.wait_ms }) }), true)
    }
    case 'snapshot': return formatPage('snapshot', await readPage(resolveRefId(manager, input.ref_id)), false)
    case 'links': {
      const page = await readPage(resolveRefId(manager, input.ref_id))
      const bounded = sanitizeLinks(page.links, MAX_OUT - 1024)
      return { ok: true, available: true, action: 'links', ref_id: page.refId, url: clipClean(page.url, 1024).text, title: clipClean(page.title, 256).text, links: bounded.links, truncated: bounded.truncated, untrusted: true }
    }
    case 'click': {
      const page = await manager.click(resolveRefId(manager, input.ref_id), {
        ...(input.link_id === undefined ? {} : { linkId: input.link_id }), ...(input.selector === undefined ? {} : { selector: input.selector }),
        ...(input.text === undefined ? {} : { text: input.text }), ...(input.wait_ms === undefined ? {} : { waitMs: input.wait_ms }),
      })
      return formatPage('click', page, true)
    }
    case 'type': {
      const text = typeof input.text === 'string' ? input.text : ''
      if (text === '' || text.length > MAX_TYPE || text.includes('\0')) throw new Error(`Browser type requires text with 1..${MAX_TYPE} characters`)
      const refId = resolveRefId(manager, input.ref_id)
      if (!manager.type) return { ok: false, available: true, action: 'type', error: 'Connected browser manager does not support element typing' }
      return formatPage('type', await manager.type(refId, { ...(input.selector === undefined ? {} : { selector: input.selector }), text, ...(input.submit === undefined ? {} : { submit: input.submit }) }), false)
    }
    case 'scroll': {
      const deltaY = input.delta_y ?? 600
      if (!Number.isSafeInteger(deltaY) || deltaY < -MAX_SCROLL || deltaY > MAX_SCROLL) throw new Error(`delta_y must be an integer between -${MAX_SCROLL} and ${MAX_SCROLL}`)
      const refId = resolveRefId(manager, input.ref_id)
      if (!manager.scroll) return { ok: false, available: true, action: 'scroll', error: 'Connected browser manager does not support scrolling' }
      const page = await manager.scroll(refId, deltaY)
      return { ...formatPage('scroll', page, false), ...(page.scrollY === undefined ? {} : { scroll_y: page.scrollY }) }
    }
  }
}
