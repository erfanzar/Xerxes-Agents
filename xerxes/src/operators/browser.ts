// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ClientError, ValidationError } from '../core/errors.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { checkUrl, type UrlSafetyOptions } from '../security/urlSafety.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import type { CdpBrowserAdapterOptions } from './cdpBrowser.js'

export interface BrowserLink { readonly id?: number; readonly url: string }
export interface BrowserPageState { readonly linkMap: ReadonlyMap<number, string>; readonly refId: string; readonly title: string; readonly url: string }
export interface BrowserPageObservation { readonly contentPreview?: string; readonly links?: readonly BrowserLink[]; readonly refId?: string; readonly title?: string; readonly url: string }
export interface BrowserOpenRequest { readonly refId?: string; readonly url?: string; readonly waitMs: number }
export interface BrowserClickRequest { readonly refId: string; readonly selector?: string; readonly text?: string; readonly waitMs: number }
export interface BrowserFindResult { readonly matchCount: number; readonly matches: readonly string[]; readonly pattern: string; readonly refId: string }
export interface BrowserScreenshotResult { readonly fullPage: boolean; readonly path: string; readonly refId: string }
export interface BrowserConnectionStatus { readonly connected: boolean; readonly endpoint?: string; readonly kind: string }

export interface BrowserAdapter {
  click(request: BrowserClickRequest): Promise<BrowserPageObservation>
  find(refId: string, pattern: string): Promise<BrowserFindResult>
  open(request: BrowserOpenRequest): Promise<BrowserPageObservation>
  screenshot(refId: string, options: { readonly fullPage: boolean; readonly path?: string }): Promise<BrowserScreenshotResult>
  close?(): Promise<void>
  connectionStatus?(): BrowserConnectionStatus
}

export interface BrowserManagerOptions { readonly adapter?: BrowserAdapter; readonly urlSafety?: UrlSafetyOptions }

const MAX_BROWSER_LINKS = 200
const MAX_WAIT_MS = 60_000

type RecordedPage = BrowserPageObservation & { readonly links: readonly BrowserLink[]; readonly refId: string; readonly title: string }

export class BrowserManager {
  private adapter: BrowserAdapter | undefined
  private readonly pages = new Map<string, BrowserPageState>()
  private readonly urlSafety: UrlSafetyOptions

  constructor(options: BrowserManagerOptions = {}) {
    this.adapter = options.adapter
    this.urlSafety = options.urlSafety ?? {}
  }

  async setAdapter(adapter: BrowserAdapter | undefined): Promise<void> {
    const previous = this.adapter
    if (previous !== undefined && previous !== adapter) await previous.close?.()
    this.adapter = adapter
    this.pages.clear()
  }

  async connectCdp(endpoint: string, options: CdpBrowserAdapterOptions = {}): Promise<BrowserConnectionStatus> {
    const { CdpBrowserAdapter } = await import('./cdpBrowser.js')
    const adapter = await CdpBrowserAdapter.connect(endpoint, options)
    try { await this.disconnect() } catch (error) { await adapter.close(); throw error }
    this.adapter = adapter
    return this.connectionStatus()
  }

  async disconnect(): Promise<void> {
    const adapter = this.adapter
    this.adapter = undefined
    this.pages.clear()
    await adapter?.close?.()
  }

  connectionStatus(): BrowserConnectionStatus {
    if (!this.adapter) return Object.freeze({ connected: false, kind: 'none' })
    return this.adapter.connectionStatus?.() ?? Object.freeze({ connected: true, kind: 'injected' })
  }

  async open(options: { readonly refId?: string; readonly url?: string; readonly waitMs?: number }): Promise<RecordedPage> {
    const waitMs = normalizeWait(options.waitMs)
    const refId = options.refId?.trim()
    const url = options.url?.trim()
    if (!refId && !url) throw new ValidationError('browser.open', 'requires url or ref_id')
    if (url) this.assertSafeUrl(url)
    if (refId && !this.pages.has(refId)) throw new ValidationError('ref_id', 'browser page not found', refId)
    const obs = await this.requireAdapter().open({ ...(refId ? { refId } : {}), ...(url ? { url } : {}), waitMs })
    return this.record(obs.refId?.trim() || refId || `page_${crypto.randomUUID().replaceAll('-', '').slice(0, 10)}`, obs)
  }

  async click(refId: string, options: { readonly linkId?: number; readonly selector?: string; readonly text?: string; readonly waitMs?: number }): Promise<RecordedPage> {
    const state = this.requirePage(refId)
    const sel = options.selector?.trim()
    const txt = options.text?.trim()
    if (Number(options.linkId !== undefined) + Number(Boolean(sel)) + Number(Boolean(txt)) !== 1) {
      throw new ValidationError('browser.click', 'requires exactly one of link_id, selector, or text')
    }
    if (options.linkId !== undefined) {
      const url = state.linkMap.get(options.linkId)
      if (url === undefined) throw new ValidationError('link_id', 'was not found for browser page', options.linkId)
      return this.open({ refId, url, ...(options.waitMs === undefined ? {} : { waitMs: options.waitMs }) })
    }
    const obs = await this.requireAdapter().click({ refId, ...(sel ? { selector: sel } : {}), ...(txt ? { text: txt } : {}), waitMs: normalizeWait(options.waitMs) })
    return this.record(refId, obs)
  }

  async find(refId: string, pattern: string): Promise<BrowserFindResult> {
    this.requirePage(refId)
    if (!pattern) throw new ValidationError('pattern', 'must not be empty', pattern)
    const result = await this.requireAdapter().find(refId, pattern)
    return Object.freeze({ refId, pattern, matchCount: result.matchCount, matches: Object.freeze([...result.matches].slice(0, 20)) })
  }

  async screenshot(refId: string, options: { readonly fullPage?: boolean; readonly path?: string } = {}): Promise<BrowserScreenshotResult> {
    this.requirePage(refId)
    return this.requireAdapter().screenshot(refId, { fullPage: options.fullPage ?? true, ...(options.path?.trim() ? { path: options.path.trim() } : {}) })
  }

  listPages(): Array<{ readonly refId: string; readonly title: string; readonly url: string }> {
    return [...this.pages.values()]
      .sort((a, b) => a.refId.localeCompare(b.refId))
      .map(s => Object.freeze({ refId: s.refId, url: s.url, title: s.title }))
  }

  async close(): Promise<void> { await this.disconnect() }

  private record(refId: string, obs: BrowserPageObservation): RecordedPage {
    this.assertSafeUrl(obs.url)
    const links = normalizeLinks(obs.links)
    const state: BrowserPageState = Object.freeze({ refId, url: obs.url, title: obs.title ?? '', linkMap: new Map(links.map(l => [l.id ?? 0, l.url])) })
    this.pages.set(refId, state)
    return Object.freeze({
      refId, url: state.url, title: state.title,
      ...(obs.contentPreview === undefined ? {} : { contentPreview: obs.contentPreview.slice(0, 2_000) }),
      links: Object.freeze(links),
    })
  }

  private assertSafeUrl(url: string): void {
    const decision = checkUrl(url, this.urlSafety)
    if (!decision.allowed) throw new ValidationError('url', decision.reason, url)
  }

  private requireAdapter(): BrowserAdapter {
    if (!this.adapter) throw new ClientError('browser', 'no browser adapter is configured; install or inject a Playwright-compatible adapter')
    return this.adapter
  }

  private requirePage(refId: string): BrowserPageState {
    const page = this.pages.get(refId)
    if (!page) throw new ValidationError('ref_id', 'browser page not found', refId)
    return page
  }
}

export function registerBrowserManagerTools(registry: ToolRegistry, browserManager: BrowserManager, agentId = 'default'): readonly ToolDefinition[] {
  const s = (description: string) => ({ type: 'string', description })
  const i = (description: string) => ({ type: 'integer', description })
  const b = (description: string) => ({ type: 'boolean', description })
  const def = (name: string, description: string, properties: Record<string, unknown>, required: readonly string[] = []): ToolDefinition =>
    Object.freeze({ type: 'function', function: Object.freeze({ name, description, parameters: Object.freeze({ type: 'object', additionalProperties: false, properties, ...(required.length ? { required } : {}) }) }) })
  const reqStr = (inputs: JsonObject, f: string): string => {
    const v = inputs[f]; if (typeof v !== 'string' || !v.trim()) throw new ValidationError(f, 'must be a non-empty string', v); return v.trim()
  }
  const optStr = (inputs: JsonObject, f: string): string | undefined => {
    const v = inputs[f]; if (v === undefined || v === null) return undefined
    if (typeof v !== 'string') throw new ValidationError(f, 'must be a string', v); return v.trim() || undefined
  }
  const optInt = (inputs: JsonObject, f: string): number | undefined => {
    const v = inputs[f]; if (v === undefined || v === null) return undefined
    if (!Number.isInteger(v)) throw new ValidationError(f, 'must be an integer', v); return Number(v)
  }
  const optBool = (inputs: JsonObject, f: string): boolean | undefined => {
    const v = inputs[f]; if (v === undefined || v === null) return undefined
    if (typeof v !== 'boolean') throw new ValidationError(f, 'must be a boolean', v); return v
  }
  const openWire = (v: RecordedPage) => Object.freeze({ ref_id: v.refId, url: v.url, title: v.title, content_preview: v.contentPreview ?? '', links: v.links.map(l => ({ id: l.id, url: l.url })) })

  const tools: readonly { readonly definition: ToolDefinition; readonly handler: (inputs: JsonObject) => Promise<unknown> }[] = [
    {
      definition: def('web.open', 'Open or revisit a page through the connected Chromium CDP browser.', { url: s('Public http(s) URL to navigate to.'), ref_id: s('Existing browser page reference.'), wait_ms: i('Milliseconds to wait after navigation.') }),
      handler: async inp => {
        const url = optStr(inp, 'url'), refId = optStr(inp, 'ref_id'), waitMs = optInt(inp, 'wait_ms')
        return openWire(await browserManager.open({ ...(url ? { url } : {}), ...(refId ? { refId } : {}), ...(waitMs === undefined ? {} : { waitMs }) }))
      },
    },
    {
      definition: def('web.click', 'Click a discovered link, CSS selector, or visible-text target.', { ref_id: s('Browser page reference.'), link_id: i('Numeric link id returned by web.open.'), selector: s('CSS selector target.'), text: s('Visible text target.'), wait_ms: i('Milliseconds to wait after interaction.') }, ['ref_id']),
      handler: async inp => {
        const linkId = optInt(inp, 'link_id'), selector = optStr(inp, 'selector'), text = optStr(inp, 'text'), waitMs = optInt(inp, 'wait_ms')
        return openWire(await browserManager.click(reqStr(inp, 'ref_id'), { ...(linkId === undefined ? {} : { linkId }), ...(selector ? { selector } : {}), ...(text ? { text } : {}), ...(waitMs === undefined ? {} : { waitMs }) }))
      },
    },
    {
      definition: def('web.find', 'Find case-insensitive regular-expression matches in a page.', { ref_id: s('Browser page reference.'), pattern: s('Regular expression to find.') }, ['ref_id', 'pattern']),
      handler: async inp => {
        const r = await browserManager.find(reqStr(inp, 'ref_id'), reqStr(inp, 'pattern'))
        return Object.freeze({ ref_id: r.refId, pattern: r.pattern, match_count: r.matchCount, matches: [...r.matches] })
      },
    },
    {
      definition: def('web.screenshot', 'Capture a PNG under the configured browser screenshot directory.', { ref_id: s('Browser page reference.'), path: s('Optional path beneath the configured screenshot directory.'), full_page: b('Capture the entire page rather than the viewport.') }, ['ref_id']),
      handler: async inp => {
        const path = optStr(inp, 'path'), fullPage = optBool(inp, 'full_page')
        const r = await browserManager.screenshot(reqStr(inp, 'ref_id'), { ...(path ? { path } : {}), ...(fullPage === undefined ? {} : { fullPage }) })
        return Object.freeze({ ref_id: r.refId, path: r.path, full_page: r.fullPage })
      },
    },
  ]
  for (const tool of tools) registry.replace(tool.definition, tool.handler, agentId)
  return tools.map(t => t.definition)
}

function normalizeWait(value: number | undefined): number {
  const wait = value ?? 500
  if (!Number.isInteger(wait) || wait < 0) throw new ValidationError('wait_ms', 'must be a non-negative integer', wait)
  if (wait > MAX_WAIT_MS) throw new ValidationError('wait_ms', `must be at most ${MAX_WAIT_MS} (60 seconds)`, wait)
  return wait
}

function normalizeLinks(links: readonly BrowserLink[] | undefined): BrowserLink[] {
  const out: BrowserLink[] = []
  const used = new Set<number>()
  let next = 0
  for (const src of links ?? []) {
    if (out.length >= MAX_BROWSER_LINKS) break
    const url = src.url.trim()
    if (!url) continue
    let id = src.id
    if (id === undefined || !Number.isInteger(id) || id < 0 || used.has(id)) {
      while (used.has(next)) next += 1
      id = next
    }
    used.add(id)
    out.push(Object.freeze({ id, url }))
  }
  return out
}
