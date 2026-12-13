// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../../protocol.js'
import { REDACTED, redactString } from '../../../security/redact.js'
import type { DnsLookup } from '../../../security/urlSafety.js'
import { PublicWebClient, type WebFetch } from '../../../tools/webTools.js'
import { boundedAbort, clipText, clipUtf8Bytes, readBoundedStream } from './storeUtils.js'

const TIMEOUT_MS = 10_000, MAX_DL = 512 * 1024, MAX_SEARCH_OUT = 32 * 1024
const USER_AGENT = 'Xerxes-Superagent-Research/1.0'
const ENTITIES: Readonly<Record<string, string>> = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', ndash: '–', mdash: '—',
  hellip: '…', copy: '©', reg: '®', trade: '™', rsquo: '’', lsquo: '‘', rdquo: '”', ldquo: '“',
}

export type WebSearchTopic = 'general' | 'news' | 'github' | 'docs'
export interface WebSearchInput { readonly query: string; readonly topic?: WebSearchTopic; readonly limit?: number }
export interface WebSearchOptions { readonly env?: Readonly<Record<string, string | undefined>>; readonly fetcher?: WebFetch; readonly dnsLookup?: DnsLookup; readonly signal?: AbortSignal }
export interface WebSearchItem { readonly title: string; readonly url: string; readonly snippet: string; readonly source?: string }
export interface WebSearchResult { readonly query: string; readonly engine: string; readonly results: readonly WebSearchItem[]; readonly truncated: boolean; readonly untrusted: true }
export interface WebFetchInput { readonly url: string; readonly max_bytes?: number }
export interface WebFetchOptions { readonly fetcher?: WebFetch; readonly dnsLookup?: DnsLookup; readonly signal?: AbortSignal }
export interface WebFetchResult {
  readonly url: string; readonly final_url: string; readonly status: number; readonly content_type: string
  readonly title?: string; readonly text: string; readonly truncated: boolean; readonly untrusted: true
}

const scrub = (text: string, secret?: string): string => redactString(secret ? text.replaceAll(secret, REDACTED) : text).replace(/\0/g, '')

export function decodeHtmlEntities(input: string): string {
  return input.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (match, raw: string) => {
    const low = raw.toLowerCase()
    if (low.startsWith('#')) {
      const code = low.startsWith('#x') ? Number.parseInt(low.slice(2), 16) : Number.parseInt(low.slice(1), 10)
      return Number.isSafeInteger(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : match
    }
    return ENTITIES[low] ?? match
  })
}

export function stripHtmlToText(html: string): { readonly title?: string; readonly text: string } {
  const tm = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(html)
  const title = tm?.[1] !== undefined ? (clipText(decodeHtmlEntities(tm[1].replace(/<[^>]+>/g, ' ')), 240) || undefined) : undefined
  const stripped = decodeHtmlEntities(
    html.replace(/<!--[\s\S]*?-->/g, ' ').replace(/<(script|style|noscript|svg|template)\b[^>]*>[\s\S]*?<\/\1>/gi, ' ')
      .replace(/<(?:br|hr)\s*\/?>/gi, '\n').replace(/<\/(?:p|div|li|tr|h[1-6]|section|article|header|footer|aside|blockquote|pre)>/gi, '\n').replace(/<[^>]+>/g, ' '),
  )
  const out: string[] = []
  let blanks = 0
  for (const raw of stripped.split(/\r?\n/)) {
    const line = raw.replace(/[ \t\f\v]+/g, ' ').trim()
    if (line === '') { if (++blanks <= 1 && out.length > 0) out.push('') } else { blanks = 0; out.push(line) }
  }
  return { ...(title ? { title } : {}), text: out.join('\n').trim() }
}

function normalizeUrl(rawUrl: string): string | undefined {
  let cand = decodeHtmlEntities(rawUrl).trim()
  if (!cand) return undefined
  if (cand.startsWith('//')) cand = `https:${cand}`
  else if (cand.startsWith('/l/?')) cand = `https://duckduckgo.com${cand}`
  try {
    const p = new URL(cand)
    if ((p.hostname === 'duckduckgo.com' || p.hostname.endsWith('.duckduckgo.com')) && p.pathname === '/l/') {
      const uddg = p.searchParams.get('uddg')?.trim()
      if (uddg) cand = uddg
    }
    const f = new URL(cand)
    if (f.protocol !== 'http:' && f.protocol !== 'https:') return undefined
    const s = f.toString()
    return s.length <= 2048 ? s : undefined
  } catch { return undefined }
}

export function parseDuckDuckGoLiteHtml(html: string, limit: number): readonly WebSearchItem[] {
  const linkRe = /<a\b[^>]*class=["'][^"']*result-link[^"']*["'][^>]*href=["']([^"']+)["'][^>]*>([\s\S]*?)<\/a>|<a\b[^>]*href=["']([^"']+)["'][^>]*class=["'][^"']*result-link[^"']*["'][^>]*>([\s\S]*?)<\/a>/gi
  const snipRe = /<td\b[^>]*class=["'][^"']*result-snippet[^"']*["'][^>]*>([\s\S]*?)<\/td>/gi
  const links: { url: string; title: string; index: number }[] = [], snips: { text: string; index: number }[] = []
  let m: RegExpExecArray | null
  while ((m = linkRe.exec(html)) !== null) {
    const url = normalizeUrl(m[1] ?? m[3] ?? ''), title = clipText(decodeHtmlEntities((m[2] ?? m[4] ?? '').replace(/<[^>]+>/g, ' ')), 240)
    if (url && title) links.push({ url, title, index: m.index })
  }
  while ((m = snipRe.exec(html)) !== null) snips.push({ text: clipText(decodeHtmlEntities((m[1] ?? '').replace(/<[^>]+>/g, ' ')), 600), index: m.index })
  const items: WebSearchItem[] = [], seen = new Set<string>()
  for (let i = 0; i < links.length && items.length < limit; i++) {
    const l = links[i]!
    if (seen.has(l.url)) continue
    seen.add(l.url)
    const nextIdx = links[i + 1]?.index ?? Number.POSITIVE_INFINITY
    items.push({ title: l.title, url: l.url, snippet: snips.find(s => s.index > l.index && s.index < nextIdx)?.text ?? '', source: 'duckduckgo' })
  }
  return items
}

const makeClient = (opts: { readonly fetcher?: WebFetch; readonly dnsLookup?: DnsLookup; readonly maxRedirects?: number }) =>
  new PublicWebClient({
    maxRedirects: opts.maxRedirects ?? 3, maxResponseBytes: MAX_DL, timeoutMs: TIMEOUT_MS,
    ...(opts.fetcher ? { fetcher: opts.fetcher } : {}), ...(opts.dnsLookup ? { urlSafety: { dnsLookup: opts.dnsLookup } } : {}),
  })

async function fetchJson(
  client: PublicWebClient, url: string, domain: string, label: string,
  opts: { readonly method?: 'GET' | 'POST'; readonly headers?: Record<string, string>; readonly body?: string; readonly signal?: AbortSignal } = {},
): Promise<unknown> {
  const { response } = await client.fetch(url, {
    method: opts.method ?? 'GET', headers: { accept: 'application/json', 'user-agent': USER_AGENT, ...opts.headers },
    credentials: 'omit', ...(opts.body !== undefined ? { body: opts.body } : {}),
  }, { allowedDomains: [domain], ...(opts.signal ? { signal: opts.signal } : {}) })
  if (!response.ok) { void response.body?.cancel().catch(() => {}); throw new Error(`${label} HTTP ${response.status}`) }
  return JSON.parse(await client.text(response, { signal: opts.signal })) as unknown
}

function sanitizeItems(items: readonly WebSearchItem[], limit: number, secret?: string) {
  const results: WebSearchItem[] = [], seen = new Set<string>()
  let truncated = items.length > limit, used = 256
  for (const raw of items) {
    if (results.length >= limit) { truncated = true; break }
    const url = normalizeUrl(scrub(raw.url, secret)), title = clipText(scrub(raw.title, secret), 240), snippet = clipText(scrub(raw.snippet, secret), 600)
    if (!url || !title || seen.has(url)) continue
    seen.add(url)
    const entry: WebSearchItem = { title, url, snippet, ...(raw.source ? { source: raw.source } : {}) }
    const bytes = Buffer.byteLength(JSON.stringify(entry), 'utf8') + 2
    if (used + bytes > MAX_SEARCH_OUT) { truncated = true; break }
    used += bytes; results.push(entry)
  }
  return { results, truncated }
}

const mapRows = (rows: unknown[], urlKey: string, snipKey: string, source: string): WebSearchItem[] =>
  rows.flatMap(r => isRecord(r) && typeof r[urlKey] === 'string' && typeof r.title === 'string'
    ? [{ title: r.title, url: r[urlKey], snippet: typeof r[snipKey] === 'string' ? r[snipKey] : '', source }] : [])

async function searchGitHubPublic(client: PublicWebClient, query: string, limit: number, sig?: AbortSignal): Promise<readonly WebSearchItem[]> {
  const headers = { accept: 'application/vnd.github+json', 'x-github-api-version': '2022-11-28' }, sOpt = sig ? { signal: sig } : {}
  const raw = await fetchJson(client, `https://api.github.com/search/repositories?q=${encodeURIComponent(query)}&per_page=${limit}`, 'api.github.com', 'GitHub search', { headers, ...sOpt })
  const items: WebSearchItem[] = []
  for (const r of isRecord(raw) && Array.isArray(raw.items) ? raw.items : []) {
    if (!isRecord(r) || typeof r.full_name !== 'string' || typeof r.html_url !== 'string') continue
    const meta = [typeof r.stargazers_count === 'number' ? `★${r.stargazers_count}` : '', typeof r.language === 'string' ? r.language : ''].filter(Boolean).join(' · ')
    items.push({ title: r.full_name, url: r.html_url, snippet: [typeof r.description === 'string' ? r.description : '', meta].filter(Boolean).join(' — '), source: 'github' })
  }
  if (items.length < Math.min(3, limit)) {
    try {
      const iRaw = await fetchJson(client, `https://api.github.com/search/issues?q=${encodeURIComponent(query)}&per_page=${Math.max(1, limit - items.length)}`, 'api.github.com', 'GitHub issues', { headers, ...sOpt })
      for (const r of isRecord(iRaw) && Array.isArray(iRaw.items) ? iRaw.items : []) {
        if (isRecord(r) && typeof r.title === 'string' && typeof r.html_url === 'string') {
          items.push({ title: `${typeof r.state === 'string' ? `[${r.state}] ` : ''}${r.title}`, url: r.html_url, snippet: typeof r.body === 'string' ? r.body : '', source: 'github-issues' })
        }
      }
    } catch { /* best-effort */ }
  }
  return items
}

async function searchHackerNews(client: PublicWebClient, query: string, limit: number, sig?: AbortSignal): Promise<readonly WebSearchItem[]> {
  const raw = await fetchJson(client, `https://hn.algolia.com/api/v1/search?query=${encodeURIComponent(query)}&hitsPerPage=${limit}&tags=story`, 'hn.algolia.com', 'HN Algolia', sig ? { signal: sig } : {})
  return (isRecord(raw) && Array.isArray(raw.hits) ? raw.hits : []).flatMap(h => {
    if (!isRecord(h)) return []
    const title = typeof h.title === 'string' ? h.title : typeof h.story_title === 'string' ? h.story_title : ''
    const url = typeof h.url === 'string' && h.url.trim() ? h.url : typeof h.objectID === 'string' && h.objectID ? `https://news.ycombinator.com/item?id=${encodeURIComponent(h.objectID)}` : ''
    if (!title || !url) return []
    const meta = [typeof h.points === 'number' ? `${h.points} pts` : '', typeof h.num_comments === 'number' ? `${h.num_comments} comments` : '', typeof h.author === 'string' ? `by ${h.author}` : ''].filter(Boolean).join(' · ')
    return [{ title, url, snippet: [typeof h.story_text === 'string' ? stripHtmlToText(h.story_text).text : '', meta].filter(Boolean).join(' — '), source: 'hackernews' }]
  })
}

async function searchWikipedia(client: PublicWebClient, query: string, limit: number, sig?: AbortSignal): Promise<readonly WebSearchItem[]> {
  const raw = await fetchJson(client, `https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=${limit}&srsearch=${encodeURIComponent(query)}`, 'en.wikipedia.org', 'Wikipedia search', sig ? { signal: sig } : {})
  const rows = isRecord(raw) && isRecord(raw.query) && Array.isArray(raw.query.search) ? raw.query.search : []
  return rows.flatMap(r => isRecord(r) && typeof r.title === 'string' ? [{
    title: r.title, url: `https://en.wikipedia.org/wiki/${encodeURIComponent(r.title.replace(/ /g, '_'))}`,
    snippet: typeof r.snippet === 'string' ? stripHtmlToText(r.snippet).text : '', source: 'wikipedia',
  }] : [])
}

async function searchDdgLite(client: PublicWebClient, query: string, limit: number, sig?: AbortSignal): Promise<readonly WebSearchItem[]> {
  const { response } = await client.fetch(`https://lite.duckduckgo.com/lite/?q=${encodeURIComponent(query)}`,
    { method: 'GET', headers: { accept: 'text/html', 'user-agent': USER_AGENT }, credentials: 'omit' },
    { allowedDomains: ['lite.duckduckgo.com'], ...(sig ? { signal: sig } : {}) })
  if (response.status === 202 || response.status === 403 || response.status === 429 || !response.ok) { void response.body?.cancel().catch(() => {}); return [] }
  return parseDuckDuckGoLiteHtml(await client.text(response, { signal: sig }), limit)
}

/** Multi-backend SSRF-safe web search for Superagent with zero-config built-in fallbacks. */
export async function superagentWebSearch(input: WebSearchInput, options: WebSearchOptions = {}): Promise<WebSearchResult> {
  options.signal?.throwIfAborted()
  const query = typeof input.query === 'string' ? input.query.trim() : ''
  if (!query || query.length > 500 || /[\0\r\n]/.test(query)) throw new Error('Search query must contain 1..500 single-line characters')
  const topic: WebSearchTopic = input.topic ?? 'general'
  if (topic !== 'general' && topic !== 'news' && topic !== 'github' && topic !== 'docs') throw new Error('Search topic must be one of general, news, github, or docs')
  const limit = input.limit ?? 8
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > 15) throw new Error('Search limit must be an integer from 1 to 15')

  const env = options.env ?? process.env, sig = options.signal, sOpt = sig ? { signal: sig } : {}
  const client = makeClient({ ...(options.fetcher ? { fetcher: options.fetcher } : {}), ...(options.dnsLookup ? { dnsLookup: options.dnsLookup } : {}) })
  const braveKey = env.BRAVE_API_KEY?.trim(), tavilyKey = env.TAVILY_API_KEY?.trim(), serperKey = env.SERPER_API_KEY?.trim()
  const googleKey = env.GOOGLE_API_KEY?.trim(), googleCseId = env.GOOGLE_CSE_ID?.trim()
  const finish = (engine: string, raw: readonly WebSearchItem[], secret?: string): WebSearchResult => ({ query, engine, ...sanitizeItems(raw, limit, secret), untrusted: true })

  try {
    if (braveKey) {
      const raw = await fetchJson(client, `https://api.search.brave.com/res/v1/web/search?q=${encodeURIComponent(query)}&count=${limit}`, 'api.search.brave.com', 'Brave search', { headers: { 'x-subscription-token': braveKey }, ...sOpt })
      return finish('brave', mapRows(isRecord(raw) && isRecord(raw.web) && Array.isArray(raw.web.results) ? raw.web.results : [], 'url', 'description', 'brave'), braveKey)
    }
    if (tavilyKey) {
      const raw = await fetchJson(client, 'https://api.tavily.com/search', 'api.tavily.com', 'Tavily search', {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ api_key: tavilyKey, query, max_results: limit, topic: topic === 'news' ? 'news' : 'general' }), ...sOpt,
      })
      return finish('tavily', mapRows(isRecord(raw) && Array.isArray(raw.results) ? raw.results : [], 'url', 'content', 'tavily'), tavilyKey)
    }
    if (serperKey) {
      const raw = await fetchJson(client, topic === 'news' ? 'https://google.serper.dev/news' : 'https://google.serper.dev/search', 'google.serper.dev', 'Serper search', {
        method: 'POST', headers: { 'content-type': 'application/json', 'x-api-key': serperKey }, body: JSON.stringify({ q: query, num: limit }), ...sOpt,
      })
      return finish('serper', mapRows(isRecord(raw) ? (Array.isArray(raw.news) ? raw.news : Array.isArray(raw.organic) ? raw.organic : []) : [], 'link', 'snippet', 'serper'), serperKey)
    }
    if (googleKey && googleCseId) {
      const raw = await fetchJson(client, `https://www.googleapis.com/customsearch/v1?key=${encodeURIComponent(googleKey)}&cx=${encodeURIComponent(googleCseId)}&q=${encodeURIComponent(query)}&num=${Math.min(limit, 10)}`, 'www.googleapis.com', 'Google CSE', sOpt)
      return finish('google-cse', mapRows(isRecord(raw) && Array.isArray(raw.items) ? raw.items : [], 'link', 'snippet', 'google'), googleKey)
    }
    if (topic === 'github') return finish('github', await searchGitHubPublic(client, query, limit, sig))
    if (topic === 'news') {
      try { const hn = await searchHackerNews(client, query, limit, sig); if (hn.length) return finish('hackernews', hn) } catch (e) { if (sig?.aborted) throw e }
      return finish('duckduckgo-lite', await searchDdgLite(client, query, limit, sig))
    }
    try { const ddg = await searchDdgLite(client, query, limit, sig); if (ddg.length) return finish('duckduckgo-lite', ddg) } catch (e) { if (sig?.aborted) throw e }
    const [wRes, hRes] = await Promise.allSettled([searchWikipedia(client, query, limit, sig), searchHackerNews(client, query, limit, sig)])
    sig?.throwIfAborted()
    const wiki = wRes.status === 'fulfilled' ? wRes.value : [], hn = hRes.status === 'fulfilled' ? hRes.value : []
    const combined: WebSearchItem[] = []
    for (let i = 0; i < Math.max(wiki.length, hn.length) && combined.length < limit * 2; i++) {
      if (wiki[i]) combined.push(wiki[i]!); if (hn[i]) combined.push(hn[i]!)
    }
    return finish(wiki.length && hn.length ? 'wikipedia+hackernews' : wiki.length ? 'wikipedia' : hn.length ? 'hackernews' : 'duckduckgo-lite', combined)
  } catch (error) {
    if (sig?.aborted) throw new Error('Web search cancelled')
    throw new Error(`Web search failed: ${(error instanceof Error ? scrub(error.message, braveKey || tavilyKey || serperKey || googleKey) : 'unavailable').slice(0, 200)}`)
  }
}

/** SSRF-safe public HTTP/HTTPS fetch for Superagent. */
export async function superagentWebFetch(input: WebFetchInput, options: WebFetchOptions = {}): Promise<WebFetchResult> {
  options.signal?.throwIfAborted()
  const rawUrl = typeof input.url === 'string' ? input.url.trim() : ''
  if (!rawUrl || rawUrl.length > 4096 || /[\0\r\n]/.test(rawUrl)) throw new Error('URL must contain 1..4096 single-line characters')
  let parsed: URL
  try { parsed = new URL(rawUrl) } catch { throw new Error('URL must be a valid public http:// or https:// URL') }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') throw new Error(`Refused URL scheme '${parsed.protocol}'; only public http:// and https:// URLs are allowed`)
  const maxBytes = input.max_bytes ?? 16_000
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 256 || maxBytes > 32_768) throw new Error('max_bytes must be an integer from 256 to 32768')
  const client = makeClient({ maxRedirects: 5, ...(options.fetcher ? { fetcher: options.fetcher } : {}), ...(options.dnsLookup ? { dnsLookup: options.dnsLookup } : {}) })
  try {
    const { response, url: finalUrl } = await client.fetch(rawUrl, {
      method: 'GET', credentials: 'omit',
      headers: { accept: 'text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.5', 'user-agent': USER_AGENT },
    }, { ...(options.signal ? { signal: options.signal } : {}) })
    const ctHeader = (response.headers.get('content-type') ?? 'application/octet-stream').trim()
    const mime = (ctHeader.split(';')[0] ?? '').trim().toLowerCase()
    const { text: rawBody, truncated: dlTrunc } = response.body
      ? await readBoundedStream(response.body, MAX_DL, { signal: boundedAbort(options.signal, TIMEOUT_MS), cancelOnTruncate: true })
      : { text: '', truncated: false }
    let title: string | undefined, rendered: string
    if (mime === 'application/json' || mime.endsWith('+json')) { try { rendered = JSON.stringify(JSON.parse(rawBody), null, 2) } catch { rendered = rawBody } }
    else if (mime === 'text/html' || mime === 'application/xhtml+xml' || /^\s*<(?:!doctype\s+html|html)\b/i.test(rawBody)) {
      const ext = stripHtmlToText(rawBody); title = ext.title ? scrub(ext.title) : undefined; rendered = ext.text
    } else rendered = rawBody.trim()
    const clipped = clipUtf8Bytes(scrub(rendered), maxBytes)
    return { url: rawUrl, final_url: finalUrl, status: response.status, content_type: clipText(ctHeader, 120), ...(title ? { title } : {}), text: clipped.text, truncated: dlTrunc || clipped.truncated, untrusted: true }
  } catch (error) {
    if (options.signal?.aborted) throw new Error('Web fetch cancelled')
    throw new Error(`Web fetch refused or failed: ${(error instanceof Error ? scrub(error.message) : 'unavailable').slice(0, 240)}`)
  }
}
