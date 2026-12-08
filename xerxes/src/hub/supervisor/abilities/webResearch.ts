// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../../protocol.js'
import { REDACTED, redactString } from '../../../security/redact.js'
import type { DnsLookup } from '../../../security/urlSafety.js'
import { PublicWebClient, type WebFetch } from '../../../tools/webTools.js'

const SEARCH_TIMEOUT_MS = 10_000
const FETCH_TIMEOUT_MS = 10_000
const MAX_SEARCH_RESPONSE_BYTES = 512 * 1024
const MAX_FETCH_DOWNLOAD_BYTES = 512 * 1024
const MAX_SEARCH_OUTPUT_BYTES = 32 * 1024
const DEFAULT_FETCH_MAX_BYTES = 16_000
const MIN_FETCH_MAX_BYTES = 256
const MAX_FETCH_MAX_BYTES = 32_768
const DEFAULT_SEARCH_LIMIT = 8
const MAX_SEARCH_LIMIT = 15
const MAX_QUERY_CHARS = 500
const MAX_TITLE_CHARS = 240
const MAX_SNIPPET_CHARS = 600
const MAX_URL_CHARS = 2048
const USER_AGENT = 'Xerxes-Superagent-Research/1.0'

export type WebSearchTopic = 'general' | 'news' | 'github' | 'docs'

export interface WebSearchInput {
  readonly query: string
  readonly topic?: WebSearchTopic
  readonly limit?: number
}

export interface WebSearchOptions {
  readonly env?: Readonly<Record<string, string | undefined>>
  readonly fetcher?: WebFetch
  readonly dnsLookup?: DnsLookup
  readonly signal?: AbortSignal
}

export interface WebSearchItem {
  readonly title: string
  readonly url: string
  readonly snippet: string
  readonly source?: string
}

export interface WebSearchResult {
  readonly query: string
  readonly engine: string
  readonly results: readonly WebSearchItem[]
  readonly truncated: boolean
  readonly untrusted: true
}

export interface WebFetchInput {
  readonly url: string
  readonly max_bytes?: number
}

export interface WebFetchOptions {
  readonly fetcher?: WebFetch
  readonly dnsLookup?: DnsLookup
  readonly signal?: AbortSignal
}

export interface WebFetchResult {
  readonly url: string
  readonly final_url: string
  readonly status: number
  readonly content_type: string
  readonly title?: string
  readonly text: string
  readonly truncated: boolean
  readonly untrusted: true
}

function scrubSecret(text: string, secret?: string): string {
  const withoutSecret = secret !== undefined && secret !== '' ? text.replaceAll(secret, REDACTED) : text
  return redactString(withoutSecret).replace(/\0/g, '')
}

function clipChars(text: string, maxChars: number): string {
  const normalized = text.replace(/\s+/g, ' ').trim()
  return normalized.length <= maxChars ? normalized : `${normalized.slice(0, Math.max(0, maxChars - 1))}…`
}

function clipUtf8Bytes(text: string, maxBytes: number): { readonly text: string; readonly truncated: boolean } {
  const buf = Buffer.from(text, 'utf8')
  if (buf.length <= maxBytes) return { text, truncated: false }
  let low = 0
  let high = text.length
  while (low < high) {
    const mid = Math.ceil((low + high) / 2)
    if (Buffer.byteLength(text.slice(0, mid), 'utf8') <= maxBytes) low = mid
    else high = mid - 1
  }
  return { text: text.slice(0, low), truncated: true }
}

const NAMED_ENTITIES: Readonly<Record<string, string>> = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'",
  nbsp: ' ',
  ndash: '–',
  mdash: '—',
  hellip: '…',
  copy: '©',
  reg: '®',
  trade: '™',
  rsquo: '’',
  lsquo: '‘',
  rdquo: '”',
  ldquo: '“',
}

export function decodeHtmlEntities(input: string): string {
  return input.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (match, raw: string) => {
    const lower = raw.toLowerCase()
    if (lower.startsWith('#x')) {
      const code = Number.parseInt(lower.slice(2), 16)
      return Number.isSafeInteger(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : match
    }
    if (lower.startsWith('#')) {
      const code = Number.parseInt(lower.slice(1), 10)
      return Number.isSafeInteger(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : match
    }
    return NAMED_ENTITIES[lower] ?? match
  })
}

export function stripHtmlToText(html: string): { readonly title?: string; readonly text: string } {
  const titleMatch = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(html)
  const rawTitle = titleMatch?.[1] !== undefined ? clipChars(decodeHtmlEntities(titleMatch[1].replace(/<[^>]+>/g, ' ')), MAX_TITLE_CHARS) : undefined
  const title = rawTitle !== undefined && rawTitle !== '' ? rawTitle : undefined

  const stripped = html
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/<(script|style|noscript|svg|template)\b[^>]*>[\s\S]*?<\/\1>/gi, ' ')
    .replace(/<(?:br|hr)\s*\/?>/gi, '\n')
    .replace(/<\/(?:p|div|li|tr|h[1-6]|section|article|header|footer|aside|blockquote|pre)>/gi, '\n')
    .replace(/<[^>]+>/g, ' ')

  const decoded = decodeHtmlEntities(stripped)
  const lines = decoded
    .split(/\r?\n/)
    .map(line => line.replace(/[ \t\f\v]+/g, ' ').trim())
  const compacted: string[] = []
  let blankStreak = 0
  for (const line of lines) {
    if (line === '') {
      blankStreak += 1
      if (blankStreak <= 1 && compacted.length > 0) compacted.push('')
    } else {
      blankStreak = 0
      compacted.push(line)
    }
  }
  const text = compacted.join('\n').trim()
  return { ...(title === undefined ? {} : { title }), text }
}

function normalizeResultUrl(rawUrl: string): string | undefined {
  const trimmed = decodeHtmlEntities(rawUrl).trim()
  if (trimmed === '') return undefined
  let candidate = trimmed
  // Decode DuckDuckGo redirect links (`//duckduckgo.com/l/?uddg=...` or `/l/?uddg=...`)
  if (candidate.startsWith('//')) candidate = `https:${candidate}`
  else if (candidate.startsWith('/l/?')) candidate = `https://duckduckgo.com${candidate}`
  try {
    const parsed = new URL(candidate)
    if ((parsed.hostname === 'duckduckgo.com' || parsed.hostname.endsWith('.duckduckgo.com')) && parsed.pathname === '/l/') {
      const uddg = parsed.searchParams.get('uddg')
      if (uddg !== null && uddg.trim() !== '') {
        candidate = uddg.trim()
      }
    }
    const finalParsed = new URL(candidate)
    if (finalParsed.protocol !== 'http:' && finalParsed.protocol !== 'https:') return undefined
    const serialized = finalParsed.toString()
    return serialized.length <= MAX_URL_CHARS ? serialized : undefined
  } catch {
    return undefined
  }
}

export function parseDuckDuckGoLiteHtml(html: string, limit: number): readonly WebSearchItem[] {
  const linkRe = /<a\b[^>]*class=["'][^"']*result-link[^"']*["'][^>]*href=["']([^"']+)["'][^>]*>([\s\S]*?)<\/a>|<a\b[^>]*href=["']([^"']+)["'][^>]*class=["'][^"']*result-link[^"']*["'][^>]*>([\s\S]*?)<\/a>/gi
  const snippetRe = /<td\b[^>]*class=["'][^"']*result-snippet[^"']*["'][^>]*>([\s\S]*?)<\/td>/gi

  const links: { url: string; title: string; index: number }[] = []
  let match: RegExpExecArray | null
  while ((match = linkRe.exec(html)) !== null) {
    const rawHref = match[1] ?? match[3] ?? ''
    const rawTitle = match[2] ?? match[4] ?? ''
    const url = normalizeResultUrl(rawHref)
    const title = clipChars(decodeHtmlEntities(rawTitle.replace(/<[^>]+>/g, ' ')), MAX_TITLE_CHARS)
    if (url !== undefined && title !== '') {
      links.push({ url, title, index: match.index })
    }
  }

  const snippets: { text: string; index: number }[] = []
  while ((match = snippetRe.exec(html)) !== null) {
    const rawSnippet = match[1] ?? ''
    const text = clipChars(decodeHtmlEntities(rawSnippet.replace(/<[^>]+>/g, ' ')), MAX_SNIPPET_CHARS)
    snippets.push({ text, index: match.index })
  }

  const items: WebSearchItem[] = []
  const seen = new Set<string>()
  for (let i = 0; i < links.length && items.length < limit; i++) {
    const link = links[i]!
    if (seen.has(link.url)) continue
    seen.add(link.url)
    const nextLinkIndex = links[i + 1]?.index ?? Number.POSITIVE_INFINITY
    const matchedSnippet = snippets.find(s => s.index > link.index && s.index < nextLinkIndex)
    items.push({
      title: link.title,
      url: link.url,
      snippet: matchedSnippet?.text ?? '',
      source: 'duckduckgo',
    })
  }
  return items
}

function makeClient(options: { readonly fetcher?: WebFetch; readonly dnsLookup?: DnsLookup; readonly maxRedirects?: number; readonly maxResponseBytes?: number; readonly timeoutMs?: number }): PublicWebClient {
  return new PublicWebClient({
    maxRedirects: options.maxRedirects ?? 3,
    maxResponseBytes: options.maxResponseBytes ?? MAX_SEARCH_RESPONSE_BYTES,
    timeoutMs: options.timeoutMs ?? SEARCH_TIMEOUT_MS,
    ...(options.fetcher === undefined ? {} : { fetcher: options.fetcher }),
    ...(options.dnsLookup === undefined ? {} : { urlSafety: { dnsLookup: options.dnsLookup } }),
  })
}

async function readBoundedResponse(
  response: Response,
  maxBytes: number,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<{ readonly text: string; readonly truncated: boolean }> {
  signal?.throwIfAborted()
  const body = response.body
  if (body === null) return { text: '', truncated: false }
  const deadline = AbortSignal.timeout(timeoutMs)
  const bounded = signal === undefined ? deadline : AbortSignal.any([signal, deadline])
  const reader = body.getReader()
  const onAbort = () => {
    void reader.cancel().catch(() => {})
  }
  bounded.addEventListener('abort', onAbort, { once: true })
  if (bounded.aborted) onAbort()
  const chunks: Uint8Array[] = []
  let used = 0
  let truncated = false
  try {
    while (true) {
      bounded.throwIfAborted()
      const { done, value } = await reader.read()
      if (done) break
      const remaining = Math.max(0, maxBytes - used)
      if (remaining > 0) {
        const slice = value.subarray(0, remaining)
        chunks.push(slice)
        used += slice.byteLength
      }
      if (value.byteLength > remaining) {
        truncated = true
        await reader.cancel().catch(() => {})
        break
      }
    }
    bounded.throwIfAborted()
    return { text: Buffer.concat(chunks).toString('utf8'), truncated }
  } finally {
    bounded.removeEventListener('abort', onAbort)
    reader.releaseLock()
  }
}

function sanitizeSearchItems(
  items: readonly WebSearchItem[],
  limit: number,
  secret?: string,
): { readonly results: readonly WebSearchItem[]; readonly truncated: boolean } {
  const results: WebSearchItem[] = []
  const seen = new Set<string>()
  let truncated = items.length > limit
  let usedBytes = 256 // reserve envelope overhead

  for (const raw of items) {
    if (results.length >= limit) {
      truncated = true
      break
    }
    const url = normalizeResultUrl(scrubSecret(raw.url, secret))
    const title = clipChars(scrubSecret(raw.title, secret), MAX_TITLE_CHARS)
    const snippet = clipChars(scrubSecret(raw.snippet, secret), MAX_SNIPPET_CHARS)
    if (url === undefined || title === '' || seen.has(url)) continue
    seen.add(url)
    const entry: WebSearchItem = {
      title,
      url,
      snippet,
      ...(raw.source === undefined ? {} : { source: raw.source }),
    }
    const entryBytes = Buffer.byteLength(JSON.stringify(entry), 'utf8') + 2
    if (usedBytes + entryBytes > MAX_SEARCH_OUTPUT_BYTES) {
      truncated = true
      break
    }
    usedBytes += entryBytes
    results.push(entry)
  }
  return { results, truncated }
}

async function searchBrave(client: PublicWebClient, query: string, limit: number, apiKey: string, signal?: AbortSignal): Promise<readonly WebSearchItem[]> {
  const url = `https://api.search.brave.com/res/v1/web/search?q=${encodeURIComponent(query)}&count=${limit}`
  const { response } = await client.fetch(
    url,
    { method: 'GET', headers: { accept: 'application/json', 'x-subscription-token': apiKey, 'user-agent': USER_AGENT }, credentials: 'omit' },
    { allowedDomains: ['api.search.brave.com'], ...(signal === undefined ? {} : { signal }) },
  )
  if (!response.ok) {
    void response.body?.cancel().catch(() => {})
    throw new Error(`Brave search HTTP ${response.status}`)
  }
  const raw: unknown = JSON.parse(await client.text(response, { signal }))
  const web = isRecord(raw) && isRecord(raw.web) ? raw.web : undefined
  const rows = web !== undefined && Array.isArray(web.results) ? web.results : []
  const items: WebSearchItem[] = []
  for (const row of rows) {
    if (!isRecord(row)) continue
    if (typeof row.url !== 'string' || typeof row.title !== 'string') continue
    items.push({
      title: row.title,
      url: row.url,
      snippet: typeof row.description === 'string' ? row.description : '',
      source: 'brave',
    })
  }
  return items
}

async function searchTavily(
  client: PublicWebClient,
  query: string,
  topic: WebSearchTopic,
  limit: number,
  apiKey: string,
  signal?: AbortSignal,
): Promise<readonly WebSearchItem[]> {
  const { response } = await client.fetch(
    'https://api.tavily.com/search',
    {
      method: 'POST',
      headers: { accept: 'application/json', 'content-type': 'application/json', 'user-agent': USER_AGENT },
      credentials: 'omit',
      body: JSON.stringify({
        api_key: apiKey,
        query,
        max_results: limit,
        topic: topic === 'news' ? 'news' : 'general',
      }),
    },
    { allowedDomains: ['api.tavily.com'], ...(signal === undefined ? {} : { signal }) },
  )
  if (!response.ok) {
    void response.body?.cancel().catch(() => {})
    throw new Error(`Tavily search HTTP ${response.status}`)
  }
  const raw: unknown = JSON.parse(await client.text(response, { signal }))
  const rows = isRecord(raw) && Array.isArray(raw.results) ? raw.results : []
  const items: WebSearchItem[] = []
  for (const row of rows) {
    if (!isRecord(row)) continue
    if (typeof row.url !== 'string' || typeof row.title !== 'string') continue
    items.push({
      title: row.title,
      url: row.url,
      snippet: typeof row.content === 'string' ? row.content : '',
      source: 'tavily',
    })
  }
  return items
}

async function searchSerper(
  client: PublicWebClient,
  query: string,
  topic: WebSearchTopic,
  limit: number,
  apiKey: string,
  signal?: AbortSignal,
): Promise<readonly WebSearchItem[]> {
  const endpoint = topic === 'news' ? 'https://google.serper.dev/news' : 'https://google.serper.dev/search'
  const { response } = await client.fetch(
    endpoint,
    {
      method: 'POST',
      headers: { accept: 'application/json', 'content-type': 'application/json', 'x-api-key': apiKey, 'user-agent': USER_AGENT },
      credentials: 'omit',
      body: JSON.stringify({ q: query, num: limit }),
    },
    { allowedDomains: ['google.serper.dev'], ...(signal === undefined ? {} : { signal }) },
  )
  if (!response.ok) {
    void response.body?.cancel().catch(() => {})
    throw new Error(`Serper search HTTP ${response.status}`)
  }
  const raw: unknown = JSON.parse(await client.text(response, { signal }))
  const rows = isRecord(raw)
    ? (Array.isArray(raw.news) ? raw.news : Array.isArray(raw.organic) ? raw.organic : [])
    : []
  const items: WebSearchItem[] = []
  for (const row of rows) {
    if (!isRecord(row)) continue
    if (typeof row.link !== 'string' || typeof row.title !== 'string') continue
    items.push({
      title: row.title,
      url: row.link,
      snippet: typeof row.snippet === 'string' ? row.snippet : '',
      source: 'serper',
    })
  }
  return items
}

async function searchGoogleCse(
  client: PublicWebClient,
  query: string,
  limit: number,
  apiKey: string,
  cseId: string,
  signal?: AbortSignal,
): Promise<readonly WebSearchItem[]> {
  const num = Math.min(limit, 10)
  const url = `https://www.googleapis.com/customsearch/v1?key=${encodeURIComponent(apiKey)}&cx=${encodeURIComponent(cseId)}&q=${encodeURIComponent(query)}&num=${num}`
  const { response } = await client.fetch(
    url,
    { method: 'GET', headers: { accept: 'application/json', 'user-agent': USER_AGENT }, credentials: 'omit' },
    { allowedDomains: ['www.googleapis.com'], ...(signal === undefined ? {} : { signal }) },
  )
  if (!response.ok) {
    void response.body?.cancel().catch(() => {})
    throw new Error(`Google CSE HTTP ${response.status}`)
  }
  const raw: unknown = JSON.parse(await client.text(response, { signal }))
  const rows = isRecord(raw) && Array.isArray(raw.items) ? raw.items : []
  const items: WebSearchItem[] = []
  for (const row of rows) {
    if (!isRecord(row)) continue
    if (typeof row.link !== 'string' || typeof row.title !== 'string') continue
    items.push({
      title: row.title,
      url: row.link,
      snippet: typeof row.snippet === 'string' ? row.snippet : '',
      source: 'google',
    })
  }
  return items
}

async function searchGitHubPublic(client: PublicWebClient, query: string, limit: number, signal?: AbortSignal): Promise<readonly WebSearchItem[]> {
  const headers: Record<string, string> = {
    accept: 'application/vnd.github+json',
    'x-github-api-version': '2022-11-28',
    'user-agent': USER_AGENT,
  }
  const repoUrl = `https://api.github.com/search/repositories?q=${encodeURIComponent(query)}&per_page=${limit}`
  const { response } = await client.fetch(
    repoUrl,
    { method: 'GET', headers, credentials: 'omit' },
    { allowedDomains: ['api.github.com'], ...(signal === undefined ? {} : { signal }) },
  )
  if (!response.ok) {
    void response.body?.cancel().catch(() => {})
    throw new Error(`GitHub search HTTP ${response.status}`)
  }
  const raw: unknown = JSON.parse(await client.text(response, { signal }))
  const rows = isRecord(raw) && Array.isArray(raw.items) ? raw.items : []
  const items: WebSearchItem[] = []
  for (const row of rows) {
    if (!isRecord(row)) continue
    if (typeof row.full_name !== 'string' || typeof row.html_url !== 'string') continue
    const desc = typeof row.description === 'string' ? row.description : ''
    const stars = typeof row.stargazers_count === 'number' ? `★${row.stargazers_count}` : ''
    const lang = typeof row.language === 'string' ? row.language : ''
    const meta = [stars, lang].filter(Boolean).join(' · ')
    items.push({
      title: row.full_name,
      url: row.html_url,
      snippet: [desc, meta].filter(Boolean).join(' — '),
      source: 'github',
    })
  }
  if (items.length < Math.min(3, limit)) {
    try {
      const issueUrl = `https://api.github.com/search/issues?q=${encodeURIComponent(query)}&per_page=${Math.max(1, limit - items.length)}`
      const { response: issueResponse } = await client.fetch(
        issueUrl,
        { method: 'GET', headers, credentials: 'omit' },
        { allowedDomains: ['api.github.com'], ...(signal === undefined ? {} : { signal }) },
      )
      if (issueResponse.ok) {
        const issueRaw: unknown = JSON.parse(await client.text(issueResponse, { signal }))
        const issueRows = isRecord(issueRaw) && Array.isArray(issueRaw.items) ? issueRaw.items : []
        for (const row of issueRows) {
          if (!isRecord(row) || typeof row.title !== 'string' || typeof row.html_url !== 'string') continue
          const state = typeof row.state === 'string' ? `[${row.state}] ` : ''
          const body = typeof row.body === 'string' ? row.body : ''
          items.push({
            title: `${state}${row.title}`,
            url: row.html_url,
            snippet: body,
            source: 'github-issues',
          })
        }
      } else {
        void issueResponse.body?.cancel().catch(() => {})
      }
    } catch {
      // Secondary issue lookup is best-effort.
    }
  }
  return items
}

async function searchHackerNews(client: PublicWebClient, query: string, limit: number, signal?: AbortSignal): Promise<readonly WebSearchItem[]> {
  const url = `https://hn.algolia.com/api/v1/search?query=${encodeURIComponent(query)}&hitsPerPage=${limit}&tags=story`
  const { response } = await client.fetch(
    url,
    { method: 'GET', headers: { accept: 'application/json', 'user-agent': USER_AGENT }, credentials: 'omit' },
    { allowedDomains: ['hn.algolia.com'], ...(signal === undefined ? {} : { signal }) },
  )
  if (!response.ok) {
    void response.body?.cancel().catch(() => {})
    throw new Error(`HN Algolia HTTP ${response.status}`)
  }
  const raw: unknown = JSON.parse(await client.text(response, { signal }))
  const hits = isRecord(raw) && Array.isArray(raw.hits) ? raw.hits : []
  const items: WebSearchItem[] = []
  for (const hit of hits) {
    if (!isRecord(hit)) continue
    const title = typeof hit.title === 'string' ? hit.title : typeof hit.story_title === 'string' ? hit.story_title : ''
    const objectId = typeof hit.objectID === 'string' ? hit.objectID : ''
    const targetUrl = typeof hit.url === 'string' && hit.url.trim() !== ''
      ? hit.url
      : objectId !== ''
        ? `https://news.ycombinator.com/item?id=${encodeURIComponent(objectId)}`
        : ''
    if (title === '' || targetUrl === '') continue
    const points = typeof hit.points === 'number' ? `${hit.points} pts` : ''
    const comments = typeof hit.num_comments === 'number' ? `${hit.num_comments} comments` : ''
    const author = typeof hit.author === 'string' ? `by ${hit.author}` : ''
    const rawStory = typeof hit.story_text === 'string' ? stripHtmlToText(hit.story_text).text : ''
    const snippet = [rawStory, [points, comments, author].filter(Boolean).join(' · ')].filter(Boolean).join(' — ')
    items.push({ title, url: targetUrl, snippet, source: 'hackernews' })
  }
  return items
}

async function searchWikipedia(client: PublicWebClient, query: string, limit: number, signal?: AbortSignal): Promise<readonly WebSearchItem[]> {
  const url = `https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=${limit}&srsearch=${encodeURIComponent(query)}`
  const { response } = await client.fetch(
    url,
    { method: 'GET', headers: { accept: 'application/json', 'user-agent': USER_AGENT }, credentials: 'omit' },
    { allowedDomains: ['en.wikipedia.org'], ...(signal === undefined ? {} : { signal }) },
  )
  if (!response.ok) {
    void response.body?.cancel().catch(() => {})
    throw new Error(`Wikipedia search HTTP ${response.status}`)
  }
  const raw: unknown = JSON.parse(await client.text(response, { signal }))
  const queryObj = isRecord(raw) && isRecord(raw.query) ? raw.query : undefined
  const rows = queryObj !== undefined && Array.isArray(queryObj.search) ? queryObj.search : []
  const items: WebSearchItem[] = []
  for (const row of rows) {
    if (!isRecord(row) || typeof row.title !== 'string') continue
    const slug = encodeURIComponent(row.title.replace(/ /g, '_'))
    const snippet = typeof row.snippet === 'string' ? stripHtmlToText(row.snippet).text : ''
    items.push({
      title: row.title,
      url: `https://en.wikipedia.org/wiki/${slug}`,
      snippet,
      source: 'wikipedia',
    })
  }
  return items
}

async function searchDuckDuckGoLite(client: PublicWebClient, query: string, limit: number, signal?: AbortSignal): Promise<readonly WebSearchItem[]> {
  const url = `https://lite.duckduckgo.com/lite/?q=${encodeURIComponent(query)}`
  const { response } = await client.fetch(
    url,
    { method: 'GET', headers: { accept: 'text/html', 'user-agent': USER_AGENT }, credentials: 'omit' },
    { allowedDomains: ['lite.duckduckgo.com'], ...(signal === undefined ? {} : { signal }) },
  )
  if (response.status === 202 || response.status === 403 || response.status === 429 || !response.ok) {
    void response.body?.cancel().catch(() => {})
    return []
  }
  const html = await client.text(response, { signal })
  return parseDuckDuckGoLiteHtml(html, limit)
}

/**
 * Multi-backend SSRF-safe web search for Superagent with zero-config built-in fallbacks.
 * Returns bounded (`<= 32 KiB`), redacted, `untrusted: true` search results.
 */
export async function superagentWebSearch(input: WebSearchInput, options: WebSearchOptions = {}): Promise<WebSearchResult> {
  options.signal?.throwIfAborted()
  const query = typeof input.query === 'string' ? input.query.trim() : ''
  if (query === '' || query.length > MAX_QUERY_CHARS || /[\0\r\n]/.test(query)) {
    throw new Error(`Search query must contain 1..${MAX_QUERY_CHARS} single-line characters`)
  }
  const topic: WebSearchTopic = input.topic ?? 'general'
  if (topic !== 'general' && topic !== 'news' && topic !== 'github' && topic !== 'docs') {
    throw new Error('Search topic must be one of general, news, github, or docs')
  }
  const limit = input.limit ?? DEFAULT_SEARCH_LIMIT
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > MAX_SEARCH_LIMIT) {
    throw new Error(`Search limit must be an integer from 1 to ${MAX_SEARCH_LIMIT}`)
  }

  const env = options.env ?? process.env
  const client = makeClient({
    ...(options.fetcher === undefined ? {} : { fetcher: options.fetcher }),
    ...(options.dnsLookup === undefined ? {} : { dnsLookup: options.dnsLookup }),
  })
  const signal = options.signal

  const braveKey = env.BRAVE_API_KEY?.trim()
  const tavilyKey = env.TAVILY_API_KEY?.trim()
  const serperKey = env.SERPER_API_KEY?.trim()
  const googleKey = env.GOOGLE_API_KEY?.trim()
  const googleCseId = env.GOOGLE_CSE_ID?.trim()

  const finish = (engine: string, rawItems: readonly WebSearchItem[], secret?: string): WebSearchResult => {
    const { results, truncated } = sanitizeSearchItems(rawItems, limit, secret)
    return { query, engine, results, truncated, untrusted: true }
  }

  try {
    if (braveKey) {
      return finish('brave', await searchBrave(client, query, limit, braveKey, signal), braveKey)
    }
    if (tavilyKey) {
      return finish('tavily', await searchTavily(client, query, topic, limit, tavilyKey, signal), tavilyKey)
    }
    if (serperKey) {
      return finish('serper', await searchSerper(client, query, topic, limit, serperKey, signal), serperKey)
    }
    if (googleKey && googleCseId) {
      return finish('google-cse', await searchGoogleCse(client, query, limit, googleKey, googleCseId, signal), googleKey)
    }

    // Zero-config built-in fallbacks (no API keys required)
    if (topic === 'github') {
      return finish('github', await searchGitHubPublic(client, query, limit, signal))
    }

    if (topic === 'news') {
      try {
        const hnItems = await searchHackerNews(client, query, limit, signal)
        if (hnItems.length > 0) return finish('hackernews', hnItems)
      } catch (error) {
        if (signal?.aborted) throw error
      }
      const ddgItems = await searchDuckDuckGoLite(client, query, limit, signal)
      return finish('duckduckgo-lite', ddgItems)
    }

    // General & Docs: try DuckDuckGo Lite first, then fall back to Wikipedia + HN Algolia in parallel
    try {
      const ddgItems = await searchDuckDuckGoLite(client, query, limit, signal)
      if (ddgItems.length > 0) return finish('duckduckgo-lite', ddgItems)
    } catch (error) {
      if (signal?.aborted) throw error
    }

    const [wikiOutcome, hnOutcome] = await Promise.allSettled([
      searchWikipedia(client, query, limit, signal),
      searchHackerNews(client, query, limit, signal),
    ])
    signal?.throwIfAborted()
    const wikiItems = wikiOutcome.status === 'fulfilled' ? wikiOutcome.value : []
    const hnItems = hnOutcome.status === 'fulfilled' ? hnOutcome.value : []
    const combined: WebSearchItem[] = []
    const maxLen = Math.max(wikiItems.length, hnItems.length)
    for (let i = 0; i < maxLen && combined.length < limit * 2; i++) {
      if (wikiItems[i] !== undefined) combined.push(wikiItems[i]!)
      if (hnItems[i] !== undefined) combined.push(hnItems[i]!)
    }
    const engine = wikiItems.length > 0 && hnItems.length > 0
      ? 'wikipedia+hackernews'
      : wikiItems.length > 0
        ? 'wikipedia'
        : hnItems.length > 0
          ? 'hackernews'
          : 'duckduckgo-lite'
    return finish(engine, combined)
  } catch (error) {
    if (signal?.aborted) throw new Error('Web search cancelled')
    const message = error instanceof Error ? scrubSecret(error.message, braveKey || tavilyKey || serperKey || googleKey) : 'unavailable'
    throw new Error(`Web search failed: ${message.slice(0, 200)}`)
  }
}

/**
 * SSRF-safe public HTTP/HTTPS fetch for Superagent.
 * Downloads up to 512 KiB (10s timeout), converts HTML to clean text or formats JSON,
 * bounds output to `max_bytes` (default 16_000, max 32_768), redacts secrets, and tags `untrusted: true`.
 */
export async function superagentWebFetch(input: WebFetchInput, options: WebFetchOptions = {}): Promise<WebFetchResult> {
  options.signal?.throwIfAborted()
  const rawUrl = typeof input.url === 'string' ? input.url.trim() : ''
  if (rawUrl === '' || rawUrl.length > 4096 || /[\0\r\n]/.test(rawUrl)) {
    throw new Error('URL must contain 1..4096 single-line characters')
  }
  let parsed: URL
  try {
    parsed = new URL(rawUrl)
  } catch {
    throw new Error('URL must be a valid public http:// or https:// URL')
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Refused URL scheme '${parsed.protocol}'; only public http:// and https:// URLs are allowed`)
  }

  const maxBytes = input.max_bytes ?? DEFAULT_FETCH_MAX_BYTES
  if (!Number.isSafeInteger(maxBytes) || maxBytes < MIN_FETCH_MAX_BYTES || maxBytes > MAX_FETCH_MAX_BYTES) {
    throw new Error(`max_bytes must be an integer from ${MIN_FETCH_MAX_BYTES} to ${MAX_FETCH_MAX_BYTES}`)
  }

  const client = makeClient({
    maxRedirects: 5,
    maxResponseBytes: MAX_FETCH_DOWNLOAD_BYTES,
    timeoutMs: FETCH_TIMEOUT_MS,
    ...(options.fetcher === undefined ? {} : { fetcher: options.fetcher }),
    ...(options.dnsLookup === undefined ? {} : { dnsLookup: options.dnsLookup }),
  })

  try {
    const { response, url: finalUrl } = await client.fetch(
      rawUrl,
      {
        method: 'GET',
        headers: {
          accept: 'text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.5',
          'user-agent': USER_AGENT,
        },
        credentials: 'omit',
      },
      { ...(options.signal === undefined ? {} : { signal: options.signal }) },
    )
    const contentTypeHeader = (response.headers.get('content-type') ?? 'application/octet-stream').trim()
    const contentType = clipChars(contentTypeHeader, 120)
    const mime = (contentTypeHeader.split(';')[0] ?? '').trim().toLowerCase()

    const { text: rawBody, truncated: downloadTruncated } = await readBoundedResponse(
      response,
      MAX_FETCH_DOWNLOAD_BYTES,
      FETCH_TIMEOUT_MS,
      options.signal,
    )

    let title: string | undefined
    let rendered: string
    if (mime === 'application/json' || mime.endsWith('+json')) {
      try {
        rendered = JSON.stringify(JSON.parse(rawBody), null, 2)
      } catch {
        rendered = rawBody
      }
    } else if (mime === 'text/html' || mime === 'application/xhtml+xml' || /^\s*<(?:!doctype\s+html|html)\b/i.test(rawBody)) {
      const extracted = stripHtmlToText(rawBody)
      title = extracted.title === undefined ? undefined : scrubSecret(extracted.title)
      rendered = extracted.text
    } else {
      rendered = rawBody.trim()
    }

    const redacted = scrubSecret(rendered)
    const clipped = clipUtf8Bytes(redacted, maxBytes)
    return {
      url: rawUrl,
      final_url: finalUrl,
      status: response.status,
      content_type: contentType,
      ...(title === undefined ? {} : { title }),
      text: clipped.text,
      truncated: downloadTruncated || clipped.truncated,
      untrusted: true,
    }
  } catch (error) {
    if (options.signal?.aborted) throw new Error('Web fetch cancelled')
    const message = error instanceof Error ? scrubSecret(error.message) : 'unavailable'
    throw new Error(`Web fetch refused or failed: ${message.slice(0, 240)}`)
  }
}
