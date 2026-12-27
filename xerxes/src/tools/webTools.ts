// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ClientError, ConfigurationError, ValidationError, XerxesTimeoutError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { checkUrl, checkUrlDns, type UrlSafetyDecision, type UrlSafetyOptions } from '../security/urlSafety.js'
import { isJsonObject, type JsonObject, type JsonValue, type ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalInteger, optionalString, requiredString } from './inputs.js'
import { PdfTextError, pdfTextView, readPdfText } from './pdfText.js'
import { sBool, sEnum, sInt, sRec, sStr, toolDef } from './schemaKit.js'
import { DEFAULT_SOURCE_SESSION, getSourceLog } from './sourceLog.js'

const DEFAULT_TIMEOUT_MS = 30_000, MAX_TIMEOUT_MS = 300_000
const DEFAULT_MAX_REDIRECTS = 5, MAX_REDIRECTS = 10
const DEFAULT_MAX_RESPONSE_BYTES = 1_000_000, MAX_RESPONSE_BYTES = 10_000_000
const MAX_SCRAPED_CONTENT_CHARS = 10_000, MAX_RSS_CONTENT_CHARS = 5_000
const MAX_LINKS = 100, MAX_IMAGES = 50, MAX_RSS_ITEMS = 100
const HTTP_METHODS = ['GET', 'POST', 'PUT', 'DELETE', 'PATCH', 'HEAD', 'OPTIONS'] as const
const SENSITIVE_RESPONSE_HEADERS = new Set(['set-cookie', 'set-cookie2', 'proxy-authenticate'])
const RESTRICTED_REQUEST_HEADERS = new Set(['connection', 'content-length', 'host', 'transfer-encoding', 'upgrade'])
const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308])
const HTML_ENTITIES: Readonly<Record<string, string>> = { amp: '&', apos: "'", gt: '>', lt: '<', nbsp: ' ', quot: '"' }
const UTF8_DECODER = new TextDecoder()
const TEXT_TAG_RE_CACHE = new Map<string, RegExp>()

export type WebFetch = (url: string, init: RequestInit) => Promise<Response>
export interface PublicWebClientOptions { readonly fetcher?: WebFetch; readonly maxRedirects?: number; readonly maxResponseBytes?: number; readonly timeoutMs?: number; readonly urlSafety?: UrlSafetyOptions }
export interface PublicFetchOptions { readonly allowedDomains?: readonly string[]; readonly signal?: AbortSignal; readonly timeoutMs?: number }
export interface PublicTextOptions { readonly signal?: AbortSignal | undefined; readonly timeoutMs?: number | undefined }
export interface PublicFetchResponse { readonly response: Response; readonly url: string }
export interface ApiRequest { readonly data?: string; readonly headers?: Readonly<Record<string, string>>; readonly jsonData?: JsonObject; readonly method?: string; readonly params?: Readonly<Record<string, JsonValue>>; readonly timeoutMs?: number; readonly url: string }
export interface ApiResponse { readonly headers: Readonly<Record<string, string>>; readonly json?: JsonValue; readonly statusCode: number; readonly text?: string; readonly url: string }
export interface WebScrapeRequest { readonly allowedDomains?: readonly string[]; readonly cleanText?: boolean; readonly extractImages?: boolean; readonly extractLinks?: boolean; readonly selector?: string; readonly sessionId?: string; readonly timeoutMs?: number; readonly url: string }
export interface ScrapedLink { readonly text: string; readonly url: string }
export interface ScrapedImage { readonly alt: string; readonly src: string }
export interface ScrapedWebPage { readonly content?: string; readonly images?: readonly ScrapedImage[]; readonly links?: readonly ScrapedLink[]; readonly meta: Readonly<Record<string, string>>; readonly selectedContent?: readonly string[]; readonly statusCode: number; readonly title: string | null; readonly url: string }
export interface RssFeedItem { readonly author: string; readonly content?: string; readonly link: string; readonly published: string; readonly tags: readonly string[]; readonly title: string }
export interface RssFeed { readonly description: string; readonly items: readonly RssFeedItem[]; readonly link: string; readonly title: string; readonly updated: string }
export interface RssRequest { readonly feedUrl: string; readonly includeContent?: boolean; readonly maxItems?: number; readonly timeoutMs?: number }
export interface UrlAnalysis {
  readonly availabilityError?: string; readonly description?: string; readonly domain: string; readonly domainName?: string
  readonly finalUrl?: string; readonly fragment: string; readonly isAvailable?: boolean; readonly isFetchable: boolean
  readonly isValid: boolean; readonly openGraph?: Readonly<Record<string, string>>; readonly params: string; readonly path: string
  readonly query: string; readonly safetyReason?: string; readonly scheme: string; readonly statusCode?: number
  readonly subdomain?: string; readonly title?: string | null; readonly tld?: string; readonly url: string
}
export interface UrlAnalysisRequest { readonly allowedDomains?: readonly string[]; readonly checkAvailability?: boolean; readonly extractMetadata?: boolean; readonly sessionId?: string; readonly timeoutMs?: number; readonly url: string }
export interface RegisterWebToolsOptions { readonly allowedDomains?: readonly string[] }

const responseReadDeadlines = new WeakMap<object, { readonly deadline: number; readonly timeoutMs: number }>()
const cancelBody = (res: Response): void => { void res.body?.cancel().catch(() => {}) }

/** HTTP-only client that blocks private URLs (literal IPs and DNS answers) and rechecks every redirect target. */
export class PublicWebClient {
  private readonly fetcher: WebFetch
  private readonly maxRedirects: number
  private readonly maxResponseBytes: number
  private readonly timeoutMs: number
  private readonly urlSafety: UrlSafetyOptions

  constructor(options: PublicWebClientOptions = {}) {
    this.fetcher = options.fetcher ?? ((url, init) => fetch(url, init))
    this.maxRedirects = boundedInt(options.maxRedirects ?? DEFAULT_MAX_REDIRECTS, 'maxRedirects', 0, MAX_REDIRECTS)
    this.maxResponseBytes = boundedInt(options.maxResponseBytes ?? DEFAULT_MAX_RESPONSE_BYTES, 'maxResponseBytes', 1, MAX_RESPONSE_BYTES)
    this.timeoutMs = boundedInt(options.timeoutMs ?? DEFAULT_TIMEOUT_MS, 'timeoutMs', 1, MAX_TIMEOUT_MS)
    this.urlSafety = options.urlSafety ?? {}
  }

  async fetch(url: string, init: RequestInit = {}, options: PublicFetchOptions = {}): Promise<PublicFetchResponse> {
    enforceDomainAllowlist(url, options.allowedDomains)
    const { signal: initSignal, ...requestBase } = init
    const signal = options.signal ?? initSignal ?? undefined
    const timeoutMs = boundedInt(options.timeoutMs ?? this.timeoutMs, 'timeoutMs', 1, MAX_TIMEOUT_MS)
    const deadline = Date.now() + timeoutMs
    let current = await runWithTimeout(() => assertPublicHttpUrl(url, this.urlSafety), remainingMs(deadline, 'web request', timeoutMs), signal)
    const method = (requestBase.method ?? 'GET').toUpperCase()
    let redirectCount = 0, currentOrigin = current.origin, crossOrigin = false

    while (true) {
      const reqInit: RequestInit = crossOrigin ? { method, redirect: 'manual' } : { ...requestBase, redirect: 'manual' }
      const response = await runWithTimeout(
        reqSignal => this.fetcher(current.href, { ...reqInit, signal: reqSignal }),
        remainingMs(deadline, 'web request', timeoutMs),
        signal,
      )
      const location = REDIRECT_STATUSES.has(response.status) && (method === 'GET' || method === 'HEAD') ? response.headers.get('location') : null
      if (!location) { responseReadDeadlines.set(response, { deadline, timeoutMs }); return { response, url: current.href } }
      cancelBody(response)
      if (redirectCount >= this.maxRedirects) throw new ClientError('web', `redirect limit of ${this.maxRedirects} exceeded`)
      const prevProtocol = current.protocol
      const nextUrl = new URL(location, current.href).href
      enforceDomainAllowlist(nextUrl, options.allowedDomains)
      current = await runWithTimeout(() => assertPublicHttpUrl(nextUrl, this.urlSafety), remainingMs(deadline, 'web request', timeoutMs), signal)
      if (prevProtocol === 'https:' && current.protocol === 'http:') throw new ClientError('web', 'refusing to follow an HTTPS to HTTP redirect downgrade')
      if (current.origin !== currentOrigin) { crossOrigin = true; currentOrigin = current.origin }
      redirectCount += 1
    }
  }

  async text(response: Response, options: PublicTextOptions = {}): Promise<string> {
    let budgetMs: number
    if (options.timeoutMs !== undefined) {
      budgetMs = boundedInt(options.timeoutMs, 'timeoutMs', 1, MAX_TIMEOUT_MS)
    } else {
      const tracked = responseReadDeadlines.get(response)
      if (tracked === undefined) budgetMs = this.timeoutMs
      else {
        const remaining = tracked.deadline - Date.now()
        if (remaining <= 0) { cancelBody(response); throw new XerxesTimeoutError('web response', Math.max(1, Math.ceil(tracked.timeoutMs / 1000))) }
        budgetMs = remaining
      }
    }
    return boundedResponseText(response, this.maxResponseBytes, { signal: options.signal, timeoutMs: budgetMs })
  }

  /** The body as a file on this computer for as long as `use` runs. */
  async withFile<T>(response: Response, extension: string, use: (path: string) => Promise<T>, options: PublicTextOptions = {}): Promise<T> {
    const bytes = await boundedResponseBytes(response, MAX_RESPONSE_BYTES, { signal: options.signal, timeoutMs: this.timeoutMs }), folder = await mkdtemp(join(tmpdir(), 'xerxes-web-'))
    try { const path = join(folder, `page${extension}`); await writeFile(path, bytes); return await use(path) }
    finally { await rm(folder, { recursive: true, force: true }) }
  }

  urlSafetyDecision(url: string): UrlSafetyDecision { return checkUrl(url, this.urlSafety) }
}

export async function apiRequest(request: ApiRequest, client: PublicWebClient = new PublicWebClient(), signal?: AbortSignal): Promise<ApiResponse> {
  const method = validMethod(request.method ?? 'GET'), headers = requestHeaders(request.headers)
  if (request.data !== undefined && request.jsonData !== undefined) throw new ValidationError('data', 'cannot be combined with json_data')
  const init: RequestInit = { headers, method }
  if (request.jsonData !== undefined) {
    if (!Object.keys(headers).some(n => n.toLowerCase() === 'content-type')) headers['content-type'] = 'application/json'
    init.body = JSON.stringify(request.jsonData)
  } else if (request.data !== undefined) init.body = request.data
  const fetched = await client.fetch(addQueryParameters(request.url, request.params), init, fetchOptions(signal, request.timeoutMs))
  const text = await client.text(fetched.response, { signal })
  const base = { headers: safeResponseHeaders(fetched.response.headers), statusCode: fetched.response.status, url: fetched.url }
  try { return { ...base, json: JSON.parse(text) as JsonValue } }
  catch { return { ...base, text: text.slice(0, MAX_SCRAPED_CONTENT_CHARS) } }
}

export async function scrapeWebPage(request: WebScrapeRequest, client: PublicWebClient = new PublicWebClient(), signal?: AbortSignal): Promise<ScrapedWebPage> {
  const fetched = await client.fetch(request.url, { method: 'GET' }, fetchOptions(signal, request.timeoutMs, request.allowedDomains))
  if (!fetched.response.ok) throw new ClientError('web', `GET ${fetched.url} returned HTTP ${fetched.response.status}`)
  if (isPdf(fetched.response, fetched.url)) return scrapePdf(request, client, fetched, signal)
  const html = await client.text(fetched.response, { signal })
  const extracted = await extractHtml(html, fetched.url, request.selector)
  getSourceLog().record({ sessionId: request.sessionId ?? DEFAULT_SOURCE_SESSION, title: extracted.title ?? undefined, tool: 'WebScraper', url: fetched.url })
  return {
    meta: extracted.meta, statusCode: fetched.response.status, title: extracted.title, url: fetched.url,
    ...(request.selector !== undefined ? { selectedContent: extracted.selectedContent } : { content: ((request.cleanText ?? true) ? extracted.text : html).slice(0, MAX_SCRAPED_CONTENT_CHARS) }),
    ...(request.extractLinks ? { links: extracted.links.slice(0, MAX_LINKS) } : {}),
    ...(request.extractImages ? { images: extracted.images.slice(0, MAX_IMAGES) } : {}),
  }
}

const isPdf = (response: Response, url: string): boolean => {
  const type = (response.headers.get('content-type') ?? '').toLowerCase()
  return type.includes('application/pdf') || (!type.includes('html') && /\.pdf(?:$|[?#])/i.test(url))
}

/** A PDF on the web is read as its words, as one on this computer is, not as the bytes it is stored in. */
async function scrapePdf(request: WebScrapeRequest, client: PublicWebClient, fetched: PublicFetchResponse, signal?: AbortSignal): Promise<ScrapedWebPage> {
  const pdf = await client.withFile(fetched.response, '.pdf', path => readPdfText(path, { ocr: false, ...(signal === undefined ? {} : { signal }) }), { signal }).catch((error: unknown) => {
    throw error instanceof PdfTextError ? new ClientError('web', `${fetched.url} ${error.message}`) : error
  })
  const view = pdfTextView(pdf), title = decodeURIComponentSafe(new URL(fetched.url).pathname.split('/').at(-1) ?? '')
  getSourceLog().record({ sessionId: request.sessionId ?? DEFAULT_SOURCE_SESSION, title: title || undefined, tool: 'WebScraper', url: fetched.url })
  const cut = view.text.length > MAX_SCRAPED_CONTENT_CHARS ? `Only the start of its ${pdf.pageCount} pages is here.` : ''
  return { meta: { ...(view.note || cut ? { note: [view.note, cut].filter(Boolean).join(' ') } : {}) }, statusCode: fetched.response.status, title: title || null, url: fetched.url, content: view.text.slice(0, MAX_SCRAPED_CONTENT_CHARS) }
}
const decodeURIComponentSafe = (text: string): string => { try { return decodeURIComponent(text) } catch { return text } }

export async function readRssFeed(request: RssRequest, client: PublicWebClient = new PublicWebClient(), signal?: AbortSignal): Promise<RssFeed> {
  const maxItems = boundedInt(request.maxItems ?? 10, 'max_items', 1, MAX_RSS_ITEMS)
  const fetched = await client.fetch(request.feedUrl, { method: 'GET' }, fetchOptions(signal, request.timeoutMs))
  if (!fetched.response.ok) throw new ClientError('rss', `GET ${fetched.url} returned HTTP ${fetched.response.status}`)
  return parseRssFeed(await client.text(fetched.response, { signal }), request.includeContent ?? true, maxItems)
}

export async function analyzeUrl(request: UrlAnalysisRequest, client: PublicWebClient = new PublicWebClient(), signal?: AbortSignal): Promise<UrlAnalysis> {
  const parsedLocal = localUrlAnalysis(request.url, client)
  const allowlistReason = domainAllowlistViolation(request.url, request.allowedDomains)
  const local: UrlAnalysis = allowlistReason === undefined ? parsedLocal : { ...parsedLocal, isFetchable: false, safetyReason: allowlistReason }
  if (!(request.checkAvailability ?? false) || !local.isValid || !local.isFetchable) return local
  try {
    const options = fetchOptions(signal, request.timeoutMs, request.allowedDomains)
    let fetched = await client.fetch(request.url, { method: 'HEAD' }, options)
    if (fetched.response.status === 405 || fetched.response.status === 501) {
      cancelBody(fetched.response)
      fetched = await client.fetch(request.url, { method: 'GET' }, options)
    }
    const statusCode = fetched.response.status, finalUrl = fetched.url, available = statusCode < 400
    cancelBody(fetched.response)
    if (available) getSourceLog().record({ sessionId: request.sessionId ?? DEFAULT_SOURCE_SESSION, tool: 'URLAnalyzer', url: finalUrl })
    if (!(request.extractMetadata ?? true) || !available) return { ...local, finalUrl, isAvailable: available, statusCode }
    const page = await scrapeWebPage({
      url: request.url,
      ...(request.allowedDomains === undefined ? {} : { allowedDomains: request.allowedDomains }),
      ...(request.sessionId === undefined ? {} : { sessionId: request.sessionId }),
      ...(request.timeoutMs === undefined ? {} : { timeoutMs: request.timeoutMs }),
    }, client, signal)
    const openGraph = Object.fromEntries(Object.entries(page.meta).filter(([k]) => k.startsWith('og:')))
    return {
      ...local, finalUrl, isAvailable: available, statusCode, title: page.title,
      ...(page.meta.description === undefined ? {} : { description: page.meta.description }),
      ...(Object.keys(openGraph).length ? { openGraph } : {}),
    }
  } catch (error) { return { ...local, availabilityError: errorMessage(error), isAvailable: false } }
}

const TIMEOUT_SCHEMA = sInt(undefined, { default: 30, minimum: 1, maximum: 300 })

export const WEB_SCRAPER_DEFINITION: ToolDefinition = toolDef(
  'WebScraper',
  `Read the text of a public page whose URL you already have (for JSON APIs use APIClient). It fetches one URL over plain HTTP and pulls text out of the HTML that came back; a PDF is read as its words on a Mac. There is no browser: no JavaScript ever runs, so a single-page app returns its empty shell and \`content\` comes back nearly blank — that is the page as served, not a tool failure, and retrying will not change it. Extracted content is capped at ${MAX_SCRAPED_CONTENT_CHARS} characters (whitespace-collapsed text with script and style stripped, or raw HTML when clean_text=false) and the response body itself at ${DEFAULT_MAX_RESPONSE_BYTES} bytes, which is an error rather than a truncation. Passing a \`selector\` (Bun HTMLRewriter CSS syntax — no :has, no XPath) replaces \`content\` with \`selectedContent\`, one entry per match, and a selector that matches nothing yields an empty array rather than an error, so an empty result means the markup differs from what you assumed. extract_links and extract_images default off and cap at ${MAX_LINKS} and ${MAX_IMAGES} absolute http(s) URLs. Any non-2xx status throws, so a 404 or a bot-block 403 arrives as an error carrying the status. Private, loopback, and link-local targets are refused before the request, including when a public name resolves to one, and every redirect hop is re-checked, capped at ${DEFAULT_MAX_REDIRECTS}, with HTTPS-to-HTTP downgrades refused. \`timeout\` is in SECONDS, not milliseconds.`,
  { url: sStr(), selector: sStr('Optional Bun HTMLRewriter CSS selector.'), extract_links: sBool(undefined, { default: false }), extract_images: sBool(undefined, { default: false }), clean_text: sBool(undefined, { default: true }), timeout: TIMEOUT_SCHEMA },
  ['url'],
)

export const API_CLIENT_DEFINITION: ToolDefinition = toolDef(
  'APIClient',
  `Issue one HTTP request to a public endpoint and get the parsed body back. It is not a session: no cookie jar, no credential store, no retries, and Set-Cookie is redacted out of the response headers, so anything that needs a login flow cannot be driven from here. A non-2xx response is a normal successful call carrying \`statusCode\` — inspect it instead of assuming the tool failed. Redirects are followed only for GET and HEAD: a POST that receives a 301 returns the 301 itself, without the body you wanted. Once a redirect crosses origins your headers and body are dropped for every remaining hop, even if a later hop returns to the original origin. json_data and data are mutually exclusive, and json_data sets content-type unless you set it yourself. params values must be string, number, boolean, or null, where null deletes the parameter. connection, content-length, host, transfer-encoding, and upgrade cannot be set. The body is capped at ${DEFAULT_MAX_RESPONSE_BYTES} bytes and exceeding that is an error; a JSON body is parsed into \`json\`, anything else lands in \`text\` truncated to ${MAX_SCRAPED_CONTENT_CHARS} characters, so a long HTML or NDJSON reply comes back silently short. Private, loopback, and DNS-resolving-to-private targets are refused. \`timeout\` is in SECONDS. Anything sent may be logged by the recipient; a non-GET call is an external write that needs the user's go-ahead.`,
  { url: sStr(), method: sEnum(HTTP_METHODS, undefined, { default: 'GET' }), headers: sRec(undefined, { additionalProperties: { type: 'string' } }), params: sRec(undefined, { additionalProperties: true }), json_data: sRec(undefined, { additionalProperties: true }), data: sStr(), timeout: TIMEOUT_SCHEMA },
  ['url'],
)

export const RSS_READER_DEFINITION: ToolDefinition = toolDef(
  'RSSReader',
  `Read a public RSS 2.0 or Atom feed. feed_url must be the feed document itself — there is no autodiscovery, and pointing this at an ordinary HTML page returns a feed with a blank title and zero items rather than an error. Parsing is regex-based over a non-DTD XML subset, not a real XML parser: CDATA and the common entities are handled, but unusual nesting degrades to blank fields instead of failing, so an empty \`author\` or \`published\` usually means the feed shaped it differently, not that the tool broke. Items are taken in document order and only then capped at max_items — that is publisher order, which is usually but not reliably newest-first, so sort on \`published\` yourself before making a recency claim. Item content is stripped of tags and truncated at ${MAX_RSS_CONTENT_CHARS} characters; set include_content=false when headlines are enough. A non-2xx status throws. The response-size cap, the private-network refusal, and the SECONDS-based \`timeout\` behave exactly as in the other web tools.`,
  { feed_url: sStr(), max_items: sInt(undefined, { default: 10, minimum: 1, maximum: MAX_RSS_ITEMS }), include_content: sBool(undefined, { default: true }), timeout: TIMEOUT_SCHEMA },
  ['feed_url'],
)

export const URL_ANALYZER_DEFINITION: ToolDefinition = toolDef(
  'URLAnalyzer',
  'Split a URL into scheme, host, path, query, and fragment, and say whether the other web tools would be permitted to fetch it. By default it makes NO network request, which makes it the cheap way to pre-flight a URL or to explain a refusal: `isFetchable` reflects the private-network policy and `safetyReason` names the block. With check_availability=true it sends a HEAD, retries as GET only on 405 or 501, and then — unless extract_metadata=false — performs a full page scrape for title, description, and og: tags, which is a second request and the expensive path. Network problems do not throw here: they come back as isAvailable:false with `availabilityError`, which conflates DNS failure, timeout, and refusal, so read the message rather than the flag. Domain parsing is a naive last-two-labels split, so multi-part public suffixes are simply wrong — bbc.co.uk reports tld "uk" and domainName "co.uk" — never use it for registrable-domain or same-site decisions. `timeout` is in SECONDS.',
  { url: sStr(), check_availability: sBool(undefined, { default: false }), extract_metadata: sBool(undefined, { default: true }), timeout: TIMEOUT_SCHEMA },
  ['url'],
)

export const WEB_TOOL_DEFINITIONS: readonly ToolDefinition[] = [WEB_SCRAPER_DEFINITION, API_CLIENT_DEFINITION, RSS_READER_DEFINITION, URL_ANALYZER_DEFINITION]
export const PUBLIC_WEB_READ_CAPABILITIES = Object.freeze({ concurrencySafe: true, destructive: false, openWorld: true, readOnly: true })

export function registerWebTools(registry: ToolRegistry, client: PublicWebClient = new PublicWebClient(), agentId = 'default', options: RegisterWebToolsOptions = {}): void {
  const allowed = (): readonly string[] => options.allowedDomains ?? parseAllowedDomains(process.env.XERXES_RESEARCH_ALLOWED_DOMAINS)
  registry.register(WEB_SCRAPER_DEFINITION, (inputs, context, signal) => {
    const selector = optionalString(inputs, 'selector')
    return scrapeWebPage({
      allowedDomains: allowed(), cleanText: optionalBoolean(inputs, 'clean_text', true),
      extractImages: optionalBoolean(inputs, 'extract_images', false), extractLinks: optionalBoolean(inputs, 'extract_links', false),
      timeoutMs: timeoutMs(inputs), url: requiredString(inputs, 'url'),
      ...(selector === undefined ? {} : { selector }), ...(context.sessionId === undefined ? {} : { sessionId: context.sessionId }),
    }, client, signal)
  }, agentId, PUBLIC_WEB_READ_CAPABILITIES)
  registry.register(API_CLIENT_DEFINITION, (inputs, _c, signal) => apiRequest(apiRequestFromInputs(inputs), client, signal), agentId)
  registry.register(RSS_READER_DEFINITION, (inputs, _c, signal) => readRssFeed({
    feedUrl: requiredString(inputs, 'feed_url'), includeContent: optionalBoolean(inputs, 'include_content', true),
    maxItems: optionalInteger(inputs, 'max_items', 10), timeoutMs: timeoutMs(inputs),
  }, client, signal), agentId, PUBLIC_WEB_READ_CAPABILITIES)
  registry.register(URL_ANALYZER_DEFINITION, (inputs, context, signal) => analyzeUrl({
    allowedDomains: allowed(), checkAvailability: optionalBoolean(inputs, 'check_availability', false),
    extractMetadata: optionalBoolean(inputs, 'extract_metadata', true),
    ...(context.sessionId === undefined ? {} : { sessionId: context.sessionId }),
    timeoutMs: timeoutMs(inputs), url: requiredString(inputs, 'url'),
  }, client, signal), agentId, PUBLIC_WEB_READ_CAPABILITIES)
}

export function parseAllowedDomains(value: string | undefined): readonly string[] {
  if (value === undefined) return []
  const domains: string[] = []
  for (const part of value.split(',')) {
    const entry = part.trim().toLowerCase().replace(/^[a-z][a-z0-9+.-]*:\/\//, '').replace(/[/?#].*$/, '').replace(/^\*?\./, '').replace(/\.$/, '')
    if (entry && !domains.includes(entry)) domains.push(entry)
  }
  return domains
}

function domainAllowlistViolation(url: string, allowed: readonly string[] | undefined): string | undefined {
  if (!allowed?.length) return undefined
  let hostname: string
  try { hostname = new URL(url).hostname.toLowerCase().replace(/\.$/, '') } catch { return undefined }
  return allowed.some(d => hostname === d || hostname.endsWith(`.${d}`))
    ? undefined
    : `${hostname} is outside the research domain allowlist (${allowed.join(', ')}); set XERXES_RESEARCH_ALLOWED_DOMAINS to change it`
}

function enforceDomainAllowlist(url: string, allowed: readonly string[] | undefined): void {
  const reason = domainAllowlistViolation(url, allowed)
  if (reason !== undefined) throw new ValidationError('url', `is not allowed: ${reason}`, url)
}

async function assertPublicHttpUrl(value: string, safetyOptions: UrlSafetyOptions): Promise<URL> {
  let parsed: URL
  try { parsed = new URL(value) } catch { throw new ValidationError('url', 'must be an absolute HTTP or HTTPS URL', value) }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') throw new ValidationError('url', 'must use HTTP or HTTPS', value)
  const safety = checkUrl(parsed.href, safetyOptions)
  if (!safety.allowed) throw new ValidationError('url', `is not allowed: ${safety.reason}`, value)
  const dnsSafety = await checkUrlDns(parsed.href, safetyOptions)
  if (!dnsSafety.allowed) throw new ValidationError('url', `is not allowed: ${dnsSafety.reason}`, value)
  return parsed
}

function localUrlAnalysis(url: string, client: PublicWebClient): UrlAnalysis {
  let parsed: URL
  try { parsed = new URL(url) } catch {
    return { domain: '', fragment: '', isFetchable: false, isValid: false, params: '', path: '', query: '', scheme: '', url }
  }
  const isHttp = parsed.protocol === 'http:' || parsed.protocol === 'https:'
  const safety = isHttp ? client.urlSafetyDecision(parsed.href) : undefined
  const hostParts = parsed.hostname.toLowerCase().split('.').filter(Boolean)
  const [path = '', ...rest] = parsed.pathname.split(';')
  const last = hostParts.at(-1), secondLast = hostParts.at(-2)
  return {
    domain: parsed.host, fragment: parsed.hash.slice(1), isFetchable: isHttp && (safety?.allowed ?? false),
    isValid: Boolean(parsed.protocol && parsed.host), params: rest.join(';'), path, query: parsed.search.slice(1),
    scheme: parsed.protocol.slice(0, -1), url,
    ...(safety !== undefined && !safety.allowed ? { safetyReason: safety.reason } : {}),
    ...(hostParts.length >= 2 && last && secondLast
      ? { tld: last, domainName: `${secondLast}.${last}`, ...(hostParts.length > 2 ? { subdomain: hostParts.slice(0, -2).join('.') } : {}) }
      : {}),
  }
}

async function extractHtml(html: string, baseUrl: string, selector: string | undefined) {
  const titleParts: string[] = [], links: ScrapedLink[] = [], images: ScrapedImage[] = [], selectedContent: string[] = []
  const meta = Object.create(null) as Record<string, string>
  const linkStack: Array<{ text: string; url: string }> = [], selectedStack: Array<{ text: string }> = []
  const rewriter = new HTMLRewriter()
    .on('title', { text(chunk) { titleParts.push(chunk.text) } })
    .on('meta', {
      element(el) {
        const k = el.getAttribute('name') ?? el.getAttribute('property'), c = el.getAttribute('content')
        if (k && c !== null && k !== '__proto__' && k !== 'constructor' && k !== 'prototype') meta[k] = c
      },
    })
    .on('a[href]', {
      element(el) {
        const href = el.getAttribute('href'), url = href === null ? undefined : resolveHttpUrl(baseUrl, href)
        if (url === undefined) return
        linkStack.push({ text: '', url })
        el.onEndTag(() => { const done = linkStack.pop(); if (done) links.push({ text: normalizeText(done.text), url: done.url }) })
      },
      text(chunk) { const cur = linkStack.at(-1); if (cur) cur.text += chunk.text },
    })
    .on('img[src]', {
      element(el) {
        const src = el.getAttribute('src'), resolved = src === null ? undefined : resolveHttpUrl(baseUrl, src)
        if (resolved !== undefined) images.push({ alt: el.getAttribute('alt') ?? '', src: resolved })
      },
    })
  if (selector !== undefined) {
    try {
      rewriter.on(selector, {
        element(el) { selectedStack.push({ text: '' }); el.onEndTag(() => { const done = selectedStack.pop(); if (done) selectedContent.push(normalizeText(done.text)) }) },
        text(chunk) { const cur = selectedStack.at(-1); if (cur) cur.text += chunk.text },
      })
    } catch (error) { throw new ValidationError('selector', `is not supported: ${errorMessage(error)}`, selector) }
  }
  try { await rewriter.transform(new Response(html)).text() }
  catch (error) {
    if (selector !== undefined) throw new ValidationError('selector', `is not supported: ${errorMessage(error)}`, selector)
    throw new ClientError('html', errorMessage(error), error)
  }
  return {
    images, links, meta, selectedContent: selectedContent.filter(Boolean),
    text: normalizeText(stripHtml(html)), title: titleParts.length ? normalizeText(titleParts.join('')) : null,
  }
}

function parseRssFeed(xml: string, includeContent: boolean, maxItems: number): RssFeed {
  const isAtom = /<feed(?:\s|>)/i.test(xml) && !/<rss(?:\s|>)/i.test(xml)
  const feedTag = isAtom ? 'feed' : 'channel'
  const feedBody = new RegExp(`<${feedTag}(?:\\s[^>]*)?>([\\s\\S]*?)<\\/${feedTag}\\s*>`, 'i').exec(xml)?.[1] ?? xml
  const items = allTags(xml, isAtom ? 'entry' : 'item', maxItems).map(body => ({
    author: textFromTag(body, 'author'),
    link: linkFromXml(body, isAtom),
    published: textFromTag(body, isAtom ? 'published' : 'pubDate') || textFromTag(body, isAtom ? 'updated' : 'date'),
    tags: tagsFromXml(body),
    title: textFromTag(body, 'title'),
    ...(includeContent ? { content: (textFromTag(body, 'encoded') || textFromTag(body, 'content') || textFromTag(body, 'summary') || textFromTag(body, 'description')).slice(0, MAX_RSS_CONTENT_CHARS) } : {}),
  }))
  const meta = feedBody.replace(/<(item|entry)(?:\s[^>]*)?>[\s\S]*?<\/\1\s*>/gi, '')
  return { description: textFromTag(meta, isAtom ? 'subtitle' : 'description'), items, link: linkFromXml(meta, isAtom), title: textFromTag(meta, 'title'), updated: textFromTag(meta, isAtom ? 'updated' : 'lastBuildDate') }
}

function allTags(xml: string, name: string, limit: number): string[] {
  const bodies: string[] = []
  for (const m of xml.matchAll(new RegExp(`<${name}(?:\\s[^>]*)?>([\\s\\S]*?)<\\/${name}\\s*>`, 'gi'))) {
    if (m[1] !== undefined) { bodies.push(m[1]); if (bodies.length >= limit) break }
  }
  return bodies
}

function textFromTag(xml: string, name: string): string {
  let re = TEXT_TAG_RE_CACHE.get(name)
  if (!re) {
    const q = `(?:[\\w.-]+:)?${name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`
    re = new RegExp(`<${q}(?:\\s[^>]*)?>([\\s\\S]*?)<\\/${q}\\s*>`, 'i')
    TEXT_TAG_RE_CACHE.set(name, re)
  }
  const value = re.exec(xml)?.[1]
  return value === undefined ? '' : normalizeText(value.replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1').replace(/<[^>]+>/g, ' '))
}

function linkFromXml(xml: string, isAtom: boolean): string {
  if (!isAtom) return textFromTag(xml, 'link')
  const href = /<link\b[^>]*\bhref=["']([^"']+)["'][^>]*>/i.exec(xml)?.[1]
  return href === undefined ? '' : decodeEntities(href)
}

function tagsFromXml(xml: string): readonly string[] {
  const values: string[] = []
  for (const m of xml.matchAll(/<(?:[\w.-]+:)?category\b([^>]*)>([\s\S]*?)<\/(?:[\w.-]+:)?category\s*>|<(?:[\w.-]+:)?category\b([^>]*)\/>/gi)) {
    const term = /\bterm=["']([^"']+)["']/i.exec(m[1] ?? m[3] ?? '')?.[1]
    const text = term === undefined ? normalizeText((m[2] ?? '').replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1').replace(/<[^>]+>/g, ' ')) : decodeEntities(term)
    if (text) values.push(text)
  }
  return values
}

const stripHtml = (v: string): string => v.replace(/<!--[\s\S]*?-->/g, ' ').replace(/<(script|style|noscript|template)\b[^>]*>[\s\S]*?<\/\1\s*>/gi, ' ').replace(/<(br|hr)\b[^>]*>/gi, '\n').replace(/<\/(address|article|blockquote|div|h[1-6]|li|p|section|table|tr)\s*>/gi, '\n').replace(/<[^>]+>/g, ' ')
const normalizeText = (v: string): string => decodeEntities(v).replace(/\s+/g, ' ').trim()

function decodeEntities(value: string): string {
  return value
    .replace(/&#x([\da-f]+);/gi, (m, code: string) => decodedCodePoint(m, code, 16))
    .replace(/&#(\d+);/g, (m, code: string) => decodedCodePoint(m, code, 10))
    .replace(/&(amp|apos|gt|lt|nbsp|quot);/gi, (m, name: string) => HTML_ENTITIES[name.toLowerCase()] ?? m)
}

function decodedCodePoint(fallback: string, value: string, radix: number): string {
  const cp = Number.parseInt(value, radix)
  if (!Number.isSafeInteger(cp) || cp < 0 || cp > 0x10ffff) return fallback
  try { return String.fromCodePoint(cp) } catch { return fallback }
}

function resolveHttpUrl(baseUrl: string, value: string): string | undefined {
  try { const p = new URL(value, baseUrl); return p.protocol === 'http:' || p.protocol === 'https:' ? p.href : undefined }
  catch { return undefined }
}

function addQueryParameters(url: string, params: Readonly<Record<string, JsonValue>> | undefined): string {
  if (params === undefined) return url
  let parsed: URL
  try { parsed = new URL(url) } catch { throw new ValidationError('url', 'must be an absolute HTTP or HTTPS URL', url) }
  for (const [k, v] of Object.entries(params)) {
    if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') parsed.searchParams.set(k, String(v))
    else if (v === null) parsed.searchParams.delete(k)
    else throw new ValidationError('params', 'values must be strings, numbers, booleans, or null', v)
  }
  return parsed.href
}

function requestHeaders(headers: Readonly<Record<string, string>> | undefined): Record<string, string> {
  const result = Object.create(null) as Record<string, string>
  for (const [name, value] of Object.entries(headers ?? {})) {
    const norm = name.trim().toLowerCase()
    if (!norm || /[\r\n]/.test(name) || /[\r\n]/.test(value)) throw new ValidationError('headers', 'must not contain empty names or line breaks', name)
    if (RESTRICTED_REQUEST_HEADERS.has(norm)) throw new ValidationError('headers', `cannot set restricted header ${name}`, name)
    result[name] = value
  }
  return result
}

function safeResponseHeaders(headers: Headers): Record<string, string> {
  const result = Object.create(null) as Record<string, string>
  for (const [name, value] of headers) result[name] = SENSITIVE_RESPONSE_HEADERS.has(name.toLowerCase()) ? '[REDACTED]' : value
  return result
}

function validMethod(value: string): string {
  const method = value.toUpperCase()
  if (!(HTTP_METHODS as readonly string[]).includes(method)) throw new ValidationError('method', 'must be GET, POST, PUT, DELETE, PATCH, HEAD, or OPTIONS', value)
  return method
}

function remainingMs(deadline: number, label: 'web request' | 'web response', totalTimeoutMs: number): number {
  const rem = deadline - Date.now()
  if (rem <= 0) throw new XerxesTimeoutError(label, Math.max(1, Math.ceil(totalTimeoutMs / 1000)))
  return rem
}

async function runWithTimeout<T>(operation: (signal: AbortSignal) => Promise<T>, budgetMs: number, signal: AbortSignal | undefined): Promise<T> {
  if (signal?.aborted) throw new ClientError('web', 'request cancelled before execution')
  const controller = new AbortController()
  const abort = () => controller.abort(signal?.reason)
  signal?.addEventListener('abort', abort, { once: true })
  const timer = setTimeout(() => controller.abort(), budgetMs)
  timer.unref?.()
  let onAbort: (() => void) | undefined
  try {
    const inFlight = operation(controller.signal)
    void inFlight.catch(() => {})
    return await Promise.race([
      inFlight,
      new Promise<T>((_res, rej) => { onAbort = () => rej(new Error('request aborted')); controller.signal.addEventListener('abort', onAbort, { once: true }) }),
    ])
  } catch (error) {
    if (controller.signal.aborted && !signal?.aborted) throw new XerxesTimeoutError('web request', Math.ceil(budgetMs / 1000))
    throw error
  } finally {
    clearTimeout(timer)
    signal?.removeEventListener('abort', abort)
    if (onAbort) controller.signal.removeEventListener('abort', onAbort)
  }
}

const boundedResponseText = async (response: Response, maxBytes: number, limits: PublicTextOptions = {}): Promise<string> => UTF8_DECODER.decode(await boundedResponseBytes(response, maxBytes, limits))

async function boundedResponseBytes(response: Response, maxBytes: number, limits: PublicTextOptions = {}): Promise<Uint8Array> {
  const { signal } = limits
  if (signal?.aborted) { cancelBody(response); throw new ClientError('web', 'request cancelled before execution') }
  const declared = response.headers.get('content-length')
  if (declared !== null) {
    const len = Number.parseInt(declared, 10)
    if (Number.isFinite(len) && len > maxBytes) { cancelBody(response); throw new ClientError('web', `response exceeds ${maxBytes} byte limit`) }
  }
  if (response.body === null) return new Uint8Array()
  const reader = response.body.getReader()
  const controller = new AbortController()
  let timedOut = false
  const forwardAbort = () => controller.abort(signal?.reason)
  signal?.addEventListener('abort', forwardAbort, { once: true })
  const timer = limits.timeoutMs === undefined ? undefined : setTimeout(() => { timedOut = true; controller.abort(new Error('response body read timed out')) }, limits.timeoutMs)
  timer?.unref?.()
  const aborted = new Promise<never>((_res, rej) => { controller.signal.addEventListener('abort', () => rej(new Error('response aborted')), { once: true }) })
  const chunks: Uint8Array[] = []
  let length = 0
  try {
    while (true) {
      if (controller.signal.aborted) throw new Error('response aborted')
      const chunk = await Promise.race([reader.read(), aborted])
      if (chunk.done) break
      length += chunk.value.byteLength
      if (length > maxBytes) { await reader.cancel(); throw new ClientError('web', `response exceeds ${maxBytes} byte limit`) }
      chunks.push(chunk.value)
    }
  } catch (error) {
    void reader.cancel().catch(() => {})
    if (controller.signal.aborted) {
      if (timedOut) throw new XerxesTimeoutError('web response', Math.max(1, Math.ceil((limits.timeoutMs ?? 0) / 1000)))
      if (!signal?.aborted) throw new ClientError('web', 'request aborted during response download')
      throw signal.reason ?? new ClientError('web', 'request cancelled during response download')
    }
    throw error
  } finally {
    if (timer !== undefined) clearTimeout(timer)
    signal?.removeEventListener('abort', forwardAbort)
    try { reader.releaseLock() } catch { /* cancelled readers release their own lock */ }
  }
  const combined = new Uint8Array(length)
  let offset = 0
  for (const chunk of chunks) { combined.set(chunk, offset); offset += chunk.byteLength }
  return combined
}

function optionalStringRecord(inputs: JsonObject, name: string): Readonly<Record<string, string>> | undefined {
  const value = inputs[name]
  if (value === undefined) return undefined
  if (!isJsonObject(value)) throw new ValidationError(name, 'must be an object of strings', value)
  const result: Record<string, string> = {}
  for (const [k, v] of Object.entries(value)) {
    if (typeof v !== 'string') throw new ValidationError(name, 'must be an object of strings', value)
    result[k] = v
  }
  return result
}

function optionalJsonObject(inputs: JsonObject, name: string): JsonObject | undefined {
  const value = inputs[name]
  if (value === undefined) return undefined
  if (!isJsonObject(value)) throw new ValidationError(name, 'must be a JSON object', value)
  return value
}

function apiRequestFromInputs(inputs: JsonObject): ApiRequest {
  const data = optionalString(inputs, 'data'), headers = optionalStringRecord(inputs, 'headers')
  const jsonData = optionalJsonObject(inputs, 'json_data'), method = optionalString(inputs, 'method'), params = optionalJsonObject(inputs, 'params')
  return {
    timeoutMs: timeoutMs(inputs), url: requiredString(inputs, 'url'),
    ...(data === undefined ? {} : { data }), ...(headers === undefined ? {} : { headers }),
    ...(jsonData === undefined ? {} : { jsonData }), ...(method === undefined ? {} : { method }),
    ...(params === undefined ? {} : { params }),
  }
}

const timeoutMs = (inputs: JsonObject): number => boundedInt(optionalInteger(inputs, 'timeout', 30), 'timeout', 1, Math.floor(MAX_TIMEOUT_MS / 1000)) * 1000
const fetchOptions = (signal: AbortSignal | undefined, timeout: number | undefined, allowedDomains?: readonly string[]): PublicFetchOptions => ({
  ...(signal === undefined ? {} : { signal }), ...(timeout === undefined ? {} : { timeoutMs: timeout }), ...(allowedDomains === undefined ? {} : { allowedDomains }),
})
function boundedInt(value: number, name: string, min: number, max: number): number {
  if (!Number.isInteger(value) || value < min || value > max) throw new ConfigurationError(name, `must be an integer between ${min} and ${max}`)
  return value
}
