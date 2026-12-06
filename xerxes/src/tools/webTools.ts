// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ClientError, ConfigurationError, ValidationError, XerxesTimeoutError } from '../core/errors.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { checkUrl, checkUrlDns, type UrlSafetyDecision, type UrlSafetyOptions } from '../security/urlSafety.js'
import type { JsonObject, JsonValue, ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalInteger, optionalString, requiredString } from './inputs.js'
import { DEFAULT_SOURCE_SESSION, getSourceLog } from './sourceLog.js'

const DEFAULT_TIMEOUT_MS = 30_000
const MAX_TIMEOUT_MS = 300_000
const DEFAULT_MAX_REDIRECTS = 5
const MAX_REDIRECTS = 10
const DEFAULT_MAX_RESPONSE_BYTES = 1_000_000
const MAX_RESPONSE_BYTES = 10_000_000
const MAX_SCRAPED_CONTENT_CHARS = 10_000
const MAX_RSS_CONTENT_CHARS = 5_000
const MAX_LINKS = 100
const MAX_IMAGES = 50
const MAX_RSS_ITEMS = 100
const SENSITIVE_RESPONSE_HEADERS = new Set(['set-cookie', 'set-cookie2', 'proxy-authenticate'])
const RESTRICTED_REQUEST_HEADERS = new Set(['connection', 'content-length', 'host', 'transfer-encoding', 'upgrade'])
const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308])

export type WebFetch = (url: string, init: RequestInit) => Promise<Response>

export interface PublicWebClientOptions {
  readonly fetcher?: WebFetch
  readonly maxRedirects?: number
  readonly maxResponseBytes?: number
  readonly timeoutMs?: number
  readonly urlSafety?: UrlSafetyOptions
}

export interface PublicFetchOptions {
  /**
   * Optional research allowlist: when non-empty, the request URL and every redirect hop must be on
   * one of these domains (or a subdomain). Empty or absent means unrestricted. The private-network
   * checks still apply on top of it.
   */
  readonly allowedDomains?: readonly string[]
  readonly signal?: AbortSignal
  readonly timeoutMs?: number
}

export interface PublicTextOptions {
  /** Caller cancellation, honored while the response body streams in. */
  readonly signal?: AbortSignal | undefined
  /** Fresh budget for the body read; defaults to what remains of the fetch deadline. */
  readonly timeoutMs?: number | undefined
}

export interface PublicFetchResponse {
  readonly response: Response
  readonly url: string
}

/**
 * Epoch deadline each fetched response must finish downloading by.
 *
 * `fetch()` bounds only the headers today; the body used to be read outside any
 * timeout or abort wiring, so a server that trickled bytes forever held the tool
 * call open past every limit. Keyed weakly by response object so `text()` can
 * pick up the remaining time automatically without widening the public shape.
 */
const responseReadDeadlines = new WeakMap<object, { readonly deadline: number; readonly timeoutMs: number }>()

/** HTTP-only client that blocks private URLs — literal IPs and DNS answers — and rechecks every redirect target. */
export class PublicWebClient {
  private readonly fetcher: WebFetch
  private readonly maxRedirects: number
  private readonly maxResponseBytes: number
  private readonly timeoutMs: number
  private readonly urlSafety: UrlSafetyOptions

  constructor(options: PublicWebClientOptions = {}) {
    this.fetcher = options.fetcher ?? nativeFetch
    this.maxRedirects = boundedInteger(options.maxRedirects ?? DEFAULT_MAX_REDIRECTS, 'maxRedirects', 0, MAX_REDIRECTS)
    this.maxResponseBytes = boundedInteger(
      options.maxResponseBytes ?? DEFAULT_MAX_RESPONSE_BYTES,
      'maxResponseBytes',
      1,
      MAX_RESPONSE_BYTES,
    )
    this.timeoutMs = boundedInteger(options.timeoutMs ?? DEFAULT_TIMEOUT_MS, 'timeoutMs', 1, MAX_TIMEOUT_MS)
    this.urlSafety = options.urlSafety ?? {}
  }

  async fetch(url: string, init: RequestInit = {}, options: PublicFetchOptions = {}): Promise<PublicFetchResponse> {
    enforceDomainAllowlist(url, options.allowedDomains)
    const { signal: initSignal, ...requestBase } = init
    const signal = options.signal ?? initSignal ?? undefined
    const timeoutMs = boundedInteger(options.timeoutMs ?? this.timeoutMs, 'timeoutMs', 1, MAX_TIMEOUT_MS)
    // One deadline includes URL/DNS validation, every redirect and the body.
    // A cancelled or stalled resolver must never resume into a late fetch.
    const deadline = Date.now() + timeoutMs
    let currentUrl = await runWithTimeout(
      () => assertPublicHttpUrl(url, this.urlSafety),
      remainingDeadlineMs(deadline, 'web request', timeoutMs),
      signal,
    )
    const method = (requestBase.method ?? 'GET').toUpperCase()
    let redirectCount = 0
    let currentOrigin = new URL(currentUrl).origin
    // Once a redirect crosses an origin, caller-supplied headers (authorization,
    // cookies, and any other custom values) and the request body are never
    // forwarded again — even if a later hop returns to the original origin.
    let crossOrigin = false

    while (true) {
      const requestInit: RequestInit = crossOrigin
        ? { method, redirect: 'manual' }
        : { ...requestBase, redirect: 'manual' }
      const response = await runWithTimeout(
        requestSignal => this.fetcher(currentUrl, withSignal(requestInit, requestSignal)),
        remainingDeadlineMs(deadline, 'web request', timeoutMs),
        signal,
      )
      if (!REDIRECT_STATUSES.has(response.status) || (method !== 'GET' && method !== 'HEAD')) {
        responseReadDeadlines.set(response, { deadline, timeoutMs })
        return { response, url: currentUrl }
      }

      const location = response.headers.get('location')
      if (!location) {
        responseReadDeadlines.set(response, { deadline, timeoutMs })
        return { response, url: currentUrl }
      }
      if (redirectCount >= this.maxRedirects) {
        void response.body?.cancel().catch(() => {})
        throw new ClientError('web', `redirect limit of ${this.maxRedirects} exceeded`)
      }
      const previousProtocol = new URL(currentUrl).protocol
      // This hop's body is never read — only its Location header mattered.
      // Leaving it un-consumed pins the connection until GC notices; cancel it
      // so the socket is released before the next hop.
      void response.body?.cancel().catch(() => {})
      const nextUrl = new URL(location, currentUrl).toString()
      enforceDomainAllowlist(nextUrl, options.allowedDomains)
      currentUrl = await runWithTimeout(
        () => assertPublicHttpUrl(nextUrl, this.urlSafety),
        remainingDeadlineMs(deadline, 'web request', timeoutMs),
        signal,
      )
      if (previousProtocol === 'https:' && new URL(currentUrl).protocol === 'http:') {
        throw new ClientError('web', 'refusing to follow an HTTPS to HTTP redirect downgrade')
      }
      const nextOrigin = new URL(currentUrl).origin
      if (nextOrigin !== currentOrigin) {
        crossOrigin = true
        currentOrigin = nextOrigin
      }
      redirectCount += 1
    }
  }

  /**
   * Download the response body under the same discipline as the fetch itself.
   *
   * Reads race against the remaining time to the fetch's deadline (or an
   * explicit fresh `options.timeoutMs`), the caller's signal aborts the read,
   * and a timed-out or cancelled body is cancelled at the reader so the
   * connection is released instead of trickling on unseen.
   */
  async text(response: Response, options: PublicTextOptions = {}): Promise<string> {
    let budgetMs: number | undefined
    if (options.timeoutMs !== undefined) {
      budgetMs = boundedInteger(options.timeoutMs, 'timeoutMs', 1, MAX_TIMEOUT_MS)
    } else {
      const tracked = responseReadDeadlines.get(response)
      if (tracked === undefined) {
        budgetMs = this.timeoutMs
      } else {
        const remaining = tracked.deadline - Date.now()
        if (remaining <= 0) {
          void response.body?.cancel().catch(() => {})
          throw new XerxesTimeoutError('web response', Math.max(1, Math.ceil(tracked.timeoutMs / 1000)))
        }
        budgetMs = remaining
      }
    }
    return boundedResponseText(response, this.maxResponseBytes, { signal: options.signal, timeoutMs: budgetMs })
  }

  urlSafetyDecision(url: string): UrlSafetyDecision {
    return checkUrl(url, this.urlSafety)
  }
}

export interface ApiRequest {
  readonly data?: string
  readonly headers?: Readonly<Record<string, string>>
  readonly jsonData?: JsonObject
  readonly method?: string
  readonly params?: Readonly<Record<string, JsonValue>>
  readonly timeoutMs?: number
  readonly url: string
}

export interface ApiResponse {
  readonly headers: Readonly<Record<string, string>>
  readonly json?: JsonValue
  readonly statusCode: number
  readonly text?: string
  readonly url: string
}

/** Make a bounded public HTTP API call without exposing sensitive response headers. */
export async function apiRequest(
  request: ApiRequest,
  client: PublicWebClient = new PublicWebClient(),
  signal?: AbortSignal,
): Promise<ApiResponse> {
  const method = validMethod(request.method ?? 'GET')
  const headers = requestHeaders(request.headers)
  if (request.data !== undefined && request.jsonData !== undefined) {
    throw new ValidationError('data', 'cannot be combined with json_data')
  }

  const url = addQueryParameters(request.url, request.params)
  const init: RequestInit = { headers, method }
  if (request.jsonData !== undefined) {
    if (!hasHeader(headers, 'content-type')) headers['content-type'] = 'application/json'
    init.body = JSON.stringify(request.jsonData)
  } else if (request.data !== undefined) {
    init.body = request.data
  }

  const fetched = await client.fetch(url, init, fetchOptions(signal, request.timeoutMs))
  const text = await client.text(fetched.response, { signal })
  const result: {
    headers: Readonly<Record<string, string>>
    json?: JsonValue
    statusCode: number
    text?: string
    url: string
  } = {
    headers: safeResponseHeaders(fetched.response.headers),
    statusCode: fetched.response.status,
    url: fetched.url,
  }
  try {
    result.json = JSON.parse(text) as JsonValue
  } catch {
    result.text = text.slice(0, MAX_SCRAPED_CONTENT_CHARS)
  }
  return result
}

export interface WebScrapeRequest {
  /** Research domain allowlist; empty or absent means unrestricted. */
  readonly allowedDomains?: readonly string[]
  readonly cleanText?: boolean
  readonly extractImages?: boolean
  readonly extractLinks?: boolean
  readonly selector?: string
  /** Session the fetched URL is recorded under in the source log. */
  readonly sessionId?: string
  readonly timeoutMs?: number
  readonly url: string
}

export interface ScrapedLink {
  readonly text: string
  readonly url: string
}

export interface ScrapedImage {
  readonly alt: string
  readonly src: string
}

export interface ScrapedWebPage {
  readonly content?: string
  readonly images?: readonly ScrapedImage[]
  readonly links?: readonly ScrapedLink[]
  readonly meta: Readonly<Record<string, string>>
  readonly selectedContent?: readonly string[]
  readonly statusCode: number
  readonly title: string | null
  readonly url: string
}

/** Fetch static HTML and extract bounded text, document metadata, and optional public links/images. */
export async function scrapeWebPage(
  request: WebScrapeRequest,
  client: PublicWebClient = new PublicWebClient(),
  signal?: AbortSignal,
): Promise<ScrapedWebPage> {
  const fetched = await client.fetch(
    request.url,
    { method: 'GET' },
    fetchOptions(signal, request.timeoutMs, request.allowedDomains),
  )
  if (!fetched.response.ok) {
    throw new ClientError('web', `GET ${fetched.url} returned HTTP ${fetched.response.status}`)
  }
  const html = await client.text(fetched.response, { signal })
  const extracted = await extractHtml(html, fetched.url, request.selector)
  getSourceLog().record({
    sessionId: request.sessionId ?? DEFAULT_SOURCE_SESSION,
    title: extracted.title ?? undefined,
    tool: 'WebScraper',
    url: fetched.url,
  })
  const result: {
    content?: string
    images?: readonly ScrapedImage[]
    links?: readonly ScrapedLink[]
    meta: Readonly<Record<string, string>>
    selectedContent?: readonly string[]
    statusCode: number
    title: string | null
    url: string
  } = {
    meta: extracted.meta,
    statusCode: fetched.response.status,
    title: extracted.title,
    url: fetched.url,
  }
  if (request.selector !== undefined) {
    result.selectedContent = extracted.selectedContent
  } else {
    result.content = (request.cleanText ?? true)
      ? extracted.text.slice(0, MAX_SCRAPED_CONTENT_CHARS)
      : html.slice(0, MAX_SCRAPED_CONTENT_CHARS)
  }
  if (request.extractLinks ?? false) result.links = extracted.links.slice(0, MAX_LINKS)
  if (request.extractImages ?? false) result.images = extracted.images.slice(0, MAX_IMAGES)
  return result
}

export interface RssFeedItem {
  readonly author: string
  readonly content?: string
  readonly link: string
  readonly published: string
  readonly tags: readonly string[]
  readonly title: string
}

export interface RssFeed {
  readonly description: string
  readonly items: readonly RssFeedItem[]
  readonly link: string
  readonly title: string
  readonly updated: string
}

export interface RssRequest {
  readonly feedUrl: string
  readonly includeContent?: boolean
  readonly maxItems?: number
  readonly timeoutMs?: number
}

/** Read a public RSS 2.0 or Atom feed using a dependency-free, non-DTD XML subset parser. */
export async function readRssFeed(
  request: RssRequest,
  client: PublicWebClient = new PublicWebClient(),
  signal?: AbortSignal,
): Promise<RssFeed> {
  const maxItems = boundedInteger(request.maxItems ?? 10, 'max_items', 1, MAX_RSS_ITEMS)
  const fetched = await client.fetch(request.feedUrl, { method: 'GET' }, fetchOptions(signal, request.timeoutMs))
  if (!fetched.response.ok) {
    throw new ClientError('rss', `GET ${fetched.url} returned HTTP ${fetched.response.status}`)
  }
  const xml = await client.text(fetched.response, { signal })
  return parseRssFeed(xml, request.includeContent ?? true, maxItems)
}

export interface UrlAnalysis {
  readonly availabilityError?: string
  readonly description?: string
  readonly domain: string
  readonly domainName?: string
  readonly finalUrl?: string
  readonly fragment: string
  readonly isAvailable?: boolean
  readonly isFetchable: boolean
  readonly isValid: boolean
  readonly openGraph?: Readonly<Record<string, string>>
  readonly params: string
  readonly path: string
  readonly query: string
  readonly safetyReason?: string
  readonly scheme: string
  readonly statusCode?: number
  readonly subdomain?: string
  readonly title?: string | null
  readonly tld?: string
  readonly url: string
}

export interface UrlAnalysisRequest {
  /** Research domain allowlist; empty or absent means unrestricted. */
  readonly allowedDomains?: readonly string[]
  readonly checkAvailability?: boolean
  readonly extractMetadata?: boolean
  /** Session the fetched URL is recorded under in the source log. */
  readonly sessionId?: string
  readonly timeoutMs?: number
  readonly url: string
}

/** Parse a URL locally and only perform public HEAD/GET checks when explicitly requested. */
export async function analyzeUrl(
  request: UrlAnalysisRequest,
  client: PublicWebClient = new PublicWebClient(),
  signal?: AbortSignal,
): Promise<UrlAnalysis> {
  const parsedLocal = localUrlAnalysis(request.url, client)
  const allowlistReason = domainAllowlistViolation(request.url, request.allowedDomains)
  const local: UrlAnalysis = allowlistReason === undefined
    ? parsedLocal
    : { ...parsedLocal, isFetchable: false, safetyReason: allowlistReason }
  if (!(request.checkAvailability ?? false) || !local.isValid || !local.isFetchable) return local

  try {
    const options = fetchOptions(signal, request.timeoutMs, request.allowedDomains)
    let fetched = await client.fetch(request.url, { method: 'HEAD' }, options)
    if (fetched.response.status === 405 || fetched.response.status === 501) {
      void fetched.response.body?.cancel().catch(() => {})
      fetched = await client.fetch(request.url, { method: 'GET' }, options)
    }
    const statusCode = fetched.response.status
    const finalUrl = fetched.url
    void fetched.response.body?.cancel().catch(() => {})
    const available = statusCode < 400
    if (available) {
      getSourceLog().record({
        sessionId: request.sessionId ?? DEFAULT_SOURCE_SESSION,
        tool: 'URLAnalyzer',
        url: finalUrl,
      })
    }
    const result: {
      availabilityError?: string
      description?: string
      domain: string
      domainName?: string
      finalUrl?: string
      fragment: string
      isAvailable?: boolean
      isFetchable: boolean
      isValid: boolean
      openGraph?: Readonly<Record<string, string>>
      params: string
      path: string
      query: string
      safetyReason?: string
      scheme: string
      statusCode?: number
      subdomain?: string
      title?: string | null
      tld?: string
      url: string
    } = {
      ...local,
      finalUrl,
      isAvailable: available,
      statusCode,
    }
    if ((request.extractMetadata ?? true) && available) {
      const page = await scrapeWebPage({
        url: request.url,
        ...(request.allowedDomains === undefined ? {} : { allowedDomains: request.allowedDomains }),
        ...(request.sessionId === undefined ? {} : { sessionId: request.sessionId }),
        ...(request.timeoutMs === undefined ? {} : { timeoutMs: request.timeoutMs }),
      }, client, signal)
      result.title = page.title
      if (page.meta.description !== undefined) result.description = page.meta.description
      const openGraph = Object.fromEntries(Object.entries(page.meta).filter(([key]) => key.startsWith('og:')))
      if (Object.keys(openGraph).length) result.openGraph = openGraph
    }
    return result
  } catch (error) {
    return { ...local, availabilityError: errorMessage(error), isAvailable: false }
  }
}

export const WEB_SCRAPER_DEFINITION: ToolDefinition = {
  type: 'function',
  function: {
    name: 'WebScraper',
    description: 'Read the text of a public page whose URL you already have (for JSON APIs use APIClient). It fetches '
      + 'one URL over plain HTTP and pulls text out of the HTML that came back. There is no browser: '
      + 'no JavaScript ever runs, so a single-page app returns its empty shell and `content` comes back nearly '
      + 'blank — that is the page as served, not a tool failure, and retrying will not change it. Extracted content '
      + `is capped at ${MAX_SCRAPED_CONTENT_CHARS} characters (whitespace-collapsed text with script and style `
      + `stripped, or raw HTML when clean_text=false) and the response body itself at ${DEFAULT_MAX_RESPONSE_BYTES} `
      + 'bytes, which is an error rather than a truncation. Passing a `selector` (Bun HTMLRewriter CSS syntax — no '
      + ':has, no XPath) replaces `content` with `selectedContent`, one entry per match, and a selector that '
      + 'matches nothing yields an empty array rather than an error, so an empty result means the markup differs '
      + `from what you assumed. extract_links and extract_images default off and cap at ${MAX_LINKS} and `
      + `${MAX_IMAGES} absolute http(s) URLs. Any non-2xx status throws, so a 404 or a bot-block 403 arrives as an `
      + 'error carrying the status. Private, loopback, and link-local targets are refused before the request, '
      + 'including when a public name resolves to one, and every redirect hop is re-checked, capped at '
      + `${DEFAULT_MAX_REDIRECTS}, with HTTPS-to-HTTP downgrades refused. \`timeout\` is in SECONDS, not `
      + 'milliseconds.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        url: { type: 'string' },
        selector: { type: 'string', description: 'Optional Bun HTMLRewriter CSS selector.' },
        extract_links: { type: 'boolean', default: false },
        extract_images: { type: 'boolean', default: false },
        clean_text: { type: 'boolean', default: true },
        timeout: { type: 'integer', default: 30, minimum: 1, maximum: 300 },
      },
      required: ['url'],
    },
  },
}

export const API_CLIENT_DEFINITION: ToolDefinition = {
  type: 'function',
  function: {
    name: 'APIClient',
    description: 'Issue one HTTP request to a public endpoint and get the parsed body back. It is not a session: no '
      + 'cookie jar, no credential store, no retries, and Set-Cookie is redacted out of the response headers, so '
      + 'anything that needs a login flow cannot be driven from here. A non-2xx response is a normal successful '
      + 'call carrying `statusCode` — inspect it instead of assuming the tool failed. Redirects are followed only '
      + 'for GET and HEAD: a POST that receives a 301 returns the 301 itself, without the body you wanted. Once a '
      + 'redirect crosses origins your headers and body are dropped for every remaining hop, even if a later hop '
      + 'returns to the original origin. json_data and data are mutually exclusive, and json_data sets '
      + 'content-type unless you set it yourself. params values must be string, number, boolean, or null, where '
      + 'null deletes the parameter. connection, content-length, host, transfer-encoding, and upgrade cannot be '
      + `set. The body is capped at ${DEFAULT_MAX_RESPONSE_BYTES} bytes and exceeding that is an error; a JSON body `
      + `is parsed into \`json\`, anything else lands in \`text\` truncated to ${MAX_SCRAPED_CONTENT_CHARS} `
      + 'characters, so a long HTML or NDJSON reply comes back silently short. Private, loopback, and '
      + 'DNS-resolving-to-private targets are refused. `timeout` is in SECONDS. Anything sent may be logged by the '
      + 'recipient; a non-GET call is an external write that needs the user\'s go-ahead.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        url: { type: 'string' },
        method: { type: 'string', enum: ['GET', 'POST', 'PUT', 'DELETE', 'PATCH', 'HEAD', 'OPTIONS'], default: 'GET' },
        headers: { type: 'object', additionalProperties: { type: 'string' } },
        params: { type: 'object', additionalProperties: true },
        json_data: { type: 'object', additionalProperties: true },
        data: { type: 'string' },
        timeout: { type: 'integer', default: 30, minimum: 1, maximum: 300 },
      },
      required: ['url'],
    },
  },
}

export const RSS_READER_DEFINITION: ToolDefinition = {
  type: 'function',
  function: {
    name: 'RSSReader',
    description: 'Read a public RSS 2.0 or Atom feed. feed_url must be the feed document itself — there is no '
      + 'autodiscovery, and pointing this at an ordinary HTML page returns a feed with a blank title and zero items '
      + 'rather than an error. Parsing is regex-based over a non-DTD XML subset, not a real XML parser: CDATA and '
      + 'the common entities are handled, but unusual nesting degrades to blank fields instead of failing, so an '
      + 'empty `author` or `published` usually means the feed shaped it differently, not that the tool broke. Items '
      + 'are taken in document order and only then capped at max_items — that is publisher order, which is usually '
      + 'but not reliably newest-first, so sort on `published` yourself before making a recency claim. Item content '
      + `is stripped of tags and truncated at ${MAX_RSS_CONTENT_CHARS} characters; set include_content=false when `
      + 'headlines are enough. A non-2xx status throws. The response-size cap, the private-network refusal, and the '
      + 'SECONDS-based `timeout` behave exactly as in the other web tools.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        feed_url: { type: 'string' },
        max_items: { type: 'integer', default: 10, minimum: 1, maximum: MAX_RSS_ITEMS },
        include_content: { type: 'boolean', default: true },
        timeout: { type: 'integer', default: 30, minimum: 1, maximum: 300 },
      },
      required: ['feed_url'],
    },
  },
}

export const URL_ANALYZER_DEFINITION: ToolDefinition = {
  type: 'function',
  function: {
    name: 'URLAnalyzer',
    description: 'Split a URL into scheme, host, path, query, and fragment, and say whether the other web tools '
      + 'would be permitted to fetch it. By default it makes NO network request, which makes it the cheap way to '
      + 'pre-flight a URL or to explain a refusal: `isFetchable` reflects the private-network policy and '
      + '`safetyReason` names the block. With check_availability=true it sends a HEAD, retries as GET only on 405 '
      + 'or 501, and then — unless extract_metadata=false — performs a full page scrape for title, description, and '
      + 'og: tags, which is a second request and the expensive path. Network problems do not throw here: they come '
      + 'back as isAvailable:false with `availabilityError`, which conflates DNS failure, timeout, and refusal, so '
      + 'read the message rather than the flag. Domain parsing is a naive last-two-labels split, so multi-part '
      + 'public suffixes are simply wrong — bbc.co.uk reports tld "uk" and domainName "co.uk" — never use it for '
      + 'registrable-domain or same-site decisions. `timeout` is in SECONDS.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        url: { type: 'string' },
        check_availability: { type: 'boolean', default: false },
        extract_metadata: { type: 'boolean', default: true },
        timeout: { type: 'integer', default: 30, minimum: 1, maximum: 300 },
      },
      required: ['url'],
    },
  },
}

export const WEB_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  WEB_SCRAPER_DEFINITION,
  API_CLIENT_DEFINITION,
  RSS_READER_DEFINITION,
  URL_ANALYZER_DEFINITION,
]

/** Register safe HTTP-only web tools. Search providers are registered separately and require explicit configuration. */
export function registerWebTools(
  registry: ToolRegistry,
  client: PublicWebClient = new PublicWebClient(),
  agentId = 'default',
  options: RegisterWebToolsOptions = {},
): void {
  // Resolved per call so a changed XERXES_RESEARCH_ALLOWED_DOMAINS takes effect without re-registering.
  const allowed = (): readonly string[] =>
    options.allowedDomains ?? parseAllowedDomains(process.env.XERXES_RESEARCH_ALLOWED_DOMAINS)
  // GET-only public reads: safe to run side by side, nothing to undo. They still
  // reach the open world. APIClient keeps the fail-closed defaults: it can POST.
  const publicRead = PUBLIC_WEB_READ_CAPABILITIES
  registry.register(WEB_SCRAPER_DEFINITION, (inputs, context, signal) => scrapeWebPage({
    ...webScrapeRequestFromInputs(inputs),
    allowedDomains: allowed(),
    ...(context.sessionId === undefined ? {} : { sessionId: context.sessionId }),
  }, client, signal), agentId, publicRead)
  registry.register(API_CLIENT_DEFINITION, (inputs, _context, signal) => apiRequest(apiRequestFromInputs(inputs), client, signal), agentId)
  registry.register(RSS_READER_DEFINITION, (inputs, _context, signal) => readRssFeed({
    feedUrl: requiredString(inputs, 'feed_url'),
    includeContent: optionalBoolean(inputs, 'include_content', true),
    maxItems: optionalInteger(inputs, 'max_items', 10),
    timeoutMs: timeoutMilliseconds(inputs),
  }, client, signal), agentId, publicRead)
  registry.register(URL_ANALYZER_DEFINITION, (inputs, context, signal) => analyzeUrl({
    allowedDomains: allowed(),
    checkAvailability: optionalBoolean(inputs, 'check_availability', false),
    extractMetadata: optionalBoolean(inputs, 'extract_metadata', true),
    ...(context.sessionId === undefined ? {} : { sessionId: context.sessionId }),
    timeoutMs: timeoutMilliseconds(inputs),
    url: requiredString(inputs, 'url'),
  }, client, signal), agentId, publicRead)
}

/** Capabilities of a GET-only public web read: concurrent, non-destructive, but open-world. */
export const PUBLIC_WEB_READ_CAPABILITIES = Object.freeze({
  concurrencySafe: true,
  destructive: false,
  openWorld: true,
  readOnly: true,
})

export interface RegisterWebToolsOptions {
  /**
   * Domains WebScraper and URLAnalyzer may fetch (subdomains included). Absent means read
   * `XERXES_RESEARCH_ALLOWED_DOMAINS`; an empty list means unrestricted.
   */
  readonly allowedDomains?: readonly string[]
}

/** Parse a comma-separated domain list: lowercased, scheme/path/leading-dot stripped, empties dropped. */
export function parseAllowedDomains(value: string | undefined): readonly string[] {
  if (value === undefined) return []
  const domains: string[] = []
  for (const part of value.split(',')) {
    let entry = part.trim().toLowerCase()
    if (!entry) continue
    entry = entry.replace(/^[a-z][a-z0-9+.-]*:\/\//, '').replace(/[/?#].*$/, '').replace(/^\*?\./, '').replace(/\.$/, '')
    if (entry && !domains.includes(entry)) domains.push(entry)
  }
  return domains
}

/** Why `url` is outside the allowlist, or `undefined` when it is allowed (or no allowlist is set). */
function domainAllowlistViolation(url: string, allowed: readonly string[] | undefined): string | undefined {
  if (allowed === undefined || allowed.length === 0) return undefined
  let hostname: string
  try {
    hostname = new URL(url).hostname.toLowerCase().replace(/\.$/, '')
  } catch {
    return undefined // not a URL: the normal URL validation reports it
  }
  const permitted = allowed.some(domain => hostname === domain || hostname.endsWith(`.${domain}`))
  return permitted
    ? undefined
    : `${hostname} is outside the research domain allowlist (${allowed.join(', ')}); set XERXES_RESEARCH_ALLOWED_DOMAINS to change it`
}

function enforceDomainAllowlist(url: string, allowed: readonly string[] | undefined): void {
  const reason = domainAllowlistViolation(url, allowed)
  if (reason !== undefined) throw new ValidationError('url', `is not allowed: ${reason}`, url)
}

async function assertPublicHttpUrl(value: string, safetyOptions: UrlSafetyOptions): Promise<string> {
  let parsed: URL
  try {
    parsed = new URL(value)
  } catch {
    throw new ValidationError('url', 'must be an absolute HTTP or HTTPS URL', value)
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new ValidationError('url', 'must use HTTP or HTTPS', value)
  }
  const safety = checkUrl(parsed.toString(), safetyOptions)
  if (!safety.allowed) {
    throw new ValidationError('url', `is not allowed: ${safety.reason}`, value)
  }
  // Resolve the host so a public name cannot hide private DNS answers (SSRF). This
  // runs before the initial request and on every redirect hop. Residual TOCTOU:
  // the fetch resolves the name again when dialing; see checkUrlDns.
  const dnsSafety = await checkUrlDns(parsed.toString(), safetyOptions)
  if (!dnsSafety.allowed) {
    throw new ValidationError('url', `is not allowed: ${dnsSafety.reason}`, value)
  }
  return parsed.toString()
}

function localUrlAnalysis(url: string, client: PublicWebClient): UrlAnalysis {
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    return {
      domain: '',
      fragment: '',
      isFetchable: false,
      isValid: false,
      params: '',
      path: '',
      query: '',
      scheme: '',
      url,
    }
  }
  const isHttp = parsed.protocol === 'http:' || parsed.protocol === 'https:'
  const safety = isHttp ? client.urlSafetyDecision(parsed.toString()) : undefined
  const hostname = parsed.hostname.toLowerCase()
  const hostParts = hostname.split('.').filter(Boolean)
  const pathParts = parsed.pathname.split(';')
  const path = pathParts.shift() ?? ''
  const params = pathParts.join(';')
  const result: {
    domain: string
    domainName?: string
    fragment: string
    isFetchable: boolean
    isValid: boolean
    params: string
    path: string
    query: string
    safetyReason?: string
    scheme: string
    subdomain?: string
    tld?: string
    url: string
  } = {
    domain: parsed.host,
    fragment: parsed.hash.slice(1),
    isFetchable: isHttp && (safety?.allowed ?? false),
    isValid: Boolean(parsed.protocol && parsed.host),
    params,
    path,
    query: parsed.search.slice(1),
    scheme: parsed.protocol.slice(0, -1),
    url,
  }
  if (safety !== undefined && !safety.allowed) result.safetyReason = safety.reason
  if (hostParts.length >= 2) {
    const last = hostParts[hostParts.length - 1]
    const secondLast = hostParts[hostParts.length - 2]
    if (last !== undefined && secondLast !== undefined) {
      result.tld = last
      result.domainName = `${secondLast}.${last}`
      if (hostParts.length > 2) result.subdomain = hostParts.slice(0, -2).join('.')
    }
  }
  return result
}

async function extractHtml(html: string, baseUrl: string, selector: string | undefined): Promise<{
  readonly images: readonly ScrapedImage[]
  readonly links: readonly ScrapedLink[]
  readonly meta: Readonly<Record<string, string>>
  readonly selectedContent: readonly string[]
  readonly text: string
  readonly title: string | null
}> {
  const titleParts: string[] = []
  const meta = Object.create(null) as Record<string, string>
  const links: ScrapedLink[] = []
  const images: ScrapedImage[] = []
  const linkStack: Array<{ text: string; url: string }> = []
  const selectedStack: Array<{ text: string }> = []
  const selectedContent: string[] = []
  const rewriter = new HTMLRewriter()
  rewriter.on('title', {
    text(chunk) {
      titleParts.push(chunk.text)
    },
  })
  rewriter.on('meta', {
    element(element) {
      const key = element.getAttribute('name') ?? element.getAttribute('property')
      const content = element.getAttribute('content')
      if (key && content !== null && !isPrototypeKey(key)) meta[key] = content
    },
  })
  rewriter.on('a[href]', {
    element(element) {
      const href = element.getAttribute('href')
      const url = href === null ? undefined : resolveHttpUrl(baseUrl, href)
      if (url === undefined) return
      const link = { text: '', url }
      linkStack.push(link)
      element.onEndTag(() => {
        const completed = linkStack.pop()
        if (completed !== undefined) links.push({ text: normalizeText(completed.text), url: completed.url })
      })
    },
    text(chunk) {
      const current = linkStack[linkStack.length - 1]
      if (current !== undefined) current.text += chunk.text
    },
  })
  rewriter.on('img[src]', {
    element(element) {
      const src = element.getAttribute('src')
      const resolved = src === null ? undefined : resolveHttpUrl(baseUrl, src)
      if (resolved !== undefined) images.push({ alt: element.getAttribute('alt') ?? '', src: resolved })
    },
  })
  if (selector !== undefined) {
    try {
      rewriter.on(selector, {
        element(element) {
          const entry = { text: '' }
          selectedStack.push(entry)
          element.onEndTag(() => {
            const completed = selectedStack.pop()
            if (completed !== undefined) selectedContent.push(normalizeText(completed.text))
          })
        },
        text(chunk) {
          const current = selectedStack[selectedStack.length - 1]
          if (current !== undefined) current.text += chunk.text
        },
      })
    } catch (error) {
      throw new ValidationError('selector', `is not supported: ${errorMessage(error)}`, selector)
    }
  }
  try {
    // HTMLRewriter handlers execute as the transformed body is consumed.
    await rewriter.transform(new Response(html)).text()
  } catch (error) {
    if (selector !== undefined) throw new ValidationError('selector', `is not supported: ${errorMessage(error)}`, selector)
    throw new ClientError('html', errorMessage(error), error)
  }
  return {
    images,
    links,
    meta,
    selectedContent: selectedContent.filter(Boolean),
    text: normalizeText(stripHtml(html)),
    title: titleParts.length ? normalizeText(titleParts.join('')) : null,
  }
}

function parseRssFeed(xml: string, includeContent: boolean, maxItems: number): RssFeed {
  const isAtom = /<feed(?:\s|>)/i.test(xml) && !/<rss(?:\s|>)/i.test(xml)
  const feedBody = firstTag(xml, isAtom ? 'feed' : 'channel') ?? xml
  const itemBodies = allTags(xml, isAtom ? 'entry' : 'item').slice(0, maxItems)
  const items = itemBodies.map(body => rssItem(body, isAtom, includeContent))
  const feedMetadata = feedBody.replace(/<(item|entry)(?:\s[^>]*)?>[\s\S]*?<\/\1\s*>/gi, '')
  return {
    description: textFromTag(feedMetadata, isAtom ? 'subtitle' : 'description'),
    items,
    link: linkFromXml(feedMetadata, isAtom),
    title: textFromTag(feedMetadata, 'title'),
    updated: textFromTag(feedMetadata, isAtom ? 'updated' : 'lastBuildDate'),
  }
}

function rssItem(body: string, isAtom: boolean, includeContent: boolean): RssFeedItem {
  const item: {
    author: string
    content?: string
    link: string
    published: string
    tags: readonly string[]
    title: string
  } = {
    author: textFromTag(body, isAtom ? 'author' : 'author'),
    link: linkFromXml(body, isAtom),
    published: textFromTag(body, isAtom ? 'published' : 'pubDate') || textFromTag(body, isAtom ? 'updated' : 'date'),
    tags: tagsFromXml(body),
    title: textFromTag(body, 'title'),
  }
  if (includeContent) {
    item.content = (textFromTag(body, 'encoded') || textFromTag(body, 'content') || textFromTag(body, 'summary')
      || textFromTag(body, 'description')).slice(0, MAX_RSS_CONTENT_CHARS)
  }
  return item
}

function allTags(xml: string, name: string): string[] {
  const expression = new RegExp(`<${name}(?:\\s[^>]*)?>([\\s\\S]*?)<\\/${name}\\s*>`, 'gi')
  const bodies: string[] = []
  for (const match of xml.matchAll(expression)) {
    const body = match[1]
    if (body !== undefined) bodies.push(body)
  }
  return bodies
}

function firstTag(xml: string, name: string): string | undefined {
  return allTags(xml, name)[0]
}

function textFromTag(xml: string, name: string): string {
  const qualifiedName = `(?:[\\w.-]+:)?${escapeRegex(name)}`
  const expression = new RegExp(`<${qualifiedName}(?:\\s[^>]*)?>([\\s\\S]*?)<\\/${qualifiedName}\\s*>`, 'i')
  const value = expression.exec(xml)?.[1]
  return value === undefined ? '' : normalizeText(stripXml(value))
}

function linkFromXml(xml: string, isAtom: boolean): string {
  if (isAtom) {
    const alternate = /<link\b[^>]*\bhref=["']([^"']+)["'][^>]*>/i.exec(xml)?.[1]
    return alternate === undefined ? '' : decodeEntities(alternate)
  }
  return textFromTag(xml, 'link')
}

function tagsFromXml(xml: string): readonly string[] {
  const values: string[] = []
  const expression = /<(?:[\w.-]+:)?category\b([^>]*)>([\s\S]*?)<\/(?:[\w.-]+:)?category\s*>|<(?:[\w.-]+:)?category\b([^>]*)\/>/gi
  for (const match of xml.matchAll(expression)) {
    const attributes = match[1] ?? match[3] ?? ''
    const term = /\bterm=["']([^"']+)["']/i.exec(attributes)?.[1]
    const text = term === undefined ? normalizeText(stripXml(match[2] ?? '')) : decodeEntities(term)
    if (text) values.push(text)
  }
  return values
}

function stripHtml(value: string): string {
  return value
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/<(script|style|noscript|template)\b[^>]*>[\s\S]*?<\/\1\s*>/gi, ' ')
    .replace(/<(br|hr)\b[^>]*>/gi, '\n')
    .replace(/<\/(address|article|blockquote|div|h[1-6]|li|p|section|table|tr)\s*>/gi, '\n')
    .replace(/<[^>]+>/g, ' ')
}

function stripXml(value: string): string {
  return value
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1')
    .replace(/<[^>]+>/g, ' ')
}

function normalizeText(value: string): string {
  return decodeEntities(value).replace(/\s+/g, ' ').trim()
}

function decodeEntities(value: string): string {
  return value
    .replace(/&#x([\da-f]+);/gi, (match, code: string) => decodedCodePoint(match, code, 16))
    .replace(/&#(\d+);/g, (match, code: string) => decodedCodePoint(match, code, 10))
    .replace(/&(amp|apos|gt|lt|nbsp|quot);/gi, (_match, name: string) => {
      const entities: Record<string, string> = { amp: '&', apos: "'", gt: '>', lt: '<', nbsp: ' ', quot: '"' }
      return entities[name.toLowerCase()] ?? _match
    })
}

function decodedCodePoint(fallback: string, value: string, radix: number): string {
  const codePoint = Number.parseInt(value, radix)
  if (!Number.isSafeInteger(codePoint) || codePoint < 0 || codePoint > 0x10ffff) return fallback
  try {
    return String.fromCodePoint(codePoint)
  } catch {
    return fallback
  }
}

function resolveHttpUrl(baseUrl: string, value: string): string | undefined {
  try {
    const parsed = new URL(value, baseUrl)
    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed.toString() : undefined
  } catch {
    return undefined
  }
}

function addQueryParameters(url: string, params: Readonly<Record<string, JsonValue>> | undefined): string {
  if (params === undefined) return url
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    throw new ValidationError('url', 'must be an absolute HTTP or HTTPS URL', url)
  }
  for (const [key, value] of Object.entries(params)) {
    if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
      parsed.searchParams.set(key, String(value))
    } else if (value === null) {
      parsed.searchParams.delete(key)
    } else {
      throw new ValidationError('params', 'values must be strings, numbers, booleans, or null', value)
    }
  }
  return parsed.toString()
}

function requestHeaders(headers: Readonly<Record<string, string>> | undefined): Record<string, string> {
  const result = Object.create(null) as Record<string, string>
  for (const [name, value] of Object.entries(headers ?? {})) {
    const normalized = name.trim().toLowerCase()
    if (!normalized || /[\r\n]/.test(name) || /[\r\n]/.test(value)) {
      throw new ValidationError('headers', 'must not contain empty names or line breaks', name)
    }
    if (RESTRICTED_REQUEST_HEADERS.has(normalized)) {
      throw new ValidationError('headers', `cannot set restricted header ${name}`, name)
    }
    result[name] = value
  }
  return result
}

function safeResponseHeaders(headers: Headers): Record<string, string> {
  const result = Object.create(null) as Record<string, string>
  for (const [name, value] of headers) {
    result[name] = SENSITIVE_RESPONSE_HEADERS.has(name.toLowerCase()) ? '[REDACTED]' : value
  }
  return result
}

function validMethod(value: string): string {
  const method = value.toUpperCase()
  if (!['GET', 'POST', 'PUT', 'DELETE', 'PATCH', 'HEAD', 'OPTIONS'].includes(method)) {
    throw new ValidationError('method', 'must be GET, POST, PUT, DELETE, PATCH, HEAD, or OPTIONS', value)
  }
  return method
}

function withSignal(init: RequestInit, signal: AbortSignal | undefined): RequestInit {
  if (signal === undefined) return init
  return { ...init, signal }
}

function remainingDeadlineMs(deadline: number, label: 'web request' | 'web response', totalTimeoutMs: number): number {
  const remaining = deadline - Date.now()
  if (remaining <= 0) {
    throw new XerxesTimeoutError(label, Math.max(1, Math.ceil(totalTimeoutMs / 1000)))
  }
  return remaining
}

async function runWithTimeout<T>(
  operation: (signal: AbortSignal) => Promise<T>,
  timeoutMs: number,
  signal: AbortSignal | undefined,
): Promise<T> {
  if (signal?.aborted) throw new ClientError('web', 'request cancelled before execution')
  const controller = new AbortController()
  const abort = () => controller.abort(signal?.reason)
  signal?.addEventListener('abort', abort, { once: true })
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  let onControllerAbort: (() => void) | undefined
  try {
    const inFlight = operation(controller.signal)
    // Suppress unhandled rejections if operation rejects after abort wins Promise.race.
    void inFlight.catch(() => {})
    return await Promise.race([
      inFlight,
      new Promise<T>((_resolve, reject) => {
        onControllerAbort = () => reject(new Error('request aborted'))
        controller.signal.addEventListener('abort', onControllerAbort, { once: true })
      }),
    ])
  } catch (error) {
    if (controller.signal.aborted && !signal?.aborted) {
      throw new XerxesTimeoutError('web request', Math.ceil(timeoutMs / 1000))
    }
    throw error
  } finally {
    clearTimeout(timer)
    signal?.removeEventListener('abort', abort)
    if (onControllerAbort !== undefined) {
      controller.signal.removeEventListener('abort', onControllerAbort)
    }
  }
}

/**
 * Read a response body up to `maxBytes`, under an optional deadline and signal.
 *
 * The byte cap is enforced both from content-length up front and on the
 * accumulated stream, exactly as before. What changed: each read races against
 * a composed abort (the caller's signal plus the deadline), so a body that
 * trickles forever can no longer hold a tool call open past every limit. On
 * timeout or cancellation the reader is cancelled — releasing the connection —
 * and a deadline miss surfaces as {@link XerxesTimeoutError}.
 */
async function boundedResponseText(
  response: Response,
  maxBytes: number,
  limits: { readonly signal?: AbortSignal | undefined; readonly timeoutMs?: number | undefined } = {},
): Promise<string> {
  const signal = limits.signal
  if (signal?.aborted) {
    void response.body?.cancel().catch(() => {})
    throw new ClientError('web', 'request cancelled before execution')
  }
  const declaredLength = response.headers.get('content-length')
  if (declaredLength !== null) {
    const length = Number.parseInt(declaredLength, 10)
    if (Number.isFinite(length) && length > maxBytes) {
      void response.body?.cancel().catch(() => {})
      throw new ClientError('web', `response exceeds ${maxBytes} byte limit`)
    }
  }
  if (response.body === null) return ''
  const reader = response.body.getReader()
  const controller = new AbortController()
  let timedOut = false
  const forwardCallerAbort = () => controller.abort(signal?.reason)
  signal?.addEventListener('abort', forwardCallerAbort, { once: true })
  const timer = limits.timeoutMs === undefined ? undefined : setTimeout(() => {
    timedOut = true
    controller.abort(new Error('response body read timed out'))
  }, limits.timeoutMs)
  const aborted = new Promise<never>((_resolve, reject) => {
    controller.signal.addEventListener('abort', () => reject(new Error('response aborted')), { once: true })
  })
  const chunks: Uint8Array[] = []
  let length = 0
  try {
    while (true) {
      // Deterministic abort precedence: once the deadline or caller abort has
      // fired, stop consuming immediately. Buffered stream chunks resolve
      // reader.read() synchronously and can otherwise win Promise.race
      // repeatedly, draining up to the byte cap before the abort is observed
      // and misclassifying a deadline cutoff as a size failure.
      if (controller.signal.aborted) break
      const chunk = await Promise.race([reader.read(), aborted])
      if (chunk.done) break
      length += chunk.value.byteLength
      if (length > maxBytes) {
        await reader.cancel()
        throw new ClientError('web', `response exceeds ${maxBytes} byte limit`)
      }
      chunks.push(chunk.value)
    }
  } catch (error) {
    // Release the connection promptly on every abort path; the bytes in flight
    // are worthless once the caller has stopped waiting.
    void reader.cancel().catch(() => {})
    if (controller.signal.aborted) {
      if (timedOut) {
        throw new XerxesTimeoutError('web response', Math.max(1, Math.ceil((limits.timeoutMs ?? 0) / 1000)))
      }
      if (!signal?.aborted) {
        throw new ClientError('web', 'request aborted during response download')
      }
      throw signal.reason ?? new ClientError('web', 'request cancelled during response download')
    }
    throw error
  } finally {
    if (timer !== undefined) clearTimeout(timer)
    signal?.removeEventListener('abort', forwardCallerAbort)
    try {
      reader.releaseLock()
    } catch {
      // Cancelled readers release their own lock; nothing to do.
    }
  }
  const combined = new Uint8Array(length)
  let offset = 0
  for (const chunk of chunks) {
    combined.set(chunk, offset)
    offset += chunk.byteLength
  }
  return new TextDecoder().decode(combined)
}

function optionalStringRecord(inputs: JsonObject, name: string): Readonly<Record<string, string>> | undefined {
  const value = inputs[name]
  if (value === undefined) return undefined
  if (!isObject(value)) throw new ValidationError(name, 'must be an object of strings', value)
  const result: Record<string, string> = {}
  for (const [key, entry] of Object.entries(value)) {
    if (typeof entry !== 'string') throw new ValidationError(name, 'must be an object of strings', value)
    result[key] = entry
  }
  return result
}

function optionalJsonObject(inputs: JsonObject, name: string): JsonObject | undefined {
  const value = inputs[name]
  if (value === undefined) return undefined
  if (!isObject(value)) throw new ValidationError(name, 'must be a JSON object', value)
  return value
}

function webScrapeRequestFromInputs(inputs: JsonObject): WebScrapeRequest {
  const request: {
    cleanText: boolean
    extractImages: boolean
    extractLinks: boolean
    selector?: string
    timeoutMs: number
    url: string
  } = {
    cleanText: optionalBoolean(inputs, 'clean_text', true),
    extractImages: optionalBoolean(inputs, 'extract_images', false),
    extractLinks: optionalBoolean(inputs, 'extract_links', false),
    timeoutMs: timeoutMilliseconds(inputs),
    url: requiredString(inputs, 'url'),
  }
  const selector = optionalString(inputs, 'selector')
  if (selector !== undefined) request.selector = selector
  return request
}

function apiRequestFromInputs(inputs: JsonObject): ApiRequest {
  const request: {
    data?: string
    headers?: Readonly<Record<string, string>>
    jsonData?: JsonObject
    method?: string
    params?: Readonly<Record<string, JsonValue>>
    timeoutMs: number
    url: string
  } = {
    timeoutMs: timeoutMilliseconds(inputs),
    url: requiredString(inputs, 'url'),
  }
  const data = optionalString(inputs, 'data')
  const headers = optionalStringRecord(inputs, 'headers')
  const jsonData = optionalJsonObject(inputs, 'json_data')
  const method = optionalString(inputs, 'method')
  const params = optionalJsonObject(inputs, 'params')
  if (data !== undefined) request.data = data
  if (headers !== undefined) request.headers = headers
  if (jsonData !== undefined) request.jsonData = jsonData
  if (method !== undefined) request.method = method
  if (params !== undefined) request.params = params
  return request
}

function isObject(value: JsonValue): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function timeoutMilliseconds(inputs: JsonObject): number {
  const seconds = optionalInteger(inputs, 'timeout', 30)
  return boundedInteger(seconds, 'timeout', 1, Math.floor(MAX_TIMEOUT_MS / 1000)) * 1000
}

function fetchOptions(
  signal: AbortSignal | undefined,
  timeoutMs: number | undefined,
  allowedDomains?: readonly string[],
): PublicFetchOptions {
  const options: { allowedDomains?: readonly string[]; signal?: AbortSignal; timeoutMs?: number } = {}
  if (signal !== undefined) options.signal = signal
  if (timeoutMs !== undefined) options.timeoutMs = timeoutMs
  if (allowedDomains !== undefined) options.allowedDomains = allowedDomains
  return options
}

function boundedInteger(value: number, name: string, minimum: number, maximum: number): number {
  if (!Number.isInteger(value) || value < minimum || value > maximum) {
    throw new ConfigurationError(name, `must be an integer between ${minimum} and ${maximum}`)
  }
  return value
}

function hasHeader(headers: Readonly<Record<string, string>>, expected: string): boolean {
  return Object.keys(headers).some(name => name.toLowerCase() === expected)
}

function isPrototypeKey(value: string): boolean {
  return value === '__proto__' || value === 'constructor' || value === 'prototype'
}

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

async function nativeFetch(url: string, init: RequestInit): Promise<Response> {
  return fetch(url, init)
}
