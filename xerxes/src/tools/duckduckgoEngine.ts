// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ClientError, ConfigurationError, ValidationError } from '../core/errors.js'
import { errorMessage, stringValue } from '../core/parse.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { isJsonObject, type JsonObject, type JsonValue, type ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalInteger, optionalString, optionalStringArray, requiredString } from './inputs.js'
import { sArr, sBool, sEnum, sInt, sStr, toolDef } from './schemaKit.js'
import { DEFAULT_SOURCE_SESSION, getSourceLog } from './sourceLog.js'
import { PUBLIC_WEB_READ_CAPABILITIES, PublicWebClient } from './webTools.js'

const DUCKDUCKGO_INSTANT_ANSWER_ENDPOINT = 'https://api.duckduckgo.com/'
const MAX_SEARCH_RESULTS = 30
const DEFAULT_TITLE_LIMIT = 200
const DEFAULT_SNIPPET_LIMIT = 1_000
const SEARCH_TYPES = ['text', 'images', 'videos', 'news', 'maps'] as const
const SAFE_SEARCHES = ['strict', 'moderate', 'off'] as const
const TIME_LIMITS = ['day', 'week', 'month', 'year'] as const

export type DuckDuckGoSearchType = (typeof SEARCH_TYPES)[number]
export type DuckDuckGoSafeSearch = (typeof SAFE_SEARCHES)[number]
export type DuckDuckGoTimeLimit = (typeof TIME_LIMITS)[number]

export interface DuckDuckGoSearchRequest {
  readonly allowedDomains?: readonly string[]; readonly excludeKeywords?: readonly string[]; readonly excludedDomains?: readonly string[]
  readonly fileType?: string; readonly mustIncludeKeywords?: readonly string[]; readonly nResults?: number; readonly query: string
  readonly region?: string; readonly safeSearch?: DuckDuckGoSafeSearch; readonly searchType?: DuckDuckGoSearchType
  readonly snippetLengthLimit?: number; readonly timeLimit?: DuckDuckGoTimeLimit; readonly titleLengthLimit?: number
}
export interface DuckDuckGoSearchResult {
  readonly description?: string; readonly imageUrl?: string; readonly snippet?: string; readonly source?: string
  readonly thumbnail?: string; readonly title: string; readonly url: string
}
export interface DuckDuckGoSearchMetadata {
  readonly effectiveSearchType: DuckDuckGoSearchType; readonly filtersApplied: Readonly<Record<string, JsonValue>>
  readonly query: string; readonly searchType: DuckDuckGoSearchType; readonly timestamp: string; readonly totalResults: number
}
export interface DuckDuckGoSearchResponse { readonly metadata: DuckDuckGoSearchMetadata; readonly results: readonly DuckDuckGoSearchResult[] }
export interface DuckDuckGoSearchProvider {
  search(request: RequiredSearchRequest, signal?: AbortSignal): Promise<readonly DuckDuckGoSearchResult[]>
  suggestions?(query: string, region: string, signal?: AbortSignal): Promise<readonly string[]>
  translate?(query: string, toLanguage: string, signal?: AbortSignal): Promise<string>
}
export interface DuckDuckGoInstantAnswerOptions { readonly endpoint?: string; readonly webClient?: PublicWebClient }

type RequiredSearchRequest = DuckDuckGoSearchRequest & {
  readonly allowedDomains: readonly string[]; readonly excludeKeywords: readonly string[]; readonly excludedDomains: readonly string[]
  readonly mustIncludeKeywords: readonly string[]; readonly nResults: number; readonly region: string
  readonly safeSearch: DuckDuckGoSafeSearch; readonly searchType: DuckDuckGoSearchType
}

/** Provider-neutral search facade; it does not scrape DuckDuckGo HTML. */
export class DuckDuckGoSearch {
  constructor(private readonly provider: DuckDuckGoSearchProvider) {}

  async search(request: DuckDuckGoSearchRequest, signal?: AbortSignal): Promise<DuckDuckGoSearchResponse> {
    const n = normalizeRequest(request)
    const results = filterResults(await this.provider.search(n, signal), n)
    return {
      metadata: {
        effectiveSearchType: n.searchType,
        filtersApplied: {
          allowed_domains: [...n.allowedDomains], excluded_domains: [...n.excludedDomains], file_type: n.fileType ?? null,
          keyword_filters: { exclude: [...n.excludeKeywords], must_include: [...n.mustIncludeKeywords] },
          region: n.region, safesearch: n.safeSearch, timelimit: n.timeLimit ?? null,
        },
        query: n.query, searchType: n.searchType, timestamp: new Date().toISOString(), totalResults: results.length,
      },
      results,
    }
  }

  async searchMultipleSources(
    query: string, sources: readonly DuckDuckGoSearchType[] = ['text', 'news'], nResultsPerSource = 3, signal?: AbortSignal,
  ): Promise<Readonly<Record<string, DuckDuckGoSearchResponse | { readonly error: string }>>> {
    const output: Record<string, DuckDuckGoSearchResponse | { readonly error: string }> = {}
    for (const searchType of sources) {
      try { output[searchType] = await this.search({ nResults: nResultsPerSource, query, searchType }, signal) }
      catch (error) { output[searchType] = { error: errorMessage(error) } }
    }
    return output
  }

  async suggestions(query: string, region = 'us-en', signal?: AbortSignal): Promise<readonly string[]> {
    if (!this.provider.suggestions) throw new ConfigurationError('DuckDuckGoSearch', 'configured provider does not implement suggestions')
    return this.provider.suggestions(query, region, signal)
  }

  async translate(query: string, toLanguage = 'en', signal?: AbortSignal): Promise<string> {
    if (!this.provider.translate) throw new ConfigurationError('DuckDuckGoSearch', 'configured provider does not implement translation')
    return this.provider.translate(query, toLanguage, signal)
  }
}

/** Public no-key Instant Answer adapter. It is intentionally limited to text answers and related topics. */
export class DuckDuckGoInstantAnswerProvider implements DuckDuckGoSearchProvider {
  private readonly endpoint: string
  private readonly webClient: PublicWebClient

  constructor(options: DuckDuckGoInstantAnswerOptions = {}) {
    this.endpoint = options.endpoint ?? DUCKDUCKGO_INSTANT_ANSWER_ENDPOINT
    this.webClient = options.webClient ?? new PublicWebClient()
  }

  async search(request: RequiredSearchRequest, signal?: AbortSignal): Promise<readonly DuckDuckGoSearchResult[]> {
    if (request.searchType !== 'text') {
      throw new ConfigurationError('DuckDuckGoSearch', 'the public Instant Answer API supports text answers only; configure a licensed provider for images, videos, news, or maps')
    }
    let endpoint: URL
    try { endpoint = new URL(this.endpoint) } catch { throw new ConfigurationError('endpoint', 'must be an absolute DuckDuckGo Instant Answer API URL') }
    endpoint.searchParams.set('q', request.query)
    endpoint.searchParams.set('format', 'json')
    endpoint.searchParams.set('no_html', '1')
    endpoint.searchParams.set('skip_disambig', '1')
    endpoint.searchParams.set('kl', request.region)
    const fetched = await this.webClient.fetch(endpoint.href, { method: 'GET' }, signal === undefined ? {} : { signal })
    if (!fetched.response.ok) throw new ClientError('duckduckgo', `Instant Answer API returned HTTP ${fetched.response.status}`)
    const parsed = JSON.parse(await this.webClient.text(fetched.response)) as JsonValue
    if (!isJsonObject(parsed)) throw new ClientError('duckduckgo', 'Instant Answer API returned a non-object JSON payload')
    return instantAnswerResults(parsed, request.nResults)
  }
}

export const DUCKDUCKGO_SEARCH_DEFINITION: ToolDefinition = toolDef(
  'DuckDuckGoSearch',
  'Look a topic up through the DuckDuckGo Instant Answer API (no key, no browser, no HTML scraping). This is NOT general web search: it returns an encyclopedic abstract (usually Wikipedia) plus related topics for well-known entities and concepts, and an empty list for most specific, recent, or long-tail queries — an empty result means the API has no instant answer, not that nothing exists, so do not retry with rewordings; fetch a known URL with WebScraper or a docs/API endpoint with APIClient instead. Only search_type "text" works; images, videos, news, and maps fail with a configuration error. allowed_domains, excluded_domains, must_include_keywords, and exclude_keywords filter the returned results after the fact, so they can only shrink the list. Results are recorded in the session source log.',
  {
    query: sStr(), search_type: sEnum(SEARCH_TYPES, undefined, { default: 'text' }),
    n_results: sInt(undefined, { minimum: 1, maximum: MAX_SEARCH_RESULTS, default: 5 }),
    title_length_limit: sInt(undefined, { minimum: 0, default: DEFAULT_TITLE_LIMIT }),
    snippet_length_limit: sInt(undefined, { minimum: 0, default: DEFAULT_SNIPPET_LIMIT }),
    region: sStr(undefined, { default: 'us-en' }), safesearch: sEnum(SAFE_SEARCHES, undefined, { default: 'moderate' }),
    timelimit: sEnum(TIME_LIMITS), allowed_domains: sArr(sStr()), excluded_domains: sArr(sStr()),
    must_include_keywords: sArr(sStr()), exclude_keywords: sArr(sStr()), file_type: sStr(),
    return_metadata: sBool(undefined, { default: false }),
  },
  ['query'],
)

export function registerDuckDuckGoSearchTool(registry: ToolRegistry, search: DuckDuckGoSearch, agentId = 'default'): void {
  registry.register(DUCKDUCKGO_SEARCH_DEFINITION, async (inputs, context, signal) => {
    const result = await search.search(searchRequestFromInputs(inputs), signal)
    const log = getSourceLog(), sessionId = context.sessionId ?? DEFAULT_SOURCE_SESSION
    for (const entry of result.results) log.record({ sessionId, title: entry.title, tool: 'DuckDuckGoSearch', url: entry.url })
    return optionalBoolean(inputs, 'return_metadata', false) ? result : result.results
  }, agentId, PUBLIC_WEB_READ_CAPABILITIES)
}

const LIMITATIONS = Object.freeze([
  'The public DuckDuckGo Instant Answer API has no API key but does not provide general web, image, video, news, or map search.',
  'Full DuckDuckGo search requires a host-provided provider adapter with its own authorized API or service agreement.',
  'DuckDuckGo HTML scraping and browser automation are deliberately not implemented.',
])
export const duckDuckGoSearchLimitations = (): readonly string[] => LIMITATIONS

function normalizeRequest(request: DuckDuckGoSearchRequest): RequiredSearchRequest {
  const query = request.query.trim()
  if (!query) throw new ValidationError('query', 'must be non-empty', request.query)
  const nResults = request.nResults ?? 5
  if (!Number.isInteger(nResults) || nResults < 1 || nResults > MAX_SEARCH_RESULTS) {
    throw new ValidationError('n_results', `must be an integer between 1 and ${MAX_SEARCH_RESULTS}`, nResults)
  }
  const titleLengthLimit = optLengthLimit(request.titleLengthLimit, 'title_length_limit')
  const snippetLengthLimit = optLengthLimit(request.snippetLengthLimit, 'snippet_length_limit')
  const fileType = request.fileType?.trim()
  const allowedDomains = trimList(request.allowedDomains), excludedDomains = trimList(request.excludedDomains)
  const normalizedQuery = [
    query, fileType ? `filetype:${fileType}` : '',
    allowedDomains.length ? `(${allowedDomains.map(d => `site:${d}`).join(' OR ')})` : '',
    ...excludedDomains.map(d => `-site:${d}`),
  ].filter(Boolean).join(' ')
  return {
    allowedDomains, excludeKeywords: trimList(request.excludeKeywords), excludedDomains,
    mustIncludeKeywords: trimList(request.mustIncludeKeywords), nResults, query: normalizedQuery,
    region: request.region?.trim() || 'us-en', safeSearch: request.safeSearch ?? 'moderate', searchType: request.searchType ?? 'text',
    ...(fileType ? { fileType } : {}), ...(snippetLengthLimit === undefined ? {} : { snippetLengthLimit }),
    ...(request.timeLimit === undefined ? {} : { timeLimit: request.timeLimit }), ...(titleLengthLimit === undefined ? {} : { titleLengthLimit }),
  }
}

function filterResults(results: readonly DuckDuckGoSearchResult[], req: RequiredSearchRequest): DuckDuckGoSearchResult[] {
  const allowed = req.allowedDomains.map(cleanDomain), excluded = req.excludedDomains.map(cleanDomain)
  const mustInclude = req.mustIncludeKeywords.map(k => k.toLowerCase()), exclude = req.excludeKeywords.map(k => k.toLowerCase())
  const output: DuckDuckGoSearchResult[] = []
  for (const r of results) {
    const host = httpHostname(r.url)
    if (host === undefined) continue
    if (allowed.length && !allowed.some(d => host === d || host.endsWith(`.${d}`))) continue
    if (excluded.some(d => host === d || host.endsWith(`.${d}`))) continue
    const searchable = `${r.title} ${r.snippet ?? r.description ?? ''}`.toLowerCase()
    if (mustInclude.some(k => !searchable.includes(k)) || exclude.some(k => searchable.includes(k))) continue
    output.push({
      ...(r.description === undefined ? {} : { description: trunc(r.description, req.snippetLengthLimit) }),
      ...(r.imageUrl === undefined ? {} : { imageUrl: r.imageUrl }),
      ...(r.snippet === undefined ? {} : { snippet: trunc(r.snippet, req.snippetLengthLimit) }),
      ...(r.source === undefined ? {} : { source: r.source }),
      ...(r.thumbnail === undefined ? {} : { thumbnail: r.thumbnail }),
      title: trunc(r.title, req.titleLengthLimit), url: r.url,
    })
    if (output.length >= req.nResults) break
  }
  return output
}

function instantAnswerResults(payload: JsonObject, maximum: number): DuckDuckGoSearchResult[] {
  const results: DuckDuckGoSearchResult[] = []
  const abstractUrl = stringValue(payload.AbstractURL), abstractText = stringValue(payload.AbstractText)
  if (abstractUrl && abstractText && httpHostname(abstractUrl) !== undefined) {
    results.push({ snippet: abstractText, source: stringValue(payload.AbstractSource) || 'DuckDuckGo Instant Answer', title: stringValue(payload.Heading) || abstractUrl, url: abstractUrl })
  }
  collectTopics(payload.RelatedTopics, results, maximum)
  return results.slice(0, maximum)
}

function collectTopics(value: JsonValue | undefined, results: DuckDuckGoSearchResult[], maximum: number): void {
  if (!Array.isArray(value) || results.length >= maximum) return
  for (const entry of value) {
    if (results.length >= maximum) return
    if (!isJsonObject(entry)) continue
    if (entry.Topics !== undefined) { collectTopics(entry.Topics, results, maximum); continue }
    const url = stringValue(entry.FirstURL), text = stringValue(entry.Text)
    if (url && text && httpHostname(url) !== undefined) results.push({ source: 'DuckDuckGo Instant Answer', snippet: text, title: text, url })
  }
}

function searchRequestFromInputs(inputs: JsonObject): DuckDuckGoSearchRequest {
  const fileType = optionalString(inputs, 'file_type'), timeLimit = optionalString(inputs, 'timelimit')
  if (timeLimit !== undefined && !(TIME_LIMITS as readonly string[]).includes(timeLimit)) {
    throw new ValidationError('timelimit', 'must be day, week, month, or year', timeLimit)
  }
  return {
    allowedDomains: optionalStringArray(inputs, 'allowed_domains'), excludeKeywords: optionalStringArray(inputs, 'exclude_keywords'),
    excludedDomains: optionalStringArray(inputs, 'excluded_domains'), mustIncludeKeywords: optionalStringArray(inputs, 'must_include_keywords'),
    nResults: optionalInteger(inputs, 'n_results', 5), query: requiredString(inputs, 'query'),
    region: optionalString(inputs, 'region') ?? 'us-en', safeSearch: enumValue(inputs, 'safesearch', SAFE_SEARCHES, 'moderate'),
    searchType: enumValue(inputs, 'search_type', SEARCH_TYPES, 'text'),
    snippetLengthLimit: optionalInteger(inputs, 'snippet_length_limit', DEFAULT_SNIPPET_LIMIT),
    titleLengthLimit: optionalInteger(inputs, 'title_length_limit', DEFAULT_TITLE_LIMIT),
    ...(fileType === undefined ? {} : { fileType }), ...(timeLimit === undefined ? {} : { timeLimit: timeLimit as DuckDuckGoTimeLimit }),
  }
}

function enumValue<T extends string>(inputs: JsonObject, name: string, values: readonly T[], fallback: T): T {
  const value = optionalString(inputs, name) ?? fallback
  if (!values.includes(value as T)) throw new ValidationError(name, `must be one of ${values.join(', ')}`, value)
  return value as T
}

function optLengthLimit(value: number | undefined, name: string): number | undefined {
  if (value === undefined) return undefined
  if (!Number.isInteger(value) || value < 0) throw new ValidationError(name, 'must be a non-negative integer', value)
  return value
}

const trimList = (values?: readonly string[]): string[] => (values ?? []).map(v => v.trim()).filter(Boolean)
const trunc = (v: string, limit: number | undefined): string => (limit === undefined ? v : v.slice(0, limit))
function cleanDomain(value: string): string {
  try { return new URL(value.includes('://') ? value : `https://${value}`).hostname.toLowerCase() }
  catch { return value.toLowerCase().replace(/^\.+|\.+$/g, '') }
}
function httpHostname(value: string): string | undefined {
  try { const u = new URL(value); return u.protocol === 'http:' || u.protocol === 'https:' ? u.hostname.toLowerCase() : undefined }
  catch { return undefined }
}
