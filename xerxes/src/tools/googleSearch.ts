// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ValidationError } from '../core/errors.js'
import { stringValue } from '../core/parse.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { isJsonObject, type JsonObject, type JsonValue, type ToolDefinition } from '../types/toolCalls.js'
import { optionalInteger, optionalString, requiredString } from './inputs.js'
import { sInt, sStr, toolDef } from './schemaKit.js'
import { PUBLIC_WEB_READ_CAPABILITIES, PublicWebClient } from './webTools.js'

const GOOGLE_CUSTOM_SEARCH_ENDPOINT = 'https://www.googleapis.com/customsearch/v1'
const GOOGLE_RESULT_LIMIT = 10

export interface GoogleCustomSearchOptions { readonly apiKey: string; readonly endpoint?: string; readonly safeSearch?: 'active' | 'off'; readonly searchEngineId: string; readonly webClient?: PublicWebClient }
export interface GoogleSearchRequest { readonly nResults?: number; readonly query: string; readonly site?: string; readonly timeRange?: string }
export interface GoogleSearchResult { readonly displayedUrl: string; readonly snippet: string; readonly title: string; readonly url: string }
export interface GoogleSearchResponse { readonly count?: number; readonly engine: 'google_api'; readonly error?: string; readonly query: string; readonly results: readonly GoogleSearchResult[]; readonly searchInformation?: JsonObject }

/** Google Custom Search JSON API client. It intentionally has no anonymous HTML-scraping fallback. */
export class GoogleCustomSearchClient {
  private readonly apiKey: string
  private readonly endpoint: string
  private readonly safeSearch: 'active' | 'off'
  private readonly searchEngineId: string
  private readonly webClient: PublicWebClient

  constructor(options: GoogleCustomSearchOptions) {
    this.apiKey = requiredConfig(options.apiKey, 'apiKey')
    this.searchEngineId = requiredConfig(options.searchEngineId, 'searchEngineId')
    this.endpoint = options.endpoint ?? GOOGLE_CUSTOM_SEARCH_ENDPOINT
    this.safeSearch = options.safeSearch ?? 'off'
    this.webClient = options.webClient ?? new PublicWebClient()
  }

  async search(request: GoogleSearchRequest, signal?: AbortSignal): Promise<GoogleSearchResponse> {
    const query = request.query.trim()
    if (!query) throw new ValidationError('query', 'must be non-empty', request.query)
    const rawCount = request.nResults ?? 5
    if (!Number.isInteger(rawCount) || rawCount < 1) throw new ValidationError('n_results', 'must be a positive integer', rawCount)
    const nResults = Math.min(rawCount, GOOGLE_RESULT_LIMIT)
    const fetched = await this.webClient.fetch(this.requestUrl(query, nResults, request.site, request.timeRange), { method: 'GET' }, signal === undefined ? {} : { signal })
    if (!fetched.response.ok) return { engine: 'google_api', error: `HTTP ${fetched.response.status}`, query, results: [] }
    let payload: JsonObject
    try {
      const parsed = JSON.parse(await this.webClient.text(fetched.response)) as JsonValue
      if (!isJsonObject(parsed)) throw new Error('expected object')
      payload = parsed
    } catch { return { engine: 'google_api', error: 'Google Custom Search returned invalid JSON', query, results: [] } }
    const results = googleResults(payload.items, nResults)
    return { count: results.length, engine: 'google_api', query, results, ...(isJsonObject(payload.searchInformation) ? { searchInformation: payload.searchInformation } : {}) }
  }

  private requestUrl(query: string, nResults: number, site: string | undefined, timeRange: string | undefined): string {
    let endpoint: URL
    try { endpoint = new URL(this.endpoint) } catch { throw new ConfigurationError('endpoint', 'must be an absolute Google Custom Search API URL') }
    if (endpoint.protocol !== 'http:' && endpoint.protocol !== 'https:') throw new ConfigurationError('endpoint', 'must use HTTP or HTTPS')
    const sitePrefix = site?.trim()
    endpoint.searchParams.set('key', this.apiKey)
    endpoint.searchParams.set('cx', this.searchEngineId)
    endpoint.searchParams.set('q', sitePrefix ? `site:${sitePrefix} ${query}` : query)
    endpoint.searchParams.set('num', String(nResults))
    endpoint.searchParams.set('safe', this.safeSearch)
    if (timeRange !== undefined) {
      if (!/^[dwmy]\d*$/i.test(timeRange)) throw new ValidationError('time_range', 'must use Google dateRestrict syntax such as d, w, m, y, or m6', timeRange)
      endpoint.searchParams.set('dateRestrict', timeRange)
    }
    return endpoint.href
  }
}

export const GOOGLE_SEARCH_DEFINITION: ToolDefinition = toolDef(
  'GoogleSearch',
  'General web search through the Google Custom Search JSON API, registered only when the host has GOOGLE_CSE_API_KEY and GOOGLE_CSE_ID set. Prefer it over DuckDuckGoSearch for specific, recent, or long-tail queries. It returns at most 10 results per call (title, url, displayedUrl, snippet) — snippets are short search-engine excerpts, not page content, so open the pages you rely on with WebScraper before quoting them. An HTTP failure (quota exhausted, bad key) is a normal result carrying `error` and an empty `results` list, not a thrown error: read `error` before concluding nothing exists. `site` restricts to one domain; `time_range` uses Google dateRestrict syntax (d, w, m, y, or a count such as m6), anything else is refused. Each call spends paid API quota, so do not loop on rewordings.',
  { query: sStr(), n_results: sInt(undefined, { minimum: 1, maximum: GOOGLE_RESULT_LIMIT, default: 5 }), site: sStr(), time_range: sStr('Google dateRestrict value such as d, w, m, y, or m6.') },
  ['query'],
)

export function registerGoogleSearchTool(registry: ToolRegistry, search: GoogleCustomSearchClient, agentId = 'default'): void {
  registry.register(GOOGLE_SEARCH_DEFINITION, (inputs, _c, signal) => {
    const site = optionalString(inputs, 'site'), timeRange = optionalString(inputs, 'time_range')
    return search.search({ nResults: optionalInteger(inputs, 'n_results', 5), query: requiredString(inputs, 'query'), ...(site === undefined ? {} : { site }), ...(timeRange === undefined ? {} : { timeRange }) }, signal)
  }, agentId, PUBLIC_WEB_READ_CAPABILITIES)
}

export const GOOGLE_CSE_API_KEY_ENV = 'GOOGLE_CSE_API_KEY'
export const GOOGLE_CSE_ID_ENV = 'GOOGLE_CSE_ID'

export function googleSearchFromEnv(env: Readonly<Record<string, string | undefined>>, webClient?: PublicWebClient): GoogleCustomSearchClient | undefined {
  const apiKey = env[GOOGLE_CSE_API_KEY_ENV]?.trim() ?? '', searchEngineId = env[GOOGLE_CSE_ID_ENV]?.trim() ?? ''
  return apiKey && searchEngineId ? new GoogleCustomSearchClient({ apiKey, searchEngineId, ...(webClient === undefined ? {} : { webClient }) }) : undefined
}

const LIMITATIONS = Object.freeze([
  'GoogleSearch requires an explicit Google Custom Search API key and search-engine id.',
  'Anonymous Google HTML scraping is deliberately not implemented.',
])
export const googleSearchLimitations = (): readonly string[] => LIMITATIONS

function requiredConfig(value: string, name: string): string {
  const normalized = value.trim()
  if (!normalized) throw new ConfigurationError(name, 'must be explicitly configured')
  return normalized
}

function googleResults(value: JsonValue | undefined, maximum: number): GoogleSearchResult[] {
  if (!Array.isArray(value)) return []
  const results: GoogleSearchResult[] = []
  for (const item of value) {
    if (!isJsonObject(item)) continue
    const url = stringValue(item.link)
    if (!url) continue
    results.push({ displayedUrl: stringValue(item.displayLink), snippet: stringValue(item.snippet), title: stringValue(item.title), url })
    if (results.length >= maximum) break
  }
  return results
}
