// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { optionalString } from '../core/parse.js'
import { requireSkillText, skillFetchText, type SkillFetch } from './http.js'

export const ARXIV_QUERY_URL = 'https://export.arxiv.org/api/query'

export interface ArxivSearchOptions {
  readonly query?: string; readonly author?: string; readonly category?: string
  readonly ids?: string; readonly maxResults?: number; readonly sort?: string
}
export interface ArxivPaper {
  readonly abstract: string; readonly arxivId: string; readonly authors: readonly string[]
  readonly categories: readonly string[]; readonly pdfUrl: string; readonly published: string
  readonly title: string; readonly updated: string; readonly url: string; readonly version: string
}
export interface ArxivSearchResult { readonly papers: readonly ArxivPaper[]; readonly totalResults?: number }
export interface ArxivClientOptions { readonly endpoint?: string; readonly fetchImplementation?: SkillFetch }

const SORT_BY: Readonly<Record<string, string>> = { date: 'submittedDate', updated: 'lastUpdatedDate' }
const XML_ENTITIES: Readonly<Record<string, string>> = { '&lt;': '<', '&gt;': '>', '&quot;': '"', '&apos;': "'", '&amp;': '&' }
const XML_ENTITY_RE = /&(?:#x([\da-f]+)|#(\d+)|lt|gt|quot|apos|amp);/gi
const ENTRY_RE = /<(?:[\w-]+:)?entry\b[^>]*>([\s\S]*?)<\/(?:[\w-]+:)?entry\s*>/gi
const AUTHOR_RE = /<(?:[\w-]+:)?author\b[^>]*>([\s\S]*?)<\/(?:[\w-]+:)?author\s*>/gi
const CATEGORY_RE = /<(?:[\w-]+:)?category\b([^>]*)\/?\s*>/gi
const TERM_ATTR_RE = /\bterm\s*=\s*(["'])(.*?)\1/i
const FIRST_TAG_RE = Object.fromEntries(
  ['totalResults', 'title', 'id', 'published', 'updated', 'name', 'summary'].map(tag => [
    tag, new RegExp(`<(?:(?:[\\w-]+):)?${tag}\\b[^>]*>([\\s\\S]*?)<\\/(?:(?:[\\w-]+):)?${tag}\\s*>`, 'i'),
  ]),
) as Readonly<Record<'totalResults' | 'title' | 'id' | 'published' | 'updated' | 'name' | 'summary', RegExp>>

export function arxivSearchUrl(options: ArxivSearchOptions = {}, endpoint = ARXIV_QUERY_URL): string {
  const ids = optionalString(options.ids), query = optionalString(options.query)
  const author = optionalString(options.author), category = optionalString(options.category)
  const maxResults = options.maxResults ?? 5
  if (!Number.isSafeInteger(maxResults) || maxResults < 0) throw new RangeError('maxResults must be a non-negative safe integer')
  let filterParam: string
  if (ids) {
    filterParam = `id_list=${ids}`
  } else {
    const parts = [...(query ? [`all:${arxivQuote(query)}`] : []), ...(author ? [`au:${arxivQuote(author)}`] : []), ...(category ? [`cat:${category}`] : [])]
    if (!parts.length) throw new TypeError('provide an arXiv query, author, category, or id list')
    filterParam = `search_query=${parts.join('+AND+')}`
  }
  const sort = options.sort ?? 'relevance'
  return `${requireSkillText(endpoint, 'endpoint').replace(/\?+$/, '')}?${filterParam}&max_results=${maxResults}&sortBy=${SORT_BY[sort] ?? sort}&sortOrder=descending`
}

export function parseArxivAtom(xml: string): ArxivSearchResult {
  const papers = [...xml.matchAll(ENTRY_RE)].map(match => parseArxivEntry(match[1] ?? ''))
  const totalText = FIRST_TAG_RE.totalResults.exec(xml)?.[1]
  const totalResults = totalText !== undefined && Number.isFinite(Number(totalText)) ? Number(totalText) : undefined
  return { papers, ...(totalResults === undefined ? {} : { totalResults }) }
}

export function formatArxivResult(result: ArxivSearchResult): string {
  if (!result.papers.length) return 'No results found.'
  const lines = result.totalResults === undefined ? [] : [`Found ${result.totalResults} results (showing ${result.papers.length})`, '']
  for (const [i, p] of result.papers.entries()) {
    const abstract = p.abstract.length > 300 ? `${p.abstract.slice(0, 300)}...` : p.abstract
    lines.push(
      `${i + 1}. ${p.title}`,
      `   ID: ${p.arxivId}${p.version} | Published: ${p.published} | Updated: ${p.updated}`,
      `   Authors: ${p.authors.join(', ')}`,
      `   Categories: ${p.categories.join(', ')}`,
      `   Abstract: ${abstract}`,
      `   Links: ${p.url} | ${p.pdfUrl}`,
      '',
    )
  }
  return lines.join('\n').trimEnd()
}

export class ArxivClient {
  private readonly endpoint: string
  private readonly fetchImplementation: SkillFetch
  constructor(options: ArxivClientOptions = {}) {
    this.endpoint = options.endpoint ?? ARXIV_QUERY_URL
    this.fetchImplementation = options.fetchImplementation ?? fetch
  }
  async search(options: ArxivSearchOptions = {}, signal?: AbortSignal): Promise<ArxivSearchResult> {
    return parseArxivAtom(await skillFetchText(this.fetchImplementation, arxivSearchUrl(options, this.endpoint), {
      headers: { Accept: 'application/atom+xml, application/xml;q=0.9', 'User-Agent': 'Xerxes/1.0' },
      ...(signal === undefined ? {} : { signal }),
    }))
  }
}

const arxivQuote = (value: string): string =>
  encodeURIComponent(value).replace(/[!'()*]/g, ch => `%${ch.codePointAt(0)?.toString(16).toUpperCase()}`).replaceAll('%2F', '/')

const firstText = (xml: string, tag: keyof typeof FIRST_TAG_RE): string =>
  decodeXml((FIRST_TAG_RE[tag].exec(xml)?.[1] ?? '').replace(/^<!\[CDATA\[([\s\S]*)\]\]>$/, '$1')).replace(/\s+/g, ' ').trim()

function parseArxivEntry(entry: string): ArxivPaper {
  const rawId = firstText(entry, 'id')
  const fullId = rawId.includes('/abs/') ? rawId.split('/abs/').at(-1) ?? rawId : rawId
  const versionMatch = /^(.*?)(v\d+)$/.exec(fullId)
  const arxivId = versionMatch?.[1] ?? fullId
  const authors = [...entry.matchAll(AUTHOR_RE)].map(match => firstText(match[1] ?? '', 'name')).filter(Boolean)
  const categories = [...entry.matchAll(CATEGORY_RE)].flatMap(m => { const t = TERM_ATTR_RE.exec(m[1] ?? '')?.[2]; return t === undefined ? [] : [decodeXml(t)] })
  return {
    abstract: firstText(entry, 'summary'), arxivId, authors, categories,
    pdfUrl: `https://arxiv.org/pdf/${arxivId}`, published: firstText(entry, 'published').slice(0, 10),
    title: firstText(entry, 'title'), updated: firstText(entry, 'updated').slice(0, 10),
    url: `https://arxiv.org/abs/${arxivId}`, version: versionMatch?.[2] ?? '',
  }
}

const decodeXml = (value: string): string =>
  value.replace(XML_ENTITY_RE, (whole, hex?: string, dec?: string) => {
    if (hex === undefined && dec === undefined) return XML_ENTITIES[whole.toLowerCase()] ?? whole
    const code = Number.parseInt(hex ?? dec ?? '', hex !== undefined ? 16 : 10)
    return Number.isSafeInteger(code) && code > 0 && code <= 0x10ffff && (code < 0xd800 || code > 0xdfff) ? String.fromCodePoint(code) : whole
  })
