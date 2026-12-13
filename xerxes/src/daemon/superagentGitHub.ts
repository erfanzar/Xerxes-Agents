// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../hub/protocol.js'
import type { ObservationHosts } from '../hub/supervisor/abilities/observations.js'
import { REDACTED, redactString } from '../security/redact.js'
import type { DnsLookup } from '../security/urlSafety.js'
import { PublicWebClient, type WebFetch } from '../tools/webTools.js'

const OWNER_RE = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$/
const REPO_RE = /^[A-Za-z0-9_.-]{1,100}$/
const BAD_CRED_RE = /[\r\n\0]/
const NEXT_LINK_RE = /rel="next"/
const PUBLIC_GITHUB_MAX_BYTES = 32 * 1024

export const PUBLIC_GITHUB_VIEWS = ['issues', 'prs', 'ci', 'releases', 'readme'] as const
export type PublicGitHubView = (typeof PUBLIC_GITHUB_VIEWS)[number]
export interface PublicGitHubReadInput { readonly repository: string; readonly view: PublicGitHubView }
export interface PublicGitHubReadOptions { readonly token?: string; readonly fetcher?: WebFetch; readonly dnsLookup?: DnsLookup; readonly signal?: AbortSignal }

function parseExplicitRepository(rawRepository: string, trim = false): string {
  const parts = (trim ? rawRepository.trim() : rawRepository).split('/')
  const [owner, name] = parts
  if (parts.length !== 2 || !owner || !name || !OWNER_RE.test(owner) || !REPO_RE.test(name) || name === '.' || name === '..') {
    throw new Error('GitHub repository must be an explicit owner/name')
  }
  return `${owner}/${name}`
}

function assertValidToken(token: string | undefined): void {
  if (token !== undefined && (token.length === 0 || token.length > 512 || BAD_CRED_RE.test(token))) throw new Error('Invalid GitHub credential header')
}

function makeGitHubClient(options: { readonly token?: string; readonly fetcher?: WebFetch; readonly dnsLookup?: DnsLookup; readonly maxResponseBytes: number; readonly timeoutMs: number }) {
  const client = new PublicWebClient({
    maxRedirects: 0, maxResponseBytes: options.maxResponseBytes, timeoutMs: options.timeoutMs,
    ...(options.fetcher === undefined ? {} : { fetcher: options.fetcher }),
    ...(options.dnsLookup === undefined ? {} : { urlSafety: { dnsLookup: options.dnsLookup } }),
  })
  const headers: Record<string, string> = {
    accept: 'application/vnd.github+json', 'x-github-api-version': '2022-11-28', 'user-agent': 'Xerxes-Observations',
    ...(options.token === undefined ? {} : { authorization: `Bearer ${options.token}` }),
  }
  return async <T>(url: string, signal: AbortSignal | undefined, parse: (raw: unknown, linkHeader: string) => T): Promise<T> => {
    let status: number | undefined
    try {
      if (signal?.aborted) throw new Error('cancelled')
      const { response } = await client.fetch(url, { method: 'GET', headers, credentials: 'omit' }, { allowedDomains: ['api.github.com'], ...(signal === undefined ? {} : { signal }) })
      status = response.status
      if (!response.ok) { void response.body?.cancel().catch(() => {}); throw new Error('HTTP failure') }
      return parse(JSON.parse(await client.text(response, { signal })), response.headers.get('link') ?? '')
    } catch {
      if (signal?.aborted) throw new Error('GitHub observation cancelled')
      throw new Error(`GitHub observation unavailable${status !== undefined && (status < 200 || status >= 300) ? ` (HTTP ${status})` : ''}`)
    }
  }
}

function clipUtf8ToBudget(text: string, maxBytes: number): { readonly text: string; readonly truncated: boolean } {
  if (Buffer.byteLength(text, 'utf8') <= maxBytes) return { text, truncated: false }
  let low = 0, high = text.length
  while (low < high) {
    const mid = Math.ceil((low + high) / 2)
    if (Buffer.byteLength(text.slice(0, mid), 'utf8') <= maxBytes) low = mid; else high = mid - 1
  }
  return { text: text.slice(0, low), truncated: true }
}

const positiveInt = (value: unknown): number => {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) throw new Error('Malformed GitHub identifier')
  return value
}

/** Host-owned selection only. Never derive repository or credentials from model/task/repository text. */
export function createGitHubObservationHost(options: {
  readonly repository: string; readonly token?: string; readonly fetcher?: WebFetch
  readonly dnsLookup?: DnsLookup; readonly maxResponseBytes?: number; readonly perPage?: number
}): NonNullable<ObservationHosts['github']> {
  const token = options.token, repository = parseExplicitRepository(options.repository, false)
  assertValidToken(token)
  const perPage = options.perPage === undefined ? 30 : Math.min(30, Math.max(1, Math.trunc(options.perPage)))
  const fetchJson = makeGitHubClient({
    maxResponseBytes: options.maxResponseBytes ?? 128 * 1024, timeoutMs: 5000,
    ...(token === undefined ? {} : { token }), ...(options.fetcher === undefined ? {} : { fetcher: options.fetcher }),
    ...(options.dnsLookup === undefined ? {} : { dnsLookup: options.dnsLookup }),
  })
  return async (view, signal) => {
    if (view !== 'issues' && view !== 'prs' && view !== 'ci') throw new Error('GitHub observation unavailable')
    const suffix = view === 'ci' ? `actions/runs?per_page=${perPage}` : `${view === 'prs' ? 'pulls' : 'issues'}?state=all&per_page=${perPage}`
    return fetchJson(`https://api.github.com/repos/${repository}/${suffix}`, signal, (raw, link) => {
      let truncated = false
      const text = (value: unknown, max: number): string => {
        if (typeof value !== 'string') throw new Error('Malformed GitHub text')
        const bytes = Buffer.from(redactString(token === undefined ? value : value.replaceAll(token, REDACTED)))
        if (bytes.length > max) truncated = true
        return bytes.subarray(0, max).toString('utf8')
      }
      const rows: unknown = view === 'ci' && isRecord(raw) ? raw.workflow_runs : raw
      if (!Array.isArray(rows)) throw new Error('Malformed GitHub list')
      const items: Record<string, unknown>[] = []
      for (const row of rows.slice(0, perPage)) {
        if (!isRecord(row)) throw new Error('Malformed GitHub item')
        if (view === 'issues' && row.pull_request !== undefined) continue
        if (view === 'ci') {
          const run = positiveInt(row.id)
          items.push({ id: run, name: text(row.name, 256), status: text(row.status, 32), conclusion: row.conclusion === null ? null : text(row.conclusion, 32), url: `https://github.com/${repository}/actions/runs/${run}` })
        } else {
          const num = positiveInt(row.number)
          const item: Record<string, unknown> = { number: num, title: text(row.title, 256), state: text(row.state, 32), body: row.body === null ? null : text(row.body, 768), url: `https://github.com/${repository}/${view === 'prs' ? 'pull' : 'issues'}/${num}` }
          if (view === 'prs') { if (typeof row.draft !== 'boolean') throw new Error('Malformed GitHub draft'); item.draft = row.draft }
          items.push(item)
        }
      }
      const result = { repository, view, items, has_more: NEXT_LINK_RE.test(link) || rows.length > perPage, coverage: 'first_page', truncated, untrusted: true }
      if (Buffer.byteLength(JSON.stringify(result)) > 60 * 1024) throw new Error('GitHub projection too large')
      return result
    })
  }
}

/** Fail-closed opt-in GitHub observation host from explicit environment variables. */
export function createConfiguredGitHubHostFromEnv(
  env: Readonly<Record<string, string | undefined>> = process.env,
  options: { readonly fetcher?: WebFetch; readonly dnsLookup?: DnsLookup } = {},
): NonNullable<ObservationHosts['github']> | undefined {
  const repository = typeof env.XERXES_SUPERAGENT_GITHUB_REPO === 'string' ? env.XERXES_SUPERAGENT_GITHUB_REPO.trim() : ''
  const rawToken = env.XERXES_SUPERAGENT_GITHUB_TOKEN
  if (!repository || (rawToken !== undefined && BAD_CRED_RE.test(rawToken))) return undefined
  const token = rawToken?.trim() || undefined
  try {
    return createGitHubObservationHost({ repository, ...(token === undefined ? {} : { token }), ...(options.fetcher === undefined ? {} : { fetcher: options.fetcher }), ...(options.dnsLookup === undefined ? {} : { dnsLookup: options.dnsLookup }) })
  } catch { return undefined }
}

/** SSRF-safe read-only GitHub REST API reader for any public `owner/name` repository. */
export async function readPublicGitHubRepository(input: PublicGitHubReadInput, options: PublicGitHubReadOptions = {}): Promise<Readonly<Record<string, unknown>>> {
  const repository = parseExplicitRepository(input.repository, true), view = input.view, token = options.token
  if (!(PUBLIC_GITHUB_VIEWS as readonly string[]).includes(view)) throw new Error('Invalid GitHub view; use issues, prs, ci, releases, or readme')
  assertValidToken(token)
  const sharedOpts = { ...(token === undefined ? {} : { token }), ...(options.fetcher === undefined ? {} : { fetcher: options.fetcher }), ...(options.dnsLookup === undefined ? {} : { dnsLookup: options.dnsLookup }) }

  if (view === 'issues' || view === 'prs' || view === 'ci') {
    const rawResult = await createGitHubObservationHost({ repository, maxResponseBytes: 1024 * 1024, perPage: 15, ...sharedOpts })(view, options.signal)
    if (Buffer.byteLength(JSON.stringify(rawResult), 'utf8') <= PUBLIC_GITHUB_MAX_BYTES) return rawResult
    const items = Array.isArray(rawResult.items) ? [...rawResult.items] : []
    let truncated = rawResult.truncated === true
    while (items.length > 0 && Buffer.byteLength(JSON.stringify({ ...rawResult, items, truncated: true }), 'utf8') > PUBLIC_GITHUB_MAX_BYTES) { items.pop(); truncated = true }
    return { ...rawResult, items, truncated }
  }

  const fetchJson = makeGitHubClient({ maxResponseBytes: 1024 * 1024, timeoutMs: 8_000, ...sharedOpts })
  const scrub = (value: string): string => redactString(token === undefined ? value : value.replaceAll(token, REDACTED)).replace(/\0/g, '')
  const endpoint = `https://api.github.com/repos/${repository}/${view === 'releases' ? 'releases?per_page=15' : 'readme'}`

  return fetchJson(endpoint, options.signal, (raw, link) => {
    if (view === 'releases') {
      if (!Array.isArray(raw)) throw new Error('Malformed GitHub releases list')
      const hasMore = NEXT_LINK_RE.test(link) || raw.length > 15, items: Record<string, unknown>[] = []
      let truncated = false
      for (const row of raw.slice(0, 15)) {
        if (!isRecord(row) || typeof row.tag_name !== 'string' || !row.tag_name.trim()) throw new Error('Malformed GitHub release item')
        const id = positiveInt(row.id), tag = scrub(row.tag_name).slice(0, 128)
        const clippedBody = typeof row.body === 'string' ? clipUtf8ToBudget(scrub(row.body), 1024) : null
        if (clippedBody?.truncated) truncated = true
        const candidate: Record<string, unknown> = {
          id, tag_name: tag, name: typeof row.name === 'string' ? scrub(row.name).slice(0, 256) : tag,
          draft: row.draft === true, prerelease: row.prerelease === true,
          published_at: typeof row.published_at === 'string' ? scrub(row.published_at).slice(0, 64) : null,
          body: clippedBody?.text ?? null, url: `https://github.com/${repository}/releases/tag/${encodeURIComponent(tag)}`,
        }
        if (Buffer.byteLength(JSON.stringify({ repository, view: 'releases', items: [...items, candidate], has_more: hasMore, coverage: 'first_page', truncated: true, untrusted: true }), 'utf8') > PUBLIC_GITHUB_MAX_BYTES) {
          truncated = true; break
        }
        items.push(candidate)
      }
      return { repository, view: 'releases', items, has_more: hasMore, coverage: 'first_page', truncated, untrusted: true }
    }

    if (!isRecord(raw) || typeof raw.name !== 'string' || typeof raw.path !== 'string' || typeof raw.content !== 'string') throw new Error('Malformed GitHub readme payload')
    if (raw.encoding !== undefined && raw.encoding !== 'base64') throw new Error('Unsupported GitHub readme encoding')
    const decoded = scrub(Buffer.from(raw.content.replace(/\s+/g, ''), 'base64').toString('utf8'))
    const name = scrub(raw.name).slice(0, 128), path = scrub(raw.path).slice(0, 256)
    const url = `https://github.com/${repository}/blob/HEAD/${path.split('/').map(encodeURIComponent).join('/')}`
    const overhead = Buffer.byteLength(JSON.stringify({ repository, view: 'readme', name, path, text: '', truncated: true, url, untrusted: true }), 'utf8')
    let { text: finalText, truncated } = clipUtf8ToBudget(decoded, Math.max(256, PUBLIC_GITHUB_MAX_BYTES - overhead - 256))
    while (finalText.length > 0 && Buffer.byteLength(JSON.stringify({ repository, view: 'readme', name, path, text: finalText, truncated: true, url, untrusted: true }), 'utf8') > PUBLIC_GITHUB_MAX_BYTES) {
      finalText = finalText.slice(0, Math.floor(finalText.length * 0.85)); truncated = true
    }
    return { repository, view: 'readme', name, path, text: finalText, truncated, url, untrusted: true }
  })
}
