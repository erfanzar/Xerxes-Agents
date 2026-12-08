// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../hub/protocol.js'
import type { ObservationHosts } from '../hub/supervisor/abilities/observations.js'
import { REDACTED, redactString } from '../security/redact.js'
import type { DnsLookup } from '../security/urlSafety.js'
import { PublicWebClient, type WebFetch } from '../tools/webTools.js'

/** Host-owned selection only. Never derive repository or credentials from model/task/repository text. */
export function createGitHubObservationHost(options: {
  readonly repository: string
  readonly token?: string
  readonly fetcher?: WebFetch
  readonly dnsLookup?: DnsLookup
  readonly maxResponseBytes?: number
  readonly perPage?: number
}): NonNullable<ObservationHosts['github']> {
  const token = options.token
  const parts = options.repository.split('/')
  const [owner, name] = parts
  if (parts.length !== 2 || owner === undefined || name === undefined || !/^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$/.test(owner)
    || !/^[A-Za-z0-9_.-]{1,100}$/.test(name) || name === '.' || name === '..') throw new Error('GitHub repository must be an explicit owner/name')
  if (token !== undefined && (token.length === 0 || token.length > 512 || /[\r\n\0]/.test(token))) throw new Error('Invalid GitHub credential header')
  const repository = `${owner}/${name}`
  const perPage = options.perPage === undefined ? 30 : Math.min(30, Math.max(1, Math.trunc(options.perPage)))
  const client = new PublicWebClient({ maxRedirects: 0, maxResponseBytes: options.maxResponseBytes ?? 128 * 1024, timeoutMs: 5000,
    ...(options.fetcher === undefined ? {} : { fetcher: options.fetcher }),
    ...(options.dnsLookup === undefined ? {} : { urlSafety: { dnsLookup: options.dnsLookup } }) })
  const headers: Record<string, string> = { accept: 'application/vnd.github+json', 'x-github-api-version': '2022-11-28', 'user-agent': 'Xerxes-Observations' }
  if (token !== undefined) headers.authorization = `Bearer ${token}`
  return async (view, signal) => {
    let status: number | undefined
    let truncated = false
    const text = (value: unknown, max: number): string => {
      if (typeof value !== 'string') throw new Error('Malformed GitHub text')
      const safe = redactString(token === undefined ? value : value.replaceAll(token, REDACTED))
      const bytes = Buffer.from(safe)
      if (bytes.length > max) truncated = true
      return bytes.subarray(0, max).toString('utf8')
    }
    const id = (value: unknown): number => {
      if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) throw new Error('Malformed GitHub identifier')
      return value
    }
    try {
      if (signal?.aborted) throw new Error('cancelled')
      if (view !== 'issues' && view !== 'prs' && view !== 'ci') throw new Error('Invalid GitHub view')
      const suffix = view === 'ci' ? `actions/runs?per_page=${perPage}` : `${view === 'prs' ? 'pulls' : 'issues'}?state=all&per_page=${perPage}`
      const { response } = await client.fetch(`https://api.github.com/repos/${repository}/${suffix}`,
        { method: 'GET', headers, credentials: 'omit' }, { allowedDomains: ['api.github.com'], ...(signal === undefined ? {} : { signal }) })
      status = response.status
      if (!response.ok) { void response.body?.cancel().catch(() => {}); throw new Error('HTTP failure') }
      const raw: unknown = JSON.parse(await client.text(response, { signal }))
      const rows: unknown = view === 'ci' && isRecord(raw) ? raw.workflow_runs : raw
      if (!Array.isArray(rows)) throw new Error('Malformed GitHub list')
      const items: Record<string, unknown>[] = []
      for (const row of rows.slice(0, perPage)) {
        if (!isRecord(row)) throw new Error('Malformed GitHub item')
        if (view === 'issues' && row.pull_request !== undefined) continue
        if (view === 'ci') {
          const run = id(row.id)
          items.push({ id: run, name: text(row.name, 256), status: text(row.status, 32), conclusion: row.conclusion === null ? null : text(row.conclusion, 32),
            url: `https://github.com/${repository}/actions/runs/${run}` })
        } else {
          const number = id(row.number)
          const item: Record<string, unknown> = { number, title: text(row.title, 256), state: text(row.state, 32), body: row.body === null ? null : text(row.body, 768),
            url: `https://github.com/${repository}/${view === 'prs' ? 'pull' : 'issues'}/${number}` }
          if (view === 'prs') { if (typeof row.draft !== 'boolean') throw new Error('Malformed GitHub draft'); item.draft = row.draft }
          items.push(item)
        }
      }
      const result = { repository, view, items, has_more: /rel="next"/.test(response.headers.get('link') ?? '') || rows.length > perPage,
        coverage: 'first_page', truncated, untrusted: true }
      if (Buffer.byteLength(JSON.stringify(result)) > 60 * 1024) throw new Error('GitHub projection too large')
      return result
    } catch {
      // No upstream body, URL, transport message or credential reaches the model.
      if (signal?.aborted) throw new Error('GitHub observation cancelled')
      throw new Error(`GitHub observation unavailable${status !== undefined && (status < 200 || status >= 300) ? ` (HTTP ${status})` : ''}`)
    }
  }
}

/**
 * Fail-closed opt-in GitHub observation host from explicit environment variables.
 * Activates ONLY when XERXES_SUPERAGENT_GITHUB_REPO (exact owner/name) is configured;
 * never inspects git remotes, ambient GITHUB_TOKEN/GH_TOKEN, or gh CLI credentials.
 */
export function createConfiguredGitHubHostFromEnv(
  env: Readonly<Record<string, string | undefined>> = process.env,
  options: { readonly fetcher?: WebFetch; readonly dnsLookup?: DnsLookup } = {},
): NonNullable<ObservationHosts['github']> | undefined {
  const rawRepository = env.XERXES_SUPERAGENT_GITHUB_REPO
  if (typeof rawRepository !== 'string') return undefined
  const repository = rawRepository.trim()
  if (repository === '') return undefined

  const rawToken = env.XERXES_SUPERAGENT_GITHUB_TOKEN
  let token: string | undefined
  if (rawToken !== undefined) {
    if (/[\r\n\0]/.test(rawToken)) return undefined
    const trimmed = rawToken.trim()
    if (trimmed !== '') token = trimmed
  }

  try {
    return createGitHubObservationHost({
      repository,
      ...(token === undefined ? {} : { token }),
      ...(options.fetcher === undefined ? {} : { fetcher: options.fetcher }),
      ...(options.dnsLookup === undefined ? {} : { dnsLookup: options.dnsLookup }),
    })
  } catch {
    return undefined
  }
}

export const PUBLIC_GITHUB_VIEWS = ['issues', 'prs', 'ci', 'releases', 'readme'] as const
export type PublicGitHubView = (typeof PUBLIC_GITHUB_VIEWS)[number]

export interface PublicGitHubReadInput {
  readonly repository: string
  readonly view: PublicGitHubView
}

export interface PublicGitHubReadOptions {
  readonly token?: string
  readonly fetcher?: WebFetch
  readonly dnsLookup?: DnsLookup
  readonly signal?: AbortSignal
}

const PUBLIC_GITHUB_MAX_BYTES = 32 * 1024

function parseExplicitRepository(rawRepository: string): string {
  const parts = rawRepository.trim().split('/')
  const [owner, name] = parts
  if (
    parts.length !== 2
    || owner === undefined
    || name === undefined
    || !/^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$/.test(owner)
    || !/^[A-Za-z0-9_.-]{1,100}$/.test(name)
    || name === '.'
    || name === '..'
  ) {
    throw new Error('GitHub repository must be an explicit owner/name')
  }
  return `${owner}/${name}`
}

function clipUtf8ToBudget(text: string, maxBytes: number): { readonly text: string; readonly truncated: boolean } {
  if (Buffer.byteLength(text, 'utf8') <= maxBytes) return { text, truncated: false }
  let low = 0
  let high = text.length
  while (low < high) {
    const mid = Math.ceil((low + high) / 2)
    if (Buffer.byteLength(text.slice(0, mid), 'utf8') <= maxBytes) low = mid
    else high = mid - 1
  }
  return { text: text.slice(0, low), truncated: true }
}

/**
 * SSRF-safe read-only GitHub REST API reader for any public `owner/name` repository
 * (`issues`, `prs`, `ci`, `releases`, or base64-decoded `readme`), bounded to 32 KiB,
 * redacted, and marked `untrusted: true`.
 */
export async function readPublicGitHubRepository(
  input: PublicGitHubReadInput,
  options: PublicGitHubReadOptions = {},
): Promise<Readonly<Record<string, unknown>>> {
  const repository = parseExplicitRepository(input.repository)
  const view = input.view
  if (!(PUBLIC_GITHUB_VIEWS as readonly string[]).includes(view)) {
    throw new Error('Invalid GitHub view; use issues, prs, ci, releases, or readme')
  }
  const token = options.token
  if (token !== undefined && (token.length === 0 || token.length > 512 || /[\r\n\0]/.test(token))) {
    throw new Error('Invalid GitHub credential header')
  }

  if (view === 'issues' || view === 'prs' || view === 'ci') {
    const host = createGitHubObservationHost({
      repository,
      maxResponseBytes: 1024 * 1024,
      perPage: 15,
      ...(token === undefined ? {} : { token }),
      ...(options.fetcher === undefined ? {} : { fetcher: options.fetcher }),
      ...(options.dnsLookup === undefined ? {} : { dnsLookup: options.dnsLookup }),
    })
    const rawResult = await host(view, options.signal)
    if (Buffer.byteLength(JSON.stringify(rawResult), 'utf8') <= PUBLIC_GITHUB_MAX_BYTES) {
      return rawResult
    }
    const items = Array.isArray(rawResult.items) ? [...rawResult.items] : []
    let truncated = rawResult.truncated === true
    while (items.length > 0 && Buffer.byteLength(JSON.stringify({ ...rawResult, items, truncated: true }), 'utf8') > PUBLIC_GITHUB_MAX_BYTES) {
      items.pop()
      truncated = true
    }
    return { ...rawResult, items, truncated }
  }

  const signal = options.signal
  const client = new PublicWebClient({
    maxRedirects: 0,
    maxResponseBytes: 1024 * 1024,
    timeoutMs: 8_000,
    ...(options.fetcher === undefined ? {} : { fetcher: options.fetcher }),
    ...(options.dnsLookup === undefined ? {} : { urlSafety: { dnsLookup: options.dnsLookup } }),
  })
  const headers: Record<string, string> = {
    accept: 'application/vnd.github+json',
    'x-github-api-version': '2022-11-28',
    'user-agent': 'Xerxes-Observations',
  }
  if (token !== undefined) headers.authorization = `Bearer ${token}`

  let status: number | undefined
  const scrub = (value: string): string => redactString(token === undefined ? value : value.replaceAll(token, REDACTED)).replace(/\0/g, '')

  try {
    if (signal?.aborted) throw new Error('cancelled')
    const endpoint = view === 'releases'
      ? `https://api.github.com/repos/${repository}/releases?per_page=15`
      : `https://api.github.com/repos/${repository}/readme`
    const { response } = await client.fetch(
      endpoint,
      { method: 'GET', headers, credentials: 'omit' },
      { allowedDomains: ['api.github.com'], ...(signal === undefined ? {} : { signal }) },
    )
    status = response.status
    if (!response.ok) {
      void response.body?.cancel().catch(() => {})
      throw new Error('HTTP failure')
    }
    const raw: unknown = JSON.parse(await client.text(response, { signal }))

    if (view === 'releases') {
      if (!Array.isArray(raw)) throw new Error('Malformed GitHub releases list')
      let truncated = false
      const items: Record<string, unknown>[] = []
      for (const row of raw.slice(0, 15)) {
        if (!isRecord(row)) throw new Error('Malformed GitHub release item')
        if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) throw new Error('Malformed release id')
        if (typeof row.tag_name !== 'string' || row.tag_name.trim() === '') throw new Error('Malformed release tag')
        const tag = scrub(row.tag_name).slice(0, 128)
        const name = typeof row.name === 'string' ? scrub(row.name).slice(0, 256) : tag
        const rawBody = typeof row.body === 'string' ? scrub(row.body) : null
        const clippedBody = rawBody === null ? null : clipUtf8ToBudget(rawBody, 1024)
        if (clippedBody?.truncated) truncated = true
        const candidate: Record<string, unknown> = {
          id: row.id,
          tag_name: tag,
          name,
          draft: row.draft === true,
          prerelease: row.prerelease === true,
          published_at: typeof row.published_at === 'string' ? scrub(row.published_at).slice(0, 64) : null,
          body: clippedBody === null ? null : clippedBody.text,
          url: `https://github.com/${repository}/releases/tag/${encodeURIComponent(tag)}`,
        }
        const nextItems = [...items, candidate]
        const probe = {
          repository,
          view: 'releases',
          items: nextItems,
          has_more: /rel="next"/.test(response.headers.get('link') ?? '') || raw.length > 15,
          coverage: 'first_page',
          truncated: true,
          untrusted: true,
        }
        if (Buffer.byteLength(JSON.stringify(probe), 'utf8') > PUBLIC_GITHUB_MAX_BYTES) {
          truncated = true
          break
        }
        items.push(candidate)
      }
      return {
        repository,
        view: 'releases',
        items,
        has_more: /rel="next"/.test(response.headers.get('link') ?? '') || raw.length > 15,
        coverage: 'first_page',
        truncated,
        untrusted: true,
      }
    }

    // view === 'readme'
    if (!isRecord(raw) || typeof raw.name !== 'string' || typeof raw.path !== 'string' || typeof raw.content !== 'string') {
      throw new Error('Malformed GitHub readme payload')
    }
    if (raw.encoding !== undefined && raw.encoding !== 'base64') {
      throw new Error('Unsupported GitHub readme encoding')
    }
    const decoded = scrub(Buffer.from(raw.content.replace(/\s+/g, ''), 'base64').toString('utf8'))
    const name = scrub(raw.name).slice(0, 128)
    const path = scrub(raw.path).slice(0, 256)
    const url = `https://github.com/${repository}/blob/HEAD/${path.split('/').map(encodeURIComponent).join('/')}`
    const overhead = Buffer.byteLength(
      JSON.stringify({ repository, view: 'readme', name, path, text: '', truncated: true, url, untrusted: true }),
      'utf8',
    )
    const maxTextBytes = Math.max(256, PUBLIC_GITHUB_MAX_BYTES - overhead - 256)
    const clipped = clipUtf8ToBudget(decoded, maxTextBytes)
    // Re-check serialized JSON budget in case JSON escaping expands text size
    let finalText = clipped.text
    let truncated = clipped.truncated
    while (
      finalText.length > 0
      && Buffer.byteLength(JSON.stringify({ repository, view: 'readme', name, path, text: finalText, truncated: true, url, untrusted: true }), 'utf8') > PUBLIC_GITHUB_MAX_BYTES
    ) {
      finalText = finalText.slice(0, Math.floor(finalText.length * 0.85))
      truncated = true
    }
    return {
      repository,
      view: 'readme',
      name,
      path,
      text: finalText,
      truncated,
      url,
      untrusted: true,
    }
  } catch {
    if (signal?.aborted) throw new Error('GitHub observation cancelled')
    throw new Error(`GitHub observation unavailable${status !== undefined && (status < 200 || status >= 300) ? ` (HTTP ${status})` : ''}`)
  }
}
