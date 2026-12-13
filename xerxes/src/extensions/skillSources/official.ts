// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../../core/parse.js'
import { normalizeSkillSearchLimit, requireSkillIdentifier, requireSkillSearchQuery, SkillSourceError, type SkillBundle, type SkillSearchHit, type SkillSource } from './base.js'

export const DEFAULT_OFFICIAL_SKILL_REGISTRY_URL = 'https://skills.xerxes-agent.dev'
export interface SkillRegistryFetchResponse { readonly ok: boolean; readonly status: number; text(): Promise<string> }
export interface SkillRegistryFetchTransport { fetch(url: string, init: Readonly<{ method: 'GET' }>): Promise<SkillRegistryFetchResponse> }
export interface OfficialSkillSourceOptions { readonly baseUrl?: string; readonly transport: SkillRegistryFetchTransport }

export class SkillRegistryHttpError extends SkillSourceError {
  readonly status: number
  constructor(url: string, status: number) { super(`skill registry request failed with HTTP ${status}: ${url}`); this.name = 'SkillRegistryHttpError'; this.status = status }
}

function normalizeRegistryBaseUrl(value: string): string {
  try {
    const url = new URL(value)
    if (url.protocol !== 'http:' && url.protocol !== 'https:') throw new SkillSourceError('skill registry baseUrl must use http or https')
    url.hash = ''; url.search = ''; url.pathname = `${url.pathname.replace(/\/+$/, '')}/`
    return url.toString()
  } catch (error) {
    if (error instanceof SkillSourceError) throw error
    throw new SkillSourceError(`invalid skill registry baseUrl: ${value}`, { cause: error })
  }
}

function registryUrl(baseUrl: string, path: string, query: Readonly<Record<string, string>> = {}): string {
  const url = new URL(path, baseUrl)
  for (const [k, v] of Object.entries(query)) url.searchParams.set(k, v)
  return url.toString()
}

export class OfficialSkillSource implements SkillSource {
  readonly baseUrl: string; readonly name: string = 'official'; protected readonly transport: SkillRegistryFetchTransport

  constructor(options: OfficialSkillSourceOptions) {
    this.baseUrl = normalizeRegistryBaseUrl(options.baseUrl ?? DEFAULT_OFFICIAL_SKILL_REGISTRY_URL)
    this.transport = options.transport
  }

  async search(query: string, limit = 20): Promise<readonly SkillSearchHit[]> {
    const q = requireSkillSearchQuery(query), max = normalizeSkillSearchLimit(limit)
    if (max === 0) return []
    try {
      const response = await this.transport.fetch(registryUrl(this.baseUrl, 'search', { q, limit: String(max) }), { method: 'GET' })
      if (!response.ok) return []
      const decoded: unknown = JSON.parse(await response.text())
      if (!Array.isArray(decoded)) throw new SkillSourceError('skill registry search response must be a JSON array')
      return decoded.slice(0, max).map(row => {
        if (!isRecord(row) || typeof row.name !== 'string' || !row.name.trim()) throw new SkillSourceError('skill registry search row must include a skill name')
        return {
          name: row.name, description: typeof row.description === 'string' ? row.description : '', sourceName: this.name,
          version: typeof row.version === 'string' ? row.version : '',
          tags: Array.isArray(row.tags) && row.tags.every(t => typeof t === 'string') ? [...row.tags] : [],
        }
      })
    } catch { return [] }
  }

  async fetch(identifier: string): Promise<SkillBundle> {
    const id = requireSkillIdentifier(identifier)
    const url = registryUrl(this.baseUrl, `skills/${encodeURIComponent(id)}/SKILL.md`)
    const response = await this.transport.fetch(url, { method: 'GET' })
    if (!response.ok) throw new SkillRegistryHttpError(url, response.status)
    return { name: id, version: 'official', bodyMarkdown: await response.text(), metadata: {}, sourceName: this.name }
  }
}
