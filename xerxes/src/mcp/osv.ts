// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { atomicWriteJson, readJson } from '../core/atomicFs.js'
import { isRecord, stringArray, stringValue } from '../core/parse.js'

export const OSV_API_URL = 'https://api.osv.dev/v1/query'
export const DEFAULT_CACHE_TTL_MS = 24 * 60 * 60 * 1_000
const CACHE_FILE = 'osv_cache.json'

export interface Vulnerability {
  readonly aliases: readonly string[]
  readonly id: string
  readonly severity: string
  readonly summary: string
}

export type OSVFetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>

export interface CheckPackageOptions {
  readonly cacheDirectory?: string
  readonly cacheTtlMs?: number
  readonly fetchImplementation?: OSVFetch
  readonly now?: () => number
  readonly signal?: AbortSignal
}

type Cache = Readonly<Record<string, { readonly fetchedAt: number; readonly vulnerabilities: readonly Vulnerability[] }>>

const clone = (vulns: readonly Vulnerability[]): Vulnerability[] => vulns.map(v => ({ ...v, aliases: [...v.aliases] }))

export async function checkPackage(
  ecosystem: string,
  name: string,
  version: string | undefined = undefined,
  options: CheckPackageOptions = {},
): Promise<readonly Vulnerability[]> {
  const pkgName = name.trim()
  if (!pkgName) throw new TypeError('name must not be empty')
  const pkgEco = ecosystem.trim()
  if (!pkgEco) throw new TypeError('ecosystem must not be empty')
  const pkgVer = version === undefined ? undefined : version.trim()
  if (version !== undefined && !pkgVer) throw new TypeError('version must not be empty when supplied')
  const cacheTtlMs = options.cacheTtlMs ?? DEFAULT_CACHE_TTL_MS
  if (!Number.isFinite(cacheTtlMs) || cacheTtlMs < 0) throw new RangeError('cacheTtlMs must be a non-negative finite number')

  const now = options.now ?? Date.now
  const key = `${pkgEco}::${pkgName}::${pkgVer ?? ''}`
  const cache = options.cacheDirectory === undefined ? {} : await loadCache(options.cacheDirectory)
  const entry = cache[key]
  if (entry !== undefined && now() - entry.fetchedAt < cacheTtlMs) return clone(entry.vulnerabilities)

  let vulnerabilities: readonly Vulnerability[]
  try {
    const response = await (options.fetchImplementation ?? fetch)(OSV_API_URL, {
      method: 'POST',
      headers: { accept: 'application/json', 'content-type': 'application/json' },
      body: JSON.stringify({ package: { ecosystem: pkgEco, name: pkgName }, ...(pkgVer === undefined ? {} : { version: pkgVer }) }),
      ...(options.signal === undefined ? {} : { signal: options.signal }),
    })
    if (!response.ok) return []
    vulnerabilities = parseResponse(await response.json())
  } catch { return [] }

  if (options.cacheDirectory !== undefined) {
    await atomicWriteJson(join(options.cacheDirectory, CACHE_FILE), { ...cache, [key]: { fetchedAt: now(), vulnerabilities } }).catch(() => undefined)
  }
  return clone(vulnerabilities)
}

export const isBlocked = (vulnerabilities: readonly Vulnerability[]): boolean =>
  vulnerabilities.some(v => v.id.startsWith('MAL-') || /^(?:CRITICAL|HIGH)/i.test(v.severity))

export function parseResponse(payload: unknown): readonly Vulnerability[] {
  if (!isRecord(payload) || !Array.isArray(payload.vulns)) return []
  return payload.vulns.flatMap(v => {
    if (!isRecord(v)) return []
    const db = isRecord(v.database_specific) ? v.database_specific : {}
    return [{ id: stringValue(v.id), summary: stringValue(v.summary), severity: stringValue(db.severity), aliases: Object.freeze(stringArray(v.aliases)) }]
  })
}

async function loadCache(directory: string): Promise<Cache> {
  const payload = await readJson(join(directory, CACHE_FILE))
  if (!isRecord(payload)) return {}
  const entries: Record<string, { readonly fetchedAt: number; readonly vulnerabilities: readonly Vulnerability[] }> = {}
  for (const [k, v] of Object.entries(payload)) {
    if (isRecord(v) && typeof v.fetchedAt === 'number' && Number.isFinite(v.fetchedAt)) {
      entries[k] = { fetchedAt: v.fetchedAt, vulnerabilities: parseResponse({ vulns: v.vulnerabilities }) }
    }
  }
  return entries
}
