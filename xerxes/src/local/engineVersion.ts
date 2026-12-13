// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface LlamaCppVersion { readonly build?: number; readonly version?: string }
export type VersionCheck =
  | { readonly ok: true; readonly found: string }
  | { readonly ok: false; readonly reason: 'too-old'; readonly found: string }
  | { readonly ok: false; readonly reason: 'unknown' }

export function parseLlamaCppVersion(text: string): LlamaCppVersion {
  const release = /version:\s*v?(\d+\.\d+\.\d+)\s*\(build\s+(\d+)/i.exec(text)
  if (release) {
    const build = Number(release[2])
    return { version: release[1]!, ...(build > 0 ? { build } : {}) }
  }
  const legacy = /version:\s*(\d+)\s*\(/i.exec(text)
  if (legacy) { const build = Number(legacy[1]); return build > 0 ? { build } : {} }
  const bare = /version:\s*v?(\d+\.\d+\.\d+)/i.exec(text)
  return bare ? { version: bare[1]! } : {}
}

export function compareVersions(a: string, b: string): number {
  const l = a.split('.').map(p => Number.parseInt(p, 10) || 0), r = b.split('.').map(p => Number.parseInt(p, 10) || 0)
  for (let i = 0; i < Math.max(l.length, r.length); i += 1) {
    const diff = (l[i] ?? 0) - (r[i] ?? 0)
    if (diff !== 0) return diff
  }
  return 0
}

export function checkLlamaCpp(found: LlamaCppVersion, minimum: { readonly build: number; readonly version: string }): VersionCheck {
  if (found.build === undefined) return checkMlxLm(found.version, minimum.version)
  const label = `build ${found.build}${found.version === undefined ? '' : ` (${found.version})`}`
  return found.build >= minimum.build ? { ok: true, found: label } : { ok: false, reason: 'too-old', found: label }
}

export const parseMlxLmVersion = (text: string): string | undefined => /(?:^|\s)v?(\d+\.\d+\.\d+)/.exec(text.trim())?.[1]
export const checkMlxLm = (found: string | undefined, minimum: string): VersionCheck =>
  found === undefined ? { ok: false, reason: 'unknown' }
    : compareVersions(found, minimum) >= 0 ? { ok: true, found } : { ok: false, reason: 'too-old', found }
