// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const DEFAULT_SOURCE_SESSION = 'default'
export const MAX_SOURCES_PER_SESSION = 500
export const MAX_SOURCE_SESSIONS = 200

export interface SourceInput { readonly sessionId?: string | undefined; readonly url: string; readonly title?: string | undefined; readonly tool: string; readonly at?: string | undefined }
export interface SourceEntry { readonly url: string; readonly title?: string; readonly tool: string; readonly at: string }

/** Bounded, URL-deduplicated per-session source list with O(1) dedup and LRU session eviction. */
export class SourceLog {
  private readonly sessions = new Map<string, Map<string, SourceEntry>>()

  record(input: SourceInput): SourceEntry | undefined {
    const url = normalizeSourceUrl(input.url)
    if (url === undefined) return undefined
    const sessionId = input.sessionId?.trim() || DEFAULT_SOURCE_SESSION
    const title = input.title?.replace(/\s+/g, ' ').trim()
    const entries = this.sessions.get(sessionId) ?? new Map<string, SourceEntry>()
    this.sessions.delete(sessionId)
    this.sessions.set(sessionId, entries)
    const current = entries.get(url)
    if (current !== undefined) {
      if (current.title === undefined && title) { const filled: SourceEntry = { ...current, title }; entries.set(url, filled); return filled }
      return current
    }
    const entry: SourceEntry = { at: input.at ?? new Date().toISOString(), tool: input.tool, url, ...(title ? { title } : {}) }
    entries.set(url, entry)
    evictOldest(entries, MAX_SOURCES_PER_SESSION)
    evictOldest(this.sessions, MAX_SOURCE_SESSIONS)
    return entry
  }

  list(sessionId: string = DEFAULT_SOURCE_SESSION): readonly SourceEntry[] { return [...(this.sessions.get(sessionId)?.values() ?? [])] }
  clear(sessionId?: string): void { if (sessionId === undefined) this.sessions.clear(); else this.sessions.delete(sessionId) }
}

export function renderSources(list: readonly SourceEntry[]): string {
  if (list.length === 0) return 'No sources recorded for this session.'
  return [`Sources (${list.length}):`, '', ...list.map((e, i) => `${i + 1}. [${(e.title ?? e.url).replace(/[[\]]/g, '')}](${e.url}) — ${e.tool}, ${e.at}`)].join('\n')
}

let defaultLog = new SourceLog()
export const getSourceLog = (): SourceLog => defaultLog
export function setSourceLog(log: SourceLog): SourceLog { const prev = defaultLog; defaultLog = log; return prev }

function evictOldest<K, V>(map: Map<K, V>, limit: number): void {
  while (map.size > limit) { const oldest = map.keys().next().value; if (oldest === undefined) break; map.delete(oldest) }
}

function normalizeSourceUrl(value: string): string | undefined {
  try {
    const parsed = new URL(value.trim())
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return undefined
    parsed.hash = ''
    return parsed.href
  } catch { return undefined }
}
