// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const DEFAULT_HIT_LIMIT = 20
const DEFAULT_HITS_PER_SESSION = 5
const EXCERPT_RADIUS = 80
const MAX_INDEXED_CHARS = 16_384
const TOKEN_PATTERN = /[\p{L}\p{N}_]+/gu

export interface TranscriptSearchDocument {
  readonly messages: readonly unknown[]
  readonly sessionId: string
  readonly title?: string
  readonly updatedAt?: string
}
export interface TranscriptSearchHit {
  readonly excerpt: string
  readonly messageIndex: number
  readonly role: string
  readonly sessionId: string
  readonly title: string
  readonly updatedAt: string
}
export interface TranscriptSearchOptions { readonly limit?: number; readonly perSession?: number; readonly sessionId?: string }
export interface TranscriptSearchStats {
  readonly indexedMessages: number
  readonly searchableMessages: number
  readonly sessions: number
  readonly truncatedMessages: number
  readonly unrecognizedMessages: number
}

interface IndexedRow { readonly lowerText: string; readonly messageIndex: number; readonly role: string; readonly text: string }
interface IndexedSession {
  readonly rows: readonly IndexedRow[]
  readonly searchableMessages: number
  readonly title: string
  readonly tokens: ReadonlyMap<string, readonly number[]>
  readonly truncatedMessages: number
  readonly unrecognizedMessages: number
  readonly updatedAt: string
}

export class TranscriptSearchIndex {
  private readonly sessions = new Map<string, IndexedSession>()

  index(document: TranscriptSearchDocument): void {
    if (!document.sessionId) return
    const rows: IndexedRow[] = [], tokens = new Map<string, number[]>()
    let searchableMessages = 0, truncatedMessages = 0, unrecognizedMessages = 0
    document.messages.forEach((message, messageIndex) => {
      const extracted = extractSearchableText(message)
      if (!extracted.recognized) unrecognizedMessages += 1
      let text = extracted.text
      if (text.length > MAX_INDEXED_CHARS) { text = text.slice(0, MAX_INDEXED_CHARS); truncatedMessages += 1 }
      const lowerText = text.toLowerCase()
      const role = isRecord(message) && typeof message.role === 'string' ? message.role : ''
      const ordinal = rows.push({ lowerText, messageIndex, role, text }) - 1
      let tokenized = false
      for (const m of lowerText.matchAll(TOKEN_PATTERN)) {
        tokenized = true
        const postings = tokens.get(m[0])
        if (!postings) tokens.set(m[0], [ordinal])
        else if (postings[postings.length - 1] !== ordinal) postings.push(ordinal)
      }
      if (tokenized) searchableMessages += 1
    })
    this.sessions.set(document.sessionId, {
      rows, searchableMessages, title: document.title ?? '', tokens,
      truncatedMessages, unrecognizedMessages, updatedAt: document.updatedAt ?? '',
    })
  }

  has(sessionId: string): boolean { return this.sessions.has(sessionId) }
  remove(sessionId: string): boolean { return this.sessions.delete(sessionId) }
  clear(): void { this.sessions.clear() }

  search(query: string, options: TranscriptSearchOptions = {}): readonly TranscriptSearchHit[] {
    const terms = [...new Set(Array.from(query.toLowerCase().matchAll(TOKEN_PATTERN), m => m[0]))]
    if (terms.length === 0) return []
    const limit = boundedCount(options.limit, DEFAULT_HIT_LIMIT)
    const perSession = boundedCount(options.perSession, DEFAULT_HITS_PER_SESSION)
    const scoped = [...this.sessions.entries()]
      .filter(([id]) => options.sessionId === undefined || id === options.sessionId)
      .sort(([, a], [, b]) => tsMs(b.updatedAt) - tsMs(a.updatedAt))
    const hits: TranscriptSearchHit[] = []
    for (const [sessionId, session] of scoped) {
      if (hits.length >= limit) break
      const ordinals = intersectPostings(session.tokens, terms)
      if (!ordinals) continue
      let taken = 0
      for (const ord of ordinals) {
        if (taken >= perSession || hits.length >= limit) break
        const row = session.rows[ord]
        if (!row) continue
        hits.push({ excerpt: excerptAround(row, terms), messageIndex: row.messageIndex, role: row.role, sessionId, title: session.title, updatedAt: session.updatedAt })
        taken += 1
      }
    }
    return hits
  }

  stats(): TranscriptSearchStats {
    let indexedMessages = 0, searchableMessages = 0, truncatedMessages = 0, unrecognizedMessages = 0
    for (const s of this.sessions.values()) {
      indexedMessages += s.rows.length; searchableMessages += s.searchableMessages
      truncatedMessages += s.truncatedMessages; unrecognizedMessages += s.unrecognizedMessages
    }
    return { indexedMessages, searchableMessages, sessions: this.sessions.size, truncatedMessages, unrecognizedMessages }
  }
}

export function extractSearchableText(message: unknown): { readonly recognized: boolean; readonly text: string } {
  if (!isRecord(message)) return { recognized: false, text: '' }
  const { content, text } = message
  if (typeof content === 'string') return { recognized: true, text: content }
  if (Array.isArray(content)) {
    const parts: string[] = []
    let recognized = true
    for (const block of content) {
      if (typeof block === 'string') parts.push(block)
      else if (!isRecord(block)) recognized = false
      else if (typeof block.text === 'string') parts.push(block.text)
      else if (typeof block.type !== 'string') recognized = false
    }
    return { recognized, text: parts.join('\n') }
  }
  if (content === undefined || content === null) {
    return text === undefined ? { recognized: true, text: '' } : typeof text === 'string' ? { recognized: true, text } : { recognized: false, text: '' }
  }
  return { recognized: false, text: '' }
}

function intersectPostings(tokens: ReadonlyMap<string, readonly number[]>, terms: readonly string[]): readonly number[] | undefined {
  let current: readonly number[] | undefined
  for (const term of terms) {
    const postings = tokens.get(term)
    if (!postings) return undefined
    if (!current) { current = postings; continue }
    const known = new Set(postings)
    current = current.filter(o => known.has(o))
    if (current.length === 0) return current
  }
  return current
}

function excerptAround(row: IndexedRow, terms: readonly string[]): string {
  let earliest = -1
  for (const term of terms) {
    const idx = row.lowerText.indexOf(term)
    if (idx >= 0 && (earliest < 0 || idx < earliest)) earliest = idx
  }
  const start = Math.max(0, (earliest < 0 ? 0 : earliest) - EXCERPT_RADIUS)
  const end = Math.min(row.text.length, start + EXCERPT_RADIUS * 2)
  const slice = row.text.slice(start, end).replaceAll(/\s+/g, ' ').trim()
  return `${start > 0 ? '…' : ''}${slice}${end < row.text.length ? '…' : ''}`
}

const boundedCount = (v: number | undefined, fb: number): number => v !== undefined && Number.isInteger(v) && v > 0 ? v : fb
const tsMs = (v: string): number => { const p = Date.parse(v); return Number.isFinite(p) ? p : 0 }
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
