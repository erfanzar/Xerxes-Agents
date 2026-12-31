// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const DEFAULT_HIT_LIMIT = 20
const DEFAULT_HITS_PER_SESSION = 5
const EXCERPT_RADIUS = 80
const MAX_INDEXED_CHARS = 16_384
const TOKEN_PATTERN = /[\p{L}\p{N}_]+/gu
const ANY_TOKEN = /[\p{L}\p{N}_]/u
/** Longest stretch of indexing allowed between two turns of the event loop. */
const INDEX_SLICE_MS = 4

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

interface IndexedRow { readonly messageIndex: number; readonly role: string; readonly text: string }
interface IndexedSession {
  readonly rows: IndexedRow[]
  searchableMessages: number
  title: string
  readonly tokens: Map<string, number[]>
  truncatedMessages: number
  unrecognizedMessages: number
  updatedAt: string
}
/** One session on its way into the index. `next` is the first message not added yet. */
interface IndexJob { readonly document: TranscriptSearchDocument; readonly session: IndexedSession; next: number }

export class TranscriptSearchIndex {
  private readonly sessions = new Map<string, IndexedSession>()
  private readonly jobs = new Map<string, IndexJob>()
  private slice: ReturnType<typeof setTimeout> | undefined

  index(document: TranscriptSearchDocument): void {
    if (!document.sessionId) return
    this.begin(document)
    this.finish(document.sessionId)
  }

  /**
   * Index without holding the event loop: a chat can hold tens of thousands of
   * messages, and everything the daemon does, terminal echo included, shares
   * this thread. A read before the work is done finishes it first.
   */
  indexSoon(document: TranscriptSearchDocument): void {
    if (!document.sessionId) return
    this.begin({ ...document, messages: document.messages.slice() })
    this.schedule()
  }

  /** Waits for queued chats without holding the event loop, so the next search or count has nothing left to finish. */
  async settled(): Promise<void> {
    while (this.jobs.size > 0) { this.schedule(); await Bun.sleep(INDEX_SLICE_MS) }
  }

  has(sessionId: string): boolean { return this.sessions.has(sessionId) || this.jobs.has(sessionId) }
  remove(sessionId: string): boolean { const queued = this.jobs.delete(sessionId); return this.sessions.delete(sessionId) || queued }
  clear(): void {
    this.sessions.clear(); this.jobs.clear()
    if (this.slice !== undefined) clearTimeout(this.slice)
    this.slice = undefined
  }

  private begin(document: TranscriptSearchDocument): void {
    // An unfinished job already took its session out of the index and only added rows to it.
    const known = this.jobs.get(document.sessionId)?.session ?? this.sessions.get(document.sessionId)
    const reuse = known !== undefined && extendsRows(known.rows, document.messages)
    const session: IndexedSession = reuse ? known : {
      rows: [], searchableMessages: 0, title: '', tokens: new Map(), truncatedMessages: 0, unrecognizedMessages: 0, updatedAt: '',
    }
    session.title = document.title ?? ''; session.updatedAt = document.updatedAt ?? ''
    this.jobs.set(document.sessionId, { document, session, next: session.rows.length })
  }

  private schedule(): void {
    if (this.slice !== undefined || this.jobs.size === 0) return
    this.slice = setTimeout(() => {
      this.slice = undefined
      const until = performance.now() + INDEX_SLICE_MS
      for (const id of [...this.jobs.keys()]) { if (!this.advance(id, until)) break }
      this.schedule()
    }, 1)
    this.slice.unref?.()
  }

  private finish(sessionId: string): void { this.advance(sessionId, Number.POSITIVE_INFINITY) }
  private finishAll(): void { for (const id of [...this.jobs.keys()]) this.finish(id) }

  /** Add messages until the deadline. True when this session is completely indexed. */
  private advance(sessionId: string, until: number): boolean {
    const job = this.jobs.get(sessionId)
    if (!job) return true
    const { document: { messages }, session } = job
    while (job.next < messages.length) {
      addMessage(session, messages[job.next], job.next)
      job.next += 1
      if (performance.now() >= until) break
    }
    if (job.next < messages.length) return false
    this.jobs.delete(sessionId)
    this.sessions.set(sessionId, session)
    return true
  }

  search(query: string, options: TranscriptSearchOptions = {}): readonly TranscriptSearchHit[] {
    this.finishAll()
    const terms = termsOf(query)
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
    this.finishAll()
    let indexedMessages = 0, searchableMessages = 0, truncatedMessages = 0, unrecognizedMessages = 0
    for (const s of this.sessions.values()) {
      indexedMessages += s.rows.length; searchableMessages += s.searchableMessages
      truncatedMessages += s.truncatedMessages; unrecognizedMessages += s.unrecognizedMessages
    }
    return { indexedMessages, searchableMessages, sessions: this.sessions.size, truncatedMessages, unrecognizedMessages }
  }
}

const termsOf = (query: string): readonly string[] => [...new Set(Array.from(query.toLowerCase().matchAll(TOKEN_PATTERN), m => m[0]))]

/**
 * Search one saved chat without keeping it. An index of every saved chat costs
 * over a gigabyte, nearly all of it tool output, so chats that are not open are
 * read when a search asks for them. Pauses between slices like `indexSoon`.
 */
export async function scanTranscript(document: TranscriptSearchDocument, query: string, options: Pick<TranscriptSearchOptions, 'limit' | 'perSession'> = {}): Promise<{ readonly hits: readonly TranscriptSearchHit[]; readonly stats: TranscriptSearchStats }> {
  const terms = termsOf(query), hits: TranscriptSearchHit[] = []
  const most = Math.min(boundedCount(options.limit, DEFAULT_HIT_LIMIT), boundedCount(options.perSession, DEFAULT_HITS_PER_SESSION))
  let searchableMessages = 0, truncatedMessages = 0, unrecognizedMessages = 0, until = performance.now() + INDEX_SLICE_MS
  for (const [messageIndex, message] of document.messages.entries()) {
    if (performance.now() >= until) { await Bun.sleep(0); until = performance.now() + INDEX_SLICE_MS }
    const { recognized, text: full } = extractSearchableText(message)
    if (!recognized) unrecognizedMessages += 1
    if (full.length > MAX_INDEXED_CHARS) truncatedMessages += 1
    const text = full.length > MAX_INDEXED_CHARS ? full.slice(0, MAX_INDEXED_CHARS) : full
    if (ANY_TOKEN.test(text)) searchableMessages += 1
    if (hits.length >= most || terms.length === 0) continue
    const lower = text.toLowerCase()
    // Most messages hold none of the words, and only the rest need splitting into whole words.
    if (!terms.every(term => lower.includes(term))) continue
    const words = new Set(Array.from(lower.matchAll(TOKEN_PATTERN), m => m[0]))
    if (!terms.every(term => words.has(term))) continue
    const role = roleOf(message)
    hits.push({ excerpt: excerptAround({ messageIndex, role, text }, terms), messageIndex, role, sessionId: document.sessionId, title: document.title ?? '', updatedAt: document.updatedAt ?? '' })
  }
  return { hits, stats: { indexedMessages: document.messages.length, searchableMessages, sessions: 1, truncatedMessages, unrecognizedMessages } }
}

/** Newest chat first, keeping the order inside each chat. */
export const newestFirst = (hits: readonly TranscriptSearchHit[]): TranscriptSearchHit[] => [...hits].sort((a, b) => tsMs(b.updatedAt) - tsMs(a.updatedAt))

function addMessage(session: IndexedSession, message: unknown, messageIndex: number): void {
  const { recognized, text: full } = extractSearchableText(message)
  if (!recognized) session.unrecognizedMessages += 1
  const text = full.length > MAX_INDEXED_CHARS ? full.slice(0, MAX_INDEXED_CHARS) : full
  if (text !== full) session.truncatedMessages += 1
  const ordinal = session.rows.push({ messageIndex, role: roleOf(message), text }) - 1
  let tokenized = false
  for (const m of text.toLowerCase().matchAll(TOKEN_PATTERN)) {
    tokenized = true
    const postings = session.tokens.get(m[0])
    if (!postings) session.tokens.set(m[0], [ordinal])
    else if (postings[postings.length - 1] !== ordinal) postings.push(ordinal)
  }
  if (tokenized) session.searchableMessages += 1
}

/** True when the indexed rows are an unchanged prefix, so only later messages need indexing. */
function extendsRows(rows: readonly IndexedRow[], messages: readonly unknown[]): boolean {
  if (rows.length > messages.length) return false
  return rows.every((row, i) => {
    const message = messages[i], { text } = extractSearchableText(message)
    return row.role === roleOf(message) && row.text === (text.length > MAX_INDEXED_CHARS ? text.slice(0, MAX_INDEXED_CHARS) : text)
  })
}

const roleOf = (message: unknown): string => isRecord(message) && typeof message.role === 'string' ? message.role : ''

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
  const lowerText = row.text.toLowerCase()
  for (const term of terms) {
    const idx = lowerText.indexOf(term)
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
