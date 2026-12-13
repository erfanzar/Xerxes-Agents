// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database, type Statement } from 'bun:sqlite'
import { mkdirSync } from 'node:fs'
import { dirname } from 'node:path'

import { cosineSimilarity, type Embedder } from '../memory/embedders.js'
import type { SessionRecord, TurnRecord } from './models.js'

export interface SearchOptions { readonly agentId?: string; readonly k?: number; readonly sessionId?: string }

export interface SearchHit {
  readonly agentId: string | null; readonly bm25Score: number; readonly metadata: Readonly<Record<string, unknown>>
  readonly prompt: string; readonly response: string; readonly score: number; readonly semanticScore: number
  readonly sessionId: string; readonly timestamp: string; readonly turnId: string
}
export interface FtsSearchResult { readonly agentId: string; readonly content: string; readonly rank: number; readonly sessionId: string; readonly turnId: string }

const MAX_PREPARED_STATEMENTS = 64

/** Apply performance and concurrency PRAGMAs to a SQLite database connection. */
export function configureSqliteDatabase(database: Database, busyTimeoutMs = 5_000): void {
  database.run(`PRAGMA busy_timeout = ${busyTimeoutMs}`)
  database.run('PRAGMA journal_mode = WAL')
  database.run('PRAGMA synchronous = NORMAL')
  database.run('PRAGMA temp_store = MEMORY')
  database.run('PRAGMA cache_size = -16000')
}

/** Bounded prepared statement cache finalized explicitly on database close. */
export class PreparedStatementCache {
  private readonly cache = new Map<string, Statement>()
  constructor(private readonly database: Database) {}

  get(sql: string): Statement {
    let stmt = this.cache.get(sql)
    if (stmt) return stmt
    if (this.cache.size >= MAX_PREPARED_STATEMENTS) {
      const oldest = this.cache.entries().next().value
      if (oldest) { try { oldest[1].finalize() } catch {} this.cache.delete(oldest[0]) }
    }
    stmt = typeof this.database.prepare === 'function' ? this.database.prepare(sql) : this.database.query(sql)
    this.cache.set(sql, stmt)
    return stmt
  }

  clear(): void {
    for (const stmt of this.cache.values()) { try { stmt.finalize() } catch {} }
    this.cache.clear()
  }
}

export class SessionFTSIndex {
  readonly dbPath: string
  readonly ftsAvailable: boolean
  private readonly database: Database
  private readonly stmts: PreparedStatementCache

  constructor(dbPath = ':memory:') {
    this.dbPath = dbPath
    if (dbPath !== ':memory:') mkdirSync(dirname(dbPath), { recursive: true })
    this.database = new Database(dbPath)
    configureSqliteDatabase(this.database)
    this.stmts = new PreparedStatementCache(this.database)
    try {
      this.database.run('CREATE VIRTUAL TABLE IF NOT EXISTS session_fts USING fts5(session_id UNINDEXED, turn_id UNINDEXED, agent_id UNINDEXED, content)')
      this.ftsAvailable = true
    } catch { this.ftsAvailable = false }
  }

  close(): void { this.stmts.clear(); this.database.close() }

  deleteSession(sessionId: string): void {
    if (this.ftsAvailable) this.stmts.get('DELETE FROM session_fts WHERE session_id = ?').run(sessionId)
  }

  indexSession(session: SessionRecord): void {
    if (!this.ftsAvailable) return
    runTransaction(this.database, () => {
      this.stmts.get('DELETE FROM session_fts WHERE session_id = ?').run(session.sessionId)
      const insert = this.stmts.get('INSERT INTO session_fts (session_id, turn_id, agent_id, content) VALUES (?, ?, ?, ?)')
      for (const turn of session.turns) {
        const content = `${turn.prompt}\n${turn.responseContent ?? ''}`.trim()
        if (content.length > 0) insert.run(session.sessionId, turn.turnId, turn.agentId ?? '', content)
      }
    })
  }

  search(query: string, options: SearchOptions = {}): FtsSearchResult[] {
    if (!this.ftsAvailable || query.trim().length === 0) return []
    const k = positiveLimit(options.k)
    const { where, params } = filterClause(options, '')
    try {
      const rows = this.stmts.get(
        `SELECT session_id, turn_id, agent_id, content, rank FROM session_fts WHERE session_fts MATCH ?${where} ORDER BY rank LIMIT ?`,
      ).all(query, ...params, k) as FtsRow[]
      return rows.map(ftsResult)
    } catch (error) {
      if (!isFtsSyntaxError(error)) throw error
      const rows = this.stmts.get(
        `SELECT session_id, turn_id, agent_id, content, 0 AS rank FROM session_fts WHERE content LIKE ? ESCAPE '\\'${where} LIMIT ?`,
      ).all(`%${escapeLike(query)}%`, ...params, k) as FtsRow[]
      return rows.map(ftsResult)
    }
  }
}

export interface SessionIndexOptions { readonly database?: Database; readonly dbPath?: string; readonly embedder?: Embedder }

export class SessionIndex {
  readonly dbPath: string
  readonly embedder: Embedder | undefined
  readonly ftsAvailable: boolean
  private readonly database: Database
  private readonly ownsDatabase: boolean
  private readonly stmts: PreparedStatementCache
  private transactionDepth = 0

  constructor(options: SessionIndexOptions = {}) {
    this.dbPath = options.dbPath ?? ':memory:'
    this.embedder = options.embedder
    this.ownsDatabase = options.database === undefined
    if (this.ownsDatabase && this.dbPath !== ':memory:') mkdirSync(dirname(this.dbPath), { recursive: true })
    this.database = options.database ?? new Database(this.dbPath)
    this.stmts = new PreparedStatementCache(this.database)
    try {
      if (this.ownsDatabase) configureSqliteDatabase(this.database)
      this.ftsAvailable = this.initialize()
    } catch (error) { this.close(); throw error }
  }

  close(): void { this.stmts.clear(); if (this.ownsDatabase) this.database.close() }

  indexSession(session: SessionRecord): number {
    this.transaction(() => {
      this.removeSessionRows(session.sessionId)
      for (const turn of session.turns) this.insertTurn(session.sessionId, turn)
    })
    return session.turns.length
  }

  indexSessionIncremental(session: SessionRecord): number {
    const rows = this.stmts.get('SELECT turn_id, agent_id, prompt, response, started_at, metadata FROM session_turns WHERE session_id = ?').all(session.sessionId) as Array<Record<string, unknown>>
    const existing = new Map<string, { agentId: string | null; metadata: string; prompt: string; response: string; startedAt: string }>()
    for (const r of rows) {
      if (typeof r.turn_id !== 'string') continue
      existing.set(r.turn_id, { agentId: nullStr(r.agent_id), metadata: strCell(r.metadata), prompt: strCell(r.prompt), response: strCell(r.response), startedAt: strCell(r.started_at) })
    }
    const currentIds = new Set(session.turns.map(t => t.turnId))
    for (const id of existing.keys()) if (!currentIds.has(id)) return this.indexSession(session)
    const contentChanged: TurnRecord[] = [], detailsChanged: Array<{ readonly startedAt: string; readonly turn: TurnRecord }> = []
    for (const turn of session.turns) {
      const prior = existing.get(turn.turnId)
      if (!prior || prior.prompt !== turn.prompt || prior.response !== (turn.responseContent ?? '')) { contentChanged.push(turn); continue }
      const startedAt = turn.startedAt || prior.startedAt
      if (prior.agentId !== turn.agentId || prior.startedAt !== startedAt || prior.metadata !== JSON.stringify(turn.metadata)) detailsChanged.push({ turn, startedAt })
    }
    if (!contentChanged.length && !detailsChanged.length) return 0
    this.transaction(() => {
      for (const turn of contentChanged) this.insertTurn(session.sessionId, turn)
      if (detailsChanged.length > 0) {
        const upd = this.stmts.get('UPDATE session_turns SET agent_id = ?, started_at = ?, metadata = ? WHERE session_id = ? AND turn_id = ?')
        for (const { turn, startedAt } of detailsChanged) upd.run(turn.agentId, startedAt, JSON.stringify(turn.metadata), session.sessionId, turn.turnId)
      }
    })
    return contentChanged.length + detailsChanged.length
  }

  indexTurn(sessionId: string, turn: TurnRecord): void {
    this.transaction(() => this.insertTurn(sessionId, turn))
  }

  removeSession(sessionId: string): number {
    const row = this.stmts.get('SELECT COUNT(*) AS count FROM session_turns WHERE session_id = ?').get(sessionId) as { count?: number } | null
    this.transaction(() => this.removeSessionRows(sessionId))
    return typeof row?.count === 'number' ? row.count : 0
  }

  search(query: string, options: SearchOptions & { readonly weights?: readonly [number, number] } = {}): SearchHit[] {
    if (query.trim().length === 0) return []
    const k = positiveLimit(options.k)
    const weights = normalizedWeights(options.weights)
    const rows = this.candidates(query, k * 4, options)
    if (rows.length === 0) return []
    const maxBm25 = Math.max(...rows.map(r => r.bm25), 1)
    let queryEmbedding: number[] | undefined
    if (this.embedder && weights.semantic > 0) { try { queryEmbedding = this.embedder.embed(query) } catch {} }
    return rows.map(row => {
      const bm25Score = row.bm25 / maxBm25
      const semanticScore = queryEmbedding && row.embedding ? Math.max(0, cosineSimilarity(queryEmbedding, parseEmbedding(row.embedding))) : 0
      return {
        sessionId: row.sessionId, turnId: row.turnId, agentId: row.agentId,
        prompt: row.prompt.slice(0, 500), response: row.response.slice(0, 1000),
        score: weights.bm25 * bm25Score + weights.semantic * semanticScore, bm25Score, semanticScore,
        timestamp: row.startedAt, metadata: parseMetadata(row.metadata),
      } satisfies SearchHit
    }).sort((a, b) => b.score - a.score).slice(0, k)
  }

  private candidates(query: string, k: number, options: SearchOptions): IndexedTurnRow[] {
    if (this.ftsAvailable) {
      const { where, params } = filterClause(options, 't.')
      try {
        const rows = this.stmts.get(
          `SELECT t.session_id, t.turn_id, t.agent_id, t.prompt, t.response, t.started_at, t.metadata, t.embedding, bm25(session_turns_fts) AS rank
           FROM session_turns_fts JOIN session_turns t ON t.session_id = session_turns_fts.session_id AND t.turn_id = session_turns_fts.turn_id
           WHERE session_turns_fts MATCH ?${where} ORDER BY rank LIMIT ?`,
        ).all(query, ...params, k) as IndexedFtsRow[]
        if (rows.length > 0) return rows.map(r => ({ ...indexedRow(r), bm25: Math.max(-numCell(r.rank), 0) }))
      } catch (error) { if (!isFtsSyntaxError(error)) throw error }
    }
    const { where, params } = filterClause(options, '')
    const pattern = `%${escapeLike(query)}%`
    const rows = this.stmts.get(
      `SELECT session_id, turn_id, agent_id, prompt, response, started_at, metadata, embedding
       FROM session_turns WHERE (prompt LIKE ? ESCAPE '\\' OR response LIKE ? ESCAPE '\\')${where} ORDER BY started_at DESC LIMIT ?`,
    ).all(pattern, pattern, ...params, k) as IndexedRow[]
    return rows.map(r => ({ ...indexedRow(r), bm25: 1 }))
  }

  private initialize(): boolean {
    this.database.run(`CREATE TABLE IF NOT EXISTS session_turns (
      session_id TEXT NOT NULL, turn_id TEXT NOT NULL, agent_id TEXT, prompt TEXT NOT NULL,
      response TEXT NOT NULL, started_at TEXT NOT NULL, metadata TEXT NOT NULL, embedding TEXT NOT NULL,
      PRIMARY KEY (session_id, turn_id))`)
    try {
      this.database.run("CREATE VIRTUAL TABLE IF NOT EXISTS session_turns_fts USING fts5(prompt, response, session_id UNINDEXED, turn_id UNINDEXED, tokenize = 'porter unicode61')")
      return true
    } catch { return false }
  }

  private insertTurn(sessionId: string, turn: TurnRecord): void {
    const prompt = turn.prompt, response = turn.responseContent ?? ''
    let embedding = ''
    if (this.embedder && (prompt || response)) { try { embedding = JSON.stringify(this.embedder.embed(`${prompt}\n${response}`)) } catch {} }
    this.stmts.get(`INSERT INTO session_turns (session_id, turn_id, agent_id, prompt, response, started_at, metadata, embedding)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(session_id, turn_id) DO UPDATE SET
      agent_id = excluded.agent_id, prompt = excluded.prompt, response = excluded.response,
      started_at = excluded.started_at, metadata = excluded.metadata, embedding = excluded.embedding`)
      .run(sessionId, turn.turnId, turn.agentId, prompt, response, turn.startedAt || new Date().toISOString(), JSON.stringify(turn.metadata), embedding)
    if (!this.ftsAvailable) return
    this.stmts.get('DELETE FROM session_turns_fts WHERE session_id = ? AND turn_id = ?').run(sessionId, turn.turnId)
    this.stmts.get('INSERT INTO session_turns_fts (prompt, response, session_id, turn_id) VALUES (?, ?, ?, ?)').run(prompt, response, sessionId, turn.turnId)
  }

  private removeSessionRows(sessionId: string): void {
    this.stmts.get('DELETE FROM session_turns WHERE session_id = ?').run(sessionId)
    if (this.ftsAvailable) this.stmts.get('DELETE FROM session_turns_fts WHERE session_id = ?').run(sessionId)
  }

  transaction(work: () => void): void {
    if (this.transactionDepth > 0) { work(); return }
    this.transactionDepth += 1
    try { runTransaction(this.database, work) } finally { this.transactionDepth -= 1 }
  }
}

export function linearSessionSearch(sessions: Iterable<SessionRecord>, query: string, options: SearchOptions = {}): SearchHit[] {
  const normalized = query.trim().toLocaleLowerCase()
  if (normalized.length === 0) return []
  const limit = positiveLimit(options.k), hits: SearchHit[] = []
  for (const session of sessions) {
    if (options.sessionId !== undefined && session.sessionId !== options.sessionId) continue
    for (const turn of session.turns) {
      if (options.agentId !== undefined && turn.agentId !== options.agentId) continue
      if (!`${turn.prompt}\n${turn.responseContent ?? ''}`.toLocaleLowerCase().includes(normalized)) continue
      hits.push({
        sessionId: session.sessionId, turnId: turn.turnId, agentId: turn.agentId,
        prompt: turn.prompt.slice(0, 500), response: (turn.responseContent ?? '').slice(0, 1000),
        score: 1, bm25Score: 1, semanticScore: 0, timestamp: turn.startedAt, metadata: { ...turn.metadata },
      })
      if (hits.length >= limit) return hits
    }
  }
  return hits
}

interface FtsRow { readonly agent_id: unknown; readonly content: unknown; readonly rank: unknown; readonly session_id: unknown; readonly turn_id: unknown }
interface IndexedRow {
  readonly agent_id: unknown; readonly embedding: unknown; readonly metadata: unknown; readonly prompt: unknown
  readonly response: unknown; readonly session_id: unknown; readonly started_at: unknown; readonly turn_id: unknown
}
interface IndexedFtsRow extends IndexedRow { readonly rank: unknown }
interface IndexedTurnRow {
  readonly agentId: string | null; readonly bm25: number; readonly embedding: string; readonly metadata: string
  readonly prompt: string; readonly response: string; readonly sessionId: string; readonly startedAt: string; readonly turnId: string
}

function runTransaction(db: Database, work: () => void): void {
  db.run('BEGIN')
  try { work(); db.run('COMMIT') } catch (e) { db.run('ROLLBACK'); throw e }
}

function filterClause(options: SearchOptions, prefix: string): { where: string; params: string[] } {
  const clauses: string[] = [], params: string[] = []
  if (options.agentId !== undefined) { clauses.push(`${prefix}agent_id = ?`); params.push(options.agentId) }
  if (options.sessionId !== undefined) { clauses.push(`${prefix}session_id = ?`); params.push(options.sessionId) }
  return { where: clauses.length === 0 ? '' : ` AND ${clauses.join(' AND ')}`, params }
}

const ftsResult = (r: FtsRow): FtsSearchResult => ({
  sessionId: strCell(r.session_id), turnId: strCell(r.turn_id), agentId: strCell(r.agent_id),
  content: strCell(r.content), rank: numCell(r.rank),
})
const indexedRow = (r: IndexedRow): Omit<IndexedTurnRow, 'bm25'> => ({
  sessionId: strCell(r.session_id), turnId: strCell(r.turn_id), agentId: nullStr(r.agent_id),
  prompt: strCell(r.prompt), response: strCell(r.response), startedAt: strCell(r.started_at),
  metadata: strCell(r.metadata), embedding: strCell(r.embedding),
})
const escapeLike = (v: string): string => v.replaceAll('\\', '\\\\').replaceAll('%', '\\%').replaceAll('_', '\\_')
const isFtsSyntaxError = (e: unknown): boolean => {
  const m = e instanceof Error ? e.message : String(e)
  return /fts5:\s*syntax error/i.test(m) || /^unterminated string/i.test(m) || /^no such column:/i.test(m)
}
const normalizedWeights = (w: readonly [number, number] | undefined) => {
  const [b, s] = w ?? [0.6, 0.4], total = b + s
  return total <= 0 ? { bm25: 0.5, semantic: 0.5 } : { bm25: b / total, semantic: s / total }
}
const parseEmbedding = (v: string): number[] => {
  try { const p = JSON.parse(v) as unknown; return Array.isArray(p) && p.every(x => typeof x === 'number') ? p : [] } catch { return [] }
}
const parseMetadata = (v: string): Record<string, unknown> => {
  try { const p = JSON.parse(v) as unknown; return typeof p === 'object' && p !== null && !Array.isArray(p) ? p as Record<string, unknown> : {} } catch { return {} }
}
const positiveLimit = (v: number | undefined): number => v === undefined || !Number.isFinite(v) ? 10 : Math.max(1, Math.floor(v))
const nullStr = (v: unknown): string | null => typeof v === 'string' ? v : null
const numCell = (v: unknown): number => typeof v === 'number' && Number.isFinite(v) ? v : 0
const strCell = (v: unknown): string => typeof v === 'string' ? v : ''
