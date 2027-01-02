// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { errorMessage } from '../core/parse.js'
import { createStatementCache, openTunedSqlite, type StatementCache } from '../core/sqlite.js'

export type ModelUsageRole = 'worker' | 'advisor' | 'subagent'
export interface ModelUsageRound {
  readonly model: string; readonly profile?: string | undefined; readonly session?: string | undefined
  readonly role?: ModelUsageRole | undefined; readonly bytesSent?: number | undefined
  readonly inputTokens: number; readonly outputTokens: number
  readonly cacheReadTokens?: number | undefined; readonly cacheWriteTokens?: number | undefined; readonly at?: number
}
export interface ModelUsageTotal {
  readonly model: string; readonly profile: string; readonly rounds: number
  readonly inputTokens: number; readonly outputTokens: number
  readonly cacheReadTokens: number; readonly cacheWriteTokens: number; readonly lastAt: number
}
export interface ModelUsageSessionTotal extends ModelUsageTotal { readonly role: ModelUsageRole | ''; readonly bytesSent: number }
/** How one sessionless model call went. Sizes and labels only, never message text. */
export interface ModelCallRecord {
  readonly at: number; readonly model: string; readonly profile: string; readonly durationMs: number
  /** The provider's stop reason, or silent, timeout, cancelled, failed or unreported. */
  readonly outcome: string; readonly textChars?: number; readonly toolCalls?: number
}

type UsageRow = Record<string, number | string>
const ROLES: ReadonlySet<string> = new Set(['worker', 'advisor', 'subagent'])
const MAX_CACHE = 64
const CALLS_KEPT_MS = 30 * 24 * 60 * 60 * 1000
const whole = (v: number | undefined): number => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? Math.round(v) : 0)
const INSERT_SQL = 'INSERT INTO rounds (at, model, profile, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, session_id, role, bytes_sent) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)'
const SESSION_SQL = 'SELECT model, profile, role, COUNT(*) AS rounds, SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens, SUM(cache_read_tokens) AS cache_read_tokens, SUM(cache_write_tokens) AS cache_write_tokens, SUM(bytes_sent) AS bytes_sent, MAX(at) AS last_at FROM rounds WHERE session_id = ? GROUP BY model, profile, role ORDER BY SUM(input_tokens + output_tokens + cache_read_tokens + cache_write_tokens) DESC'
const TOTALS_SQL = 'SELECT model, profile, COUNT(*) AS rounds, SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens, SUM(cache_read_tokens) AS cache_read_tokens, SUM(cache_write_tokens) AS cache_write_tokens, MAX(at) AS last_at FROM rounds WHERE at >= ? GROUP BY model, profile ORDER BY SUM(input_tokens + output_tokens + cache_read_tokens + cache_write_tokens) DESC'
const mapBase = (r: UsageRow): ModelUsageTotal => ({
  model: String(r.model), profile: String(r.profile ?? ''), rounds: Number(r.rounds),
  inputTokens: Number(r.input_tokens), outputTokens: Number(r.output_tokens),
  cacheReadTokens: Number(r.cache_read_tokens), cacheWriteTokens: Number(r.cache_write_tokens), lastAt: Number(r.last_at),
})
const setBounded = <K, V>(m: Map<K, V>, k: K, v: V): void => { if (m.size >= MAX_CACHE) m.delete(m.keys().next().value!); m.set(k, v) }

export class ModelUsageLedger {
  private readonly db: Database
  private readonly stmts: StatementCache
  private readonly isMemory: boolean
  private dataVersion = -1
  private readonly totalsCache = new Map<number, ModelUsageTotal[]>()
  private readonly sessionCache = new Map<string, ModelUsageSessionTotal[]>()

  constructor(path: string) {
    this.isMemory = path === ':memory:'
    this.db = openTunedSqlite(path, { create: true })
    this.stmts = createStatementCache(this.db)
    this.db.exec(`CREATE TABLE IF NOT EXISTS rounds (at INTEGER NOT NULL, model TEXT NOT NULL, profile TEXT NOT NULL DEFAULT '', input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, cache_read_tokens INTEGER NOT NULL DEFAULT 0, cache_write_tokens INTEGER NOT NULL DEFAULT 0); CREATE INDEX IF NOT EXISTS rounds_at ON rounds (at);`)
    const cols = new Set((this.db.query('PRAGMA table_info(rounds)').all() as Array<{ name: string }>).map(c => c.name))
    for (const [col, ddl] of [['session_id', "TEXT NOT NULL DEFAULT ''"], ['role', "TEXT NOT NULL DEFAULT ''"], ['bytes_sent', 'INTEGER NOT NULL DEFAULT 0']] as const) {
      if (!cols.has(col)) this.db.exec(`ALTER TABLE rounds ADD COLUMN ${col} ${ddl}`)
    }
    this.db.exec('CREATE INDEX IF NOT EXISTS rounds_session ON rounds (session_id)')
    this.db.exec(`CREATE TABLE IF NOT EXISTS calls (at INTEGER NOT NULL, model TEXT NOT NULL, profile TEXT NOT NULL, duration_ms INTEGER NOT NULL, outcome TEXT NOT NULL, text_chars INTEGER NOT NULL DEFAULT 0, tool_calls INTEGER NOT NULL DEFAULT 0); CREATE INDEX IF NOT EXISTS calls_at ON calls (at);`)
    this.db.query('DELETE FROM calls WHERE at < ?').run(Date.now() - CALLS_KEPT_MS)
  }

  recordCall(call: ModelCallRecord): void {
    this.stmts.prepare('INSERT INTO calls (at, model, profile, duration_ms, outcome, text_chars, tool_calls) VALUES (?, ?, ?, ?, ?, ?, ?)')
      .run(call.at, call.model, call.profile, whole(call.durationMs), call.outcome, whole(call.textChars), whole(call.toolCalls))
  }

  record(round: ModelUsageRound): void {
    const model = round.model.trim()
    if (!model) return
    const i = whole(round.inputTokens), o = whole(round.outputTokens), cr = whole(round.cacheReadTokens), cw = whole(round.cacheWriteTokens), b = whole(round.bytesSent)
    if (!i && !o && !cr && !cw && !b) return
    const session = round.session?.trim() ?? '', role = round.role !== undefined && ROLES.has(round.role) ? round.role : ''
    this.stmts.prepare(INSERT_SQL).run(round.at ?? Date.now(), model, round.profile?.trim() ?? '', i, o, cr, cw, session, role, b)
    this.totalsCache.clear()
    if (session) this.sessionCache.delete(session)
  }

  sessionTotals(sessionId: string): ModelUsageSessionTotal[] {
    const id = sessionId.trim()
    if (!id) return []
    this.syncCache()
    let rows = this.sessionCache.get(id)
    if (!rows) {
      rows = this.stmts.prepare<UsageRow, [string]>(SESSION_SQL).all(id).map(r => ({
        ...mapBase(r), role: ROLES.has(String(r.role)) ? String(r.role) as ModelUsageRole : '', bytesSent: Number(r.bytes_sent),
      }))
      setBounded(this.sessionCache, id, rows)
    }
    return rows.map(r => ({ ...r }))
  }

  totals(since: number): ModelUsageTotal[] {
    this.syncCache()
    let rows = this.totalsCache.get(since)
    if (!rows) { rows = this.stmts.prepare<UsageRow, [number]>(TOTALS_SQL).all(since).map(mapBase); setBounded(this.totalsCache, since, rows) }
    return rows.map(r => ({ ...r }))
  }

  close(): void { this.totalsCache.clear(); this.sessionCache.clear(); this.stmts.clear(); this.db.close() }

  private syncCache(): void {
    if (this.isMemory) return
    const dv = this.stmts.prepare<{ data_version: number }, []>('PRAGMA data_version').get()?.data_version ?? 0
    if (dv !== this.dataVersion) { this.dataVersion = dv; this.totalsCache.clear(); this.sessionCache.clear() }
  }
}

let shared: ModelUsageLedger | null = null, warned = false
export function openModelUsageLedger(path: string): ModelUsageLedger | null {
  shared?.close()
  try { shared = new ModelUsageLedger(path) } catch (e) { shared = null; warnOnce(e) }
  return shared
}
export const modelUsageLedger = (): ModelUsageLedger | null => shared
export function closeModelUsageLedger(): void { shared?.close(); shared = null }
export function recordModelUsage(round: ModelUsageRound): void { if (shared) try { shared.record(round) } catch (e) { warnOnce(e) } }
export function recordModelCall(call: ModelCallRecord): void { if (shared) try { shared.recordCall(call) } catch (e) { warnOnce(e) } }
function warnOnce(e: unknown): void { if (!warned) { warned = true; console.warn(`Per-model usage is not being recorded: ${errorMessage(e)}`) } }
