// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { chmodSync, mkdirSync } from 'node:fs'
import { dirname } from 'node:path'
import { errorMessage, isRecord } from '../core/parse.js'
import { createStatementCache, openTunedSqlite, type StatementCache } from '../core/sqlite.js'
import type { ModelCallReceipt } from '../llms/callBudget.js'

export type { ModelCallReceipt } from '../llms/callBudget.js'
export interface GoalTokenSummary { readonly inputTokens: number; readonly outputTokens: number; readonly measuredCalls: number; readonly settledCalls: number; readonly pendingCalls: number; readonly complete: boolean }
interface LedgerRow { session_id: string; goal_id: string; baseline_complete: number }
interface CallRow { receipt_id: string; session_id: string; goal_id: string; owner_id: string; state: string; measured: number; input_tokens: number | null; cache_read_tokens: number | null; cache_creation_tokens: number | null; output_tokens: number | null }
interface StoredUsage { readonly inputTokens: number; readonly cacheReadTokens: number; readonly cacheCreationTokens: number; readonly outputTokens: number }

const MAX_ID_LENGTH = 8192, MAX_TOKEN = Number.MAX_SAFE_INTEGER
const CALL_COLS = 'receipt_id,session_id,goal_id,owner_id,state,measured,input_tokens,cache_read_tokens,cache_creation_tokens,output_tokens'
const EXPECTED_SCHEMA: readonly (readonly [string, readonly string[]])[] = [['goal_token_ledgers', ['session_id', 'goal_id', 'baseline_complete']], ['goal_token_calls', CALL_COLS.split(',')]]
class ReceiptAccountingError extends Error { override readonly name = 'ReceiptAccountingError' }

export class GoalTokenLedger {
  private readonly db: Database
  private readonly stmts: StatementCache
  private closed = false

  constructor(readonly path: string) {
    if (typeof path !== 'string' || !path || (path !== ':memory:' && path.includes('\0'))) throw new Error('Invalid goal token ledger path')
    if (path !== ':memory:') mkdirSync(dirname(path), { recursive: true, mode: 0o700 })
    this.db = openTunedSqlite(path, { create: true })
    this.stmts = createStatementCache(this.db)
    try {
      if (path !== ':memory:') chmodSync(path, 0o600)
      this.db.exec(`CREATE TABLE IF NOT EXISTS goal_token_ledgers (session_id TEXT NOT NULL, goal_id TEXT NOT NULL, baseline_complete INTEGER NOT NULL CHECK (baseline_complete IN (0, 1)), PRIMARY KEY (session_id, goal_id)) STRICT; CREATE TABLE IF NOT EXISTS goal_token_calls (receipt_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, goal_id TEXT NOT NULL, owner_id TEXT NOT NULL, state TEXT NOT NULL CHECK (state IN ('pending', 'settled')), measured INTEGER NOT NULL CHECK (measured IN (0, 1)), input_tokens INTEGER, cache_read_tokens INTEGER, cache_creation_tokens INTEGER, output_tokens INTEGER, FOREIGN KEY (session_id, goal_id) REFERENCES goal_token_ledgers(session_id, goal_id), CHECK (state = 'pending' AND measured = 0 AND input_tokens IS NULL AND cache_read_tokens IS NULL AND cache_creation_tokens IS NULL AND output_tokens IS NULL OR state = 'settled' AND (measured = 0 OR (input_tokens IS NOT NULL AND cache_read_tokens IS NOT NULL AND cache_creation_tokens IS NOT NULL AND output_tokens IS NOT NULL)))) STRICT; CREATE INDEX IF NOT EXISTS goal_token_calls_lookup ON goal_token_calls(session_id, goal_id);`)
      for (const [table, cols] of EXPECTED_SCHEMA) {
        const actual = this.db.query<{ name: string }, []>(`PRAGMA table_info(${table})`).all().map(r => r.name)
        if (actual.length !== cols.length || actual.some((n, i) => n !== cols[i])) throw new Error(`Invalid goal token ledger schema for ${table}`)
      }
      this.validatePersistedRows()
    } catch (error) { this.closed = true; this.stmts.clear(); this.db.close(); throw error }
  }

  initialize(sessionId: string, goalId: string, baselineComplete = true): void {
    this.ensureOpen(); validateId(sessionId, 'sessionId'); validateId(goalId, 'goalId')
    if (typeof baselineComplete !== 'boolean') throw new Error('Invalid goal token baseline')
    this.db.transaction(() => {
      const { ledger } = this.readValidatedTarget(sessionId, goalId)
      if (ledger) { if (Boolean(ledger.baseline_complete) !== baselineComplete) throw new Error('Goal token ledger already initialized'); return }
      this.stmts.prepare('INSERT INTO goal_token_ledgers(session_id,goal_id,baseline_complete) VALUES(?,?,?)').run(sessionId, goalId, baselineComplete ? 1 : 0)
    }).immediate()
  }

  inspect(sessionId: string, goalId: string): GoalTokenSummary | null {
    this.ensureOpen(); validateId(sessionId, 'sessionId'); validateId(goalId, 'goalId')
    return this.db.transaction(() => this.readValidatedTarget(sessionId, goalId).summary).deferred()
  }

  admit(sessionId: string, goalId: string, ownerId: string, maximum?: number): ModelCallReceipt {
    this.ensureOpen(); validateId(sessionId, 'sessionId'); validateId(goalId, 'goalId'); validateId(ownerId, 'ownerId'); validateMaximum(maximum)
    const receiptId = crypto.randomUUID()
    this.db.transaction(() => {
      this.checkAdmission(sessionId, goalId, ownerId, maximum)
      this.stmts.prepare(`INSERT INTO goal_token_calls(${CALL_COLS}) VALUES(?,?,?,?, 'pending', 0, NULL, NULL, NULL, NULL)`).run(receiptId, sessionId, goalId, ownerId)
    }).immediate()
    let settled = false
    return (usage, completed = true) => {
      this.ensureOpen()
      if (settled) return
      try {
        if (completed !== undefined && typeof completed !== 'boolean') throw new ReceiptAccountingError('Invalid model call completion flag')
        const validUsage = usage === undefined ? undefined : validateUsage(usage)
        this.db.transaction(() => {
          const row = this.stmts.prepare<CallRow, [string, string, string]>(`SELECT ${CALL_COLS} FROM goal_token_calls WHERE receipt_id=? AND session_id=? AND goal_id=?`).get(receiptId, sessionId, goalId)
          if (!row) throw new Error('Unknown goal token receipt')
          validateCallRow(row)
          if (row.state !== 'pending') return
          if (validUsage !== undefined) {
            const { ledger, summary } = this.readValidatedTarget(sessionId, goalId)
            if (!ledger || !summary) throw new Error('Goal token ledger is not initialized')
            try {
              const nextIn = safeAdd(summary.inputTokens, effectiveInput(validUsage), 'Goal token input usage overflow')
              const nextOut = safeAdd(summary.outputTokens, validUsage.outputTokens, 'Goal token output usage overflow')
              safeAdd(nextIn, nextOut, 'Goal token usage overflow')
            } catch (e) { throw new ReceiptAccountingError(errorMessage(e)) }
            this.stmts.prepare("UPDATE goal_token_calls SET state='settled',measured=?,input_tokens=?,cache_read_tokens=?,cache_creation_tokens=?,output_tokens=? WHERE receipt_id=? AND state='pending'")
              .run(completed === false ? 0 : 1, validUsage.inputTokens, validUsage.cacheReadTokens, validUsage.cacheCreationTokens, validUsage.outputTokens, receiptId)
          } else this.stmts.prepare("UPDATE goal_token_calls SET state='settled',measured=0 WHERE receipt_id=? AND state='pending'").run(receiptId)
        }).immediate()
      } catch (error) {
        if (error instanceof ReceiptAccountingError) { this.settleUnknownReceipt(receiptId, sessionId, goalId); settled = true }
        throw error
      }
      settled = true
    }
  }

  assertAdmission(sessionId: string, goalId: string, ownerId: string, maximum?: number): void {
    this.ensureOpen(); validateId(sessionId, 'sessionId'); validateId(goalId, 'goalId'); validateId(ownerId, 'ownerId'); validateMaximum(maximum)
    this.db.transaction(() => { this.checkAdmission(sessionId, goalId, ownerId, maximum) }).deferred()
  }

  close(): void { if (!this.closed) { this.closed = true; this.stmts.clear(); this.db.close() } }
  private ensureOpen(): void { if (this.closed) throw new Error('Goal token ledger is closed') }
  private getLedger(s: string, g: string): LedgerRow | null { return this.stmts.prepare<LedgerRow, [string, string]>('SELECT session_id,goal_id,baseline_complete FROM goal_token_ledgers WHERE session_id=? AND goal_id=?').get(s, g) }

  private settleUnknownReceipt(receiptId: string, sessionId: string, goalId: string): void {
    this.db.transaction(() => {
      const row = this.stmts.prepare<CallRow, [string, string, string]>(`SELECT ${CALL_COLS} FROM goal_token_calls WHERE receipt_id=? AND session_id=? AND goal_id=?`).get(receiptId, sessionId, goalId)
      if (!row) throw new Error('Unknown goal token receipt')
      validateCallRow(row)
      if (row.state === 'pending') this.stmts.prepare("UPDATE goal_token_calls SET state='settled',measured=0,input_tokens=NULL,cache_read_tokens=NULL,cache_creation_tokens=NULL,output_tokens=NULL WHERE receipt_id=? AND state='pending'").run(receiptId)
    }).immediate()
  }

  private checkAdmission(sessionId: string, goalId: string, ownerId: string, maximum: number | undefined): void {
    const ledger = this.getLedger(sessionId, goalId)
    if (!ledger) throw new Error('Goal token ledger is not initialized')
    validateLedgerRow(ledger)
    const calls = this.readCalls(sessionId, goalId)
    if (maximum !== undefined) {
      if (calls.some(r => r.state === 'pending' && r.owner_id !== ownerId)) throw new Error('Goal token ledger has a pending call owned by another process')
      if (calls.some(r => r.state === 'settled' && r.measured === 0)) throw new Error('Goal token usage is incomplete; further calls are blocked')
      if (!ledger.baseline_complete) throw new Error('Goal token baseline is incomplete; capped admission is blocked')
    }
    const summary = summarize(ledger, calls)
    if (maximum !== undefined && safeAdd(summary.inputTokens, summary.outputTokens, 'Goal token usage overflow') >= maximum) {
      throw new Error(`Goal token budget exhausted (${summary.inputTokens + summary.outputTokens}/${maximum})`)
    }
  }

  private readCalls(s?: string, g?: string): CallRow[] {
    const rows = s === undefined || g === undefined
      ? this.stmts.prepare<CallRow, []>(`SELECT ${CALL_COLS} FROM goal_token_calls`).all()
      : this.stmts.prepare<CallRow, [string, string]>(`SELECT ${CALL_COLS} FROM goal_token_calls WHERE session_id=? AND goal_id=?`).all(s, g)
    rows.forEach(validateCallRow)
    return rows
  }

  private readValidatedTarget(s: string, g: string): { ledger: LedgerRow | null; summary: GoalTokenSummary | null } {
    const ledger = this.getLedger(s, g), calls = this.readCalls(s, g)
    if (!ledger) { if (calls.length > 0) throw new Error('Goal token call has no ledger'); return { ledger: null, summary: null } }
    validateLedgerRow(ledger)
    return { ledger, summary: summarize(ledger, calls) }
  }

  private validatePersistedRows(): void {
    const ledgers = this.stmts.prepare<LedgerRow, []>('SELECT session_id,goal_id,baseline_complete FROM goal_token_ledgers').all()
    const byKey = new Map<string, CallRow[]>()
    for (const l of ledgers) { validateLedgerRow(l); byKey.set(`${l.session_id}\0${l.goal_id}`, []) }
    for (const r of this.readCalls()) { const b = byKey.get(`${r.session_id}\0${r.goal_id}`); if (!b) throw new Error('Goal token call has no ledger'); b.push(r) }
    for (const l of ledgers) summarize(l, byKey.get(`${l.session_id}\0${l.goal_id}`)!)
  }
}

function summarize(ledger: LedgerRow, calls: readonly CallRow[]): GoalTokenSummary {
  let inputTokens = 0, outputTokens = 0, measuredCalls = 0, settledCalls = 0, pendingCalls = 0
  for (const r of calls) {
    validateCallRow(r)
    if (r.state === 'pending') { pendingCalls++; continue }
    settledCalls++; if (r.measured === 1) measuredCalls++
    const u = rowUsage(r)
    if (u) { inputTokens = safeAdd(inputTokens, effectiveInput(u), 'Goal token input usage overflow'); outputTokens = safeAdd(outputTokens, u.outputTokens, 'Goal token output usage overflow') }
    safeAdd(inputTokens, outputTokens, 'Goal token usage overflow')
  }
  return { inputTokens, outputTokens, measuredCalls, settledCalls, pendingCalls, complete: ledger.baseline_complete === 1 && pendingCalls === 0 && measuredCalls === settledCalls }
}

function rowUsage(r: CallRow): StoredUsage | undefined {
  if (r.input_tokens === null && r.cache_read_tokens === null && r.cache_creation_tokens === null && r.output_tokens === null) return undefined
  if (r.input_tokens === null || r.cache_read_tokens === null || r.cache_creation_tokens === null || r.output_tokens === null) throw new Error('Invalid partial goal token call')
  return { inputTokens: r.input_tokens, cacheReadTokens: r.cache_read_tokens, cacheCreationTokens: r.cache_creation_tokens, outputTokens: r.output_tokens }
}
const effectiveInput = (u: StoredUsage): number => safeAdd(safeAdd(u.inputTokens, u.cacheReadTokens, 'Goal token input usage overflow'), u.cacheCreationTokens, 'Goal token input usage overflow')
function validateLedgerRow(r: LedgerRow): void {
  validateId(r.session_id, 'stored session id'); validateId(r.goal_id, 'stored goal id')
  if (!Number.isInteger(r.baseline_complete) || (r.baseline_complete !== 0 && r.baseline_complete !== 1)) throw new Error('Invalid stored goal token baseline')
}
function validateCallRow(r: CallRow): void {
  validateId(r.receipt_id, 'stored receipt id'); validateId(r.session_id, 'stored session id'); validateId(r.goal_id, 'stored goal id'); validateId(r.owner_id, 'stored owner id')
  if (r.state !== 'pending' && r.state !== 'settled') throw new Error('Invalid stored goal token state')
  if (r.measured !== 0 && r.measured !== 1) throw new Error('Invalid stored goal token measured flag')
  if (r.state === 'pending') { if (r.measured !== 0 || r.input_tokens !== null || r.cache_read_tokens !== null || r.cache_creation_tokens !== null || r.output_tokens !== null) throw new Error('Invalid pending goal token call'); return }
  const u = rowUsage(r)
  if (r.measured === 1 && u === undefined) throw new Error('Invalid measured goal token call')
  if (u) { validateToken(u.inputTokens, 'stored input tokens'); validateToken(u.cacheReadTokens, 'stored cache-read tokens'); validateToken(u.cacheCreationTokens, 'stored cache-creation tokens'); validateToken(u.outputTokens, 'stored output tokens'); effectiveInput(u) }
}
function validateUsage(usage: { readonly inputTokens: number; readonly outputTokens: number; readonly cacheReadTokens?: number; readonly cacheCreationTokens?: number }): StoredUsage {
  try {
    if (!isRecord(usage)) throw new Error('Invalid model call usage')
    const r: StoredUsage = { inputTokens: validateToken(usage.inputTokens, 'input tokens'), outputTokens: validateToken(usage.outputTokens, 'output tokens'), cacheReadTokens: validateToken(usage.cacheReadTokens ?? 0, 'cache-read tokens'), cacheCreationTokens: validateToken(usage.cacheCreationTokens ?? 0, 'cache-creation tokens') }
    effectiveInput(r); return r
  } catch (e) { throw new ReceiptAccountingError(errorMessage(e)) }
}
function validateToken(v: number | null | undefined, name: string): number { if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 0 || v > MAX_TOKEN) throw new Error(`Invalid ${name}`); return v }
function validateMaximum(max: number | undefined): void { if (max !== undefined) validateToken(max, 'maximum token budget'); if (max === 0) throw new Error('Invalid maximum token budget') }
function validateId(v: unknown, name: string): asserts v is string { if (typeof v !== 'string' || !v || v.length > MAX_ID_LENGTH || v.trim() !== v || /[\u0000-\u001f\u007f]/u.test(v)) throw new Error(`Invalid ${name}`) }
function safeAdd(a: number, b: number, msg: string): number { const s = a + b; if (!Number.isSafeInteger(s) || s < 0) throw new Error(msg); return s }
