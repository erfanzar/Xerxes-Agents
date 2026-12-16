// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'
import { isRecord } from '../../protocol.js'
import type { SupervisorModelPort } from '../runner.js'
import { sha256Hex, StmtCache } from './storeUtils.js'

export type ControlMetric = 'actions' | 'wakes' | 'modelCalls' | 'tokens' | 'usd'
export type ControlKind = 'command' | 'edit' | 'risk' | 'wake' | 'model'
export type ControlLimits = Readonly<Partial<Record<ControlMetric, number>>>
export interface ControlCharge { readonly tokens?: number; readonly usd?: number }
export interface ControlState { readonly revision: number; readonly paused: boolean; readonly killed: boolean; readonly limits: ControlLimits }
export interface ControlUsage { readonly actions: number; readonly wakes: number; readonly modelCalls: number; readonly tokens: number | null; readonly usd: number | null }
export interface ControlAudit { readonly kind: 'configure' | 'reserve'; readonly hash: string; readonly ownerId?: string }
export interface ControlOptions { readonly db: Database; readonly clock?: () => number; readonly isOwner: (id: string) => boolean; readonly audit: (event: ControlAudit) => Promise<void> }
interface StateRow { revision: number; paused: number; killed: number; limits: string }
interface ChargeRow { id: string; day: string; kind: ControlKind; tokens: number | null; usd: number | null; settled: number }

const METRICS: readonly ControlMetric[] = ['actions', 'wakes', 'modelCalls', 'tokens', 'usd']
const KINDS: readonly string[] = ['command', 'edit', 'risk', 'wake', 'model']
const CONFIG_KEYS = new Set(['revision', 'paused', 'killed', 'limits'])
const digest = (input: unknown): string => sha256Hex(JSON.stringify(input))
const amount = (v: unknown, name: string): number => {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || (name !== 'usd' && !Number.isSafeInteger(v))) throw new Error(`Invalid ${name} budget`)
  return v
}
function parseLimits(input: unknown): ControlLimits {
  if (!isRecord(input)) throw new Error('Invalid daily limits')
  const out: Partial<Record<ControlMetric, number>> = {}
  for (const [k, v] of Object.entries(input)) { if (!(METRICS as readonly string[]).includes(k)) throw new Error('Unknown daily limit'); out[k as ControlMetric] = amount(v, k) }
  return out
}
function parseQuote(input: unknown): ControlCharge {
  if (!isRecord(input) || Object.keys(input).some(k => k !== 'tokens' && k !== 'usd')) throw new Error('Invalid usage quote')
  return { ...(input.tokens === undefined ? {} : { tokens: amount(input.tokens, 'tokens') }), ...(input.usd === undefined ? {} : { usd: amount(input.usd, 'usd') }) }
}

/** Durable admission ledger. Pending reservations are conservative charges, not measured billing. */
export class SuperagentControl {
  private readonly s: StmtCache
  private readonly clock: () => number
  private controller = new AbortController()
  private disposed = false

  constructor(private readonly options: ControlOptions) {
    this.clock = options.clock ?? Date.now
    this.s = new StmtCache(options.db)
    options.db.exec(`CREATE TABLE IF NOT EXISTS hub_superagent_control (singleton INTEGER PRIMARY KEY CHECK(singleton=1), revision INTEGER NOT NULL, paused INTEGER NOT NULL, killed INTEGER NOT NULL, limits TEXT NOT NULL);
      INSERT OR IGNORE INTO hub_superagent_control VALUES(1,0,0,0,'{}');
      CREATE TABLE IF NOT EXISTS hub_superagent_charges (id TEXT PRIMARY KEY, day TEXT NOT NULL, kind TEXT NOT NULL, tokens REAL, usd REAL, settled INTEGER NOT NULL DEFAULT 0);
      CREATE INDEX IF NOT EXISTS hub_superagent_charges_day ON hub_superagent_charges(day);`)
    if (this.status().killed) this.controller.abort(new Error('Superagent is killed'))
  }

  get signal(): AbortSignal {
    if (!this.disposed && this.status().killed && !this.controller.signal.aborted) this.controller.abort(new Error('Superagent is killed'))
    return this.controller.signal
  }
  dispose(): void { this.disposed = true; this.s.clear(); this.controller.abort(new Error('Superagent control disposed')) }

  model(port: SupervisorModelPort): SupervisorModelPort {
    return {
      get id() { return port.id }, get reportsCost() { return port.reportsCost }, get captures() { return port.captures },
      ...(port.createMediaTurn ? { createMediaTurn: port.createMediaTurn } : {}),
      ...(port.quote ? { quote: req => port.quote!(req) } : {}),
      complete: async req => {
        const signal = req.signal ? AbortSignal.any([req.signal, this.signal]) : this.signal
        signal.throwIfAborted()
        const resv = await this.reserve('model', `model-${randomUUID()}`, port.quote?.(req))
        signal.throwIfAborted(); this.assertActive()
        const response = await port.complete({ ...req, signal })
        if (!this.disposed) {
          const u = response.usage
          this.settle(resv.id, u ? { tokens: u.inputTokens + u.outputTokens, ...(u.costUsd === undefined ? {} : { usd: u.costUsd }) } : {})
        }
        signal.throwIfAborted(); this.assertActive()
        return response
      },
    }
  }

  status(): ControlState {
    if (this.disposed) throw new Error('Superagent control disposed')
    const row = this.s.q<StateRow, []>('SELECT revision,paused,killed,limits FROM hub_superagent_control WHERE singleton=1').get()
    if (!row) throw new Error('Control state unavailable')
    return { revision: row.revision, paused: row.paused !== 0, killed: row.killed !== 0, limits: parseLimits(JSON.parse(row.limits)) }
  }

  usage(day = new Date(this.clock()).toISOString().slice(0, 10)): ControlUsage {
    const row = this.s.q<ControlUsage, [string]>(`SELECT COALESCE(SUM(CASE WHEN kind NOT IN ('wake','model') THEN 1 ELSE 0 END),0) AS actions,
      COALESCE(SUM(CASE WHEN kind='wake' THEN 1 ELSE 0 END),0) AS wakes, COALESCE(SUM(CASE WHEN kind='model' THEN 1 ELSE 0 END),0) AS modelCalls,
      CASE WHEN COUNT(*)=COUNT(tokens) THEN COALESCE(SUM(tokens),0) ELSE NULL END AS tokens,
      CASE WHEN COUNT(*)=COUNT(usd) THEN COALESCE(SUM(usd),0) ELSE NULL END AS usd FROM hub_superagent_charges WHERE day=?`).get(day)
    if (!row) throw new Error('Usage ledger unavailable')
    return row
  }

  async configure(ownerId: string, input: unknown): Promise<ControlState> {
    if (!this.options.isOwner(ownerId)) throw new Error('Only the current Hub owner can change control settings')
    if (!isRecord(input) || Object.keys(input).some(k => !CONFIG_KEYS.has(k)) || typeof input.revision !== 'number' || !Number.isSafeInteger(input.revision) || input.revision < 0) throw new Error('Invalid control settings')
    if ((input.paused !== undefined && typeof input.paused !== 'boolean') || (input.killed !== undefined && typeof input.killed !== 'boolean')) throw new Error('Invalid control flag')
    const { revision, paused, killed } = input, changedLimits = input.limits === undefined ? undefined : parseLimits(input.limits)
    await this.options.audit({ kind: 'configure', ownerId, hash: digest({ ownerId, revision, paused, killed, limits: changedLimits }) })
    if (!this.options.isOwner(ownerId)) throw new Error('Hub ownership changed')
    const state = this.s.tx(() => {
      const cur = this.status()
      if (cur.revision !== revision) throw new Error('Stale control revision')
      const next: ControlState = { revision: revision + 1, paused: killed === true ? true : typeof paused === 'boolean' ? paused : cur.paused, killed: typeof killed === 'boolean' ? killed : cur.killed, limits: changedLimits ?? cur.limits }
      this.s.q('UPDATE hub_superagent_control SET revision=?,paused=?,killed=?,limits=? WHERE singleton=1 AND revision=?').run(next.revision, next.paused ? 1 : 0, next.killed ? 1 : 0, JSON.stringify(next.limits), revision)
      return next
    })
    if (state.killed) this.controller.abort(new Error('Superagent killed by owner'))
    else if (this.controller.signal.aborted) this.controller = new AbortController()
    return state
  }

  assertActive(): void { const s = this.status(); if (s.paused || s.killed) throw new Error('Superagent admission is paused or killed') }

  async reserve(kind: ControlKind, id: string, bound: ControlCharge = {}): Promise<{ readonly id: string; readonly day: string }> {
    if (!KINDS.includes(kind) || typeof id !== 'string' || !id || id.length > 200) throw new Error('Invalid reservation')
    const checked = parseQuote(bound)
    this.assertActive()
    await this.options.audit({ kind: 'reserve', hash: digest({ kind, id, bound: checked }) })
    return this.s.tx(() => {
      this.assertActive()
      const state = this.status(), day = new Date(this.clock()).toISOString().slice(0, 10), used = this.usage(day)
      if (this.s.q<{ id: string }, [string]>('SELECT id FROM hub_superagent_charges WHERE id=?').get(id)) throw new Error('Reservation already exists; never replay uncertain work')
      const tokens = kind === 'model' ? checked.tokens ?? null : checked.tokens ?? 0
      const usd = kind === 'model' || kind === 'risk' ? checked.usd ?? null : checked.usd ?? 0
      const req: ControlUsage = { actions: kind === 'wake' || kind === 'model' ? 0 : 1, wakes: kind === 'wake' ? 1 : 0, modelCalls: kind === 'model' ? 1 : 0, tokens, usd }
      for (const key of METRICS) {
        const cap = state.limits[key], prior = used[key], next = req[key]
        if (cap !== undefined && (prior === null || next === null || prior + next > cap)) throw new Error(`Daily ${key} budget exhausted or unknown`)
      }
      this.s.q('INSERT INTO hub_superagent_charges(id,day,kind,tokens,usd) VALUES(?,?,?,?,?)').run(id, day, kind, tokens, usd)
      return { id, day }
    })
  }

  settle(id: string, actual: ControlCharge): void {
    const checked = parseQuote(actual)
    const overrun = this.s.tx(() => {
      const row = this.s.q<ChargeRow, [string]>('SELECT * FROM hub_superagent_charges WHERE id=?').get(id)
      if (!row || row.settled !== 0) throw new Error('Missing or already settled reservation')
      const tokens = checked.tokens ?? row.tokens, usd = checked.usd ?? row.usd
      const over = (row.tokens !== null && tokens !== null && tokens > row.tokens) || (row.usd !== null && usd !== null && usd > row.usd)
      this.s.q('UPDATE hub_superagent_charges SET tokens=?,usd=?,settled=1 WHERE id=? AND settled=0').run(tokens, usd, id)
      if (over) this.s.q('UPDATE hub_superagent_control SET paused=1,revision=revision+1 WHERE singleton=1').run()
      return over
    })
    if (overrun) throw new Error('Usage exceeded reserved upper bound; admission paused')
  }
}
