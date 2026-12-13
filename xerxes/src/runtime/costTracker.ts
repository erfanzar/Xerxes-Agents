// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { QuerySource } from '../llms/client.js'
import { calcCost, type CostSource } from '../llms/providerRegistry.js'

export const UNSCOPED_COST_SCOPE = '(unscoped)'
const MAIN_COST_SOURCE: QuerySource = 'main'

export type CostCalculator = (model: string, inputTokens: number, outputTokens: number, source?: CostSource) => number | undefined

export interface CostEventOptions {
  readonly agentId?: string; readonly cacheCreationTokens?: number; readonly cacheReadTokens?: number
  readonly costUsd: number; readonly inputTokens: number; readonly label?: string; readonly model: string
  readonly outputTokens: number; readonly sessionId?: string; readonly source?: QuerySource; readonly timestamp?: string
}
export interface CostEventRecord {
  readonly agent_id: string | null; readonly cache_creation_tokens: number; readonly cache_read_tokens: number
  readonly cost_usd: number; readonly in_tokens: number; readonly label: string; readonly model: string
  readonly out_tokens: number; readonly session_id: string | null; readonly source: string | null; readonly timestamp: string
}
export interface LegacyCostEventRecord {
  readonly cost_usd: number; readonly in_tokens: number; readonly label: string
  readonly model: string; readonly out_tokens: number; readonly timestamp: string
}
export interface RecordTurnOptions {
  readonly agentId?: string; readonly cacheCreationTokens?: number; readonly cacheReadTokens?: number
  readonly serviceTier?: string; readonly sessionId?: string; readonly source?: QuerySource; readonly timestamp?: string
}
export interface RecordRawOptions { readonly agentId?: string; readonly sessionId?: string; readonly source?: QuerySource; readonly timestamp?: string }
export interface CostTrackerOptions {
  readonly agentId?: string; readonly costCalculator?: CostCalculator; readonly now?: () => Date
  readonly sessionId?: string; readonly source?: QuerySource
}
export interface CostSourceBreakdownOptions { readonly agentId?: string; readonly sessionId?: string }
export interface CostSourceBreakdown {
  readonly bySource: Readonly<Record<string, CostAggregate>>; readonly housekeeping: CostAggregate
  readonly housekeepingCostShare: number; readonly main: CostAggregate; readonly total: CostAggregate; readonly untagged: CostAggregate
}
export interface CostAggregate {
  readonly cacheCreationTokens: number; readonly cacheHitRate: number; readonly cacheReadTokens: number
  readonly costUsd: number; readonly inputTokens: number; readonly outputTokens: number; readonly tokens: number; readonly turns: number
}

export class CostEvent {
  readonly agentId: string | undefined; readonly cacheCreationTokens: number; readonly cacheReadTokens: number
  readonly costUsd: number; readonly inputTokens: number; readonly label: string; readonly model: string
  readonly outputTokens: number; readonly sessionId: string | undefined; readonly source: QuerySource | undefined; readonly timestamp: string

  constructor(options: CostEventOptions) {
    this.model = strVal(options.model, 'model')
    this.inputTokens = tokenCount(options.inputTokens, 'inputTokens')
    this.outputTokens = tokenCount(options.outputTokens, 'outputTokens')
    this.costUsd = finiteNum(options.costUsd, 'costUsd')
    this.label = strVal(options.label ?? '', 'label')
    this.timestamp = timestampVal(options.timestamp ?? new Date().toISOString())
    this.cacheReadTokens = tokenCount(options.cacheReadTokens ?? 0, 'cacheReadTokens')
    this.cacheCreationTokens = tokenCount(options.cacheCreationTokens ?? 0, 'cacheCreationTokens')
    this.sessionId = scopeVal(options.sessionId, 'sessionId')
    this.agentId = scopeVal(options.agentId, 'agentId')
    this.source = sourceVal(options.source)
    Object.freeze(this)
  }

  toRecord(): CostEventRecord {
    return {
      model: this.model, in_tokens: this.inputTokens, out_tokens: this.outputTokens, cost_usd: this.costUsd,
      label: this.label, timestamp: this.timestamp, cache_read_tokens: this.cacheReadTokens,
      cache_creation_tokens: this.cacheCreationTokens, session_id: this.sessionId ?? null,
      agent_id: this.agentId ?? null, source: this.source ?? null,
    }
  }

  toLegacyRecord(): LegacyCostEventRecord {
    return { model: this.model, in_tokens: this.inputTokens, out_tokens: this.outputTokens, cost_usd: this.costUsd, label: this.label, timestamp: this.timestamp }
  }
}

export class CostTracker {
  private readonly calculator: CostCalculator
  private readonly clock: () => Date
  private readonly defaultAgentId: string | undefined
  private readonly defaultSessionId: string | undefined
  private readonly defaultSource: QuerySource | undefined
  private readonly ledger: CostEvent[] = []
  private cachedTotals: CostAggregate | undefined

  constructor(options: CostTrackerOptions = {}) {
    this.calculator = options.costCalculator ?? calcCost
    this.clock = options.now ?? (() => new Date())
    this.defaultSessionId = scopeVal(options.sessionId, 'sessionId')
    this.defaultAgentId = scopeVal(options.agentId, 'agentId')
    this.defaultSource = sourceVal(options.source)
  }

  private totals(): CostAggregate { return (this.cachedTotals ??= aggregate(this.ledger)) }
  get events(): readonly CostEvent[] { return [...this.ledger] }
  get eventCount(): number { return this.ledger.length }
  get totalCostUsd(): number { return this.totals().costUsd }
  get totalCost(): number { return this.totals().costUsd }
  get totalInputTokens(): number { return this.totals().inputTokens }
  get totalOutputTokens(): number { return this.totals().outputTokens }
  get totalTokens(): number { return this.totals().tokens }
  get totalCacheReadTokens(): number { return this.totals().cacheReadTokens }
  get totalCacheCreationTokens(): number { return this.totals().cacheCreationTokens }

  recordTurn(model: string, inputTokens: number, outputTokens: number, label = '', options: RecordTurnOptions = {}): CostEvent {
    const m = strVal(model, 'model')
    const inTok = tokenCount(inputTokens, 'inputTokens')
    const outTok = tokenCount(outputTokens, 'outputTokens')
    const cacheReadTokens = tokenCount(options.cacheReadTokens ?? 0, 'cacheReadTokens')
    const cacheCreationTokens = tokenCount(options.cacheCreationTokens ?? 0, 'cacheCreationTokens')
    const priced = this.calculator(m, inTok, outTok, { cacheReadTokens, cacheWriteTokens: cacheCreationTokens })
    return this.append(new CostEvent({
      model: m, inputTokens: inTok, outputTokens: outTok, costUsd: priced === undefined ? 0 : finiteNum(priced, 'calculated cost'),
      label: strVal(label, 'label'), timestamp: options.timestamp ?? this.nowTimestamp(), cacheReadTokens, cacheCreationTokens,
      ...this.scopeOptions(options),
    }))
  }

  recordRaw(label: string, costUsd: number, model = '', options: RecordRawOptions = {}): CostEvent {
    return this.append(new CostEvent({
      model: strVal(model, 'model'), inputTokens: 0, outputTokens: 0, costUsd: finiteNum(costUsd, 'costUsd'),
      label: strVal(label, 'label'), timestamp: options.timestamp ?? this.nowTimestamp(), ...this.scopeOptions(options),
    }))
  }

  record(event: CostEvent): CostEvent {
    if (!(event instanceof CostEvent)) throw new TypeError('event must be a CostEvent')
    return this.append(event)
  }

  cacheHitRate(): number { return this.totals().cacheHitRate }
  byModel(): Readonly<Record<string, CostAggregate>> { return groupBy(this.ledger, e => e.model) }
  bySession(): Readonly<Record<string, CostAggregate>> { return groupBy(this.ledger, e => e.sessionId ?? UNSCOPED_COST_SCOPE) }
  byAgent(): Readonly<Record<string, CostAggregate>> { return groupBy(this.ledger, e => e.agentId ?? UNSCOPED_COST_SCOPE) }
  bySource(): Readonly<Record<string, CostAggregate>> { return groupBy(this.ledger, e => e.source ?? UNSCOPED_COST_SCOPE) }
  forSource(source: QuerySource): CostAggregate { return aggregate(this.ledger.filter(e => e.source === source)) }
  forSession(sessionId: string): CostAggregate { const id = scopeVal(sessionId, 'sessionId'); return aggregate(this.ledger.filter(e => e.sessionId === id)) }
  forAgent(agentId: string): CostAggregate { const id = scopeVal(agentId, 'agentId'); return aggregate(this.ledger.filter(e => e.agentId === id)) }

  sourceBreakdown(options: CostSourceBreakdownOptions = {}): CostSourceBreakdown {
    const sessionId = scopeVal(options.sessionId, 'sessionId')
    const agentId = scopeVal(options.agentId, 'agentId')
    const totalAcc = newAcc(), mainAcc = newAcc(), hkAcc = newAcc(), untaggedAcc = newAcc()
    const byKey = new Map<string, Acc>()
    for (const e of this.ledger) {
      if ((sessionId !== undefined && e.sessionId !== sessionId) || (agentId !== undefined && e.agentId !== agentId)) continue
      addAcc(totalAcc, e)
      addAcc(e.source === undefined ? untaggedAcc : e.source === MAIN_COST_SOURCE ? mainAcc : hkAcc, e)
      const k = e.source ?? UNSCOPED_COST_SCOPE
      let bucket = byKey.get(k)
      if (!bucket) { bucket = newAcc(); byKey.set(k, bucket) }
      addAcc(bucket, e)
    }
    const bySource: Record<string, CostAggregate> = {}
    for (const [k, acc] of byKey) bySource[k] = finishAcc(acc)
    const total = finishAcc(totalAcc), housekeeping = finishAcc(hkAcc)
    return Object.freeze({
      total, main: finishAcc(mainAcc), housekeeping, untagged: finishAcc(untaggedAcc),
      bySource: Object.freeze(bySource), housekeepingCostShare: total.costUsd > 0 ? housekeeping.costUsd / total.costUsd : 0,
    })
  }

  clear(): void { this.ledger.length = 0; this.cachedTotals = undefined }

  summary(): string {
    const totals = this.totals()
    const fmt = (n: number) => n.toLocaleString('en-US')
    const fmtSection = (heading: string, map: Readonly<Record<string, CostAggregate>>) => [
      heading,
      ...Object.entries(map).sort(([a], [b]) => a.localeCompare(b)).map(([k, s]) => `- **${k}**: $${s.costUsd.toFixed(4)} (${s.turns} turns, ${fmt(s.tokens)} tokens)`),
    ]
    const lines = [
      '# Cost Summary', '', `Total cost: $${totals.costUsd.toFixed(4)}`,
      `Total tokens: ${fmt(totals.tokens)} (in: ${fmt(totals.inputTokens)}, out: ${fmt(totals.outputTokens)})`,
      `Events: ${totals.turns}`, '',
    ]
    const models = this.byModel()
    if (Object.keys(models).length) lines.push(...fmtSection('## By Model', models))
    const breakdown = this.sourceBreakdown()
    if (breakdown.housekeeping.turns || breakdown.main.turns) {
      lines.push('', ...fmtSection('## By Source', breakdown.bySource), `Housekeeping share: ${(breakdown.housekeepingCostShare * 100).toFixed(1)}%`)
    }
    return lines.join('\n')
  }

  asRecords(): readonly CostEventRecord[] { return this.ledger.map(e => e.toRecord()) }
  asDicts(): readonly LegacyCostEventRecord[] { return this.ledger.map(e => e.toLegacyRecord()) }

  private append(event: CostEvent): CostEvent { this.ledger.push(event); this.cachedTotals = undefined; return event }

  private nowTimestamp(): string {
    const now = this.clock()
    if (!(now instanceof Date) || Number.isNaN(now.valueOf())) throw new RangeError('now must return a valid Date')
    return now.toISOString()
  }

  private scopeOptions(options: RecordTurnOptions | RecordRawOptions): { readonly agentId?: string; readonly sessionId?: string; readonly source?: QuerySource } {
    const sessionId = scopeVal(options.sessionId, 'sessionId') ?? this.defaultSessionId
    const agentId = scopeVal(options.agentId, 'agentId') ?? this.defaultAgentId
    const source = sourceVal(options.source) ?? this.defaultSource
    return { ...(sessionId !== undefined ? { sessionId } : {}), ...(agentId !== undefined ? { agentId } : {}), ...(source !== undefined ? { source } : {}) }
  }
}

interface Acc { turns: number; inTok: number; outTok: number; read: number; create: number; usd: number }
const newAcc = (): Acc => ({ turns: 0, inTok: 0, outTok: 0, read: 0, create: 0, usd: 0 })
function addAcc(a: Acc, e: CostEvent): void { a.turns += 1; a.inTok += e.inputTokens; a.outTok += e.outputTokens; a.read += e.cacheReadTokens; a.create += e.cacheCreationTokens; a.usd += e.costUsd }
function finishAcc(a: Acc): CostAggregate {
  const served = a.inTok + a.read + a.create
  return Object.freeze({
    turns: a.turns, inputTokens: a.inTok, outputTokens: a.outTok, tokens: a.inTok + a.outTok,
    cacheReadTokens: a.read, cacheCreationTokens: a.create, cacheHitRate: served > 0 ? a.read / served : 0, costUsd: a.usd,
  })
}
function aggregate(events: readonly CostEvent[]): CostAggregate { const a = newAcc(); for (const e of events) addAcc(a, e); return finishAcc(a) }
function groupBy(events: readonly CostEvent[], keyFor: (e: CostEvent) => string): Readonly<Record<string, CostAggregate>> {
  const groups = new Map<string, Acc>()
  for (const e of events) {
    const k = keyFor(e)
    let a = groups.get(k)
    if (!a) { a = newAcc(); groups.set(k, a) }
    addAcc(a, e)
  }
  const out: Record<string, CostAggregate> = {}
  for (const [k, a] of groups) out[k] = finishAcc(a)
  return Object.freeze(out)
}

const finiteNum = (v: unknown, name: string): number => { if (typeof v !== 'number' || !Number.isFinite(v)) throw new RangeError(`${name} must be a finite number`); return v }
const tokenCount = (v: unknown, name: string): number => { if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 0) throw new RangeError(`${name} must be a non-negative safe integer`); return v }
const strVal = (v: unknown, name: string): string => { if (typeof v !== 'string') throw new TypeError(`${name} must be a string`); return v }
const scopeVal = (v: unknown, name: string): string | undefined => {
  if (v === undefined) return undefined
  if (typeof v !== 'string' || !v.trim()) throw new TypeError(`${name} must be a non-empty string`)
  return v
}
const sourceVal = (v: QuerySource | undefined): QuerySource | undefined => {
  if (v === undefined) return undefined
  if (typeof v !== 'string' || !v.trim()) throw new TypeError('source must be a non-empty string')
  return v
}
const timestampVal = (v: unknown): string => { if (typeof v !== 'string' || Number.isNaN(new Date(v).valueOf())) throw new RangeError('timestamp must be a valid ISO timestamp'); return v }
