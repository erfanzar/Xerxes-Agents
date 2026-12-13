// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFileSync, closeSync, fstatSync, mkdirSync, openSync, readSync, statSync } from 'node:fs'
import { dirname, join } from 'node:path'

import type { MatrixReport } from '../../playground/matrixReport.js'
import { isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'
import type { HardwareProfile } from '../local/hardware.js'
import type { CalibrationLookup, CalibrationRecord, StrategyStats } from '../routing/types.js'

const NAME_PATTERN = /^[\w.:+-]{1,80}$/
const MAX_READ_BYTES = 4 * 1024 * 1024
const GIB = 1024 ** 3
const MEMORY_BUCKETS_GIB = [8, 12, 16, 24, 32, 48, 64, 96, 128] as const
const DEFAULT_SIMPLICITY_ORDER = ['local-only', 'cloud-cheap', 'local-advisor', 'cloud-strong', 'hybrid-planned'] as const
const SIMPLER_WALL_SLACK = 1.2

export interface CalibrationStoreOptions { readonly path?: string; readonly now?: () => Date }
export interface MatrixImportOptions { readonly hardwareKey: string; readonly workloadOf?: (taskId: string, benchmark: string) => string }
export interface MatrixImportResult { readonly imported: number; readonly skipped: number }
export interface RecommendOptions { readonly minRuns?: number; readonly simplicityOrder?: readonly string[]; readonly tolerance?: { readonly acceptRate: number } }
export interface Recommendation { readonly strategy: string | undefined; readonly reason: string; readonly considered: StrategyStats[] }

function memoryBucket(bytes: number): string {
  const threshold = (bytes / GIB) * 1.05
  let bucket: number | undefined
  for (const c of MEMORY_BUCKETS_GIB) if (c <= threshold) bucket = c
  return bucket === undefined ? 'lt8g' : `${bucket}g`
}

export function hardwareKey(hw: HardwareProfile): string {
  const arch = hw.arch.toLowerCase().replace(/[^\w]/g, '') || 'unknown'
  if (hw.gpu.vendor === 'nvidia' && hw.gpu.vramBytes !== undefined && hw.gpu.vramBytes > 0) {
    return `${hw.platform}-${arch}-nvidia-${memoryBucket(hw.gpu.vramBytes)}-vram`
  }
  const kind = hw.gpu.vendor === 'apple' || hw.appleSilicon ? 'apple' : hw.gpu.vendor === 'nvidia' ? 'nvidia-novram' : 'cpu'
  return `${hw.platform}-${arch}-${kind}-${memoryBucket(hw.totalMemBytes)}`
}

function validName(field: string, value: unknown): string {
  if (typeof value !== 'string' || !NAME_PATTERN.test(value)) throw new ValidationError(field, 'must match [A-Za-z0-9_.:+-]{1,80}', value)
  return value
}

function validateRecord(input: Omit<CalibrationRecord, 'at'>): Omit<CalibrationRecord, 'at'> {
  const workload = validName('workload', input.workload)
  const key = validName('hardwareKey', input.hardwareKey)
  const strategy = validName('strategy', input.strategy)
  if (typeof input.accepted !== 'boolean') throw new ValidationError('accepted', 'must be a boolean', input.accepted)
  if (typeof input.wallMs !== 'number' || !Number.isFinite(input.wallMs) || input.wallMs < 0) throw new ValidationError('wallMs', 'must be a non-negative finite number', input.wallMs)
  if (input.costUsd !== undefined && (typeof input.costUsd !== 'number' || !Number.isFinite(input.costUsd) || input.costUsd < 0)) throw new ValidationError('costUsd', 'must be a non-negative finite number when reported', input.costUsd)
  if (input.retries !== undefined && (!Number.isInteger(input.retries) || input.retries < 0)) throw new ValidationError('retries', 'must be a non-negative integer', input.retries)
  return {
    workload, hardwareKey: key, strategy, accepted: input.accepted, wallMs: input.wallMs,
    ...(input.costUsd === undefined ? {} : { costUsd: input.costUsd }),
    ...(input.retries === undefined ? {} : { retries: input.retries }),
  }
}

function median(values: readonly number[]): number {
  const s = [...values].sort((a, b) => a - b)
  const mid = Math.floor(s.length / 2)
  const hi = s[mid] ?? 0
  return s.length % 2 === 1 ? hi : ((s[mid - 1] ?? hi) + hi) / 2
}

function parseLine(line: string): CalibrationRecord | undefined {
  let value: unknown
  try { value = JSON.parse(line) } catch { return undefined }
  if (!isRecord(value) || typeof value.at !== 'string') return undefined
  try {
    return {
      at: value.at,
      ...validateRecord({
        workload: value.workload as string, hardwareKey: value.hardwareKey as string, strategy: value.strategy as string,
        accepted: value.accepted as boolean, wallMs: value.wallMs as number,
        ...(value.costUsd === undefined ? {} : { costUsd: value.costUsd as number }),
        ...(value.retries === undefined ? {} : { retries: value.retries as number }),
      }),
    }
  } catch { return undefined }
}

export class CalibrationStore implements CalibrationLookup {
  readonly path: string
  private readonly now: () => Date
  private cache: { readonly sig: string; readonly records: readonly CalibrationRecord[] } | undefined

  constructor(options: CalibrationStoreOptions = {}) {
    this.path = options.path ?? join(xerxesHome(), 'calibration', 'outcomes.jsonl')
    this.now = options.now ?? (() => new Date())
  }

  record(input: Omit<CalibrationRecord, 'at'>): CalibrationRecord {
    const full: CalibrationRecord = { at: this.now().toISOString(), ...validateRecord(input) }
    this.append([full])
    return full
  }

  private append(records: readonly CalibrationRecord[]): void {
    if (!records.length) return
    this.cache = undefined
    mkdirSync(dirname(this.path), { recursive: true, mode: 0o700 })
    appendFileSync(this.path, records.map(r => `${JSON.stringify(r)}\n`).join(''), { mode: 0o600 })
  }

  readAll(): CalibrationRecord[] {
    let sig: string
    try { const s = statSync(this.path); sig = `${s.ino}:${s.size}:${s.mtimeMs}` } catch (err) {
      if (isMissingFileError(err)) { this.cache = undefined; return [] }
      throw err
    }
    if (this.cache?.sig === sig) return [...this.cache.records]
    let fd: number
    try { fd = openSync(this.path, 'r') } catch (err) {
      if (isMissingFileError(err)) return []
      throw err
    }
    try {
      const size = fstatSync(fd).size
      const start = Math.max(0, size - MAX_READ_BYTES)
      const buf = Buffer.alloc(size - start)
      let offset = 0
      while (offset < buf.length) {
        const read = readSync(fd, buf, offset, buf.length - offset, start + offset)
        if (read === 0) break
        offset += read
      }
      let text = buf.subarray(0, offset).toString('utf8')
      if (start > 0) { const nl = text.indexOf('\n'); text = nl === -1 ? '' : text.slice(nl + 1) }
      const records: CalibrationRecord[] = []
      for (const line of text.split('\n')) {
        if (!line) continue
        const parsed = parseLine(line)
        if (parsed) records.push(parsed)
      }
      this.cache = { sig, records }
      return [...records]
    } finally { closeSync(fd) }
  }

  stats(workload: string, hardwareKeyValue: string): readonly StrategyStats[] {
    const groups = new Map<string, CalibrationRecord[]>()
    for (const r of this.readAll()) {
      if (r.workload !== workload || r.hardwareKey !== hardwareKeyValue) continue
      const g = groups.get(r.strategy)
      if (g) g.push(r); else groups.set(r.strategy, [r])
    }
    return [...groups].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([strategy, recs]) => {
      let accepted = 0, costSum = 0, costCount = 0
      const walls: number[] = []
      for (const r of recs) {
        if (r.accepted) accepted += 1
        walls.push(r.wallMs)
        if (r.costUsd !== undefined) { costSum += r.costUsd; costCount += 1 }
      }
      return {
        strategy, runs: recs.length, accepted, acceptRate: accepted / recs.length, medianWallMs: median(walls),
        ...(costCount === 0 ? {} : { meanCostUsd: costSum / costCount }),
      }
    })
  }

  importMatrixReport(report: Pick<MatrixReport, 'records'>, options: MatrixImportOptions): MatrixImportResult {
    const at = this.now().toISOString()
    const records: CalibrationRecord[] = []
    let skipped = 0
    for (const run of report.records) {
      if (run.status === 'needs_review') { skipped += 1; continue }
      records.push({
        at,
        ...validateRecord({
          workload: options.workloadOf ? options.workloadOf(run.taskId, run.benchmark) : run.benchmark,
          hardwareKey: options.hardwareKey, strategy: run.configId, accepted: run.accepted, wallMs: run.wallMs,
          ...(run.costUsd === undefined ? {} : { costUsd: run.costUsd }),
        }),
      })
    }
    this.append(records)
    return { imported: records.length, skipped }
  }
}

const pct = (v: number): string => `${(v * 100).toFixed(0)}%`
const cheaperOrFaster = (c: StrategyStats, cur: StrategyStats): boolean =>
  c.meanCostUsd !== undefined && cur.meanCostUsd !== undefined && c.meanCostUsd !== cur.meanCostUsd
    ? c.meanCostUsd < cur.meanCostUsd
    : c.medianWallMs < cur.medianWallMs

export function recommend(stats: readonly StrategyStats[], opts: RecommendOptions = {}): Recommendation {
  const minRuns = opts.minRuns ?? 3
  const order = opts.simplicityOrder ?? DEFAULT_SIMPLICITY_ORDER
  const tol = opts.tolerance?.acceptRate ?? 0.02
  const rank = (s: string) => { const idx = order.indexOf(s); return idx === -1 ? Number.MAX_SAFE_INTEGER : idx }
  const considered = stats.filter(e => e.runs >= minRuns)
  if (!considered.length) {
    const most = stats.reduce((m, e) => Math.max(m, e.runs), 0)
    return { strategy: undefined, reason: `not enough data: no strategy has ${minRuns} runs yet (most has ${most})`, considered: [] }
  }
  const bestRate = Math.max(...considered.map(e => e.acceptRate))
  const tied = considered.filter(e => bestRate - e.acceptRate <= tol + 1e-12).sort((a, b) => rank(a.strategy) - rank(b.strategy))
  let winner = tied[0]!
  for (let i = 1; i < tied.length; i += 1) if (cheaperOrFaster(tied[i]!, winner)) winner = tied[i]!
  const simpler = tied.find(e => rank(e.strategy) < rank(winner.strategy) && e.medianWallMs <= winner.medianWallMs * SIMPLER_WALL_SLACK)
  if (simpler) {
    return {
      strategy: simpler.strategy, considered,
      reason: `${simpler.strategy} kept over ${winner.strategy}: coordination adds no benefit (accept ${pct(simpler.acceptRate)} vs ${pct(winner.acceptRate)}, within ${pct(tol)}; not more than 20% slower)`,
    }
  }
  return {
    strategy: winner.strategy, considered,
    reason: tied.length === 1
      ? `${winner.strategy} has the best accept rate (${pct(winner.acceptRate)} over ${winner.runs} runs)`
      : `${winner.strategy} ties on quality (within ${pct(tol)} of ${pct(bestRate)}) and is cheaper or faster`,
  }
}

export function renderCalibration(stats: readonly StrategyStats[], recommendation: Recommendation): string {
  if (!stats.length) return 'No calibration data yet for this workload and hardware.'
  const rows = stats.map(e => [e.strategy, String(e.runs), `${e.accepted}/${e.runs} (${pct(e.acceptRate)})`, `${Math.round(e.medianWallMs)} ms`, e.meanCostUsd === undefined ? 'n/a' : `$${e.meanCostUsd.toFixed(4)}`])
  const header = ['strategy', 'runs', 'accepted', 'median wall', 'mean cost']
  const widths = header.map((t, col) => Math.max(t.length, ...rows.map(r => r[col]!.length)))
  const fmt = (cells: readonly string[]) => cells.map((c, col) => c.padEnd(widths[col]!)).join('  ').trimEnd()
  return [fmt(header), ...rows.map(fmt), '', `Recommendation: ${recommendation.strategy ?? 'none'}. ${recommendation.reason}`].join('\n')
}
