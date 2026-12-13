// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFileSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'

import type { DataBoundaryMode, DataTrust, Sensitivity } from '../routing/types.js'
import { DataBoundaryError } from '../security/boundaryTypes.js'

const CLIP = 500
const MAX_ID = 200

export type SharedStateErrorCode =
  | 'INVALID_ARGUMENT' | 'INVALID_STATE' | 'UNKNOWN_WORKER' | 'UNKNOWN_ARTIFACT' | 'UNKNOWN_STEP'
  | 'VALUE_UNAVAILABLE' | 'JOURNAL_EXISTS' | 'JOURNAL_NOT_FOUND' | 'JOURNAL_CORRUPT'

export class SharedStateError extends Error {
  readonly code: SharedStateErrorCode
  readonly line?: number
  constructor(code: SharedStateErrorCode, message: string, line?: number) {
    super(message)
    this.name = 'SharedStateError'
    this.code = code
    if (line !== undefined) this.line = line
  }
}

export interface SharedStateOptions { readonly runId: string; readonly boundaryMode: DataBoundaryMode; readonly journalPath?: string; readonly persistValues?: boolean; readonly now?: () => Date }
export interface WorkerInput { readonly id: string; readonly trust: DataTrust; readonly role?: string }
export interface ArtifactCheck { readonly passed: boolean; readonly detail?: string }
export interface ArtifactInput { readonly ref: string; readonly value: string; readonly sensitivity: Sensitivity; readonly producedBy: string; readonly check?: ArtifactCheck }
export interface ArtifactVersionInfo { readonly ref: string; readonly version: number; readonly sensitivity: Sensitivity; readonly forced?: 'sticky' | 'taint'; readonly sha256: string; readonly bytes: number }
export interface StepOutcome { readonly outputs: readonly string[]; readonly accepted: boolean }
export interface ExternalActionInput { readonly key: string; readonly description: string }
export type StepStatus = 'running' | 'completed' | 'failed'
export interface StepSummary { readonly id: string; readonly workerId: string; readonly status: StepStatus; readonly attempts: number; readonly outputs: readonly string[]; readonly accepted?: boolean; readonly failure?: string; readonly externalKeys: readonly string[] }
export interface RecoveryPlan {
  readonly skip: readonly string[]
  readonly rerun: readonly string[]
  readonly blockedExternal: readonly { readonly stepId: string; readonly keys: readonly string[] }[]
  readonly pending: readonly string[]
  readonly reasons: Readonly<Record<string, string>>
}
export interface SharedStateSnapshot {
  readonly runId: string
  readonly boundaryMode: DataBoundaryMode
  readonly workers: readonly { readonly id: string; readonly trust: DataTrust; readonly role?: string; readonly tainted: boolean }[]
  readonly artifacts: readonly {
    readonly ref: string; readonly latestVersion: number; readonly versions: number; readonly sensitivity: Sensitivity
    readonly bytes: number; readonly sha256: string; readonly producedBy: string; readonly createdAt: string
    readonly check?: ArtifactCheck; readonly valueAvailable: boolean
  }[]
  readonly steps: readonly StepSummary[]
  readonly reads: { readonly total: number; readonly denied: number }
}
export interface RestoreReport { readonly events: number; readonly truncatedTail: boolean; readonly droppedBytes: number }

type JournalEvent =
  | { readonly t: 'run'; readonly at: string; readonly runId: string; readonly boundaryMode: DataBoundaryMode }
  | { readonly t: 'worker'; readonly at: string; readonly id: string; readonly trust: DataTrust; readonly role?: string }
  | { readonly t: 'artifact'; readonly at: string; readonly ref: string; readonly version: number; readonly sensitivity: Sensitivity; readonly forced?: 'sticky' | 'taint'; readonly producedBy: string; readonly sha256: string; readonly bytes: number; readonly check?: ArtifactCheck; readonly value?: string }
  | { readonly t: 'read'; readonly at: string; readonly worker: string; readonly ref: string; readonly version: number; readonly sensitivity: Sensitivity; readonly denied: boolean }
  | { readonly t: 'step_started'; readonly at: string; readonly step: string; readonly worker: string }
  | { readonly t: 'step_completed'; readonly at: string; readonly step: string; readonly outputs: readonly string[]; readonly accepted: boolean }
  | { readonly t: 'step_failed'; readonly at: string; readonly step: string; readonly reason: string }
  | { readonly t: 'external'; readonly at: string; readonly step: string; readonly key: string; readonly description: string }

interface WorkerState { readonly id: string; readonly trust: DataTrust; readonly role: string | undefined; tainted: boolean }
interface VersionMeta { readonly version: number; readonly sensitivity: Sensitivity; readonly producedBy: string; readonly sha256: string; readonly bytes: number; readonly createdAt: string; readonly check: ArtifactCheck | undefined }
interface ArtifactState { readonly ref: string; sensitivity: Sensitivity; readonly versions: VersionMeta[]; value: string | undefined }
interface StepState { readonly id: string; workerId: string; status: StepStatus; attempts: number; outputs: string[]; accepted: boolean | undefined; failure: string | undefined; readonly externals: { readonly key: string; readonly description: string }[] }

const asRec = (v: unknown): Record<string, unknown> => {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new Error('journal line is not an object')
  return Object.fromEntries(Object.entries(v))
}
const reqStr = (r: Record<string, unknown>, k: string): string => { if (typeof r[k] !== 'string') throw new Error(`field "${k}" must be a string`); return r[k] }
const optStr = (r: Record<string, unknown>, k: string): string | undefined => { if (r[k] === undefined) return undefined; return reqStr(r, k) }
const reqNum = (r: Record<string, unknown>, k: string): number => { const v = r[k]; if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error(`field "${k}" must be a number`); return v }
const reqBool = (r: Record<string, unknown>, k: string): boolean => { if (typeof r[k] !== 'boolean') throw new Error(`field "${k}" must be a boolean`); return r[k] }
const reqEnum = <T extends string>(r: Record<string, unknown>, k: string, allowed: readonly T[], msg: string): T => {
  const v = reqStr(r, k)
  if (!(allowed as readonly string[]).includes(v)) throw new Error(msg)
  return v as T
}

function parseEvent(raw: unknown): JournalEvent {
  const r = asRec(raw), at = reqStr(r, 'at')
  switch (r.t) {
    case 'run': return { t: 'run', at, runId: reqStr(r, 'runId'), boundaryMode: reqEnum(r, 'boundaryMode', ['off', 'private', 'hybrid', 'cloud'], 'field "boundaryMode" is not a boundary mode') }
    case 'worker': { const role = optStr(r, 'role'); return { t: 'worker', at, id: reqStr(r, 'id'), trust: reqEnum(r, 'trust', ['local', 'cloud'], 'field "trust" must be local|cloud'), ...(role !== undefined ? { role } : {}) } }
    case 'artifact': {
      const forced = optStr(r, 'forced')
      if (forced !== undefined && forced !== 'sticky' && forced !== 'taint') throw new Error('field "forced" is invalid')
      const checkRaw = r.check === undefined ? undefined : asRec(r.check)
      const detail = checkRaw ? optStr(checkRaw, 'detail') : undefined
      const check = checkRaw ? { passed: reqBool(checkRaw, 'passed'), ...(detail !== undefined ? { detail } : {}) } : undefined
      const value = optStr(r, 'value')
      return {
        t: 'artifact', at, ref: reqStr(r, 'ref'), version: reqNum(r, 'version'),
        sensitivity: reqEnum(r, 'sensitivity', ['private', 'shareable'], 'field "sensitivity" must be private|shareable'),
        producedBy: reqStr(r, 'producedBy'), sha256: reqStr(r, 'sha256'), bytes: reqNum(r, 'bytes'),
        ...(forced !== undefined ? { forced } : {}), ...(check !== undefined ? { check } : {}), ...(value !== undefined ? { value } : {}),
      }
    }
    case 'read': return { t: 'read', at, worker: reqStr(r, 'worker'), ref: reqStr(r, 'ref'), version: reqNum(r, 'version'), sensitivity: reqEnum(r, 'sensitivity', ['private', 'shareable'], 'field "sensitivity" must be private|shareable'), denied: reqBool(r, 'denied') }
    case 'step_started': return { t: 'step_started', at, step: reqStr(r, 'step'), worker: reqStr(r, 'worker') }
    case 'step_completed': {
      const outs = r.outputs
      if (!Array.isArray(outs) || outs.some(x => typeof x !== 'string')) throw new Error('field "outputs" must be a string array')
      return { t: 'step_completed', at, step: reqStr(r, 'step'), outputs: outs.map(String), accepted: reqBool(r, 'accepted') }
    }
    case 'step_failed': return { t: 'step_failed', at, step: reqStr(r, 'step'), reason: reqStr(r, 'reason') }
    case 'external': return { t: 'external', at, step: reqStr(r, 'step'), key: reqStr(r, 'key'), description: reqStr(r, 'description') }
    default: throw new Error(`unknown event type ${JSON.stringify(r.t)}`)
  }
}

const clip = (s: string, n = CLIP): string => (s.length <= n ? s : `${s.slice(0, n)}…`)
const sha256Hex = (s: string): string => new Bun.CryptoHasher('sha256').update(s).digest('hex')
const errMessage = (e: unknown): string => (e instanceof Error ? e.message : String(e))
function requireId(what: string, v: string): void {
  if (typeof v !== 'string' || !v.length || v.length > MAX_ID) {
    throw new SharedStateError('INVALID_ARGUMENT', `${what} must be a non-empty string of at most ${MAX_ID} characters`)
  }
}

/** Shared execution state for local/cloud hybrid runs with optional append-only JSONL journal. */
export class SharedExecutionState {
  readonly runId: string
  readonly boundaryMode: DataBoundaryMode
  private readonly persistValues: boolean
  private readonly now: () => Date
  private journalPath: string | undefined
  private headerSeen = false
  private restoreInfo: RestoreReport | undefined
  private readonly workers = new Map<string, WorkerState>()
  private readonly artifacts = new Map<string, ArtifactState>()
  private readonly steps = new Map<string, StepState>()
  private readonly externalKeys = new Map<string, string>()
  private readReads = 0
  private deniedReads = 0

  constructor(opts: SharedStateOptions) {
    requireId('runId', opts.runId)
    this.runId = opts.runId
    this.boundaryMode = opts.boundaryMode
    this.persistValues = opts.persistValues === true
    this.now = opts.now ?? (() => new Date())
    if (opts.journalPath !== undefined) {
      const path = opts.journalPath
      const existing = statSync(path, { throwIfNoEntry: false })
      if (existing && existing.size > 0) {
        throw new SharedStateError('JOURNAL_EXISTS', `journal ${path} already has content; use SharedExecutionState.restore() to continue it`)
      }
      mkdirSync(dirname(path), { recursive: true, mode: 0o700 })
      this.journalPath = path
      this.commit({ t: 'run', at: this.stamp(), runId: this.runId, boundaryMode: this.boundaryMode })
    }
  }

  static restore(journalPath: string, opts: Omit<SharedStateOptions, 'journalPath'>): SharedExecutionState {
    let text: string
    try { text = readFileSync(journalPath, 'utf8') }
    catch (err) {
      if (typeof err === 'object' && err !== null && 'code' in err && err.code === 'ENOENT') {
        throw new SharedStateError('JOURNAL_NOT_FOUND', `no journal at ${journalPath}`)
      }
      throw err
    }
    const endsWithNewline = text.endsWith('\n')
    const lines = text.length ? text.split('\n') : []
    if (endsWithNewline) lines.pop()
    const state = new SharedExecutionState(opts)
    let events = 0, truncatedTail = false, droppedBytes = 0
    for (const [i, line] of lines.entries()) {
      let ev: JournalEvent
      try { ev = parseEvent(JSON.parse(line)) }
      catch (err) {
        if (i === lines.length - 1 && !endsWithNewline) { truncatedTail = true; droppedBytes = Buffer.byteLength(line); break }
        throw new SharedStateError('JOURNAL_CORRUPT', `${journalPath}:${i + 1}: ${errMessage(err)}`, i + 1)
      }
      try { state.check(ev); state.mutate(ev) }
      catch (err) { throw new SharedStateError('JOURNAL_CORRUPT', `${journalPath}:${i + 1}: ${errMessage(err)}`, i + 1) }
      events++
    }
    if (!state.headerSeen) throw new SharedStateError('JOURNAL_CORRUPT', `${journalPath}: no run header`, 1)
    if (truncatedTail) writeFileSync(journalPath, lines.slice(0, -1).map(l => `${l}\n`).join(''), { mode: 0o600 })
    else if (!endsWithNewline) appendFileSync(journalPath, '\n', { mode: 0o600 })
    state.journalPath = journalPath
    state.restoreInfo = { events, truncatedTail, droppedBytes }
    return state
  }

  get restoreReport(): RestoreReport | undefined { return this.restoreInfo }

  registerWorker(input: WorkerInput): void {
    requireId('worker id', input.id)
    if (input.trust !== 'local' && input.trust !== 'cloud') throw new SharedStateError('INVALID_ARGUMENT', `worker trust must be local|cloud, got ${String(input.trust)}`)
    const existing = this.workers.get(input.id)
    if (existing !== undefined) {
      if (existing.trust !== input.trust) throw new SharedStateError('INVALID_STATE', `worker ${input.id} is already registered with trust ${existing.trust}`)
      return
    }
    this.commit({ t: 'worker', at: this.stamp(), id: input.id, trust: input.trust, ...(input.role !== undefined ? { role: clip(input.role, MAX_ID) } : {}) })
  }

  putArtifact(input: ArtifactInput): ArtifactVersionInfo {
    requireId('artifact ref', input.ref)
    if (typeof input.value !== 'string') throw new SharedStateError('INVALID_ARGUMENT', 'artifact value must be a string')
    if (input.sensitivity !== 'private' && input.sensitivity !== 'shareable') throw new SharedStateError('INVALID_ARGUMENT', `sensitivity must be private|shareable, got ${String(input.sensitivity)}`)
    const worker = this.needWorker(input.producedBy)
    const existing = this.artifacts.get(input.ref)
    let sensitivity: Sensitivity = input.sensitivity
    let forced: 'sticky' | 'taint' | undefined
    if (sensitivity === 'shareable') {
      if (existing?.sensitivity === 'private') { sensitivity = 'private'; forced = 'sticky' }
      else if (worker.tainted) { sensitivity = 'private'; forced = 'taint' }
    }
    const version = (existing?.versions.length ?? 0) + 1
    const sha256 = sha256Hex(input.value), bytes = Buffer.byteLength(input.value)
    const check = input.check !== undefined ? { passed: input.check.passed, ...(input.check.detail !== undefined ? { detail: clip(input.check.detail) } : {}) } : undefined
    this.commit({
      t: 'artifact', at: this.stamp(), ref: input.ref, version, sensitivity, producedBy: input.producedBy, sha256, bytes,
      ...(forced !== undefined ? { forced } : {}), ...(check !== undefined ? { check } : {}), ...(this.persistValues ? { value: input.value } : {}),
    }, input.value)
    return { ref: input.ref, version, sensitivity, sha256, bytes, ...(forced !== undefined ? { forced } : {}) }
  }

  read(workerId: string, ref: string): string {
    const worker = this.needWorker(workerId)
    const art = this.artifacts.get(ref)
    const latest = art?.versions.at(-1)
    if (art === undefined || latest === undefined) throw new SharedStateError('UNKNOWN_ARTIFACT', `no artifact ${ref}`)
    const denied = this.deniesRead(worker, art)
    if (!denied && art.value === undefined) {
      throw new SharedStateError('VALUE_UNAVAILABLE', `artifact ${ref} v${latest.version} exists but its value was not persisted; rerun its producer`)
    }
    this.commit({ t: 'read', at: this.stamp(), worker: workerId, ref, version: latest.version, sensitivity: art.sensitivity, denied })
    if (denied || art.value === undefined) {
      throw new DataBoundaryError('DATA_BOUNDARY_DENIED', `worker ${workerId} (cloud) may not read private artifact ${ref} under data boundary mode ${this.boundaryMode}`)
    }
    return art.value
  }

  view(workerId: string): readonly { ref: string; version: number; sensitivity: Sensitivity; bytes: number }[] {
    const worker = this.needWorker(workerId)
    return [...this.artifacts.values()].flatMap(art => {
      const latest = art.versions.at(-1)
      return !latest || this.deniesRead(worker, art) ? [] : [{ ref: art.ref, version: latest.version, sensitivity: art.sensitivity, bytes: latest.bytes }]
    })
  }

  stepStarted(stepId: string, workerId: string): void {
    requireId('step id', stepId)
    this.needWorker(workerId)
    this.commit({ t: 'step_started', at: this.stamp(), step: stepId, worker: workerId })
  }

  stepCompleted(stepId: string, outcome: StepOutcome): StepSummary {
    this.needStep(stepId)
    for (const ref of outcome.outputs) requireId('output ref', ref)
    const checkFailed = outcome.outputs.some(ref => this.artifacts.get(ref)?.versions.at(-1)?.check?.passed === false)
    this.commit({ t: 'step_completed', at: this.stamp(), step: stepId, outputs: [...outcome.outputs], accepted: outcome.accepted && !checkFailed })
    return this.summarize(this.needStep(stepId))
  }

  stepFailed(stepId: string, reason: string): void {
    this.needStep(stepId)
    this.commit({ t: 'step_failed', at: this.stamp(), step: stepId, reason: clip(reason) })
  }

  externalAction(stepId: string, action: ExternalActionInput): boolean {
    this.needStep(stepId)
    requireId('external action key', action.key)
    const owner = this.externalKeys.get(action.key)
    if (owner !== undefined) {
      if (owner === stepId) return false
      throw new SharedStateError('INVALID_STATE', `external action key "${action.key}" already belongs to step ${owner}`)
    }
    this.commit({ t: 'external', at: this.stamp(), step: stepId, key: action.key, description: clip(action.description) })
    return true
  }

  hasExternalAction(key: string): boolean { return this.externalKeys.has(key) }

  recoveryPlan(allStepIds: readonly string[], deps: ReadonlyMap<string, readonly string[]>): RecoveryPlan {
    const ids = new Set<string>()
    for (const id of allStepIds) { if (ids.has(id)) throw new SharedStateError('INVALID_ARGUMENT', `duplicate step id ${id}`); ids.add(id) }
    for (const [id, list] of deps) {
      if (!ids.has(id)) throw new SharedStateError('INVALID_ARGUMENT', `deps names unknown step ${id}`)
      for (const d of list) if (!ids.has(d)) throw new SharedStateError('INVALID_ARGUMENT', `step ${id} depends on unknown step ${d}`)
    }
    type Verdict = 'skip' | 'rerun' | 'pending'
    const memo = new Map<string, Verdict>(), reasons: Record<string, string> = {}, visiting = new Set<string>()
    const verdict = (id: string): Verdict => {
      const known = memo.get(id)
      if (known !== undefined) return known
      if (visiting.has(id)) throw new SharedStateError('INVALID_ARGUMENT', `dependency cycle through step ${id}`)
      visiting.add(id)
      const own = this.ownRecoveryState(id)
      let res: Verdict = own.kind === 'pending' ? 'pending' : own.kind === 'bad' ? 'rerun' : 'skip'
      if (own.kind === 'bad') reasons[id] = own.reason
      for (const d of deps.get(id) ?? []) {
        const dv = verdict(d)
        if (own.kind === 'good' && dv !== 'skip') {
          reasons[id] = `upstream step ${d} ${dv === 'rerun' ? 'must rerun' : 'has not completed'}`
          res = 'rerun'
        }
      }
      visiting.delete(id)
      memo.set(id, res)
      return res
    }
    const skip: string[] = [], rerun: string[] = [], pending: string[] = [], blockedExternal: { stepId: string; keys: string[] }[] = []
    for (const id of allStepIds) {
      const v = verdict(id)
      if (v === 'skip') skip.push(id)
      else if (v === 'pending') pending.push(id)
      else {
        const keys = this.steps.get(id)?.externals.map(e => e.key) ?? []
        if (keys.length) {
          blockedExternal.push({ stepId: id, keys })
          reasons[id] = `${reasons[id] ?? 'needs rerun'}; already committed external action(s): ${keys.join(', ')}`
        } else rerun.push(id)
      }
    }
    return { skip, rerun, blockedExternal, pending, reasons }
  }

  snapshot(): SharedStateSnapshot {
    return {
      runId: this.runId, boundaryMode: this.boundaryMode,
      workers: [...this.workers.values()].map(w => ({ id: w.id, trust: w.trust, ...(w.role !== undefined ? { role: w.role } : {}), tainted: w.tainted })),
      artifacts: [...this.artifacts.values()].flatMap(a => {
        const latest = a.versions.at(-1)
        return latest ? [{ ref: a.ref, latestVersion: latest.version, versions: a.versions.length, sensitivity: a.sensitivity, bytes: latest.bytes, sha256: latest.sha256, producedBy: latest.producedBy, createdAt: latest.createdAt, ...(latest.check !== undefined ? { check: latest.check } : {}), valueAvailable: a.value !== undefined }] : []
      }),
      steps: [...this.steps.values()].map(s => this.summarize(s)),
      reads: { total: this.readReads, denied: this.deniedReads },
    }
  }

  private stamp(): string { return this.now().toISOString() }
  private needWorker(id: string): WorkerState { const w = this.workers.get(id); if (!w) throw new SharedStateError('UNKNOWN_WORKER', `worker ${id} is not registered`); return w }
  private needStep(id: string): StepState { const s = this.steps.get(id); if (!s) throw new SharedStateError('UNKNOWN_STEP', `step ${id} was never started`); return s }
  private deniesRead(w: WorkerState, a: ArtifactState): boolean { return a.sensitivity === 'private' && w.trust === 'cloud' && this.boundaryMode !== 'off' }
  private summarize(s: StepState): StepSummary {
    return { id: s.id, workerId: s.workerId, status: s.status, attempts: s.attempts, outputs: [...s.outputs], ...(s.accepted !== undefined ? { accepted: s.accepted } : {}), ...(s.failure !== undefined ? { failure: s.failure } : {}), externalKeys: s.externals.map(e => e.key) }
  }

  private ownRecoveryState(id: string): { kind: 'pending' } | { kind: 'good' } | { kind: 'bad'; reason: string } {
    const s = this.steps.get(id)
    if (!s) return { kind: 'pending' }
    if (s.status === 'running') return { kind: 'bad', reason: 'interrupted: started but never finished' }
    if (s.status === 'failed') return { kind: 'bad', reason: `failed: ${s.failure ?? 'no reason recorded'}` }
    if (s.accepted !== true) return { kind: 'bad', reason: 'completed but not accepted' }
    for (const ref of s.outputs) {
      const art = this.artifacts.get(ref)
      if (!art) return { kind: 'bad', reason: `output ${ref} is missing` }
      if (art.value === undefined) return { kind: 'bad', reason: `output ${ref} cannot be served (value not persisted)` }
      if (art.versions.at(-1)?.check?.passed === false) return { kind: 'bad', reason: `output ${ref} failed its result check` }
    }
    return { kind: 'good' }
  }

  private commit(ev: JournalEvent, value?: string): void {
    this.check(ev)
    if (this.journalPath !== undefined) appendFileSync(this.journalPath, `${JSON.stringify(ev)}\n`, { mode: 0o600 })
    this.mutate(ev, value)
  }

  private check(ev: JournalEvent): void {
    switch (ev.t) {
      case 'run':
        if (this.headerSeen) throw new SharedStateError('JOURNAL_CORRUPT', 'duplicate run header')
        if (ev.runId !== this.runId) throw new SharedStateError('JOURNAL_CORRUPT', `journal belongs to run ${ev.runId}, not ${this.runId}`)
        return
      case 'worker': { const w = this.workers.get(ev.id); if (w && w.trust !== ev.trust) throw new SharedStateError('INVALID_STATE', `worker ${ev.id} re-registered with a different trust`); return }
      case 'artifact': {
        this.needWorker(ev.producedBy)
        const art = this.artifacts.get(ev.ref), expected = (art?.versions.length ?? 0) + 1
        if (ev.version !== expected) throw new SharedStateError('INVALID_STATE', `artifact ${ev.ref}: expected version ${expected}, got ${ev.version}`)
        if (art?.sensitivity === 'private' && ev.sensitivity !== 'private') throw new SharedStateError('INVALID_STATE', `artifact ${ev.ref}: sensitivity cannot drop from private`)
        return
      }
      case 'read': {
        this.needWorker(ev.worker)
        const art = this.artifacts.get(ev.ref)
        if (!art) throw new SharedStateError('UNKNOWN_ARTIFACT', `read of unknown artifact ${ev.ref}`)
        if (ev.version !== art.versions.length) throw new SharedStateError('INVALID_STATE', `read of ${ev.ref} v${ev.version}, latest is v${art.versions.length}`)
        return
      }
      case 'step_started': this.needWorker(ev.worker); return
      case 'step_completed':
      case 'step_failed': { const s = this.needStep(ev.step); if (s.status !== 'running') throw new SharedStateError('INVALID_STATE', `step ${ev.step} is ${s.status}, not running`); return }
      case 'external': { this.needStep(ev.step); const owner = this.externalKeys.get(ev.key); if (owner !== undefined) throw new SharedStateError('INVALID_STATE', `external action key "${ev.key}" already recorded for step ${owner}`); return }
    }
  }

  private mutate(ev: JournalEvent, liveValue?: string): void {
    switch (ev.t) {
      case 'run': this.headerSeen = true; return
      case 'worker': if (!this.workers.has(ev.id)) this.workers.set(ev.id, { id: ev.id, trust: ev.trust, role: ev.role, tainted: false }); return
      case 'artifact': {
        let art = this.artifacts.get(ev.ref)
        if (!art) { art = { ref: ev.ref, sensitivity: 'shareable', versions: [], value: undefined }; this.artifacts.set(ev.ref, art) }
        art.versions.push({ version: ev.version, sensitivity: ev.sensitivity, producedBy: ev.producedBy, sha256: ev.sha256, bytes: ev.bytes, createdAt: ev.at, check: ev.check })
        if (ev.sensitivity === 'private') art.sensitivity = 'private'
        art.value = liveValue ?? ev.value
        return
      }
      case 'read':
        this.readReads++
        if (ev.denied) this.deniedReads++
        else if (ev.sensitivity === 'private') { const w = this.workers.get(ev.worker); if (w) w.tainted = true }
        return
      case 'step_started': {
        const s = this.steps.get(ev.step)
        if (!s) this.steps.set(ev.step, { id: ev.step, workerId: ev.worker, status: 'running', attempts: 1, outputs: [], accepted: undefined, failure: undefined, externals: [] })
        else { s.workerId = ev.worker; s.status = 'running'; s.attempts++; s.outputs = []; s.accepted = undefined; s.failure = undefined }
        return
      }
      case 'step_completed': { const s = this.steps.get(ev.step); if (s) { s.status = 'completed'; s.outputs = [...ev.outputs]; s.accepted = ev.accepted; s.failure = undefined }; return }
      case 'step_failed': { const s = this.steps.get(ev.step); if (s) { s.status = 'failed'; s.failure = ev.reason; s.accepted = undefined }; return }
      case 'external': { const s = this.steps.get(ev.step); if (s) { s.externals.push({ key: ev.key, description: ev.description }); this.externalKeys.set(ev.key, ev.step) }; return }
    }
  }
}
