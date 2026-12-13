// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isAbsolute } from 'node:path'
import { subagentGroupOf, type SubAgentManager } from '../agents/subagentManager.js'
import type { PersistedSubagentDelivery } from '../agents/subagentPersistence.js'
import type { ModelCallBinding } from '../llms/callBudget.js'
import type { SpawnedAgentSnapshot, SpawnedAgentStatus } from '../operators/subagents.js'

const TERMINAL_STATUSES = new Set<SpawnedAgentStatus>(['cancelled', 'closed', 'completed', 'error', 'interrupted'])
const VALID_STATUSES = new Set<string>([...TERMINAL_STATUSES, 'idle', 'running'])
const AGENT_TOOLS = new Set(['AgentTool', 'AwaitAgents', 'PeekAgent', 'ResetAgent', 'SpawnAgents', 'TaskCreateTool', 'TaskGetTool', 'TaskListTool', 'TaskOutputTool', 'TaskStopTool', 'TaskUpdateTool'])
const MAX_OUTPUT = 16_000, MAX_DELIVERED = 2_000, MAX_BINDINGS = 64, MAX_IDENTITY = 256, ROUTE_RE = /^[a-f0-9]{64}$/

interface ActiveCohort { readonly deadline: number | undefined; readonly ids: Set<string>; readonly sourceId: string; closed: boolean }
export interface SubagentTurnCohort { close(): void; waitForResults(signal?: AbortSignal): Promise<readonly SpawnedAgentSnapshot[]> }
export interface SubagentTurnCoordinator {
  begin(sourceId: string): SubagentTurnCohort; consume(snapshots: readonly SpawnedAgentSnapshot[]): void
  hydrateDelivered?(deliveries: readonly PersistedSubagentDelivery[]): void; deliveredState?(): readonly PersistedSubagentDelivery[]
  restore?(sourceId: string, snapshots: readonly SpawnedAgentSnapshot[]): number
  track(snapshots: readonly SpawnedAgentSnapshot[]): void; trackedIds(sourceId: string): readonly string[]
}

export class NativeSubagentTurnCoordinator implements SubagentTurnCoordinator {
  private readonly active = new Map<string, ActiveCohort>()
  private readonly delivered = new Map<string, PersistedSubagentDelivery>()

  constructor(
    private readonly manager: Pick<SubAgentManager, 'waitFor'>,
    private readonly listSnapshots: () => readonly SpawnedAgentSnapshot[],
    private readonly waitTimeoutMs: number | undefined = undefined,
    private readonly now: () => number = () => Date.now(),
    private readonly restoreSnapshots: (snapshots: readonly SpawnedAgentSnapshot[]) => number = () => 0,
  ) {}

  restore(sourceId: string, snapshots: readonly SpawnedAgentSnapshot[]): number {
    const id = sourceId.trim()
    return id && snapshots.length ? this.restoreSnapshots(snapshots.filter(s => s.sourceAgentId === id)) : 0
  }

  hydrateDelivered(deliveries: readonly PersistedSubagentDelivery[]): void {
    for (const d of deliveries.slice(-MAX_DELIVERED)) {
      const id = d.id.trim(), generation = d.generation.trim()
      if (id && generation) this.rememberDelivered({ id, generation })
    }
  }

  deliveredState(): readonly PersistedSubagentDelivery[] { return Object.freeze([...this.delivered.values()]) }

  begin(sourceId: string): SubagentTurnCohort {
    const id = sourceId.trim()
    if (!id) return { close: () => undefined, waitForResults: async () => [] }
    const prev = this.active.get(id); if (prev) prev.closed = true
    const snapshots = this.listSnapshots(), visible = new Set(snapshots.map(deliveryKey))
    for (const k of this.delivered.keys()) if (!visible.has(k)) this.delivered.delete(k)
    const cohort: ActiveCohort = {
      deadline: this.waitTimeoutMs === undefined ? undefined : this.now() + Math.max(0, this.waitTimeoutMs),
      ids: new Set(snapshots.filter(s => s.sourceAgentId?.trim() === id && !this.delivered.has(deliveryKey(s))).map(s => s.id)),
      sourceId: id, closed: false,
    }
    this.active.set(id, cohort)
    return {
      close: () => { cohort.closed = true; if (this.active.get(cohort.sourceId) === cohort) this.active.delete(cohort.sourceId) },
      waitForResults: signal => this.waitForResults(cohort, signal),
    }
  }

  track(snapshots: readonly SpawnedAgentSnapshot[]): void {
    for (const s of snapshots) {
      const cohort = s.sourceAgentId?.trim() ? this.active.get(s.sourceAgentId.trim()) : undefined
      if (cohort && !cohort.closed && !this.delivered.has(deliveryKey(s))) cohort.ids.add(s.id)
    }
  }

  consume(snapshots: readonly SpawnedAgentSnapshot[]): void {
    for (const s of snapshots) {
      if (!TERMINAL_STATUSES.has(s.status)) continue
      this.rememberDelivered(deliveryMarker(s))
      const src = s.sourceAgentId?.trim(); if (src) this.active.get(src)?.ids.delete(s.id)
    }
  }

  trackedIds(sourceId: string): readonly string[] { const c = this.active.get(sourceId.trim()); return !c || c.closed ? [] : Object.freeze([...c.ids]) }
  holds(taskId: string): boolean { for (const c of this.active.values()) if (!c.closed && c.ids.has(taskId)) return true; return false }
  private snapshotMap(): Map<string, SpawnedAgentSnapshot> { return new Map(this.listSnapshots().map(s => [s.id, s])) }

  private async waitForResults(cohort: ActiveCohort, signal?: AbortSignal): Promise<readonly SpawnedAgentSnapshot[]> {
    if (cohort.closed || !cohort.ids.size || signal?.aborted) return []
    await this.manager.waitFor(() => {
      const byId = this.snapshotMap()
      return [...cohort.ids].every(id => { const s = byId.get(id); return s === undefined || TERMINAL_STATUSES.has(s.status) })
    }, { extraWake: () => cohort.closed || signal?.aborted === true, ...(cohort.deadline === undefined ? {} : { timeoutMs: Math.max(0, cohort.deadline - this.now()) }) })
    if (cohort.closed || signal?.aborted) return []
    const byId = this.snapshotMap()
    const results = [...cohort.ids].flatMap(id => { const s = byId.get(id); return s ? [s] : [] })
    cohort.ids.clear()
    return Object.freeze(results)
  }

  private rememberDelivered(delivery: PersistedSubagentDelivery): void {
    const key = `${delivery.id}\u0000${delivery.generation}`
    this.delivered.delete(key); this.delivered.set(key, delivery)
    while (this.delivered.size > MAX_DELIVERED) { const oldest = this.delivered.keys().next().value; if (oldest === undefined) break; this.delivered.delete(oldest) }
  }
}

function deliveryMarker(s: SpawnedAgentSnapshot): PersistedSubagentDelivery {
  const c = s as SpawnedAgentSnapshot & { readonly attempt?: unknown; readonly generation?: unknown }
  const generation = typeof c.generation === 'number' && Number.isSafeInteger(c.generation) ? `generation:${c.generation}`
    : typeof c.generation === 'string' && c.generation.trim() ? `generation:${c.generation.trim()}`
      : typeof c.attempt === 'number' && Number.isSafeInteger(c.attempt) ? `attempt:${c.attempt}` : `snapshot:${s.createdAt}`
  return Object.freeze({ id: s.id, generation })
}
const deliveryKey = (s: SpawnedAgentSnapshot): string => { const d = deliveryMarker(s); return `${d.id}\u0000${d.generation}` }

export function recoverSubagentSnapshots(
  messages: readonly unknown[], sourceId: string, persistedSnapshots: readonly Readonly<Record<string, unknown>>[] = [],
): readonly SpawnedAgentSnapshot[] {
  const src = sourceId.trim()
  if (!src) return []
  const recovered = new Map<string, SpawnedAgentSnapshot>()
  for (const m of messages) {
    if (!isRec(m) || m.role !== 'tool') continue
    const name = str(m.name)
    if (!AGENT_TOOLS.has(name)) continue
    const content = decodedToolContent(m.content)
    if (content === undefined) continue
    if (name === 'ResetAgent' && isRec(content)) {
      const target = str(content.reset_target)
      if (target) { recovered.delete(target); for (const [id, s] of recovered) if (s.name === target) recovered.delete(id) }
    }
    collectSnapshots(content, src, recovered)
  }
  collectSnapshots(persistedSnapshots, src, recovered)
  const newest = new Map<string, SpawnedAgentSnapshot>()
  for (const s of recovered.values()) {
    const key = s.name !== s.id && s.name !== s.id.slice(0, 8) ? `name\u0000${s.name}` : `id\u0000${s.id}`
    const prev = newest.get(key)
    if (!prev || (s.createdAt.localeCompare(prev.createdAt) || s.updatedAt.localeCompare(prev.updatedAt)) >= 0) newest.set(key, s)
  }
  return Object.freeze([...newest.values()].sort((a, b) => a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id)))
}

function collectSnapshots(value: unknown, sourceId: string, recovered: Map<string, SpawnedAgentSnapshot>): void {
  if (Array.isArray(value)) { for (const item of value) collectSnapshots(item, sourceId, recovered); return }
  if (!isRec(value)) return
  const rawId = str(value.id)
  const snap = recoveredSnapshot(value, sourceId, rawId ? recovered.get(rawId) : undefined)
  if (snap) recovered.set(snap.id, snap)
  for (const nested of ['agents', 'new_task', 'task']) if (nested in value) collectSnapshots(value[nested], sourceId, recovered)
}

function recoveredSnapshot(v: Readonly<Record<string, unknown>>, sourceId: string, prev?: SpawnedAgentSnapshot): SpawnedAgentSnapshot | undefined {
  const id = str(v.id), name = str(v.name)
  const status = typeof v.status === 'string' && VALID_STATUSES.has(v.status) ? v.status as SpawnedAgentStatus : undefined
  if (!id || !name || !status) return undefined
  const recordedSource = str(v.source_agent_id) || str(v.sourceAgentId) || prev?.sourceAgentId || sourceId
  if (recordedSource !== sourceId) return undefined
  const lastOutput = boundedText(v.last_output ?? v.lastOutput, MAX_OUTPUT) ?? prev?.lastOutput
  const out: Record<string, unknown> = {
    agentId: str(v.agent_id) || str(v.agentId) || prev?.agentId || 'coder',
    closed: v.closed === true || status === 'closed',
    createdAt: timestampValue(v.created_at ?? v.createdAt, prev?.createdAt),
    id, name, title: str(v.title) || prev?.title || name,
    promptProfile: str(v.prompt_profile) || str(v.promptProfile) || prev?.promptProfile || 'coder',
    queueSize: nonNegInt(v.queue_size ?? v.queueSize) ?? prev?.queueSize ?? 0,
    sourceAgentId: recordedSource, status,
    updatedAt: timestampValue(v.updated_at ?? v.updatedAt, prev?.updatedAt),
  }
  const set = (k: string, val: unknown, keepEmpty = false) => { if (val !== undefined && (keepEmpty || val !== '')) out[k] = val }
  set('error', boundedText(v.error, 2_000) ?? prev?.error)
  set('lastInput', boundedText(v.last_input ?? v.lastInput, MAX_OUTPUT) ?? prev?.lastInput)
  set('lastOutput', lastOutput)
  set('completionSummary', boundedText(v.summary ?? v.completion_summary ?? v.completionSummary, 500) || prev?.completionSummary || (status === 'completed' ? lastOutput?.slice(0, 500) : undefined))
  set('group', subagentGroupOf(v.group) ?? prev?.group, true)
  set('attempt', nonNegInt(v.attempt), true)
  set('generation', typeof v.generation === 'string' || typeof v.generation === 'number' ? v.generation : undefined, true)
  set('modelCallBindings', recoveredBindings(v, prev?.modelCallBindings), true)
  set('workspace', 'workspace' in v ? (typeof v.workspace === 'string' && isAbsolute(v.workspace) && v.workspace.trim() === v.workspace ? v.workspace : '') : prev?.workspace, true)
  set('providerRoute', 'provider_route' in v || 'providerRoute' in v
    ? (() => { const c = 'provider_route' in v ? v.provider_route : v.providerRoute; return typeof c === 'string' && ROUTE_RE.test(c) ? c : '' })()
    : prev?.providerRoute, true)
  for (const [k, a, b, fb] of [
    ['creatorAgentId', v.creator_id, v.creatorAgentId, prev?.creatorAgentId],
    ['parentAgentId', v.parent_id, v.parentAgentId, prev?.parentAgentId],
    ['historySessionId', v.history_session_id, v.historySessionId, prev?.historySessionId],
    ['model', v.model, undefined, prev?.model], ['providerProfile', v.provider_profile, undefined, prev?.providerProfile],
    ['reasoningEffort', v.reasoning_effort, undefined, prev?.reasoningEffort],
  ] as const) set(k, str(a) || str(b) || fb)
  for (const [k, raw, fb] of [
    ['apiCalls', v.api_calls ?? v.apiCalls, prev?.apiCalls], ['toolCalls', v.tool_count ?? v.toolCalls, prev?.toolCalls],
    ['inputTokens', v.input_tokens ?? v.inputTokens, prev?.inputTokens], ['outputTokens', v.output_tokens ?? v.outputTokens],
    ['reasoningTokens', v.reasoning_tokens ?? v.reasoningTokens, prev?.reasoningTokens],
  ] as const) set(k, nonNegInt(raw) ?? fb, true)
  for (const [k, raw, fb] of [
    ['rules', v.rules, prev?.rules], ['toolsets', v.toolsets, prev?.toolsets],
    ['filesRead', v.files_read ?? v.filesRead, prev?.filesRead], ['filesWritten', v.files_written ?? v.filesWritten, prev?.filesWritten],
  ] as const) {
    const arr = Array.isArray(raw) ? Object.freeze(raw.filter((x): x is string => typeof x === 'string')) : []
    set(k, arr.length ? arr : fb, true)
  }
  return Object.freeze(out as unknown as SpawnedAgentSnapshot)
}

function recoveredBindings(v: Readonly<Record<string, unknown>>, prev: readonly ModelCallBinding[] | undefined): readonly ModelCallBinding[] | undefined {
  if (!('model_call_bindings' in v) && !('modelCallBindings' in v)) return prev
  const bad: readonly ModelCallBinding[] = Object.freeze([{ kind: 'unrecoverable' }])
  const raw = 'model_call_bindings' in v ? v.model_call_bindings : v.modelCallBindings
  if (!Array.isArray(raw) || raw.length > MAX_BINDINGS) return bad
  const parsed: ModelCallBinding[] = []
  let kind: ModelCallBinding['kind'] | undefined
  for (const c of raw) {
    if (!isRec(c) || typeof c.kind !== 'string' || (kind !== undefined && c.kind !== kind)) return bad
    kind = c.kind as ModelCallBinding['kind']
    if (c.kind === 'unrecoverable') { parsed.push({ kind: 'unrecoverable' }); continue }
    if (c.kind !== 'goal') return bad
    const sessionId = bindingId(c, 'session_id', 'sessionId'), goalId = bindingId(c, 'goal_id', 'goalId')
    if (sessionId === undefined || goalId === undefined) return bad
    parsed.push({ kind: 'goal', sessionId, goalId })
  }
  return Object.freeze(parsed)
}

function bindingId(v: Readonly<Record<string, unknown>>, snake: string, camel: string): string | undefined {
  if (v[snake] !== undefined && v[camel] !== undefined && v[snake] !== v[camel]) return undefined
  const c = v[snake] ?? v[camel]
  return typeof c === 'string' && c.trim() === c && c.length > 0 && c.length <= MAX_IDENTITY ? c : undefined
}

function decodedToolContent(v: unknown): unknown {
  if (typeof v !== 'string') return v
  const t = v.trim()
  if (!t || (t[0] !== '{' && t[0] !== '[')) return undefined
  try { return JSON.parse(t) as unknown } catch { return undefined }
}

const boundedText = (v: unknown, limit: number): string | undefined => { if (typeof v !== 'string') return undefined; const n = v.trim(); return !n ? undefined : n.length <= limit ? n : `${n.slice(0, limit - 1)}…` }
const str = (v: unknown): string => typeof v === 'string' ? v.trim() : ''
const nonNegInt = (v: unknown): number | undefined => typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 ? v : undefined
const timestampValue = (v: unknown, fb = new Date(0).toISOString()): string => { const c = str(v); return c && Number.isFinite(Date.parse(c)) ? c : fb }
const isRec = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
