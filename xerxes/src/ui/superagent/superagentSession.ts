// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
// Local-first (default) & remote Hub Superagent cockpit session for OpenTUI.

import { hostname } from 'node:os'
import { basename } from 'node:path'

import { atom } from 'nanostores'

import { createHubController, type AutopilotInput, type HubController, type SupervisorConfigInput, type SupervisorOptionsInput } from '../../client/hubController.js'
import type { SupervisorConfirmation, SupervisorMessage, SupervisorStep } from '../../client/hubParsers.js'
import { createHubStore, initialHubState, type HubState } from '../../client/hubStore.js'
import type { AutopilotRow, MachineView, TaskSummary, WorkspaceView } from '../../client/hubTypes.js'
import type { SuperagentControlSnapshot, SuperagentControlView } from '../../client/superagentControl.js'
import { NO_ACTIVITY, type TaskActivity, type TaskStatus } from '../../client/taskTypes.js'
import { compactObj } from '../../client/wireSchema.js'
import type {
  LocalSuperagentDotWire, LocalSuperagentEventPayload, LocalSuperagentStepPayload,
  LocalSuperagentTaskRelation, LocalSuperagentTaskSnapshot
} from '../gatewayTypes.js'
import { openTerminalHubLink, type TerminalHubLink, type TerminalHubLinkDeps } from './hubLink.js'
import {
  isUnsupportedSuperagentRpc, parseSuperagentDot, parseSuperagentDots, parseSuperagentInbox,
  parseSuperagentInboxItem, parseSuperagentJobs, parseSuperagentMemory, parseSuperagentSchedules,
  parseSuperagentWatches, type SuperagentDotEntry, type SuperagentInboxEntry, type SuperagentJob,
  type SuperagentMemoryEntry, type SuperagentScheduleEntry, type SuperagentWatchEntry
} from './jobs.js'

export type SuperagentMode = 'local' | 'hub'
export type SuperagentLinkPhase = 'idle' | 'opening' | 'open' | 'failed'
export type SuperagentPane = 'chat' | 'agents' | 'jobs' | 'memory' | 'inbox' | 'fleet'
export type SuperagentPickerMode = 'model' | 'effort'
export interface LocalSuperagentGateway { request<T = unknown>(method: string, params?: Record<string, unknown>): Promise<T> }

type AsyncListView<T, AllowUnsupported extends boolean = true> = {
  readonly phase: AllowUnsupported extends true ? 'idle' | 'loading' | 'ready' | 'unsupported' | 'error' : 'idle' | 'loading' | 'ready' | 'error'
  readonly list: readonly T[]
  readonly error?: string
}
export type SuperagentDotsView = AsyncListView<SuperagentDotEntry>
export type SuperagentWatchesView = AsyncListView<SuperagentWatchEntry>
export interface SuperagentInboxView extends AsyncListView<SuperagentInboxEntry> { readonly unreadCount: number }
export type SuperagentJobsView = AsyncListView<SuperagentJob, false>
export type SuperagentMemoryView = AsyncListView<SuperagentMemoryEntry>
export type SuperagentSchedulesView = AsyncListView<SuperagentScheduleEntry>
export type SuperagentTaskRelationKind = LocalSuperagentTaskRelation
export interface SuperagentTaskRelation { readonly kind: SuperagentTaskRelationKind; readonly touchedAt?: number }
export interface SuperagentLocalTaskMeta { readonly activity?: string; readonly rawStatus?: LocalSuperagentTaskSnapshot['status'] }

export interface SuperagentRosterSession {
  readonly key: string; readonly id: string; readonly shortId: string; readonly workspaceId: string
  readonly workspaceLabel: string; readonly title: string; readonly status: 'working' | 'waiting' | 'blocked' | 'done' | 'failed'
  readonly model: string; readonly activity?: string; readonly activeSubagents: number; readonly totalSubagents: number
  readonly pendingCount: number; readonly updatedAt: string; readonly relation?: SuperagentTaskRelationKind; readonly touchedAt?: number
}

export interface SuperagentView {
  readonly phase: SuperagentLinkPhase; readonly mode?: SuperagentMode; readonly localHostname?: string
  readonly pane?: SuperagentPane; readonly picker?: SuperagentPickerMode | null; readonly pickerFilter?: string
  readonly notice?: string; readonly error?: string; readonly offlineReason?: string; readonly hub: HubState
  readonly activeDotId?: string | null; readonly activeDot?: SuperagentDotEntry | null
  readonly taskRelations?: Readonly<Record<string, SuperagentTaskRelation>>
  readonly localTaskMeta?: Readonly<Record<string, SuperagentLocalTaskMeta>>
  readonly control?: SuperagentControlView; readonly dots?: SuperagentDotsView; readonly jobs?: SuperagentJobsView
  readonly memory?: SuperagentMemoryView; readonly schedules?: SuperagentSchedulesView
  readonly watches?: SuperagentWatchesView; readonly inbox?: SuperagentInboxView; readonly inboxUnread?: number
}

interface LocalSuperagentConfigWire { readonly profile: string; readonly model: string; readonly effort: string | null }
interface LocalSuperagentOpenResponse {
  readonly ok?: boolean; readonly error?: string; readonly hostname?: string; readonly config?: LocalSuperagentConfigWire | null
  readonly messages?: readonly { readonly id: string; readonly role: 'user' | 'xerxes' | 'system'; readonly text: string; readonly created_at: number; readonly author_name?: string }[]
  readonly confirmations?: readonly { readonly id: string; readonly tool: string; readonly summary: string; readonly targets: readonly string[]; readonly state: string; readonly expires_at: number }[]
  readonly working?: boolean; readonly steps?: readonly LocalSuperagentStepPayload[]
  readonly workspaces?: readonly { readonly id: string; readonly label: string; readonly health?: string; readonly project_dir?: string; readonly session_count?: number }[]
  readonly tasks?: readonly LocalSuperagentTaskSnapshot[]; readonly dots?: readonly LocalSuperagentDotWire[]
  readonly active_dot?: LocalSuperagentDotWire | null; readonly inbox_unread?: number
  readonly autopilot?: { readonly enabled: boolean; readonly mode: 'auto' | 'observe' }; readonly control?: SuperagentControlSnapshot
}

export const $superagent = atom<SuperagentView>({ phase: 'idle', mode: 'local', pane: 'chat', hub: initialHubState() })

let link: TerminalHubLink | undefined, controller: HubController | undefined, opening: Promise<void> | undefined
let stopStore: (() => void) | undefined, stopControl: (() => void) | undefined
let localGateway: LocalSuperagentGateway | undefined, localSessionKeyGetter: (() => string | undefined) | undefined
let localOpened = false, localStepSeq = 0

type Opener = (deps?: TerminalHubLinkDeps) => Promise<TerminalHubLink | { readonly error: string }>
let defaultOpener: Opener = openTerminalHubLink
let customOpenerInstalled = false

export function bindLocalSuperagentGateway(gw: LocalSuperagentGateway | undefined, getSessionKey?: () => string | undefined): void {
  if (localGateway !== gw) localOpened = false
  localGateway = gw; localSessionKeyGetter = getSessionKey
}

export function setSuperagentOpener(open: Opener | undefined): void {
  defaultOpener = open ?? openTerminalHubLink; customOpenerInstalled = open !== undefined
}

const effectiveMode = (view: SuperagentView = $superagent.get()): SuperagentMode =>
  view.mode === 'hub' ? 'hub' : customOpenerInstalled && !localGateway ? 'hub' : 'local'

const localSessionParams = (): Record<string, unknown> => {
  const key = localSessionKeyGetter?.()?.trim()
  return key ? { session_key: key } : {}
}

export const cleanLocalHostname = (raw: string | undefined): string => (raw ?? '').trim().replace(/\.local$/i, '')

export function formatSuperagentModelLabel(profile: string | undefined, model: string): string {
  const m = model.trim(), p = profile?.trim() ?? ''
  return !p || m.toLowerCase().startsWith(`${p.toLowerCase()}/`) ? m : `${p}/${m}`
}

const isoFromMs = (v: number | string | undefined): string =>
  typeof v === 'number' && Number.isFinite(v) ? new Date(v).toISOString() : typeof v === 'string' && v.trim() ? v.trim() : new Date().toISOString()

const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e))

const keepUiFields = (v: SuperagentView) => compactObj({ pane: v.pane, picker: v.picker, pickerFilter: v.pickerFilter, notice: v.notice })

function setViewWithout(keys: readonly (keyof SuperagentView)[], overrides: Partial<SuperagentView>): void {
  const next = { ...$superagent.get() } as Record<string, unknown>
  for (const k of keys) delete next[k]
  for (const [k, v] of Object.entries(overrides)) {
    if (v === undefined) delete next[k]
    else next[k] = v
  }
  $superagent.set(next as unknown as SuperagentView)
}

function patchHubSupervisor(patch: Partial<HubState['supervisor']>): void {
  const cur = $superagent.get()
  $superagent.set({ ...cur, hub: { ...cur.hub, supervisor: { ...cur.hub.supervisor, ...patch } } })
}

const CONFIRM_STATES = new Set(['pending', 'confirming', 'confirmed', 'cancelled', 'expired', 'failed'])
const LOCAL_STEP_LIMIT = 64

const mapLocalMessage = (raw: { readonly id: string; readonly role: 'user' | 'xerxes' | 'system'; readonly text: string; readonly created_at: number; readonly author_name?: string }): SupervisorMessage => ({
  id: raw.id, role: raw.role, text: raw.text, at: isoFromMs(raw.created_at), source: 'text',
  ...(raw.author_name ? { author: raw.author_name } : {})
})

const mapLocalConfirmation = (raw: { readonly id: string; readonly tool: string; readonly summary: string; readonly targets: readonly string[]; readonly state: string; readonly expires_at: number }): SupervisorConfirmation => ({
  id: raw.id, tool: raw.tool, summary: raw.summary, targets: [...(raw.targets ?? [])],
  state: (CONFIRM_STATES.has(raw.state) ? raw.state : 'pending') as SupervisorConfirmation['state'],
  ...(Number.isFinite(raw.expires_at) ? { expiresAt: isoFromMs(raw.expires_at) } : {})
})

function latestTurnEndMs(messages: readonly SupervisorMessage[]): number {
  let latest = 0
  for (const m of messages) {
    if (m.role === 'xerxes' || (m.role === 'system' && m.text.startsWith('XERXES stopped'))) {
      const t = Date.parse(m.at)
      if (Number.isFinite(t) && t > latest) latest = t
    }
  }
  return latest
}

function mapLocalStep(raw: LocalSuperagentStepPayload, index?: number, minAtMs?: number): SupervisorStep {
  const rawAt = typeof raw.at === 'number' && Number.isFinite(raw.at) && raw.at > 0 ? raw.at : Date.now()
  const tool = raw.tool?.trim() || undefined
  return {
    id: raw.id?.trim() || `local-step-${index ?? ++localStepSeq}`, turnId: 'local',
    kind: raw.kind === 'tool' ? 'tool' : raw.kind === 'say' ? 'say' : tool ? 'tool' : 'say',
    text: raw.text, ...(tool ? { tool } : {}),
    state: raw.state === 'running' || raw.state === 'done' || raw.state === 'error' ? raw.state : 'done',
    at: isoFromMs(minAtMs !== undefined ? Math.max(rawAt, minAtMs) : rawAt)
  }
}

function upsertLocalStep(steps: readonly SupervisorStep[], incoming: SupervisorStep): readonly SupervisorStep[] {
  const idx = steps.findIndex(s => s.id === incoming.id)
  if (idx >= 0) {
    const existing = steps[idx]!, next = [...steps]
    next[idx] = { ...existing, ...incoming, ...((incoming.tool ?? existing.tool) ? { tool: incoming.tool ?? existing.tool } : {}) }
    return next.slice(-LOCAL_STEP_LIMIT)
  }
  return [...steps, incoming].slice(-LOCAL_STEP_LIMIT)
}

export type CompactSuperagentStepItem =
  | { readonly kind: 'say'; readonly id: string; readonly text: string }
  | { readonly kind: 'tool_single'; readonly id: string; readonly text: string; readonly state: 'done' | 'error' }
  | { readonly kind: 'tool_group'; readonly id: string; readonly total: number; readonly failedCount: number; readonly summary: string }

export interface CompactSuperagentLiveSteps { readonly items: readonly CompactSuperagentStepItem[]; readonly activeText?: string }

const TOOL_VERB_RULES: readonly (readonly [RegExp, string])[] = [
  [/search/, 'search'], [/fetch/, 'fetch'], [/github/, 'github'], [/^(?:workspace_)?glob$/, 'glob'],
  [/^(?:workspace_)?grep$/, 'grep'], [/diff/, 'diff'], [/health/, 'health'],
  [/^(?:workspace_read|read_file|task_tail|task_digest|task_records)$/, 'read'],
  [/^(?:workspace_write|write_file)$/, 'write'], [/^(?:workspace_edit|file_edit)$/, 'edit'],
  [/^(?:workspace_run|exec_command|shell)$/, 'run'], [/^git(?:_|$)/, 'git'], [/browser/, 'browser'],
  [/^swarm/, 'swarm'], [/^job/, 'job'], [/^memory/, 'memory'], [/^schedule/, 'schedule'], [/^(?:task|goal|model|agent)/, 'task']
]
const TEXT_VERB_RULES: readonly (readonly [RegExp, string])[] = [
  [/^searching/, 'search'], [/^fetching/, 'fetch'], [/github/, 'github'], [/^finding/, 'glob'],
  [/grep/, 'grep'], [/diff/, 'diff'], [/health/, 'health'], [/^reading/, 'read'], [/^writing/, 'write'],
  [/^editing/, 'edit'], [/^running/, 'run'], [/^browser/, 'browser'], [/swarm/, 'swarm'], [/job/, 'job'],
  [/memory/, 'memory'], [/schedule/, 'schedule'], [/git/, 'git'], [/task/, 'task']
]

export function shortSuperagentToolVerb(step: Pick<SupervisorStep, 'tool' | 'text'>): string {
  const rawTool = (step.tool ?? '').trim().toLowerCase()
  if (rawTool) {
    for (const [re, verb] of TOOL_VERB_RULES) if (re.test(rawTool)) return verb
    return rawTool.replace(/^(?:workspace|superagent|supervisor)[_.:-]/, '').split(/[_.:-]/)[0]?.trim() || 'tool'
  }
  const text = step.text.trim().toLowerCase()
  for (const [re, verb] of TEXT_VERB_RULES) if (re.test(text)) return verb
  return 'tool'
}

export function compactSuperagentLiveSteps(steps: readonly SupervisorStep[]): CompactSuperagentLiveSteps {
  if (!steps.length) return { items: [] }
  if (steps.every(s => s.kind === 'say' && !s.tool && s.id.startsWith('local-step-'))) {
    const last = steps[steps.length - 1]
    return {
      items: steps.slice(0, -1).map(s => ({ kind: 'tool_single', id: s.id, text: s.text, state: s.state === 'error' ? 'error' : 'done' })),
      ...(last?.text ? { activeText: last.text } : {})
    }
  }
  let runningTool: SupervisorStep | undefined
  for (let i = steps.length - 1; i >= 0; i -= 1) if (steps[i]?.kind === 'tool' && steps[i]?.state === 'running') { runningTool = steps[i]; break }
  const items: CompactSuperagentStepItem[] = []
  let toolRun: SupervisorStep[] = []
  const flush = (): void => {
    if (!toolRun.length) return
    if (toolRun.length === 1) {
      const o = toolRun[0]!
      items.push({ kind: 'tool_single', id: o.id, text: o.text, state: o.state === 'error' ? 'error' : 'done' })
    } else {
      const counts = new Map<string, number>()
      let failedCount = 0
      for (const s of toolRun) { if (s.state === 'error') failedCount += 1; const v = shortSuperagentToolVerb(s); counts.set(v, (counts.get(v) ?? 0) + 1) }
      const breakdown = [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([v, c]) => (c > 1 ? `${v} ×${c}` : v)).join(' · ')
      items.push({ kind: 'tool_group', id: `group:${toolRun[0]!.id}:${toolRun.length}`, total: toolRun.length, failedCount, summary: `Used ${toolRun.length} tools (${breakdown})` })
    }
    toolRun = []
  }
  for (const s of steps) {
    if (s.kind === 'tool') { if (s.state !== 'running') toolRun.push(s) }
    else { flush(); const clean = s.text.trim(); if (clean) items.push({ kind: 'say', id: s.id, text: clean }) }
  }
  flush()
  return { items, ...(runningTool?.text ? { activeText: runningTool.text } : {}) }
}

const mapLocalAutopilotRow = (raw: { readonly enabled: boolean; readonly mode: 'auto' | 'observe' } | undefined): AutopilotRow | undefined =>
  raw ? { workspaceId: '*', label: 'All workspaces', enabled: raw.enabled, instruction: '', expiresAt: null, enabledBy: null, updatedAt: null, active: raw.enabled, mode: raw.mode === 'observe' ? 'observe' : 'auto' } : undefined

function buildLocalConfigState(host: string, cfg: LocalSuperagentConfigWire | null | undefined, saveError?: string): HubState['supervisorConfig'] {
  const base = initialHubState().supervisorConfig
  if (!cfg) return { ...base, phase: 'ready', status: 'unconfigured', canEdit: true, ...(saveError ? { saveError } : {}) }
  return { ...base, phase: 'ready', status: 'configured', canEdit: true, config: { machineId: 'local', machineLabel: host, profile: cfg.profile, model: cfg.model, effort: cfg.effort ?? null }, ...(saveError ? { saveError } : {}) }
}

const mapLocalTaskStatus = (s: LocalSuperagentTaskSnapshot['status']): TaskStatus =>
  s === 'working' ? 'working' : s === 'waiting' || s === 'blocked' ? 'needs_you' : s === 'failed' ? 'failed' : 'idle'

const mapLocalTaskActivity = (activity: string | undefined, status: LocalSuperagentTaskSnapshot['status']): TaskActivity => {
  const clean = activity?.trim()
  return clean ? (/^think/i.test(clean) ? { kind: 'thinking' } : { kind: 'tool', name: clean }) : status === 'working' ? { kind: 'thinking' } : NO_ACTIVITY
}

function mapLocalTasksSnapshot(
  rawTasks: readonly LocalSuperagentTaskSnapshot[] | undefined,
  existingWorkspaces: Readonly<Record<string, WorkspaceView>>,
  existingOrder: readonly string[]
) {
  const workspaces: Record<string, WorkspaceView> = { ...existingWorkspaces }, workspaceOrder = [...existingOrder]
  const tasks: Record<string, TaskSummary> = {}, taskRelations: Record<string, SuperagentTaskRelation> = {}, localTaskMeta: Record<string, SuperagentLocalTaskMeta> = {}
  const posInt = (n: number, fb = 0) => (Number.isFinite(n) && n > 0 ? Math.floor(n) : fb)
  for (const raw of rawTasks ?? []) {
    if (!raw?.id) continue
    const wsId = raw.workspace_id?.trim() || 'local'
    if (!workspaces[wsId]) { workspaceOrder.push(wsId); workspaces[wsId] = { id: wsId, label: raw.workspace_label?.trim() || wsId, health: 'online', models: [], efforts: [] } }
    const key = `${wsId}:${raw.id}`, act = raw.activity?.trim() || undefined, activeSub = posInt(raw.active_subagents)
    tasks[key] = {
      workspaceId: wsId, id: raw.id, title: raw.title?.trim() || raw.id, status: mapLocalTaskStatus(raw.status),
      model: raw.model?.trim() || '', goalSummary: '', pendingCount: posInt(raw.pending_count), interactionIds: [],
      agents: { total: posInt(raw.total_subagents, activeSub), active: activeSub },
      updatedAt: isoFromMs(raw.updated_at), stale: false, interrupted: false, activity: mapLocalTaskActivity(act, raw.status)
    }
    localTaskMeta[key] = { ...(act ? { activity: act } : {}), rawStatus: raw.status }
    if (raw.relation) taskRelations[key] = { kind: raw.relation, ...(typeof raw.touched_at === 'number' && Number.isFinite(raw.touched_at) ? { touchedAt: raw.touched_at } : {}) }
  }
  return { workspaces, workspaceOrder, tasks, taskRelations, localTaskMeta }
}

const CONFIRM_TOOL_REL: Readonly<Record<string, SuperagentTaskRelationKind>> = {
  'task.start': 'started', 'task.steer': 'steered', 'task.stop': 'stopped',
  'goal.set': 'goal', 'model.set': 'model', 'agent.message': 'messaged', 'subagent.message': 'messaged'
}
const parseTsMs = (v: string | number | undefined): number => {
  if (typeof v === 'number' && Number.isFinite(v)) return v
  if (typeof v === 'string' && v.trim()) { const p = Date.parse(v); if (Number.isFinite(p)) return p }
  return 0
}
const ROSTER_RANK: Readonly<Record<SuperagentRosterSession['status'], number>> = { working: 0, waiting: 1, blocked: 1, failed: 2, done: 3 }

export function selectSuperagentSessionRoster(view: SuperagentView): { readonly workingCount: number; readonly waitingCount: number; readonly sessions: readonly SuperagentRosterSession[] } {
  const byKey = new Map<string, SuperagentTaskRelation>(), byId = new Map<string, SuperagentTaskRelation>()
  const record = (target: string, rel: SuperagentTaskRelation) => {
    const clean = target.trim()
    if (!clean) return
    const map = clean.includes(':') ? byKey : byId, prev = map.get(clean)
    if (!prev || (rel.touchedAt ?? 0) >= (prev.touchedAt ?? 0)) map.set(clean, rel)
  }
  for (const [key, rel] of Object.entries(view.taskRelations ?? {})) {
    record(key, rel)
    const c = key.lastIndexOf(':'); if (c >= 0) record(key.slice(c + 1), rel)
  }
  for (const job of view.jobs?.list ?? []) {
    const t = parseTsMs(job.updatedAt), rel: SuperagentTaskRelation = { kind: 'job', ...(t > 0 ? { touchedAt: t } : {}) }
    for (const tid of [job.taskId, job.verifierTaskId]) if (tid) { record(`${job.workspaceId}:${tid}`, rel); record(tid, rel) }
  }
  for (const card of view.hub.supervisor.confirmations) {
    const kind = CONFIRM_TOOL_REL[card.tool]
    if (!kind) continue
    const t = parseTsMs(card.expiresAt), rel: SuperagentTaskRelation = { kind, ...(t > 0 ? { touchedAt: t } : {}) }
    for (const target of card.targets) record(target, rel)
  }
  const sessions: SuperagentRosterSession[] = []
  for (const [taskKey, task] of Object.entries(view.hub.tasks)) {
    const comp = `${task.workspaceId}:${task.id}`, rel = byKey.get(taskKey) ?? byKey.get(comp) ?? byId.get(task.id)
    const meta = view.localTaskMeta?.[taskKey] ?? view.localTaskMeta?.[comp]
    const status: SuperagentRosterSession['status'] =
      task.pendingCount > 0 || meta?.rawStatus === 'waiting' || (task.status === 'needs_you' && meta?.rawStatus !== 'blocked') ? 'waiting'
        : meta?.rawStatus === 'blocked' ? 'blocked' : task.status === 'working' ? 'working' : task.status === 'failed' ? 'failed' : 'done'
    if (!rel && status !== 'working' && status !== 'waiting' && status !== 'blocked' && task.pendingCount === 0) continue
    const activity = meta?.activity?.trim() || (task.activity.kind === 'tool' ? task.activity.name : task.activity.kind === 'thinking' ? 'thinking' : task.activity.kind === 'agents' ? `${task.activity.waiting} agents waiting` : undefined)
    sessions.push({
      key: taskKey, id: task.id, shortId: task.id.length > 8 ? task.id.slice(0, 8) : task.id,
      workspaceId: task.workspaceId, workspaceLabel: view.hub.workspaces[task.workspaceId]?.label || task.workspaceId,
      title: task.title?.trim() || task.id, status, model: task.model,
      activeSubagents: task.agents.active, totalSubagents: task.agents.total, pendingCount: task.pendingCount, updatedAt: task.updatedAt,
      ...compactObj({ activity, relation: rel?.kind, touchedAt: rel?.touchedAt })
    })
  }
  sessions.sort((a, b) => (ROSTER_RANK[a.status] - ROSTER_RANK[b.status]) || (Math.max(b.touchedAt ?? 0, parseTsMs(b.updatedAt)) - Math.max(a.touchedAt ?? 0, parseTsMs(a.updatedAt))) || a.id.localeCompare(b.id))
  return { workingCount: sessions.filter(s => s.status === 'working').length, waitingCount: sessions.filter(s => s.status === 'waiting' || s.status === 'blocked').length, sessions }
}

export function setSuperagentPane(pane: SuperagentPane): void {
  const cur = $superagent.get()
  if (cur.pane !== pane) $superagent.set({ ...cur, pane })
}

export function setSuperagentPicker(picker: SuperagentPickerMode | null, filter?: string): void {
  setViewWithout(['pickerFilter'], { picker, ...(picker === 'model' && filter ? { pickerFilter: filter } : {}) })
}

export function setSuperagentNotice(text: string | undefined): void {
  const trimmed = text?.trim()
  setViewWithout(['notice'], trimmed ? { notice: trimmed } : {})
}

function teardownHubConnection(): void {
  stopControl?.(); stopControl = undefined; stopStore?.(); stopStore = undefined
  controller?.dispose(); controller = undefined; link?.dispose(); link = undefined
}

export function switchSuperagentMode(nextMode: SuperagentMode): Promise<void> {
  teardownHubConnection(); localOpened = false; opening = undefined
  $superagent.set({ phase: 'idle', mode: nextMode, pane: $superagent.get().pane ?? 'chat', picker: null, hub: initialHubState() })
  return openSuperagent()
}

export function handleLocalSuperagentEvent(payload: LocalSuperagentEventPayload | undefined): void {
  if (!payload || typeof payload !== 'object') return
  const cur = $superagent.get()
  if (effectiveMode(cur) !== 'local' || cur.phase !== 'open') return
  const sup = cur.hub.supervisor
  switch (payload.kind) {
    case 'message': {
      const msg = mapLocalMessage(payload.message)
      const messages = sup.messages.some(i => i.id === msg.id) ? sup.messages.map(i => (i.id === msg.id ? msg : i)) : [...sup.messages, msg]
      patchHubSupervisor({ messages, ...(msg.role === 'xerxes' ? { steps: [] } : {}), busy: false })
      return
    }
    case 'step': {
      const step = mapLocalStep(payload.step, undefined, latestTurnEndMs(sup.messages) + 1)
      patchHubSupervisor({ working: true, steps: upsertLocalStep(sup.steps ?? [], step) })
      return
    }
    case 'status':
      patchHubSupervisor({ working: payload.working, ...(!payload.working || (payload.working && !sup.working) ? { steps: [] } : {}) })
      return
    case 'confirmation': {
      const card = mapLocalConfirmation(payload.confirmation)
      const confirmations = sup.confirmations.some(i => i.id === card.id) ? sup.confirmations.map(i => (i.id === card.id ? card : i)) : [...sup.confirmations, card]
      patchHubSupervisor({ confirmations })
      return
    }
    case 'config': {
      const host = cleanLocalHostname(cur.localHostname) || cleanLocalHostname(hostname()) || 'this-machine'
      $superagent.set({ ...cur, hub: { ...cur.hub, supervisorConfig: buildLocalConfigState(host, payload.config) } })
      return
    }
    case 'tasks': {
      const mapped = mapLocalTasksSnapshot(payload.tasks, cur.hub.workspaces, cur.hub.workspaceOrder)
      $superagent.set({ ...cur, taskRelations: mapped.taskRelations, localTaskMeta: mapped.localTaskMeta, hub: { ...cur.hub, workspaces: mapped.workspaces, workspaceOrder: mapped.workspaceOrder, tasks: mapped.tasks } })
      return
    }
    case 'dots': {
      const list = parseSuperagentDots(payload.dots)
      $superagent.set({ ...cur, dots: { phase: 'ready', list }, ...(cur.activeDotId ? { activeDot: list.find(d => d.id === cur.activeDotId) ?? cur.activeDot ?? null } : {}) })
      return
    }
    case 'inbox': {
      const item = parseSuperagentInboxItem(payload.item)
      const unreadCount = typeof payload.unread_count === 'number' && Number.isFinite(payload.unread_count) ? Math.max(0, Math.floor(payload.unread_count)) : cur.inboxUnread ?? cur.inbox?.unreadCount ?? 0
      const prev = cur.inbox?.list ?? []
      const list = item ? (prev.some(e => e.id === item.id) ? prev.map(e => (e.id === item.id ? item : e)) : [item, ...prev]) : prev
      $superagent.set({ ...cur, inboxUnread: unreadCount, inbox: { phase: 'ready', list, unreadCount } })
      return
    }
  }
}

async function openLocalSuperagent(dotIdOverride?: string | null): Promise<void> {
  const cur = $superagent.get(), targetDotId = dotIdOverride === undefined ? (cur.activeDotId ?? null) : dotIdOverride
  if (!localGateway) {
    $superagent.set({ phase: 'failed', mode: 'local', error: 'Local daemon gateway is not connected. Type /hub to connect to a remote Hub.', hub: cur.hub, ...keepUiFields(cur) })
    return
  }
  $superagent.set({ ...cur, phase: cur.phase === 'open' ? 'open' : 'opening', mode: 'local', activeDotId: targetDotId })
  try {
    const raw = await localGateway.request<LocalSuperagentOpenResponse>('superagent.open', { ...localSessionParams(), ...(targetDotId ? { dot_id: targetDotId } : {}) })
    if (!raw || raw.ok === false) throw new Error(raw?.error || 'Could not open local Superagent.')
    localOpened = true
    const latest = $superagent.get(), host = cleanLocalHostname(raw.hostname) || cleanLocalHostname(hostname()) || 'this-machine', baseHub = initialHubState()
    const workspaces: Record<string, WorkspaceView> = {}, workspaceOrder: string[] = []
    for (const ws of raw.workspaces ?? []) if (ws?.id) { workspaceOrder.push(ws.id); workspaces[ws.id] = { id: ws.id, label: ws.label || ws.id, health: 'online', models: [], efforts: [] } }
    const allAutopilot = mapLocalAutopilotRow(raw.autopilot), mappedMessages = (raw.messages ?? []).map(mapLocalMessage)
    const minStepAt = raw.working === true ? latestTurnEndMs(mappedMessages) + 1 : undefined
    const mappedTasks = mapLocalTasksSnapshot(raw.tasks, workspaces, workspaceOrder)
    const parsedDots = Array.isArray(raw.dots) ? parseSuperagentDots(raw.dots) : undefined
    const activeDot = raw.active_dot !== undefined
      ? (raw.active_dot === null ? null : parseSuperagentDot(raw.active_dot) ?? null)
      : targetDotId ? (parsedDots ?? latest.dots?.list ?? []).find(d => d.id === targetDotId) ?? latest.activeDot ?? null : null
    const nextUnread = typeof raw.inbox_unread === 'number' && Number.isFinite(raw.inbox_unread) ? Math.max(0, Math.floor(raw.inbox_unread)) : latest.inboxUnread
    const hubState: HubState = {
      ...baseHub, connection: { state: 'live' }, workspaces: mappedTasks.workspaces, workspaceOrder: mappedTasks.workspaceOrder, tasks: mappedTasks.tasks,
      machines: { phase: 'ready', list: [{ id: 'local', label: host, health: 'online', readOnly: false, modelsSupported: true, workspaceIds: mappedTasks.workspaceOrder }] },
      supervisor: {
        ...baseHub.supervisor, phase: 'ready', messages: mappedMessages, confirmations: (raw.confirmations ?? []).map(mapLocalConfirmation),
        working: raw.working === true, steps: (raw.steps ?? []).reduce<readonly SupervisorStep[]>((acc, s, i) => upsertLocalStep(acc, mapLocalStep(s, i, minStepAt)), []), busy: false
      },
      supervisorConfig: buildLocalConfigState(host, raw.config),
      autopilot: { ...baseHub.autopilot, phase: 'ready', canEdit: true, ...(allAutopilot ? { all: allAutopilot } : {}) }
    }
    $superagent.set({
      phase: 'open', mode: 'local', localHostname: host, hub: hubState,
      activeDotId: activeDot?.id ?? targetDotId, activeDot, taskRelations: mappedTasks.taskRelations, localTaskMeta: mappedTasks.localTaskMeta,
      ...keepUiFields(latest),
      ...compactObj({
        control: raw.control ? ({ phase: 'ready', data: raw.control } as SuperagentControlView) : undefined,
        dots: parsedDots !== undefined ? ({ phase: 'ready', list: parsedDots } as SuperagentDotsView) : latest.dots,
        inboxUnread: nextUnread, jobs: latest.jobs, memory: latest.memory, schedules: latest.schedules, watches: latest.watches, inbox: latest.inbox
      })
    })
  } catch (error) {
    const latest = $superagent.get()
    $superagent.set({ phase: 'failed', mode: 'local', error: errMsg(error), hub: latest.hub, ...keepUiFields(latest) })
  }
}

export function openSuperagent(open?: Opener): Promise<void> {
  if (open === undefined && effectiveMode() !== 'hub') {
    if (localOpened && $superagent.get().phase === 'open' && $superagent.get().mode === 'local') return Promise.resolve()
    if (opening !== undefined) return opening
    const run = openLocalSuperagent().finally(() => { opening = undefined })
    return (opening = run)
  }
  const resolvedOpener = open ?? defaultOpener
  if (controller !== undefined) { void controller.supervisorOpen(); return Promise.resolve() }
  if (opening !== undefined) return opening
  $superagent.set({ ...$superagent.get(), phase: 'opening', mode: 'hub' })
  const run = (async () => {
    const result = await resolvedOpener()
    if ('error' in result) {
      const cur = $superagent.get()
      $superagent.set({ phase: 'failed', mode: 'hub', error: result.error, hub: cur.hub, ...keepUiFields(cur) })
      return
    }
    link = result
    const store = createHubStore(), activeController = (controller = createHubController({ connection: result.connection, store }))
    const publish = (): void => {
      const cur = $superagent.get()
      $superagent.set({
        phase: 'open', mode: 'hub', hub: store.getSnapshot(), control: activeController.superagentControl.getSnapshot(),
        ...keepUiFields(cur),
        ...compactObj({
          offlineReason: result.offlineReason(), jobs: cur.jobs, memory: cur.memory, schedules: cur.schedules,
          dots: cur.dots, watches: cur.watches, inbox: cur.inbox, inboxUnread: cur.inboxUnread, activeDotId: cur.activeDotId, activeDot: cur.activeDot
        })
      })
    }
    stopStore = store.subscribe(publish); stopControl = activeController.superagentControl.subscribe(publish)
    activeController.start(); publish()
    await activeController.supervisorOpen()
    void activeController.supervisorConfigGet().catch(() => undefined)
    void activeController.machinesList().catch(() => undefined)
    void activeController.loadAutopilot().catch(() => undefined)
    void activeController.superagentControl.load().catch(() => undefined)
  })()
    .catch(error => {
      const cur = $superagent.get()
      $superagent.set({ phase: 'failed', mode: 'hub', error: errMsg(error), hub: cur.hub, ...keepUiFields(cur) })
    })
    .finally(() => { opening = undefined })
  return (opening = run)
}

export async function sendToSuperagent(text: string): Promise<boolean> {
  const trimmed = text.trim()
  if (!trimmed) return false
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    const activeDotId = $superagent.get().activeDotId
    patchHubSupervisor({ busy: true })
    try {
      const res = await localGateway.request<{ ok?: boolean; accepted?: boolean; error?: string }>('superagent.send', { text: trimmed, ...localSessionParams(), ...(activeDotId ? { dot_id: activeDotId } : {}) })
      const accepted = res?.ok !== false && res?.accepted !== false
      const startingFresh = accepted && !$superagent.get().hub.supervisor.working
      patchHubSupervisor({ busy: false, ...(accepted ? { working: true } : {}), ...(startingFresh ? { steps: [] } : {}), ...(accepted ? {} : { error: res?.error || 'Message was not accepted by local Superagent.' }) })
      return accepted
    } catch (error) { patchHubSupervisor({ busy: false, error: errMsg(error) }); return false }
  }
  return controller === undefined ? false : controller.supervisorSend(trimmed)
}

export async function cancelSuperagentTurn(): Promise<boolean> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    try {
      const res = await localGateway.request<{ ok?: boolean; cancelled?: boolean }>('superagent.cancel', {})
      if (res?.cancelled === true) patchHubSupervisor({ working: false, busy: false, steps: [] })
      return res?.cancelled === true
    } catch { return false }
  }
  return controller === undefined ? false : controller.supervisorCancel()
}

export async function loadSuperagentConfig(): Promise<void> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return
    try {
      const res = await localGateway.request<{ ok?: boolean; config?: LocalSuperagentConfigWire | null }>('superagent.config', localSessionParams())
      if (res && res.ok !== false) {
        const cur = $superagent.get()
        $superagent.set({ ...cur, hub: { ...cur.hub, supervisorConfig: buildLocalConfigState(cur.localHostname || hostname(), res.config) } })
      }
    } catch { /* keep existing */ }
    return
  }
  if (!controller) return
  await Promise.all([controller.supervisorConfigGet().catch(() => undefined), controller.machinesList().catch(() => undefined)])
}

export async function loadSuperagentModelOptions(input: SupervisorOptionsInput): Promise<void> {
  if (effectiveMode() !== 'local' && controller) await controller.supervisorConfigOptions(input).catch(() => undefined)
}

export async function saveSuperagentConfig(input: SupervisorConfigInput): Promise<boolean> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    const setCfg = (cfg: LocalSuperagentConfigWire | null, err?: string) => {
      const cur = $superagent.get()
      $superagent.set({ ...cur, hub: { ...cur.hub, supervisorConfig: buildLocalConfigState(cur.localHostname || hostname(), cfg, err) } })
    }
    const prevCfg = (): LocalSuperagentConfigWire | null => {
      const c = $superagent.get().hub.supervisorConfig.config
      return c ? { profile: c.profile, model: c.model, effort: c.effort } : null
    }
    try {
      const res = await localGateway.request<{ ok?: boolean; config?: LocalSuperagentConfigWire | null; error?: string }>('superagent.config', { profile: input.profile, model: input.model, effort: input.effort, ...localSessionParams() })
      if (!res || res.ok === false) { setCfg(prevCfg(), res?.error || 'Could not save local Superagent model.'); return false }
      setCfg(res.config ?? { profile: input.profile, model: input.model, effort: input.effort })
      return true
    } catch (error) { setCfg(prevCfg(), errMsg(error)); return false }
  }
  return controller ? controller.supervisorConfigSet(input).catch(() => false) : false
}

const patchAutopilotAll = (all: AutopilotRow | undefined): void => {
  const cur = $superagent.get()
  $superagent.set({ ...cur, hub: { ...cur.hub, autopilot: { ...cur.hub.autopilot, phase: 'ready', canEdit: true, ...(all ? { all } : {}) } } })
}

export async function loadSuperagentAutopilot(): Promise<void> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return
    try {
      const res = await localGateway.request<{ ok?: boolean; autopilot?: { enabled: boolean; mode: 'auto' | 'observe' } }>('superagent.list', { kind: 'autopilot' })
      patchAutopilotAll(mapLocalAutopilotRow(res?.autopilot))
    } catch { /* keep existing */ }
    return
  }
  if (controller) await controller.loadAutopilot().catch(() => undefined)
}

export async function saveSuperagentAutopilot(input: AutopilotInput): Promise<boolean> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    try {
      const res = await localGateway.request<{ ok?: boolean; autopilot?: { enabled: boolean; mode: 'auto' | 'observe' }; error?: string }>('superagent.control', {
        autopilot: { workspace_id: input.workspaceId, enabled: input.enabled, ...(input.mode ? { mode: input.mode } : {}) }
      })
      if (!res || res.ok === false) return false
      patchAutopilotAll(mapLocalAutopilotRow(res.autopilot ?? { enabled: input.enabled, mode: input.mode ?? 'auto' }))
      return true
    } catch { return false }
  }
  return controller ? controller.setAutopilot(input).catch(() => false) : false
}

export async function loadSuperagentControl(): Promise<void> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return
    try {
      const res = await localGateway.request<{ ok?: boolean; control?: SuperagentControlSnapshot }>('superagent.list', { kind: 'control' })
      if (res?.control) $superagent.set({ ...$superagent.get(), control: { phase: 'ready', data: res.control } })
    } catch (error) { $superagent.set({ ...$superagent.get(), control: { phase: 'error', error: errMsg(error) } }) }
    return
  }
  if (controller) await controller.superagentControl.load().catch(() => undefined)
}

export async function toggleSuperagentPause(paused: boolean): Promise<boolean> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    try {
      const res = await localGateway.request<{ ok?: boolean; control?: SuperagentControlSnapshot }>('superagent.control', { paused })
      if (!res || res.ok === false) return false
      if (res.control) $superagent.set({ ...$superagent.get(), control: { phase: 'ready', data: res.control } })
      return true
    } catch { return false }
  }
  if (!controller) return false
  const client = controller.superagentControl
  if (client.getSnapshot().phase !== 'ready') await client.load().catch(() => undefined)
  return client.save({ paused }).catch(() => false)
}

const requestOptionalHubRpc = (conn: TerminalHubLink['connection'], method: string, params: Record<string, unknown>): Promise<unknown> =>
  (conn.request as (m: string, p?: Record<string, unknown>) => Promise<unknown>)(method, params)

async function loadListResource<T>(opts: {
  localKind: string; hubMethod: string; allowUnsupported: boolean
  previous: () => readonly T[]; parse: (raw: unknown) => readonly T[]
  apply: (state: { readonly phase: 'loading' | 'ready' | 'unsupported' | 'error'; readonly list: readonly T[]; readonly error?: string }) => void
}): Promise<void> {
  const prev = opts.previous(), isLocal = effectiveMode() === 'local'
  if (isLocal && !localGateway) { opts.apply({ phase: 'error', list: prev, error: 'Local daemon gateway is not connected.' }); return }
  if (!isLocal && !link) { opts.apply({ phase: 'error', list: prev, error: 'Not connected to the Hub.' }); return }
  opts.apply({ phase: 'loading', list: prev })
  try {
    const raw = isLocal ? await localGateway!.request('superagent.list', { kind: opts.localKind }) : await requestOptionalHubRpc(link!.connection, opts.hubMethod, {})
    opts.apply({ phase: 'ready', list: opts.parse(raw) })
  } catch (error) {
    if (opts.allowUnsupported && isUnsupportedSuperagentRpc(error)) { opts.apply({ phase: 'unsupported', list: [] }); return }
    opts.apply({ phase: 'error', list: prev, error: errMsg(error) })
  }
}

const patchInbox = (inbox: SuperagentInboxView): void => $superagent.set({ ...$superagent.get(), inbox, inboxUnread: inbox.unreadCount })

export const loadSuperagentJobs = (): Promise<void> => loadListResource({
  localKind: 'jobs', hubMethod: 'supervisor.jobs.list', allowUnsupported: false,
  previous: () => $superagent.get().jobs?.list ?? [], parse: parseSuperagentJobs,
  apply: s => $superagent.set({ ...$superagent.get(), jobs: s as SuperagentJobsView })
})

export const loadSuperagentMemory = (): Promise<void> => loadListResource({
  localKind: 'memory', hubMethod: 'supervisor.memory.list', allowUnsupported: true,
  previous: () => $superagent.get().memory?.list ?? [], parse: parseSuperagentMemory,
  apply: memory => $superagent.set({ ...$superagent.get(), memory })
})

export const loadSuperagentSchedules = (): Promise<void> => loadListResource({
  localKind: 'schedules', hubMethod: 'supervisor.schedules.list', allowUnsupported: true,
  previous: () => $superagent.get().schedules?.list ?? [], parse: parseSuperagentSchedules,
  apply: schedules => $superagent.set({ ...$superagent.get(), schedules })
})

export async function loadSuperagentMemoryAndSchedules(): Promise<void> {
  await Promise.all([loadSuperagentMemory(), loadSuperagentSchedules(), loadSuperagentWatches()])
}

export const loadSuperagentDots = (): Promise<void> => loadListResource({
  localKind: 'dots', hubMethod: 'supervisor.dots.list', allowUnsupported: true,
  previous: () => $superagent.get().dots?.list ?? [], parse: parseSuperagentDots,
  apply: dots => $superagent.set({ ...$superagent.get(), dots })
})

export const loadSuperagentWatches = (): Promise<void> => loadListResource({
  localKind: 'watches', hubMethod: 'supervisor.watches.list', allowUnsupported: true,
  previous: () => $superagent.get().watches?.list ?? [], parse: parseSuperagentWatches,
  apply: watches => $superagent.set({ ...$superagent.get(), watches })
})

export async function loadSuperagentInbox(): Promise<void> {
  const cur = $superagent.get(), prev = cur.inbox?.list ?? [], prevUnread = cur.inbox?.unreadCount ?? cur.inboxUnread ?? 0, isLocal = effectiveMode() === 'local'
  if (isLocal && !localGateway) { patchInbox({ phase: 'error', list: prev, unreadCount: prevUnread, error: 'Local daemon gateway is not connected.' }); return }
  if (!isLocal && !link) { patchInbox({ phase: 'error', list: prev, unreadCount: prevUnread, error: 'Not connected to the Hub.' }); return }
  patchInbox({ phase: 'loading', list: prev, unreadCount: prevUnread })
  try {
    const raw = isLocal ? await localGateway!.request('superagent.list', { kind: 'inbox' }) : await requestOptionalHubRpc(link!.connection, 'supervisor.inbox.list', {})
    const { items, unreadCount } = parseSuperagentInbox(raw)
    patchInbox({ phase: 'ready', list: items, unreadCount })
  } catch (error) {
    if (isUnsupportedSuperagentRpc(error)) { patchInbox({ phase: 'unsupported', list: [], unreadCount: 0 }); return }
    patchInbox({ phase: 'error', list: prev, unreadCount: prevUnread, error: errMsg(error) })
  }
}

export async function selectSuperagentDot(dotIdOrName: string | null): Promise<boolean> {
  const trimmed = dotIdOrName?.trim() ?? ''
  const toMain = !trimmed || trimmed.toLowerCase() === 'main' || trimmed.toLowerCase() === 'superagent'
  let matched: SuperagentDotEntry | undefined
  if (!toMain) {
    let dots = $superagent.get().dots?.list ?? []
    matched = dots.find(d => d.id === trimmed || d.name.toLowerCase() === trimmed.toLowerCase())
    if (!matched && dots.length === 0) {
      await loadSuperagentDots()
      dots = $superagent.get().dots?.list ?? []
      matched = dots.find(d => d.id === trimmed || d.name.toLowerCase() === trimmed.toLowerCase())
    }
  }
  const resolvedId = toMain ? null : (matched?.id ?? trimmed)
  $superagent.set({ ...$superagent.get(), pane: 'chat', picker: null, activeDotId: resolvedId, activeDot: toMain ? null : (matched ?? null) })
  if (effectiveMode() === 'local' && localGateway) { localOpened = false; await openLocalSuperagent(resolvedId) }
  setSuperagentNotice(undefined)
  return true
}

export async function controlSuperagentDot(id: string, action: 'pause' | 'resume' | 'retire' | 'wake_now'): Promise<boolean> {
  if (effectiveMode() !== 'local') { setSuperagentNotice('Dot controls are supported in local mode (/local).'); return false }
  if (!localGateway) return false
  try {
    const res = await localGateway.request<{ ok?: boolean; dots?: readonly LocalSuperagentDotWire[]; error?: string }>('superagent.control', { dot: { id, action } })
    if (!res || res.ok === false) { setSuperagentNotice(res?.error || `Could not ${action} agent ${id}.`); return false }
    if (Array.isArray(res.dots)) $superagent.set({ ...$superagent.get(), dots: { phase: 'ready', list: parseSuperagentDots(res.dots) } })
    else await loadSuperagentDots()
    setSuperagentNotice(`${action === 'wake_now' ? 'Wake triggered' : `Agent ${action}d`}.`)
    return true
  } catch (error) { setSuperagentNotice(errMsg(error)); return false }
}

export async function controlSuperagentWatch(id: string, action: 'toggle' | 'remove' | 'check_now', enabled?: boolean): Promise<boolean> {
  if (effectiveMode() !== 'local') { setSuperagentNotice('World Watcher controls are supported in local mode (/local).'); return false }
  if (!localGateway) return false
  try {
    const res = await localGateway.request<{ ok?: boolean; error?: string }>('superagent.control', { watch: { id, action, ...(enabled === undefined ? {} : { enabled }) } })
    if (!res || res.ok === false) { setSuperagentNotice(res?.error || `Could not update watcher ${id}.`); return false }
    await loadSuperagentWatches()
    setSuperagentNotice(action === 'check_now' ? 'Watcher check completed.' : action === 'remove' ? 'Watcher removed.' : enabled ? 'Watcher resumed.' : 'Watcher paused.')
    return true
  } catch (error) { setSuperagentNotice(errMsg(error)); return false }
}

export async function markSuperagentInboxRead(id?: string): Promise<boolean> {
  const apply = (reported?: number): void => {
    const nextList = ($superagent.get().inbox?.list ?? []).map(i => (!id || i.id === id ? { ...i, read: true } : i))
    const unreadCount = typeof reported === 'number' && Number.isFinite(reported) ? Math.max(0, Math.floor(reported)) : nextList.filter(i => !i.read).length
    patchInbox({ phase: 'ready', list: nextList, unreadCount })
  }
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    try {
      const res = await localGateway.request<{ ok?: boolean; unread_count?: number }>('superagent.control', { inbox_read: id ?? 'all' })
      if (!res || res.ok === false) return false
      apply(res.unread_count); return true
    } catch { return false }
  }
  if (!link) return false
  try {
    const res = (await requestOptionalHubRpc(link.connection, 'supervisor.inbox.mark_read', id ? { id } : { all: true })) as { unread_count?: number } | null
    apply(res?.unread_count); return true
  } catch { return false }
}

export async function respondToSuperagentCard(confirmationId: string, decision: 'confirm' | 'cancel'): Promise<void> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return
    try {
      const res = await localGateway.request<{ ok?: boolean; state?: string }>('superagent.respond', { confirmation_id: confirmationId, decision })
      if (res?.state) {
        const valid: SupervisorConfirmation['state'] =
          res.state === 'confirmed' || res.state === 'cancelled' || res.state === 'expired' || res.state === 'failed'
            ? res.state : decision === 'confirm' ? 'confirmed' : 'cancelled'
        patchHubSupervisor({ confirmations: $superagent.get().hub.supervisor.confirmations.map(c => (c.id === confirmationId ? { ...c, state: valid } : c)) })
      }
    } catch { /* leave card intact */ }
    return
  }
  if (controller) await controller.supervisorRespond(confirmationId, decision)
}

export function retrySuperagent(): Promise<void> {
  if (effectiveMode() === 'local') { localOpened = false; return openSuperagent() }
  if (controller) { controller.reconnectNow(); return Promise.resolve() }
  const cur = $superagent.get()
  $superagent.set({ phase: 'idle', mode: 'hub', hub: cur.hub, ...keepUiFields(cur) })
  return openSuperagent()
}

export interface LocalMachineDetectContext { readonly hostname?: string; readonly cwd?: string }
const normalizeHost = (v: string): string => v.trim().toLowerCase().replace(/\.local$/i, '')

export function detectLocalMachineId(machines: readonly MachineView[], workspaces: Readonly<Record<string, WorkspaceView>>, ctx?: LocalMachineDetectContext): string | undefined {
  if (!machines.length) return undefined
  const rawHost = (ctx?.hostname ?? hostname()).trim().toLowerCase(), shortHost = normalizeHost(rawHost)
  const rawCwd = (ctx?.cwd ?? process.cwd()).trim(), cwdBase = rawCwd ? basename(rawCwd).toLowerCase() : ''
  for (const pool of [machines.filter(m => m.health === 'online' && m.modelsSupported), machines]) {
    if (!pool.length) continue
    if (shortHost) {
      const hit = pool.find(m => {
        const idN = normalizeHost(m.id), lblN = normalizeHost(m.label)
        return idN === shortHost || lblN === shortHost || m.id.toLowerCase() === rawHost || m.label.toLowerCase() === rawHost || (shortHost.length >= 3 && (lblN.startsWith(shortHost) || idN.startsWith(shortHost)))
      })
      if (hit) return hit.id
    }
    const local = pool.find(m => m.id.toLowerCase() === 'local' || m.label.toLowerCase() === 'local')
    if (local) return local.id
    if (cwdBase) {
      const byWs = pool.find(m => m.id.toLowerCase() === cwdBase || m.workspaceIds.some(id => workspaces[id]?.label.trim().toLowerCase() === cwdBase))
      if (byWs) return byWs.id
    }
  }
  return undefined
}

const MODEL_FAILURE_RE = /could not reach its model|not logged in|model.*(?:failed|error|unreachable|offline)|XERXES stopped:.*(?:model|auth|login|unreachable|offline)/i

export function hasSupervisorModelFailure(view: SuperagentView): boolean {
  const sup = view.hub.supervisor
  if (sup.error && MODEL_FAILURE_RE.test(sup.error)) return true
  const last = sup.messages.at(-1)
  return Boolean(last && (last.role === 'system' || last.role === 'xerxes') && MODEL_FAILURE_RE.test(last.text))
}

export interface SuperagentSlashSpec { readonly name: string; readonly usage: string; readonly description: string }

export const SUPERAGENT_SLASH_COMMANDS: readonly SuperagentSlashSpec[] = [
  { name: 'model', usage: '/model [filter]', description: 'pick XERXES provider profile and model' },
  { name: 'effort', usage: '/effort [level|default]', description: 'set or pick XERXES thinking effort' },
  { name: 'reasoning', usage: '/reasoning [level|default]', description: 'alias for /effort' },
  { name: 'agents', usage: '/agents', description: 'switch to persistent child Agents (Dots) tab' },
  { name: 'dots', usage: '/dots', description: 'alias for /agents' },
  { name: 'agent', usage: '/agent <name|main>', description: 'chat directly with a child Dot or return to main' },
  { name: 'watches', usage: '/watches', description: 'view Memory, Schedules & World Watchers tab' },
  { name: 'inbox', usage: '/inbox', description: 'switch to proactive Inbox briefings & alerts tab' },
  { name: 'briefing', usage: '/briefing', description: 'ask Superagent for a live executive briefing' },
  { name: 'local', usage: '/local', description: 'run Superagent locally on this machine' },
  { name: 'hub', usage: '/hub', description: 'connect Superagent to your remote Hub' },
  { name: 'autopilot', usage: '/autopilot [on|off|observe|status] [ws|*]', description: 'inspect or toggle Autopilot across workspaces' },
  { name: 'safety', usage: '/safety [pause|resume|status]', description: 'inspect limits/usage or pause/resume XERXES' },
  { name: 'chat', usage: '/chat', description: 'switch to Chat tab' },
  { name: 'jobs', usage: '/jobs', description: 'switch to Jobs tab' },
  { name: 'memory', usage: '/memory', description: 'switch to Memory & Watches tab' },
  { name: 'schedules', usage: '/schedules', description: 'switch to Memory & Watches tab' },
  { name: 'fleet', usage: '/fleet', description: 'switch to Fleet tab' },
  { name: 'help', usage: '/help', description: 'show Superagent slash commands' }
] as const

export function filterSuperagentSlashCommands(draft: string): readonly SuperagentSlashSpec[] {
  if (!draft.startsWith('/') || /\s/.test(draft)) return []
  const q = draft.slice(1).toLowerCase()
  if (!q) return SUPERAGENT_SLASH_COMMANDS
  const prefix = SUPERAGENT_SLASH_COMMANDS.filter(c => c.name.startsWith(q))
  return prefix.length ? prefix : SUPERAGENT_SLASH_COMMANDS.filter(c => c.name.includes(q) || c.description.toLowerCase().includes(q))
}

function summarizeAutopilot(view: SuperagentView): string {
  const ap = view.hub.autopilot
  if (ap.unsupported) return 'Autopilot is not supported by this Hub.'
  if (ap.error) return `Autopilot error: ${ap.error}`
  const parts = [...(ap.all?.active ? [`All workspaces ON (${ap.all.mode})`] : []), ...ap.rows.filter(r => r.active && !r.viaAll).map(r => `${r.label || r.workspaceId} ON (${r.mode})`)]
  return parts.length ? `Autopilot: ${parts.join(' · ')}` : ap.phase === 'idle' ? 'Autopilot status loading…' : 'Autopilot: off across all workspaces.'
}

function summarizeSafety(view: SuperagentView): string {
  const c = view.control
  if (!c || c.phase === 'idle' || c.phase === 'loading') return 'Safety controls loading…'
  if (c.phase === 'error' && !c.data) return `Safety: ${c.error ?? 'unavailable'}`
  if (!c.data) return 'Safety controls unavailable.'
  return `Safety: ${c.data.killed ? 'KILLED' : c.data.paused ? 'PAUSED' : 'active'} · actions ${c.data.usage.actions} · wakes ${c.data.usage.wakes} · calls ${c.data.usage.modelCalls}`
}

const PANE_COMMANDS: Readonly<Record<string, readonly [SuperagentPane, (() => Promise<void>)?]>> = {
  chat: ['chat'], agents: ['agents', loadSuperagentDots], dots: ['agents', loadSuperagentDots],
  jobs: ['jobs', loadSuperagentJobs], memory: ['memory', loadSuperagentMemoryAndSchedules],
  schedules: ['memory', loadSuperagentMemoryAndSchedules], watches: ['memory', loadSuperagentMemoryAndSchedules],
  inbox: ['inbox', loadSuperagentInbox], fleet: ['fleet']
}

export async function runSuperagentSlashCommand(rawInput: string): Promise<boolean> {
  const trimmed = rawInput.trim()
  if (!trimmed.startsWith('/')) return false
  const body = trimmed.slice(1).trim()
  if (!body) return false
  const sp = body.search(/\s/), cmd = (sp === -1 ? body : body.slice(0, sp)).toLowerCase(), rest = sp === -1 ? '' : body.slice(sp + 1).trim()

  if (cmd === 'local' || cmd === 'hub') {
    await switchSuperagentMode(cmd)
    setSuperagentNotice(cmd === 'local' ? 'Running Superagent locally on this machine.' : 'Connected to remote Hub Superagent. Type /local to switch back.')
    return true
  }
  if (cmd === 'model') { setSuperagentPane('chat'); setSuperagentNotice(undefined); setSuperagentPicker('model', rest); void loadSuperagentConfig(); return true }
  if (cmd === 'effort' || cmd === 'reasoning') {
    const saved = $superagent.get().hub.supervisorConfig.config
    if (!saved) { setSuperagentPane('chat'); setSuperagentNotice("Choose XERXES's model first with /model."); setSuperagentPicker('model'); void loadSuperagentConfig(); return true }
    if (!rest) { setSuperagentPane('chat'); setSuperagentNotice(undefined); setSuperagentPicker('effort'); return true }
    const l = rest.toLowerCase(), effort = l === 'default' || l === 'none' || l === 'off' ? null : rest
    const ok = await saveSuperagentConfig({ machineId: saved.machineId, profile: saved.profile, model: saved.model, effort })
    const err = $superagent.get().hub.supervisorConfig.saveError
    setSuperagentNotice(ok ? `XERXES thinking effort set to ${effort ?? 'default'}.` : err ? `Could not set effort: ${err}` : 'Could not update XERXES effort.')
    return true
  }
  if (cmd === 'autopilot') {
    const tokens = rest ? rest.split(/\s+/) : [], sub = (tokens[0] ?? 'status').toLowerCase(), target = tokens[1]?.trim() || '*'
    const label = target === '*' ? 'all workspaces' : target
    if (sub === 'status' || sub === '') { await loadSuperagentAutopilot(); setSuperagentNotice(summarizeAutopilot($superagent.get())); return true }
    if (sub === 'on' || sub === 'auto' || sub === 'observe') {
      const mode: 'auto' | 'observe' = sub === 'observe' ? 'observe' : 'auto'
      const ok = await saveSuperagentAutopilot({ workspaceId: target, enabled: true, mode })
      const err = $superagent.get().hub.autopilot.saveError
      setSuperagentNotice(ok ? `Autopilot enabled (${mode}) for ${label}.` : err ? `Autopilot refused: ${err}` : 'Could not enable Autopilot.')
      return true
    }
    if (sub === 'off' || sub === 'disable') {
      const ok = await saveSuperagentAutopilot({ workspaceId: target, enabled: false })
      const err = $superagent.get().hub.autopilot.saveError
      setSuperagentNotice(ok ? `Autopilot turned off for ${label}.` : err ? `Autopilot refused: ${err}` : 'Could not turn off Autopilot.')
      return true
    }
    setSuperagentNotice('Usage: /autopilot [on|off|observe|status] [workspace_id|*]')
    return true
  }
  if (cmd === 'safety') {
    const sub = (rest.split(/\s+/)[0] ?? 'status').toLowerCase()
    if (sub === 'status' || sub === '') { await loadSuperagentControl(); setSuperagentNotice(summarizeSafety($superagent.get())); return true }
    if (sub === 'pause' || sub === 'resume' || sub === 'unpause') {
      const pause = sub === 'pause', ok = await toggleSuperagentPause(pause)
      setSuperagentNotice(ok ? (pause ? 'XERXES paused. Type /safety resume to continue.' : 'XERXES resumed.') : ($superagent.get().control?.error ?? `Could not ${pause ? 'pause' : 'resume'} XERXES.`))
      return true
    }
    setSuperagentNotice(sub === 'kill' ? 'Kill requires explicit owner confirmation in Hub/Desktop safety controls; use /safety pause here.' : 'Usage: /safety [pause|resume|status]')
    return true
  }
  if (cmd === 'agent') {
    if (rest) { await selectSuperagentDot(rest); return true }
    setSuperagentPicker(null); setSuperagentPane('agents'); setSuperagentNotice(undefined); void loadSuperagentDots(); return true
  }
  if (cmd === 'briefing') {
    setSuperagentPicker(null); setSuperagentPane('chat'); setSuperagentNotice(undefined)
    void sendToSuperagent('Generate a concise executive briefing covering active Dots, jobs, world watchers, fleet health, and unread inbox items.')
    return true
  }
  if (cmd === 'help') {
    setSuperagentNotice('Commands: /model, /effort, /agents (/dots), /agent <name|main>, /watches, /inbox, /briefing, /local, /hub, /autopilot, /safety, /jobs, /memory, /fleet')
    return true
  }
  const paneEntry = PANE_COMMANDS[cmd]
  if (paneEntry) { setSuperagentPicker(null); setSuperagentPane(paneEntry[0]); setSuperagentNotice(undefined); void paneEntry[1]?.(); return true }
  setSuperagentNotice(`Unknown Superagent command "/${cmd}". Type /help for available commands.`)
  return true
}

export function disposeSuperagent(): void {
  teardownHubConnection(); localOpened = false; opening = undefined
  $superagent.set({ phase: 'idle', mode: 'local', pane: 'chat', hub: initialHubState() })
}
