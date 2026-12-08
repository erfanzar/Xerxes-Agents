// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * One superagent cockpit session for the whole TUI process.
 *
 * Runs **local-first** on this machine via the local Bun daemon's
 * `superagent.*` RPCs by default (using all local provider profiles and local
 * workspaces with zero remote Hub required). Users can switch explicitly to a
 * remote Hub via `/hub` and back via `/local`.
 */

import { hostname } from 'node:os'
import { basename } from 'node:path'

import { atom } from 'nanostores'

import {
  createHubController,
  type AutopilotInput,
  type HubController,
  type SupervisorConfigInput,
  type SupervisorOptionsInput
} from '../../client/hubController.js'
import type { SupervisorConfirmation, SupervisorMessage, SupervisorStep } from '../../client/hubParsers.js'
import { createHubStore, initialHubState, type HubState } from '../../client/hubStore.js'
import type { AutopilotRow, MachineView, TaskSummary, WorkspaceView } from '../../client/hubTypes.js'
import type { SuperagentControlSnapshot, SuperagentControlView } from '../../client/superagentControl.js'
import { NO_ACTIVITY, type TaskActivity, type TaskStatus } from '../../client/taskTypes.js'
import type {
  LocalSuperagentDotWire,
  LocalSuperagentEventPayload,
  LocalSuperagentStepPayload,
  LocalSuperagentTaskRelation,
  LocalSuperagentTaskSnapshot
} from '../gatewayTypes.js'

import { openTerminalHubLink, type TerminalHubLink, type TerminalHubLinkDeps } from './hubLink.js'
import {
  isUnsupportedSuperagentRpc,
  parseSuperagentDot,
  parseSuperagentDots,
  parseSuperagentInbox,
  parseSuperagentInboxItem,
  parseSuperagentJobs,
  parseSuperagentMemory,
  parseSuperagentSchedules,
  parseSuperagentWatches,
  type SuperagentDotEntry,
  type SuperagentInboxEntry,
  type SuperagentJob,
  type SuperagentMemoryEntry,
  type SuperagentScheduleEntry,
  type SuperagentWatchEntry
} from './jobs.js'

export type SuperagentMode = 'local' | 'hub'
export type SuperagentLinkPhase = 'idle' | 'opening' | 'open' | 'failed'
export type SuperagentPane = 'chat' | 'agents' | 'jobs' | 'memory' | 'inbox' | 'fleet'
export type SuperagentPickerMode = 'model' | 'effort'

export interface LocalSuperagentGateway {
  request<T = unknown>(method: string, params?: Record<string, unknown>): Promise<T>
}

export interface SuperagentDotsView {
  readonly phase: 'idle' | 'loading' | 'ready' | 'unsupported' | 'error'
  readonly list: readonly SuperagentDotEntry[]
  readonly error?: string
}

export interface SuperagentWatchesView {
  readonly phase: 'idle' | 'loading' | 'ready' | 'unsupported' | 'error'
  readonly list: readonly SuperagentWatchEntry[]
  readonly error?: string
}

export interface SuperagentInboxView {
  readonly phase: 'idle' | 'loading' | 'ready' | 'unsupported' | 'error'
  readonly list: readonly SuperagentInboxEntry[]
  readonly unreadCount: number
  readonly error?: string
}

export interface SuperagentJobsView {
  readonly phase: 'idle' | 'loading' | 'ready' | 'error'
  readonly list: readonly SuperagentJob[]
  readonly error?: string
}

export interface SuperagentMemoryView {
  readonly phase: 'idle' | 'loading' | 'ready' | 'unsupported' | 'error'
  readonly list: readonly SuperagentMemoryEntry[]
  readonly error?: string
}

export interface SuperagentSchedulesView {
  readonly phase: 'idle' | 'loading' | 'ready' | 'unsupported' | 'error'
  readonly list: readonly SuperagentScheduleEntry[]
  readonly error?: string
}

export type SuperagentTaskRelationKind = LocalSuperagentTaskRelation

export interface SuperagentTaskRelation {
  readonly kind: SuperagentTaskRelationKind
  readonly touchedAt?: number
}

export interface SuperagentLocalTaskMeta {
  readonly activity?: string
  readonly rawStatus?: LocalSuperagentTaskSnapshot['status']
}

export interface SuperagentRosterSession {
  readonly key: string
  readonly id: string
  readonly shortId: string
  readonly workspaceId: string
  readonly workspaceLabel: string
  readonly title: string
  readonly status: 'working' | 'waiting' | 'blocked' | 'done' | 'failed'
  readonly model: string
  readonly activity?: string
  readonly activeSubagents: number
  readonly totalSubagents: number
  readonly pendingCount: number
  readonly updatedAt: string
  readonly relation?: SuperagentTaskRelationKind
  readonly touchedAt?: number
}

export interface SuperagentView {
  readonly phase: SuperagentLinkPhase
  /** Active runtime mode: `'local'` (default, on this machine) or `'hub'` (remote Hub). */
  readonly mode?: SuperagentMode
  /** Hostname reported by the local daemon in `'local'` mode. */
  readonly localHostname?: string
  /** Active cockpit tab; defaults to `'chat'` when omitted. */
  readonly pane?: SuperagentPane
  /** Active inline picker inside the overlay (`'model'` or `'effort'`). */
  readonly picker?: SuperagentPickerMode | null
  /** Optional initial filter text when opening the inline model picker. */
  readonly pickerFilter?: string
  /** Transient inline feedback line for Superagent slash commands. */
  readonly notice?: string
  /** Set when the link could not be opened (no Hub saved, unreadable settings, or local daemon error). */
  readonly error?: string
  /** Why the last sign-in failed while reconnecting. */
  readonly offlineReason?: string
  readonly hub: HubState
  /** Active child Dot thread id (`null`/`undefined` = main Superagent thread). */
  readonly activeDotId?: string | null
  /** Active child Dot metadata when chatting with a child Dot. */
  readonly activeDot?: SuperagentDotEntry | null
  /** Superagent interaction relations keyed by `${workspaceId}:${taskId}` (and/or `taskId`). */
  readonly taskRelations?: Readonly<Record<string, SuperagentTaskRelation>>
  /** Local task fidelity metadata (exact raw status & live activity label). */
  readonly localTaskMeta?: Readonly<Record<string, SuperagentLocalTaskMeta>>
  /** Safety & daily budget controls (`controller.superagentControl` or local daemon `superagent.control`). */
  readonly control?: SuperagentControlView
  /** Persistent self-spawning child Superagents ("Dots"). */
  readonly dots?: SuperagentDotsView
  /** The owner's jobs (`supervisor.jobs.list` / `superagent.list`); absent until first loaded. */
  readonly jobs?: SuperagentJobsView
  /** Cross-workspace operator memory; optional on older Hubs. */
  readonly memory?: SuperagentMemoryView
  /** Recurring cron schedules; optional on older Hubs. */
  readonly schedules?: SuperagentSchedulesView
  /** Zero-cost model-free World Watchers. */
  readonly watches?: SuperagentWatchesView
  /** Proactive Inbox (briefings, alerts, decisions, results). */
  readonly inbox?: SuperagentInboxView
  /** Top-level unread Inbox badge count hydrated from `superagent.open` and live `inbox` events. */
  readonly inboxUnread?: number
}

interface LocalSuperagentConfigWire {
  readonly profile: string
  readonly model: string
  readonly effort: string | null
}

interface LocalSuperagentOpenResponse {
  readonly ok?: boolean
  readonly error?: string
  readonly hostname?: string
  readonly config?: LocalSuperagentConfigWire | null
  readonly messages?: readonly {
    readonly id: string
    readonly role: 'user' | 'xerxes' | 'system'
    readonly text: string
    readonly created_at: number
    readonly author_name?: string
  }[]
  readonly confirmations?: readonly {
    readonly id: string
    readonly tool: string
    readonly summary: string
    readonly targets: readonly string[]
    readonly state: string
    readonly expires_at: number
  }[]
  readonly working?: boolean
  readonly steps?: readonly LocalSuperagentStepPayload[]
  readonly workspaces?: readonly {
    readonly id: string
    readonly label: string
    readonly health?: string
    readonly project_dir?: string
    readonly session_count?: number
  }[]
  readonly tasks?: readonly LocalSuperagentTaskSnapshot[]
  readonly dots?: readonly LocalSuperagentDotWire[]
  readonly active_dot?: LocalSuperagentDotWire | null
  readonly inbox_unread?: number
  readonly autopilot?: { readonly enabled: boolean; readonly mode: 'auto' | 'observe' }
  readonly control?: SuperagentControlSnapshot
}

export const $superagent = atom<SuperagentView>({ phase: 'idle', mode: 'local', pane: 'chat', hub: initialHubState() })

let link: TerminalHubLink | undefined
let controller: HubController | undefined
let opening: Promise<void> | undefined
let stopStore: (() => void) | undefined
let stopControl: (() => void) | undefined
let localGateway: LocalSuperagentGateway | undefined
let localSessionKeyGetter: (() => string | undefined) | undefined
let localOpened = false
let localStepSeq = 0

type Opener = (deps?: TerminalHubLinkDeps) => Promise<TerminalHubLink | { readonly error: string }>

let defaultOpener: Opener = openTerminalHubLink
let customOpenerInstalled = false

/** Bind (or unbind) the live local Bun daemon gateway for local-first Superagent execution. */
export function bindLocalSuperagentGateway(
  gw: LocalSuperagentGateway | undefined,
  getSessionKey?: () => string | undefined
): void {
  if (localGateway !== gw) {
    localOpened = false
  }
  localGateway = gw
  localSessionKeyGetter = getSessionKey
}

/** Tests inject an offline Hub link opener; `undefined` restores the real Hub link. */
export function setSuperagentOpener(open: Opener | undefined): void {
  defaultOpener = open ?? openTerminalHubLink
  customOpenerInstalled = open !== undefined
}

function effectiveMode(view: SuperagentView = $superagent.get()): SuperagentMode {
  if (view.mode === 'hub') return 'hub'
  if (customOpenerInstalled && !localGateway) return 'hub'
  return 'local'
}

function localSessionParams(): Record<string, unknown> {
  const key = localSessionKeyGetter?.()?.trim()
  return key ? { session_key: key } : {}
}

/** Strip trailing `.local` suffix from mDNS hostnames for clean UI display. */
export function cleanLocalHostname(raw: string | undefined): string {
  return (raw ?? '').trim().replace(/\.local$/i, '')
}

/** Format `profile/model` without duplicating the prefix when `model` already starts with `${profile}/`. */
export function formatSuperagentModelLabel(profile: string | undefined, model: string): string {
  const cleanModel = model.trim()
  const cleanProfile = profile?.trim() ?? ''
  if (!cleanProfile) return cleanModel
  if (cleanModel.toLowerCase().startsWith(`${cleanProfile.toLowerCase()}/`)) {
    return cleanModel
  }
  return `${cleanProfile}/${cleanModel}`
}

function isoFromMs(value: number | string | undefined): string {
  if (typeof value === 'number' && Number.isFinite(value)) {
    return new Date(value).toISOString()
  }
  if (typeof value === 'string' && value.trim()) return value.trim()
  return new Date().toISOString()
}

function mapLocalMessage(raw: {
  readonly id: string
  readonly role: 'user' | 'xerxes' | 'system'
  readonly text: string
  readonly created_at: number
  readonly author_name?: string
}): SupervisorMessage {
  return {
    id: raw.id,
    role: raw.role,
    text: raw.text,
    at: isoFromMs(raw.created_at),
    source: 'text',
    ...(raw.author_name ? { author: raw.author_name } : {})
  }
}

function mapLocalConfirmation(raw: {
  readonly id: string
  readonly tool: string
  readonly summary: string
  readonly targets: readonly string[]
  readonly state: string
  readonly expires_at: number
}): SupervisorConfirmation {
  const validState =
    raw.state === 'pending' ||
    raw.state === 'confirming' ||
    raw.state === 'confirmed' ||
    raw.state === 'cancelled' ||
    raw.state === 'expired' ||
    raw.state === 'failed'
      ? raw.state
      : 'pending'
  return {
    id: raw.id,
    tool: raw.tool,
    summary: raw.summary,
    targets: [...(raw.targets ?? [])],
    state: validState,
    ...(Number.isFinite(raw.expires_at) ? { expiresAt: isoFromMs(raw.expires_at) } : {})
  }
}

function latestTurnEndMs(messages: readonly SupervisorMessage[]): number {
  let latest = 0
  for (const msg of messages) {
    if (msg.role === 'xerxes' || (msg.role === 'system' && msg.text.startsWith('XERXES stopped'))) {
      const parsed = Date.parse(msg.at)
      if (Number.isFinite(parsed) && parsed > latest) latest = parsed
    }
  }
  return latest
}

const LOCAL_STEP_LIMIT = 64

function mapLocalStep(raw: LocalSuperagentStepPayload, index?: number, minAtMs?: number): SupervisorStep {
  const rawAt = typeof raw.at === 'number' && Number.isFinite(raw.at) && raw.at > 0 ? raw.at : Date.now()
  const atMs = minAtMs !== undefined ? Math.max(rawAt, minAtMs) : rawAt
  const id = raw.id?.trim() || `local-step-${index ?? ++localStepSeq}`
  const tool = raw.tool?.trim() || undefined
  const kind: SupervisorStep['kind'] =
    raw.kind === 'tool' ? 'tool' : raw.kind === 'say' ? 'say' : tool ? 'tool' : 'say'
  const state: SupervisorStep['state'] =
    raw.state === 'running' || raw.state === 'done' || raw.state === 'error' ? raw.state : 'done'
  return {
    id,
    turnId: 'local',
    kind,
    text: raw.text,
    ...(tool ? { tool } : {}),
    state,
    at: isoFromMs(atMs)
  }
}

function upsertLocalStep(steps: readonly SupervisorStep[], incoming: SupervisorStep): readonly SupervisorStep[] {
  const existingIdx = steps.findIndex(step => step.id === incoming.id)
  if (existingIdx >= 0) {
    const existing = steps[existingIdx]!
    const merged: SupervisorStep = {
      ...existing,
      ...incoming,
      ...((incoming.tool ?? existing.tool) ? { tool: incoming.tool ?? existing.tool } : {})
    }
    const next = [...steps]
    next[existingIdx] = merged
    return next.slice(-LOCAL_STEP_LIMIT)
  }
  return [...steps, incoming].slice(-LOCAL_STEP_LIMIT)
}

export type CompactSuperagentStepItem =
  | {
      readonly kind: 'say'
      readonly id: string
      readonly text: string
    }
  | {
      readonly kind: 'tool_single'
      readonly id: string
      readonly text: string
      readonly state: 'done' | 'error'
    }
  | {
      readonly kind: 'tool_group'
      readonly id: string
      readonly total: number
      readonly failedCount: number
      readonly summary: string
    }

export interface CompactSuperagentLiveSteps {
  readonly items: readonly CompactSuperagentStepItem[]
  readonly activeText?: string
}

/** Map a Superagent tool name (or fallback label text) to a crisp human verb/noun for collapsed tool counts. */
export function shortSuperagentToolVerb(step: Pick<SupervisorStep, 'tool' | 'text'>): string {
  const rawTool = (step.tool ?? '').trim().toLowerCase()
  if (rawTool) {
    if (rawTool === 'web_search' || rawTool === 'tasks_search' || rawTool === 'task_search' || rawTool.includes('search')) return 'search'
    if (rawTool === 'web_fetch' || rawTool.includes('fetch')) return 'fetch'
    if (rawTool.startsWith('github') || rawTool.includes('github')) return 'github'
    if (rawTool === 'workspace_glob' || rawTool === 'glob') return 'glob'
    if (rawTool === 'workspace_grep' || rawTool === 'grep') return 'grep'
    if (rawTool === 'workspace_diff' || rawTool.includes('diff')) return 'diff'
    if (rawTool.includes('health')) return 'health'
    if (rawTool === 'workspace_read' || rawTool === 'read_file' || rawTool === 'task_tail' || rawTool === 'task_digest' || rawTool === 'task_records') return 'read'
    if (rawTool === 'workspace_write' || rawTool === 'write_file') return 'write'
    if (rawTool === 'workspace_edit' || rawTool === 'file_edit') return 'edit'
    if (rawTool === 'workspace_run' || rawTool === 'exec_command' || rawTool === 'shell') return 'run'
    if (rawTool.startsWith('git_') || rawTool === 'git') return 'git'
    if (rawTool.startsWith('browser') || rawTool.includes('browser')) return 'browser'
    if (rawTool.startsWith('swarm')) return 'swarm'
    if (rawTool.startsWith('job')) return 'job'
    if (rawTool.startsWith('memory')) return 'memory'
    if (rawTool.startsWith('schedule')) return 'schedule'
    if (rawTool.startsWith('task') || rawTool.startsWith('goal') || rawTool.startsWith('model') || rawTool.startsWith('agent')) return 'task'
    const stripped = rawTool.replace(/^(?:workspace|superagent|supervisor)[_.:-]/, '')
    const base = stripped.split(/[_.:-]/)[0]?.trim()
    return base || 'tool'
  }

  const text = step.text.trim().toLowerCase()
  if (text.startsWith('searching')) return 'search'
  if (text.startsWith('fetching')) return 'fetch'
  if (text.includes('github')) return 'github'
  if (text.startsWith('finding')) return 'glob'
  if (text.includes('grep')) return 'grep'
  if (text.includes('diff')) return 'diff'
  if (text.includes('health')) return 'health'
  if (text.startsWith('reading')) return 'read'
  if (text.startsWith('writing')) return 'write'
  if (text.startsWith('editing')) return 'edit'
  if (text.startsWith('running')) return 'run'
  if (text.startsWith('browser')) return 'browser'
  if (text.includes('swarm')) return 'swarm'
  if (text.includes('job')) return 'job'
  if (text.includes('memory')) return 'memory'
  if (text.includes('schedule')) return 'schedule'
  if (text.includes('git')) return 'git'
  if (text.includes('task')) return 'task'
  return 'tool'
}

/**
 * Group and collapse consecutive settled tool calls in a live Superagent turn into
 * calm main-CLI-style summary rows (`Used N tools (fetch ×4 · search ×2)`), while
 * keeping interleaved `say` narration as clean prose and the active `running` tool
 * as the single bottom shimmer line.
 */
export function compactSuperagentLiveSteps(steps: readonly SupervisorStep[]): CompactSuperagentLiveSteps {
  if (steps.length === 0) return { items: [] }

  // Backward-compatible path for untyped legacy `{ text, at }` steps without `id`/`kind`/`tool`.
  const allLegacyUntyped = steps.every(step => step.kind === 'say' && !step.tool && step.id.startsWith('local-step-'))
  if (allLegacyUntyped) {
    const items: CompactSuperagentStepItem[] = steps.slice(0, -1).map(step => ({
      kind: 'tool_single',
      id: step.id,
      text: step.text,
      state: step.state === 'error' ? 'error' : 'done'
    }))
    const last = steps[steps.length - 1]
    return {
      items,
      ...(last?.text ? { activeText: last.text } : {})
    }
  }

  let runningTool: SupervisorStep | undefined
  for (let i = steps.length - 1; i >= 0; i -= 1) {
    const step = steps[i]
    if (step?.kind === 'tool' && step.state === 'running') {
      runningTool = step
      break
    }
  }

  const items: CompactSuperagentStepItem[] = []
  let toolRun: SupervisorStep[] = []

  const flushToolRun = (): void => {
    if (toolRun.length === 0) return
    if (toolRun.length === 1) {
      const only = toolRun[0]!
      items.push({
        kind: 'tool_single',
        id: only.id,
        text: only.text,
        state: only.state === 'error' ? 'error' : 'done'
      })
    } else {
      const counts = new Map<string, number>()
      let failedCount = 0
      for (const step of toolRun) {
        if (step.state === 'error') failedCount += 1
        const verb = shortSuperagentToolVerb(step)
        counts.set(verb, (counts.get(verb) ?? 0) + 1)
      }
      const ordered = [...counts.entries()].sort((a, b) => b[1] - a[1])
      const breakdown = ordered.map(([verb, count]) => (count > 1 ? `${verb} ×${count}` : verb)).join(' · ')
      items.push({
        kind: 'tool_group',
        id: `group:${toolRun[0]!.id}:${toolRun.length}`,
        total: toolRun.length,
        failedCount,
        summary: `Used ${toolRun.length} tools (${breakdown})`
      })
    }
    toolRun = []
  }

  for (const step of steps) {
    if (step.kind === 'tool') {
      if (step.state === 'running') continue
      toolRun.push(step)
    } else {
      flushToolRun()
      const clean = step.text.trim()
      if (clean) {
        items.push({ kind: 'say', id: step.id, text: clean })
      }
    }
  }
  flushToolRun()

  return {
    items,
    ...(runningTool?.text ? { activeText: runningTool.text } : {})
  }
}

function mapLocalAutopilotRow(raw: { readonly enabled: boolean; readonly mode: 'auto' | 'observe' } | undefined): AutopilotRow | undefined {
  if (!raw) return undefined
  return {
    workspaceId: '*',
    label: 'All workspaces',
    enabled: raw.enabled,
    instruction: '',
    expiresAt: null,
    enabledBy: null,
    updatedAt: null,
    active: raw.enabled,
    mode: raw.mode === 'observe' ? 'observe' : 'auto'
  }
}

function buildLocalConfigState(
  host: string,
  cfg: LocalSuperagentConfigWire | null | undefined,
  saveError?: string
): HubState['supervisorConfig'] {
  const base = initialHubState().supervisorConfig
  if (!cfg) {
    return {
      ...base,
      phase: 'ready',
      status: 'unconfigured',
      canEdit: true,
      ...(saveError ? { saveError } : {})
    }
  }
  return {
    ...base,
    phase: 'ready',
    status: 'configured',
    canEdit: true,
    config: {
      machineId: 'local',
      machineLabel: host,
      profile: cfg.profile,
      model: cfg.model,
      effort: cfg.effort ?? null
    },
    ...(saveError ? { saveError } : {})
  }
}

function mapLocalTaskStatus(status: LocalSuperagentTaskSnapshot['status']): TaskStatus {
  switch (status) {
    case 'working':
      return 'working'
    case 'waiting':
    case 'blocked':
      return 'needs_you'
    case 'failed':
      return 'failed'
    case 'idle':
    default:
      return 'idle'
  }
}

function mapLocalTaskActivity(activity: string | undefined, status: LocalSuperagentTaskSnapshot['status']): TaskActivity {
  const clean = activity?.trim()
  if (clean) {
    if (/^think/i.test(clean)) return { kind: 'thinking' }
    return { kind: 'tool', name: clean }
  }
  return status === 'working' ? { kind: 'thinking' } : NO_ACTIVITY
}

function mapLocalTasksSnapshot(
  rawTasks: readonly LocalSuperagentTaskSnapshot[] | undefined,
  existingWorkspaces: Readonly<Record<string, WorkspaceView>>,
  existingWorkspaceOrder: readonly string[]
): {
  readonly workspaces: Record<string, WorkspaceView>
  readonly workspaceOrder: string[]
  readonly tasks: Record<string, TaskSummary>
  readonly taskRelations: Record<string, SuperagentTaskRelation>
  readonly localTaskMeta: Record<string, SuperagentLocalTaskMeta>
} {
  const workspaces: Record<string, WorkspaceView> = { ...existingWorkspaces }
  const workspaceOrder: string[] = [...existingWorkspaceOrder]
  const tasks: Record<string, TaskSummary> = {}
  const taskRelations: Record<string, SuperagentTaskRelation> = {}
  const localTaskMeta: Record<string, SuperagentLocalTaskMeta> = {}

  for (const raw of rawTasks ?? []) {
    if (!raw?.id) continue
    const wsId = raw.workspace_id?.trim() || 'local'
    if (!workspaces[wsId]) {
      workspaceOrder.push(wsId)
      workspaces[wsId] = {
        id: wsId,
        label: raw.workspace_label?.trim() || wsId,
        health: 'online',
        models: [],
        efforts: []
      }
    }
    const key = `${wsId}:${raw.id}`
    const pendingCount = Number.isFinite(raw.pending_count) && raw.pending_count > 0 ? Math.floor(raw.pending_count) : 0
    const activeSubagents = Number.isFinite(raw.active_subagents) && raw.active_subagents > 0 ? Math.floor(raw.active_subagents) : 0
    const totalSubagents = Number.isFinite(raw.total_subagents) && raw.total_subagents > 0 ? Math.floor(raw.total_subagents) : activeSubagents
    const activityText = raw.activity?.trim() || undefined

    tasks[key] = {
      workspaceId: wsId,
      id: raw.id,
      title: raw.title?.trim() || raw.id,
      status: mapLocalTaskStatus(raw.status),
      model: raw.model?.trim() || '',
      goalSummary: '',
      pendingCount,
      interactionIds: [],
      agents: { total: totalSubagents, active: activeSubagents },
      updatedAt: isoFromMs(raw.updated_at),
      stale: false,
      interrupted: false,
      activity: mapLocalTaskActivity(activityText, raw.status)
    }

    localTaskMeta[key] = {
      ...(activityText ? { activity: activityText } : {}),
      rawStatus: raw.status
    }

    if (raw.relation) {
      taskRelations[key] = {
        kind: raw.relation,
        ...(typeof raw.touched_at === 'number' && Number.isFinite(raw.touched_at) ? { touchedAt: raw.touched_at } : {})
      }
    }
  }

  return { workspaces, workspaceOrder, tasks, taskRelations, localTaskMeta }
}

function relationFromConfirmationTool(tool: string): SuperagentTaskRelationKind | undefined {
  switch (tool) {
    case 'task.start':
      return 'started'
    case 'task.steer':
      return 'steered'
    case 'task.stop':
      return 'stopped'
    case 'goal.set':
      return 'goal'
    case 'model.set':
      return 'model'
    case 'agent.message':
    case 'subagent.message':
      return 'messaged'
    default:
      return undefined
  }
}

function parseTimestampMs(value: string | number | undefined): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value
  if (typeof value === 'string' && value.trim()) {
    const parsed = Date.parse(value)
    if (Number.isFinite(parsed)) return parsed
  }
  return 0
}

function rosterStatusRank(status: SuperagentRosterSession['status']): number {
  switch (status) {
    case 'working':
      return 0
    case 'waiting':
    case 'blocked':
      return 1
    case 'failed':
      return 2
    case 'done':
    default:
      return 3
  }
}

/**
 * Pure selector for the live Superagent Session Roster (works in BOTH Local and Hub modes).
 * Includes every session Superagent has interacted with (started, steered, stopped, goal/model/messaged,
 * attached to a job, or referenced by a confirmation card) OR that is currently working/waiting/blocked.
 */
export function selectSuperagentSessionRoster(view: SuperagentView): {
  readonly workingCount: number
  readonly waitingCount: number
  readonly sessions: readonly SuperagentRosterSession[]
} {
  const relationByKey = new Map<string, SuperagentTaskRelation>()
  const relationById = new Map<string, SuperagentTaskRelation>()

  const recordRelation = (target: string, rel: SuperagentTaskRelation): void => {
    const clean = target.trim()
    if (!clean) return
    const map = clean.includes(':') ? relationByKey : relationById
    const prev = map.get(clean)
    if (!prev || (rel.touchedAt ?? 0) >= (prev.touchedAt ?? 0)) {
      map.set(clean, rel)
    }
  }

  // 1. Local daemon tracked task relations
  for (const [key, rel] of Object.entries(view.taskRelations ?? {})) {
    recordRelation(key, rel)
    const colon = key.lastIndexOf(':')
    if (colon >= 0) {
      recordRelation(key.slice(colon + 1), rel)
    }
  }

  // 2. Jobs attached worker / verifier tasks (Hub + Local)
  for (const job of view.jobs?.list ?? []) {
    const touchedAt = parseTimestampMs(job.updatedAt)
    const rel: SuperagentTaskRelation = { kind: 'job', ...(touchedAt > 0 ? { touchedAt } : {}) }
    if (job.taskId) {
      recordRelation(`${job.workspaceId}:${job.taskId}`, rel)
      recordRelation(job.taskId, rel)
    }
    if (job.verifierTaskId) {
      recordRelation(`${job.workspaceId}:${job.verifierTaskId}`, rel)
      recordRelation(job.verifierTaskId, rel)
    }
  }

  // 3. Confirmation cards targeting specific tasks/sessions (Hub + Local)
  for (const card of view.hub.supervisor.confirmations) {
    const kind = relationFromConfirmationTool(card.tool)
    if (!kind) continue
    const touchedAt = parseTimestampMs(card.expiresAt)
    const rel: SuperagentTaskRelation = { kind, ...(touchedAt > 0 ? { touchedAt } : {}) }
    for (const target of card.targets) {
      recordRelation(target, rel)
    }
  }

  const sessions: SuperagentRosterSession[] = []
  for (const [taskKey, task] of Object.entries(view.hub.tasks)) {
    const compositeKey = `${task.workspaceId}:${task.id}`
    const rel = relationByKey.get(taskKey) ?? relationByKey.get(compositeKey) ?? relationById.get(task.id)
    const meta = view.localTaskMeta?.[taskKey] ?? view.localTaskMeta?.[compositeKey]

    let status: SuperagentRosterSession['status']
    if (task.pendingCount > 0 || meta?.rawStatus === 'waiting' || (task.status === 'needs_you' && meta?.rawStatus !== 'blocked')) {
      status = 'waiting'
    } else if (meta?.rawStatus === 'blocked') {
      status = 'blocked'
    } else if (task.status === 'working') {
      status = 'working'
    } else if (task.status === 'failed') {
      status = 'failed'
    } else {
      status = 'done'
    }

    const active = status === 'working' || status === 'waiting' || status === 'blocked' || task.pendingCount > 0
    if (!rel && !active) continue

    const activity =
      meta?.activity?.trim() ||
      (task.activity.kind === 'tool'
        ? task.activity.name
        : task.activity.kind === 'thinking'
          ? 'thinking'
          : task.activity.kind === 'agents'
            ? `${task.activity.waiting} agents waiting`
            : undefined)

    const shortId = task.id.length > 8 ? task.id.slice(0, 8) : task.id
    const workspaceLabel = view.hub.workspaces[task.workspaceId]?.label || task.workspaceId

    sessions.push({
      key: taskKey,
      id: task.id,
      shortId,
      workspaceId: task.workspaceId,
      workspaceLabel,
      title: task.title?.trim() || task.id,
      status,
      model: task.model,
      ...(activity ? { activity } : {}),
      activeSubagents: task.agents.active,
      totalSubagents: task.agents.total,
      pendingCount: task.pendingCount,
      updatedAt: task.updatedAt,
      ...(rel ? { relation: rel.kind } : {}),
      ...(rel?.touchedAt !== undefined ? { touchedAt: rel.touchedAt } : {})
    })
  }

  sessions.sort((a, b) => {
    const rankDiff = rosterStatusRank(a.status) - rosterStatusRank(b.status)
    if (rankDiff !== 0) return rankDiff
    const aTime = Math.max(a.touchedAt ?? 0, parseTimestampMs(a.updatedAt))
    const bTime = Math.max(b.touchedAt ?? 0, parseTimestampMs(b.updatedAt))
    if (aTime !== bTime) return bTime - aTime
    return a.id.localeCompare(b.id)
  })

  const workingCount = sessions.filter(s => s.status === 'working').length
  const waitingCount = sessions.filter(s => s.status === 'waiting' || s.status === 'blocked').length
  return { workingCount, waitingCount, sessions }
}

/** Switch the active cockpit tab (safe before or after the overlay mounts). */
export function setSuperagentPane(pane: SuperagentPane): void {
  const current = $superagent.get()
  if (current.pane === pane) return
  $superagent.set({ ...current, pane })
}

/** Open or close an inline picker (`'model'`, `'effort'`, or `null`). */
export function setSuperagentPicker(picker: SuperagentPickerMode | null, filter?: string): void {
  const current = $superagent.get()
  const next: SuperagentView = {
    phase: current.phase,
    hub: current.hub,
    ...(current.mode === undefined ? {} : { mode: current.mode }),
    ...(current.localHostname === undefined ? {} : { localHostname: current.localHostname }),
    ...(current.pane === undefined ? {} : { pane: current.pane }),
    picker,
    ...(picker === 'model' && filter ? { pickerFilter: filter } : {}),
    ...(current.notice === undefined ? {} : { notice: current.notice }),
    ...(current.error === undefined ? {} : { error: current.error }),
    ...(current.offlineReason === undefined ? {} : { offlineReason: current.offlineReason }),
    ...(current.activeDotId === undefined ? {} : { activeDotId: current.activeDotId }),
    ...(current.activeDot === undefined ? {} : { activeDot: current.activeDot }),
    ...(current.taskRelations === undefined ? {} : { taskRelations: current.taskRelations }),
    ...(current.localTaskMeta === undefined ? {} : { localTaskMeta: current.localTaskMeta }),
    ...(current.control === undefined ? {} : { control: current.control }),
    ...(current.dots === undefined ? {} : { dots: current.dots }),
    ...(current.jobs === undefined ? {} : { jobs: current.jobs }),
    ...(current.memory === undefined ? {} : { memory: current.memory }),
    ...(current.schedules === undefined ? {} : { schedules: current.schedules }),
    ...(current.watches === undefined ? {} : { watches: current.watches }),
    ...(current.inbox === undefined ? {} : { inbox: current.inbox }),
    ...(current.inboxUnread === undefined ? {} : { inboxUnread: current.inboxUnread })
  }
  $superagent.set(next)
}

/** Set or clear the inline slash command notice line inside the overlay. */
export function setSuperagentNotice(text: string | undefined): void {
  const current = $superagent.get()
  const trimmed = text?.trim()
  const next: SuperagentView = {
    phase: current.phase,
    hub: current.hub,
    ...(current.mode === undefined ? {} : { mode: current.mode }),
    ...(current.localHostname === undefined ? {} : { localHostname: current.localHostname }),
    ...(current.pane === undefined ? {} : { pane: current.pane }),
    ...(current.picker === undefined ? {} : { picker: current.picker }),
    ...(current.pickerFilter === undefined ? {} : { pickerFilter: current.pickerFilter }),
    ...(trimmed ? { notice: trimmed } : {}),
    ...(current.error === undefined ? {} : { error: current.error }),
    ...(current.offlineReason === undefined ? {} : { offlineReason: current.offlineReason }),
    ...(current.activeDotId === undefined ? {} : { activeDotId: current.activeDotId }),
    ...(current.activeDot === undefined ? {} : { activeDot: current.activeDot }),
    ...(current.taskRelations === undefined ? {} : { taskRelations: current.taskRelations }),
    ...(current.localTaskMeta === undefined ? {} : { localTaskMeta: current.localTaskMeta }),
    ...(current.control === undefined ? {} : { control: current.control }),
    ...(current.dots === undefined ? {} : { dots: current.dots }),
    ...(current.jobs === undefined ? {} : { jobs: current.jobs }),
    ...(current.memory === undefined ? {} : { memory: current.memory }),
    ...(current.schedules === undefined ? {} : { schedules: current.schedules }),
    ...(current.watches === undefined ? {} : { watches: current.watches }),
    ...(current.inbox === undefined ? {} : { inbox: current.inbox }),
    ...(current.inboxUnread === undefined ? {} : { inboxUnread: current.inboxUnread })
  }
  $superagent.set(next)
}

function teardownHubConnection(): void {
  stopControl?.()
  stopControl = undefined
  stopStore?.()
  stopStore = undefined
  controller?.dispose()
  controller = undefined
  link?.dispose()
  link = undefined
}

/** Switch explicitly between Local daemon Superagent (`'local'`) and remote Hub Superagent (`'hub'`). */
export function switchSuperagentMode(nextMode: SuperagentMode): Promise<void> {
  teardownHubConnection()
  localOpened = false
  opening = undefined
  const current = $superagent.get()
  $superagent.set({
    phase: 'idle',
    mode: nextMode,
    pane: current.pane ?? 'chat',
    picker: null,
    hub: initialHubState()
  })
  return openSuperagent()
}

/** Handle streaming `superagent_event` notifications emitted by the local daemon. */
export function handleLocalSuperagentEvent(payload: LocalSuperagentEventPayload | undefined): void {
  if (!payload || typeof payload !== 'object') return
  const current = $superagent.get()
  if (effectiveMode(current) !== 'local' || current.phase !== 'open') return

  const sup = current.hub.supervisor
  switch (payload.kind) {
    case 'message': {
      const msg = mapLocalMessage(payload.message)
      const exists = sup.messages.some(item => item.id === msg.id)
      const nextMessages = exists
        ? sup.messages.map(item => (item.id === msg.id ? msg : item))
        : [...sup.messages, msg]
      const nextSteps = msg.role === 'xerxes' ? [] : sup.steps
      $superagent.set({
        ...current,
        hub: {
          ...current.hub,
          supervisor: {
            ...sup,
            messages: nextMessages,
            ...(nextSteps === undefined ? {} : { steps: nextSteps }),
            busy: false
          }
        }
      })
      return
    }
    case 'step': {
      const minAt = latestTurnEndMs(sup.messages) + 1
      const step = mapLocalStep(payload.step, undefined, minAt)
      const prevSteps = sup.steps ?? []
      $superagent.set({
        ...current,
        hub: {
          ...current.hub,
          supervisor: {
            ...sup,
            working: true,
            steps: upsertLocalStep(prevSteps, step)
          }
        }
      })
      return
    }
    case 'status': {
      const startingFresh = payload.working && !sup.working
      $superagent.set({
        ...current,
        hub: {
          ...current.hub,
          supervisor: {
            ...sup,
            working: payload.working,
            ...(!payload.working || startingFresh ? { steps: [] } : {})
          }
        }
      })
      return
    }
    case 'confirmation': {
      const card = mapLocalConfirmation(payload.confirmation)
      const exists = sup.confirmations.some(item => item.id === card.id)
      const nextCards = exists
        ? sup.confirmations.map(item => (item.id === card.id ? card : item))
        : [...sup.confirmations, card]
      $superagent.set({
        ...current,
        hub: {
          ...current.hub,
          supervisor: {
            ...sup,
            confirmations: nextCards
          }
        }
      })
      return
    }
    case 'config': {
      const host = cleanLocalHostname(current.localHostname) || cleanLocalHostname(hostname()) || 'this-machine'
      $superagent.set({
        ...current,
        hub: {
          ...current.hub,
          supervisorConfig: buildLocalConfigState(host, payload.config)
        }
      })
      return
    }
    case 'tasks': {
      const mapped = mapLocalTasksSnapshot(payload.tasks, current.hub.workspaces, current.hub.workspaceOrder)
      $superagent.set({
        ...current,
        taskRelations: mapped.taskRelations,
        localTaskMeta: mapped.localTaskMeta,
        hub: {
          ...current.hub,
          workspaces: mapped.workspaces,
          workspaceOrder: mapped.workspaceOrder,
          tasks: mapped.tasks
        }
      })
      return
    }
    case 'dots': {
      const parsed = parseSuperagentDots(payload.dots)
      const nextActiveDot = current.activeDotId
        ? parsed.find(dot => dot.id === current.activeDotId) ?? current.activeDot ?? null
        : null
      $superagent.set({
        ...current,
        dots: { phase: 'ready', list: parsed },
        ...(current.activeDotId ? { activeDot: nextActiveDot } : {})
      })
      return
    }
    case 'inbox': {
      const item = parseSuperagentInboxItem(payload.item)
      const unreadCount =
        typeof payload.unread_count === 'number' && Number.isFinite(payload.unread_count)
          ? Math.max(0, Math.floor(payload.unread_count))
          : current.inboxUnread ?? current.inbox?.unreadCount ?? 0
      const prevItems = current.inbox?.list ?? []
      const nextItems = item
        ? prevItems.some(existing => existing.id === item.id)
          ? prevItems.map(existing => (existing.id === item.id ? item : existing))
          : [item, ...prevItems]
        : prevItems
      $superagent.set({
        ...current,
        inboxUnread: unreadCount,
        inbox: {
          phase: 'ready',
          list: nextItems,
          unreadCount
        }
      })
      return
    }
  }
}

async function openLocalSuperagent(dotIdOverride?: string | null): Promise<void> {
  const current = $superagent.get()
  const targetDotId = dotIdOverride === undefined ? (current.activeDotId ?? null) : dotIdOverride
  if (!localGateway) {
    $superagent.set({
      phase: 'failed',
      mode: 'local',
      error: 'Local daemon gateway is not connected. Type /hub to connect to a remote Hub.',
      hub: current.hub,
      ...(current.pane === undefined ? {} : { pane: current.pane }),
      ...(current.picker === undefined ? {} : { picker: current.picker }),
      ...(current.pickerFilter === undefined ? {} : { pickerFilter: current.pickerFilter }),
      ...(current.notice === undefined ? {} : { notice: current.notice })
    })
    return
  }

  $superagent.set({
    ...current,
    phase: current.phase === 'open' ? 'open' : 'opening',
    mode: 'local',
    activeDotId: targetDotId
  })
  try {
    const openParams: Record<string, unknown> = {
      ...localSessionParams(),
      ...(targetDotId ? { dot_id: targetDotId } : {})
    }
    const raw = await localGateway.request<LocalSuperagentOpenResponse>('superagent.open', openParams)
    if (!raw || raw.ok === false) {
      throw new Error(raw?.error || 'Could not open local Superagent.')
    }
    localOpened = true
    const latest = $superagent.get()
    const host = cleanLocalHostname(raw.hostname) || cleanLocalHostname(hostname()) || 'this-machine'
    const baseHub = initialHubState()
    const workspaces: Record<string, WorkspaceView> = {}
    const workspaceOrder: string[] = []
    for (const ws of raw.workspaces ?? []) {
      if (!ws?.id) continue
      workspaceOrder.push(ws.id)
      workspaces[ws.id] = {
        id: ws.id,
        label: ws.label || ws.id,
        health: 'online',
        models: [],
        efforts: []
      }
    }
    const allAutopilot = mapLocalAutopilotRow(raw.autopilot)
    const mappedMessages = (raw.messages ?? []).map(mapLocalMessage)
    const minStepAt = raw.working === true ? latestTurnEndMs(mappedMessages) + 1 : undefined
    const mappedTasks = mapLocalTasksSnapshot(raw.tasks, workspaces, workspaceOrder)
    const parsedDots = Array.isArray(raw.dots) ? parseSuperagentDots(raw.dots) : undefined
    const parsedActiveDot =
      raw.active_dot !== undefined
        ? raw.active_dot === null
          ? null
          : parseSuperagentDot(raw.active_dot) ?? null
        : targetDotId
          ? (parsedDots ?? latest.dots?.list ?? []).find(dot => dot.id === targetDotId) ?? latest.activeDot ?? null
          : null
    const nextUnread =
      typeof raw.inbox_unread === 'number' && Number.isFinite(raw.inbox_unread)
        ? Math.max(0, Math.floor(raw.inbox_unread))
        : latest.inboxUnread
    const hubState: HubState = {
      ...baseHub,
      connection: { state: 'live' },
      workspaces: mappedTasks.workspaces,
      workspaceOrder: mappedTasks.workspaceOrder,
      tasks: mappedTasks.tasks,
      machines: {
        phase: 'ready',
        list: [{ id: 'local', label: host, health: 'online', readOnly: false, modelsSupported: true, workspaceIds: mappedTasks.workspaceOrder }]
      },
      supervisor: {
        ...baseHub.supervisor,
        phase: 'ready',
        messages: mappedMessages,
        confirmations: (raw.confirmations ?? []).map(mapLocalConfirmation),
        working: raw.working === true,
        steps: (raw.steps ?? []).reduce<readonly SupervisorStep[]>(
          (acc, step, idx) => upsertLocalStep(acc, mapLocalStep(step, idx, minStepAt)),
          []
        ),
        busy: false
      },
      supervisorConfig: buildLocalConfigState(host, raw.config),
      autopilot: {
        ...baseHub.autopilot,
        phase: 'ready',
        canEdit: true,
        ...(allAutopilot ? { all: allAutopilot } : {})
      }
    }
    const controlView: SuperagentControlView | undefined = raw.control
      ? { phase: 'ready', data: raw.control }
      : undefined
    $superagent.set({
      phase: 'open',
      mode: 'local',
      localHostname: host,
      hub: hubState,
      activeDotId: parsedActiveDot?.id ?? targetDotId,
      activeDot: parsedActiveDot,
      taskRelations: mappedTasks.taskRelations,
      localTaskMeta: mappedTasks.localTaskMeta,
      ...(controlView ? { control: controlView } : {}),
      ...(parsedDots !== undefined ? { dots: { phase: 'ready', list: parsedDots } } : latest.dots === undefined ? {} : { dots: latest.dots }),
      ...(nextUnread === undefined ? {} : { inboxUnread: nextUnread }),
      ...(latest.pane === undefined ? {} : { pane: latest.pane }),
      ...(latest.picker === undefined ? {} : { picker: latest.picker }),
      ...(latest.pickerFilter === undefined ? {} : { pickerFilter: latest.pickerFilter }),
      ...(latest.notice === undefined ? {} : { notice: latest.notice }),
      ...(latest.jobs === undefined ? {} : { jobs: latest.jobs }),
      ...(latest.memory === undefined ? {} : { memory: latest.memory }),
      ...(latest.schedules === undefined ? {} : { schedules: latest.schedules }),
      ...(latest.watches === undefined ? {} : { watches: latest.watches }),
      ...(latest.inbox === undefined ? {} : { inbox: latest.inbox })
    })
  } catch (error) {
    const latest = $superagent.get()
    $superagent.set({
      phase: 'failed',
      mode: 'local',
      error: error instanceof Error ? error.message : String(error),
      hub: latest.hub,
      ...(latest.pane === undefined ? {} : { pane: latest.pane }),
      ...(latest.picker === undefined ? {} : { picker: latest.picker }),
      ...(latest.pickerFilter === undefined ? {} : { pickerFilter: latest.pickerFilter }),
      ...(latest.notice === undefined ? {} : { notice: latest.notice })
    })
  }
}

/** Open (once) the local Superagent (default) or remote Hub Superagent (`mode === 'hub'`). */
export function openSuperagent(open?: Opener): Promise<void> {
  const useHub = open !== undefined || effectiveMode() === 'hub'

  if (!useHub) {
    if (localOpened && $superagent.get().phase === 'open' && $superagent.get().mode === 'local') {
      return Promise.resolve()
    }
    if (opening !== undefined) return opening
    const run = openLocalSuperagent().finally(() => {
      opening = undefined
    })
    opening = run
    return run
  }

  const resolvedOpener = open ?? defaultOpener
  if (controller !== undefined) {
    void controller.supervisorOpen()
    return Promise.resolve()
  }
  if (opening !== undefined) return opening
  $superagent.set({ ...$superagent.get(), phase: 'opening', mode: 'hub' })
  const run = (async () => {
    const result = await resolvedOpener()
    if ('error' in result) {
      const current = $superagent.get()
      $superagent.set({
        phase: 'failed',
        mode: 'hub',
        error: result.error,
        hub: current.hub,
        ...(current.pane === undefined ? {} : { pane: current.pane }),
        ...(current.picker === undefined ? {} : { picker: current.picker }),
        ...(current.pickerFilter === undefined ? {} : { pickerFilter: current.pickerFilter }),
        ...(current.notice === undefined ? {} : { notice: current.notice })
      })
      return
    }
    link = result
    const store = createHubStore()
    controller = createHubController({ connection: result.connection, store })
    const activeController = controller
    const publish = (): void => {
      const reason = result.offlineReason()
      const current = $superagent.get()
      const control = activeController.superagentControl.getSnapshot()
      $superagent.set({
        phase: 'open',
        mode: 'hub',
        hub: store.getSnapshot(),
        control,
        ...(current.pane === undefined ? {} : { pane: current.pane }),
        ...(current.picker === undefined ? {} : { picker: current.picker }),
        ...(current.pickerFilter === undefined ? {} : { pickerFilter: current.pickerFilter }),
        ...(current.notice === undefined ? {} : { notice: current.notice }),
        ...(reason === undefined ? {} : { offlineReason: reason }),
        ...(current.jobs === undefined ? {} : { jobs: current.jobs }),
        ...(current.memory === undefined ? {} : { memory: current.memory }),
        ...(current.schedules === undefined ? {} : { schedules: current.schedules }),
        ...(current.dots === undefined ? {} : { dots: current.dots }),
        ...(current.watches === undefined ? {} : { watches: current.watches }),
        ...(current.inbox === undefined ? {} : { inbox: current.inbox }),
        ...(current.inboxUnread === undefined ? {} : { inboxUnread: current.inboxUnread }),
        ...(current.activeDotId === undefined ? {} : { activeDotId: current.activeDotId }),
        ...(current.activeDot === undefined ? {} : { activeDot: current.activeDot })
      })
    }
    stopStore = store.subscribe(publish)
    stopControl = activeController.superagentControl.subscribe(publish)
    activeController.start()
    publish()
    await activeController.supervisorOpen()
    // Non-blocking warm-up of model config, machines, autopilot, and safety controls.
    void activeController.supervisorConfigGet().catch(() => undefined)
    void activeController.machinesList().catch(() => undefined)
    void activeController.loadAutopilot().catch(() => undefined)
    void activeController.superagentControl.load().catch(() => undefined)
  })()
    .catch(error => {
      const current = $superagent.get()
      $superagent.set({
        phase: 'failed',
        mode: 'hub',
        error: error instanceof Error ? error.message : String(error),
        hub: current.hub,
        ...(current.pane === undefined ? {} : { pane: current.pane }),
        ...(current.picker === undefined ? {} : { picker: current.picker }),
        ...(current.pickerFilter === undefined ? {} : { pickerFilter: current.pickerFilter }),
        ...(current.notice === undefined ? {} : { notice: current.notice })
      })
    })
    .finally(() => {
      opening = undefined
    })
  opening = run
  return run
}

export async function sendToSuperagent(text: string): Promise<boolean> {
  const trimmed = text.trim()
  if (trimmed === '') return false
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    const current = $superagent.get()
    $superagent.set({
      ...current,
      hub: {
        ...current.hub,
        supervisor: { ...current.hub.supervisor, busy: true }
      }
    })
    try {
      const activeDotId = current.activeDotId
      const res = await localGateway.request<{ ok?: boolean; accepted?: boolean; error?: string }>('superagent.send', {
        text: trimmed,
        ...localSessionParams(),
        ...(activeDotId ? { dot_id: activeDotId } : {})
      })
      const latest = $superagent.get()
      const accepted = res?.ok !== false && res?.accepted !== false
      const startingFresh = accepted && !latest.hub.supervisor.working
      $superagent.set({
        ...latest,
        hub: {
          ...latest.hub,
          supervisor: {
            ...latest.hub.supervisor,
            busy: false,
            ...(accepted ? { working: true } : {}),
            ...(startingFresh ? { steps: [] } : {}),
            ...(accepted ? {} : { error: res?.error || 'Message was not accepted by local Superagent.' })
          }
        }
      })
      return accepted
    } catch (error) {
      const latest = $superagent.get()
      $superagent.set({
        ...latest,
        hub: {
          ...latest.hub,
          supervisor: {
            ...latest.hub.supervisor,
            busy: false,
            error: error instanceof Error ? error.message : String(error)
          }
        }
      })
      return false
    }
  }
  if (controller === undefined) return false
  return controller.supervisorSend(trimmed)
}

export async function cancelSuperagentTurn(): Promise<boolean> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    try {
      const res = await localGateway.request<{ ok?: boolean; cancelled?: boolean }>('superagent.cancel', {})
      if (res?.cancelled === true) {
        const current = $superagent.get()
        $superagent.set({
          ...current,
          hub: {
            ...current.hub,
            supervisor: {
              ...current.hub.supervisor,
              working: false,
              busy: false,
              steps: []
            }
          }
        })
      }
      return res?.cancelled === true
    } catch {
      return false
    }
  }
  return controller === undefined ? false : controller.supervisorCancel()
}

/** Refresh XERXES's saved model config (and linked machines in Hub mode). */
export async function loadSuperagentConfig(): Promise<void> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return
    try {
      const res = await localGateway.request<{ ok?: boolean; config?: LocalSuperagentConfigWire | null }>('superagent.config', localSessionParams())
      if (res && res.ok !== false) {
        const current = $superagent.get()
        const host = current.localHostname || hostname()
        $superagent.set({
          ...current,
          hub: {
            ...current.hub,
            supervisorConfig: buildLocalConfigState(host, res.config)
          }
        })
      }
    } catch {
      /* keep existing config */
    }
    return
  }
  if (controller === undefined) return
  await Promise.all([
    controller.supervisorConfigGet().catch(() => undefined),
    controller.machinesList().catch(() => undefined)
  ])
}

/** Load provider profiles, models, and effort levels for one Hub machine/profile/model. */
export async function loadSuperagentModelOptions(input: SupervisorOptionsInput): Promise<void> {
  if (effectiveMode() === 'local' || controller === undefined) return
  await controller.supervisorConfigOptions(input).catch(() => undefined)
}

/** Save XERXES's machine, profile, model, and optional thinking effort. */
export async function saveSuperagentConfig(input: SupervisorConfigInput): Promise<boolean> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    try {
      const res = await localGateway.request<{
        ok?: boolean
        config?: LocalSuperagentConfigWire | null
        error?: string
      }>('superagent.config', {
        profile: input.profile,
        model: input.model,
        effort: input.effort,
        ...localSessionParams()
      })
      const current = $superagent.get()
      const host = current.localHostname || hostname()
      if (!res || res.ok === false) {
        $superagent.set({
          ...current,
          hub: {
            ...current.hub,
            supervisorConfig: buildLocalConfigState(
              host,
              current.hub.supervisorConfig.config
                ? {
                    profile: current.hub.supervisorConfig.config.profile,
                    model: current.hub.supervisorConfig.config.model,
                    effort: current.hub.supervisorConfig.config.effort
                  }
                : null,
              res?.error || 'Could not save local Superagent model.'
            )
          }
        })
        return false
      }
      $superagent.set({
        ...current,
        hub: {
          ...current.hub,
          supervisorConfig: buildLocalConfigState(
            host,
            res.config ?? { profile: input.profile, model: input.model, effort: input.effort }
          )
        }
      })
      return true
    } catch (error) {
      const current = $superagent.get()
      const host = current.localHostname || hostname()
      $superagent.set({
        ...current,
        hub: {
          ...current.hub,
          supervisorConfig: buildLocalConfigState(
            host,
            current.hub.supervisorConfig.config
              ? {
                  profile: current.hub.supervisorConfig.config.profile,
                  model: current.hub.supervisorConfig.config.model,
                  effort: current.hub.supervisorConfig.config.effort
                }
              : null,
            error instanceof Error ? error.message : String(error)
          )
        }
      })
      return false
    }
  }
  if (controller === undefined) return false
  return controller.supervisorConfigSet(input).catch(() => false)
}

/** Refresh Autopilot settings. */
export async function loadSuperagentAutopilot(): Promise<void> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return
    try {
      const res = await localGateway.request<{ ok?: boolean; autopilot?: { enabled: boolean; mode: 'auto' | 'observe' } }>(
        'superagent.list',
        { kind: 'autopilot' }
      )
      const all = mapLocalAutopilotRow(res?.autopilot)
      const current = $superagent.get()
      $superagent.set({
        ...current,
        hub: {
          ...current.hub,
          autopilot: {
            ...current.hub.autopilot,
            phase: 'ready',
            canEdit: true,
            ...(all ? { all } : {})
          }
        }
      })
    } catch {
      /* keep existing */
    }
    return
  }
  if (controller === undefined) return
  await controller.loadAutopilot().catch(() => undefined)
}

/** Update Autopilot for one workspace (or `'*'` for All workspaces). */
export async function saveSuperagentAutopilot(input: AutopilotInput): Promise<boolean> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    try {
      const res = await localGateway.request<{
        ok?: boolean
        autopilot?: { enabled: boolean; mode: 'auto' | 'observe' }
        error?: string
      }>('superagent.control', {
        autopilot: {
          workspace_id: input.workspaceId,
          enabled: input.enabled,
          ...(input.mode ? { mode: input.mode } : {})
        }
      })
      if (!res || res.ok === false) return false
      const all = mapLocalAutopilotRow(
        res.autopilot ?? { enabled: input.enabled, mode: input.mode ?? 'auto' }
      )
      const current = $superagent.get()
      $superagent.set({
        ...current,
        hub: {
          ...current.hub,
          autopilot: {
            ...current.hub.autopilot,
            phase: 'ready',
            canEdit: true,
            ...(all ? { all } : {})
          }
        }
      })
      return true
    } catch {
      return false
    }
  }
  if (controller === undefined) return false
  return controller.setAutopilot(input).catch(() => false)
}

/** Refresh safety pause/kill state and daily usage counters. */
export async function loadSuperagentControl(): Promise<void> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return
    try {
      const res = await localGateway.request<{ ok?: boolean; control?: SuperagentControlSnapshot }>('superagent.list', {
        kind: 'control'
      })
      if (res?.control) {
        $superagent.set({ ...$superagent.get(), control: { phase: 'ready', data: res.control } })
      }
    } catch (error) {
      $superagent.set({
        ...$superagent.get(),
        control: { phase: 'error', error: error instanceof Error ? error.message : String(error) }
      })
    }
    return
  }
  if (controller === undefined) return
  await controller.superagentControl.load().catch(() => undefined)
}

/** Pause or resume XERXES via the owner safety control RPC (never triggers kill). */
export async function toggleSuperagentPause(paused: boolean): Promise<boolean> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    try {
      const res = await localGateway.request<{
        ok?: boolean
        control?: SuperagentControlSnapshot
        error?: string
      }>('superagent.control', { paused })
      if (!res || res.ok === false) return false
      if (res.control) {
        $superagent.set({ ...$superagent.get(), control: { phase: 'ready', data: res.control } })
      }
      return true
    } catch {
      return false
    }
  }
  if (controller === undefined) return false
  const client = controller.superagentControl
  if (client.getSnapshot().phase !== 'ready') {
    await client.load().catch(() => undefined)
  }
  return client.save({ paused }).catch(() => false)
}

function patchJobs(jobs: SuperagentJobsView): void {
  $superagent.set({ ...$superagent.get(), jobs })
}

function patchMemory(memory: SuperagentMemoryView): void {
  $superagent.set({ ...$superagent.get(), memory })
}

function patchSchedules(schedules: SuperagentSchedulesView): void {
  $superagent.set({ ...$superagent.get(), schedules })
}

function patchDots(dots: SuperagentDotsView): void {
  $superagent.set({ ...$superagent.get(), dots })
}

function patchWatches(watches: SuperagentWatchesView): void {
  $superagent.set({ ...$superagent.get(), watches })
}

function patchInbox(inbox: SuperagentInboxView): void {
  $superagent.set({ ...$superagent.get(), inbox, inboxUnread: inbox.unreadCount })
}

/** Invoke an optional Hub RPC that may not exist on older Hub protocol builds. */
function requestOptionalHubRpc(
  connection: TerminalHubLink['connection'],
  method: string,
  params: Record<string, unknown>
): Promise<unknown> {
  return (connection.request as (rpcMethod: string, rpcParams?: Record<string, unknown>) => Promise<unknown>)(method, params)
}

/** Load the owner's jobs (local daemon `superagent.list` or Hub `supervisor.jobs.list`). */
export async function loadSuperagentJobs(): Promise<void> {
  const previous = $superagent.get().jobs?.list ?? []
  if (effectiveMode() === 'local') {
    if (!localGateway) {
      patchJobs({ phase: 'error', list: previous, error: 'Local daemon gateway is not connected.' })
      return
    }
    patchJobs({ phase: 'loading', list: previous })
    try {
      const list = parseSuperagentJobs(await localGateway.request('superagent.list', { kind: 'jobs' }))
      patchJobs({ phase: 'ready', list })
    } catch (error) {
      patchJobs({ phase: 'error', list: previous, error: error instanceof Error ? error.message : String(error) })
    }
    return
  }
  if (link === undefined) {
    patchJobs({ phase: 'error', list: previous, error: 'Not connected to the Hub.' })
    return
  }
  patchJobs({ phase: 'loading', list: previous })
  try {
    const list = parseSuperagentJobs(await link.connection.request('supervisor.jobs.list', {}))
    patchJobs({ phase: 'ready', list })
  } catch (error) {
    patchJobs({ phase: 'error', list: previous, error: error instanceof Error ? error.message : String(error) })
  }
}

/** Load cross-workspace operator memory; degrades gracefully on older Hubs. */
export async function loadSuperagentMemory(): Promise<void> {
  const previous = $superagent.get().memory?.list ?? []
  if (effectiveMode() === 'local') {
    if (!localGateway) {
      patchMemory({ phase: 'error', list: previous, error: 'Local daemon gateway is not connected.' })
      return
    }
    patchMemory({ phase: 'loading', list: previous })
    try {
      const list = parseSuperagentMemory(await localGateway.request('superagent.list', { kind: 'memory' }))
      patchMemory({ phase: 'ready', list })
    } catch (error) {
      if (isUnsupportedSuperagentRpc(error)) {
        patchMemory({ phase: 'unsupported', list: [] })
        return
      }
      patchMemory({ phase: 'error', list: previous, error: error instanceof Error ? error.message : String(error) })
    }
    return
  }
  if (link === undefined) {
    patchMemory({ phase: 'error', list: previous, error: 'Not connected to the Hub.' })
    return
  }
  patchMemory({ phase: 'loading', list: previous })
  try {
    const list = parseSuperagentMemory(await requestOptionalHubRpc(link.connection, 'supervisor.memory.list', {}))
    patchMemory({ phase: 'ready', list })
  } catch (error) {
    if (isUnsupportedSuperagentRpc(error)) {
      patchMemory({ phase: 'unsupported', list: [] })
      return
    }
    patchMemory({ phase: 'error', list: previous, error: error instanceof Error ? error.message : String(error) })
  }
}

/** Load recurring cron schedules; degrades gracefully on older Hubs. */
export async function loadSuperagentSchedules(): Promise<void> {
  const previous = $superagent.get().schedules?.list ?? []
  if (effectiveMode() === 'local') {
    if (!localGateway) {
      patchSchedules({ phase: 'error', list: previous, error: 'Local daemon gateway is not connected.' })
      return
    }
    patchSchedules({ phase: 'loading', list: previous })
    try {
      const list = parseSuperagentSchedules(await localGateway.request('superagent.list', { kind: 'schedules' }))
      patchSchedules({ phase: 'ready', list })
    } catch (error) {
      if (isUnsupportedSuperagentRpc(error)) {
        patchSchedules({ phase: 'unsupported', list: [] })
        return
      }
      patchSchedules({ phase: 'error', list: previous, error: error instanceof Error ? error.message : String(error) })
    }
    return
  }
  if (link === undefined) {
    patchSchedules({ phase: 'error', list: previous, error: 'Not connected to the Hub.' })
    return
  }
  patchSchedules({ phase: 'loading', list: previous })
  try {
    const list = parseSuperagentSchedules(await requestOptionalHubRpc(link.connection, 'supervisor.schedules.list', {}))
    patchSchedules({ phase: 'ready', list })
  } catch (error) {
    if (isUnsupportedSuperagentRpc(error)) {
      patchSchedules({ phase: 'unsupported', list: [] })
      return
    }
    patchSchedules({ phase: 'error', list: previous, error: error instanceof Error ? error.message : String(error) })
  }
}

/** Load operator memory, recurring schedules, and world watchers for the Memory & Watches tab. */
export async function loadSuperagentMemoryAndSchedules(): Promise<void> {
  await Promise.all([loadSuperagentMemory(), loadSuperagentSchedules(), loadSuperagentWatches()])
}

/** Load persistent child Superagents ("Dots"); degrades gracefully on older Hubs. */
export async function loadSuperagentDots(): Promise<void> {
  const previous = $superagent.get().dots?.list ?? []
  if (effectiveMode() === 'local') {
    if (!localGateway) {
      patchDots({ phase: 'error', list: previous, error: 'Local daemon gateway is not connected.' })
      return
    }
    patchDots({ phase: 'loading', list: previous })
    try {
      const list = parseSuperagentDots(await localGateway.request('superagent.list', { kind: 'dots' }))
      patchDots({ phase: 'ready', list })
    } catch (error) {
      if (isUnsupportedSuperagentRpc(error)) {
        patchDots({ phase: 'unsupported', list: [] })
        return
      }
      patchDots({ phase: 'error', list: previous, error: error instanceof Error ? error.message : String(error) })
    }
    return
  }
  if (link === undefined) {
    patchDots({ phase: 'error', list: previous, error: 'Not connected to the Hub.' })
    return
  }
  patchDots({ phase: 'loading', list: previous })
  try {
    const list = parseSuperagentDots(await requestOptionalHubRpc(link.connection, 'supervisor.dots.list', {}))
    patchDots({ phase: 'ready', list })
  } catch (error) {
    if (isUnsupportedSuperagentRpc(error)) {
      patchDots({ phase: 'unsupported', list: [] })
      return
    }
    patchDots({ phase: 'error', list: previous, error: error instanceof Error ? error.message : String(error) })
  }
}

/** Load zero-cost World Watchers; degrades gracefully on older Hubs. */
export async function loadSuperagentWatches(): Promise<void> {
  const previous = $superagent.get().watches?.list ?? []
  if (effectiveMode() === 'local') {
    if (!localGateway) {
      patchWatches({ phase: 'error', list: previous, error: 'Local daemon gateway is not connected.' })
      return
    }
    patchWatches({ phase: 'loading', list: previous })
    try {
      const list = parseSuperagentWatches(await localGateway.request('superagent.list', { kind: 'watches' }))
      patchWatches({ phase: 'ready', list })
    } catch (error) {
      if (isUnsupportedSuperagentRpc(error)) {
        patchWatches({ phase: 'unsupported', list: [] })
        return
      }
      patchWatches({ phase: 'error', list: previous, error: error instanceof Error ? error.message : String(error) })
    }
    return
  }
  if (link === undefined) {
    patchWatches({ phase: 'error', list: previous, error: 'Not connected to the Hub.' })
    return
  }
  patchWatches({ phase: 'loading', list: previous })
  try {
    const list = parseSuperagentWatches(await requestOptionalHubRpc(link.connection, 'supervisor.watches.list', {}))
    patchWatches({ phase: 'ready', list })
  } catch (error) {
    if (isUnsupportedSuperagentRpc(error)) {
      patchWatches({ phase: 'unsupported', list: [] })
      return
    }
    patchWatches({ phase: 'error', list: previous, error: error instanceof Error ? error.message : String(error) })
  }
}

/** Load Proactive Inbox briefings, alerts, decisions, and results; degrades gracefully on older Hubs. */
export async function loadSuperagentInbox(): Promise<void> {
  const previous = $superagent.get().inbox?.list ?? []
  const prevUnread = $superagent.get().inbox?.unreadCount ?? $superagent.get().inboxUnread ?? 0
  if (effectiveMode() === 'local') {
    if (!localGateway) {
      patchInbox({ phase: 'error', list: previous, unreadCount: prevUnread, error: 'Local daemon gateway is not connected.' })
      return
    }
    patchInbox({ phase: 'loading', list: previous, unreadCount: prevUnread })
    try {
      const { items, unreadCount } = parseSuperagentInbox(await localGateway.request('superagent.list', { kind: 'inbox' }))
      patchInbox({ phase: 'ready', list: items, unreadCount })
    } catch (error) {
      if (isUnsupportedSuperagentRpc(error)) {
        patchInbox({ phase: 'unsupported', list: [], unreadCount: 0 })
        return
      }
      patchInbox({ phase: 'error', list: previous, unreadCount: prevUnread, error: error instanceof Error ? error.message : String(error) })
    }
    return
  }
  if (link === undefined) {
    patchInbox({ phase: 'error', list: previous, unreadCount: prevUnread, error: 'Not connected to the Hub.' })
    return
  }
  patchInbox({ phase: 'loading', list: previous, unreadCount: prevUnread })
  try {
    const { items, unreadCount } = parseSuperagentInbox(await requestOptionalHubRpc(link.connection, 'supervisor.inbox.list', {}))
    patchInbox({ phase: 'ready', list: items, unreadCount })
  } catch (error) {
    if (isUnsupportedSuperagentRpc(error)) {
      patchInbox({ phase: 'unsupported', list: [], unreadCount: 0 })
      return
    }
    patchInbox({ phase: 'error', list: previous, unreadCount: prevUnread, error: error instanceof Error ? error.message : String(error) })
  }
}

/** Switch the active Chat thread to a child Dot (`id` or `name`) or back to main Superagent (`null` / `'main'`). */
export async function selectSuperagentDot(dotIdOrName: string | null): Promise<boolean> {
  const trimmed = dotIdOrName?.trim() ?? ''
  const toMain = !trimmed || trimmed.toLowerCase() === 'main' || trimmed.toLowerCase() === 'superagent'
  if (toMain) {
    const current = $superagent.get()
    $superagent.set({
      ...current,
      pane: 'chat',
      picker: null,
      activeDotId: null,
      activeDot: null
    })
    if (effectiveMode() === 'local' && localGateway) {
      localOpened = false
      await openLocalSuperagent(null)
    }
    setSuperagentNotice(undefined)
    return true
  }

  let dots = $superagent.get().dots?.list ?? []
  let matched = dots.find(dot => dot.id === trimmed || dot.name.toLowerCase() === trimmed.toLowerCase())
  if (!matched && dots.length === 0) {
    await loadSuperagentDots()
    dots = $superagent.get().dots?.list ?? []
    matched = dots.find(dot => dot.id === trimmed || dot.name.toLowerCase() === trimmed.toLowerCase())
  }
  const resolvedId = matched?.id ?? trimmed
  const current = $superagent.get()
  $superagent.set({
    ...current,
    pane: 'chat',
    picker: null,
    activeDotId: resolvedId,
    activeDot: matched ?? null
  })
  if (effectiveMode() === 'local' && localGateway) {
    localOpened = false
    await openLocalSuperagent(resolvedId)
  }
  setSuperagentNotice(undefined)
  return true
}

/** Pause, resume, retire, or wake a persistent child Dot. */
export async function controlSuperagentDot(
  id: string,
  action: 'pause' | 'resume' | 'retire' | 'wake_now'
): Promise<boolean> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    try {
      const res = await localGateway.request<{ ok?: boolean; dots?: readonly LocalSuperagentDotWire[]; error?: string }>(
        'superagent.control',
        { dot: { id, action } }
      )
      if (!res || res.ok === false) {
        setSuperagentNotice(res?.error || `Could not ${action} agent ${id}.`)
        return false
      }
      if (Array.isArray(res.dots)) {
        patchDots({ phase: 'ready', list: parseSuperagentDots(res.dots) })
      } else {
        await loadSuperagentDots()
      }
      const label = action === 'wake_now' ? 'Wake triggered' : `Agent ${action}d`
      setSuperagentNotice(`${label}.`)
      return true
    } catch (error) {
      setSuperagentNotice(error instanceof Error ? error.message : String(error))
      return false
    }
  }
  setSuperagentNotice('Dot controls are supported in local mode (/local).')
  return false
}

/** Toggle, remove, or check a World Watcher immediately. */
export async function controlSuperagentWatch(
  id: string,
  action: 'toggle' | 'remove' | 'check_now',
  enabled?: boolean
): Promise<boolean> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    try {
      const res = await localGateway.request<{ ok?: boolean; error?: string }>('superagent.control', {
        watch: { id, action, ...(enabled === undefined ? {} : { enabled }) }
      })
      if (!res || res.ok === false) {
        setSuperagentNotice(res?.error || `Could not update watcher ${id}.`)
        return false
      }
      await loadSuperagentWatches()
      setSuperagentNotice(
        action === 'check_now'
          ? 'Watcher check completed.'
          : action === 'remove'
            ? 'Watcher removed.'
            : enabled
              ? 'Watcher resumed.'
              : 'Watcher paused.'
      )
      return true
    } catch (error) {
      setSuperagentNotice(error instanceof Error ? error.message : String(error))
      return false
    }
  }
  setSuperagentNotice('World Watcher controls are supported in local mode (/local).')
  return false
}

/** Mark one Inbox item (or all items when `id` is omitted) as read. */
export async function markSuperagentInboxRead(id?: string): Promise<boolean> {
  const applyLocalMark = (reportedUnread?: number): void => {
    const current = $superagent.get()
    const prevList = current.inbox?.list ?? []
    const nextList = prevList.map(item => (!id || item.id === id ? { ...item, read: true } : item))
    const unreadCount =
      typeof reportedUnread === 'number' && Number.isFinite(reportedUnread)
        ? Math.max(0, Math.floor(reportedUnread))
        : nextList.filter(item => !item.read).length
    patchInbox({ phase: 'ready', list: nextList, unreadCount })
  }

  if (effectiveMode() === 'local') {
    if (!localGateway) return false
    try {
      const res = await localGateway.request<{ ok?: boolean; unread_count?: number; error?: string }>(
        'superagent.control',
        { inbox_read: id ?? 'all' }
      )
      if (!res || res.ok === false) return false
      applyLocalMark(res.unread_count)
      return true
    } catch {
      return false
    }
  }
  if (link === undefined) return false
  try {
    const res = (await requestOptionalHubRpc(
      link.connection,
      'supervisor.inbox.mark_read',
      id ? { id } : { all: true }
    )) as { ok?: boolean; unread_count?: number } | null
    applyLocalMark(res?.unread_count)
    return true
  } catch {
    return false
  }
}

export async function respondToSuperagentCard(confirmationId: string, decision: 'confirm' | 'cancel'): Promise<void> {
  if (effectiveMode() === 'local') {
    if (!localGateway) return
    try {
      const res = await localGateway.request<{ ok?: boolean; state?: string }>('superagent.respond', {
        confirmation_id: confirmationId,
        decision
      })
      if (res?.state) {
        const current = $superagent.get()
        const validState =
          res.state === 'confirmed' || res.state === 'cancelled' || res.state === 'expired' || res.state === 'failed'
            ? res.state
            : decision === 'confirm'
              ? 'confirmed'
              : 'cancelled'
        $superagent.set({
          ...current,
          hub: {
            ...current.hub,
            supervisor: {
              ...current.hub.supervisor,
              confirmations: current.hub.supervisor.confirmations.map(card =>
                card.id === confirmationId ? { ...card, state: validState } : card
              )
            }
          }
        })
      }
    } catch {
      /* leave card state intact on error */
    }
    return
  }
  if (controller === undefined) return
  await controller.supervisorRespond(confirmationId, decision)
}

/** Retry after a failure: forget the failed attempt and open again. */
export function retrySuperagent(): Promise<void> {
  if (effectiveMode() === 'local') {
    localOpened = false
    return openSuperagent()
  }
  if (controller !== undefined) {
    controller.reconnectNow()
    return Promise.resolve()
  }
  const current = $superagent.get()
  $superagent.set({
    phase: 'idle',
    mode: 'hub',
    hub: current.hub,
    ...(current.pane === undefined ? {} : { pane: current.pane }),
    ...(current.picker === undefined ? {} : { picker: current.picker }),
    ...(current.pickerFilter === undefined ? {} : { pickerFilter: current.pickerFilter }),
    ...(current.notice === undefined ? {} : { notice: current.notice })
  })
  return openSuperagent()
}

export interface LocalMachineDetectContext {
  readonly hostname?: string
  readonly cwd?: string
}

function normalizeHost(value: string): string {
  return value.trim().toLowerCase().replace(/\.local$/i, '')
}

/**
 * Identify which Hub machine corresponds to this terminal's local host.
 * Checks online model-capable machines first, then falls back to any matching machine.
 */
export function detectLocalMachineId(
  machines: readonly MachineView[],
  workspaces: Readonly<Record<string, WorkspaceView>>,
  ctx?: LocalMachineDetectContext
): string | undefined {
  if (machines.length === 0) return undefined
  const rawHost = (ctx?.hostname ?? hostname()).trim().toLowerCase()
  const shortHost = normalizeHost(rawHost)
  const rawCwd = (ctx?.cwd ?? process.cwd()).trim()
  const cwdBase = rawCwd ? basename(rawCwd).toLowerCase() : ''

  const tiers: readonly (readonly MachineView[])[] = [
    machines.filter(m => m.health === 'online' && m.modelsSupported),
    machines
  ]

  for (const pool of tiers) {
    if (pool.length === 0) continue

    if (shortHost) {
      const byHost = pool.find(m => {
        const idNorm = normalizeHost(m.id)
        const labelNorm = normalizeHost(m.label)
        return (
          idNorm === shortHost ||
          labelNorm === shortHost ||
          m.id.toLowerCase() === rawHost ||
          m.label.toLowerCase() === rawHost ||
          (shortHost.length >= 3 && (labelNorm.startsWith(shortHost) || idNorm.startsWith(shortHost)))
        )
      })
      if (byHost) return byHost.id
    }

    const byLocal = pool.find(m => m.id.toLowerCase() === 'local' || m.label.toLowerCase() === 'local')
    if (byLocal) return byLocal.id

    if (cwdBase) {
      const byWorkspace = pool.find(m => {
        if (m.id.toLowerCase() === cwdBase) return true
        return m.workspaceIds.some(wsId => {
          const ws = workspaces[wsId]
          return Boolean(ws && ws.label.trim().toLowerCase() === cwdBase)
        })
      })
      if (byWorkspace) return byWorkspace.id
    }
  }

  return undefined
}

const MODEL_FAILURE_RE = /could not reach its model|not logged in|model.*(?:failed|error|unreachable|offline)|XERXES stopped:.*(?:model|auth|login|unreachable|offline)/i

/** True when the supervisor's saved model appears broken, unauthenticated, or unreachable. */
export function hasSupervisorModelFailure(view: SuperagentView): boolean {
  const sup = view.hub.supervisor
  if (sup.error && MODEL_FAILURE_RE.test(sup.error)) return true
  const last = sup.messages.at(-1)
  if (last && (last.role === 'system' || last.role === 'xerxes') && MODEL_FAILURE_RE.test(last.text)) {
    return true
  }
  return false
}

export interface SuperagentSlashSpec {
  readonly name: string
  readonly usage: string
  readonly description: string
}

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
  const query = draft.slice(1).toLowerCase()
  if (!query) return SUPERAGENT_SLASH_COMMANDS
  const prefixMatches = SUPERAGENT_SLASH_COMMANDS.filter(cmd => cmd.name.startsWith(query))
  if (prefixMatches.length > 0) return prefixMatches
  return SUPERAGENT_SLASH_COMMANDS.filter(
    cmd => cmd.name.includes(query) || cmd.description.toLowerCase().includes(query)
  )
}

function summarizeAutopilot(view: SuperagentView): string {
  const ap = view.hub.autopilot
  if (ap.unsupported) return 'Autopilot is not supported by this Hub.'
  if (ap.error) return `Autopilot error: ${ap.error}`
  const parts: string[] = []
  if (ap.all?.active) {
    parts.push(`All workspaces ON (${ap.all.mode})`)
  }
  const activeRows = ap.rows.filter(row => row.active && !row.viaAll)
  for (const row of activeRows) {
    parts.push(`${row.label || row.workspaceId} ON (${row.mode})`)
  }
  if (parts.length === 0) {
    return ap.phase === 'idle' ? 'Autopilot status loading…' : 'Autopilot: off across all workspaces.'
  }
  return `Autopilot: ${parts.join(' · ')}`
}

function summarizeSafety(view: SuperagentView): string {
  const ctrl = view.control
  if (!ctrl || ctrl.phase === 'idle' || ctrl.phase === 'loading') {
    return 'Safety controls loading…'
  }
  if (ctrl.phase === 'error' && !ctrl.data) {
    return `Safety: ${ctrl.error ?? 'unavailable'}`
  }
  const data = ctrl.data
  if (!data) return 'Safety controls unavailable.'
  const state = data.killed ? 'KILLED' : data.paused ? 'PAUSED' : 'active'
  const usage = `actions ${data.usage.actions} · wakes ${data.usage.wakes} · calls ${data.usage.modelCalls}`
  return `Safety: ${state} · ${usage}`
}

/**
 * Execute a Superagent slash command (with leading `/`).
 * Returns `true` if handled as a Superagent command, `false` if it should be sent as a chat prompt.
 */
export async function runSuperagentSlashCommand(rawInput: string): Promise<boolean> {
  const trimmed = rawInput.trim()
  if (!trimmed.startsWith('/')) return false
  const body = trimmed.slice(1).trim()
  if (!body) return false
  const space = body.search(/\s/)
  const cmd = (space === -1 ? body : body.slice(0, space)).toLowerCase()
  const rest = space === -1 ? '' : body.slice(space + 1).trim()

  if (cmd === 'local') {
    await switchSuperagentMode('local')
    setSuperagentNotice('Running Superagent locally on this machine.')
    return true
  }

  if (cmd === 'hub') {
    await switchSuperagentMode('hub')
    setSuperagentNotice('Connected to remote Hub Superagent. Type /local to switch back.')
    return true
  }

  if (cmd === 'model') {
    setSuperagentPane('chat')
    setSuperagentNotice(undefined)
    setSuperagentPicker('model', rest)
    void loadSuperagentConfig()
    return true
  }

  if (cmd === 'effort' || cmd === 'reasoning') {
    const view = $superagent.get()
    const saved = view.hub.supervisorConfig.config
    if (!saved) {
      setSuperagentPane('chat')
      setSuperagentNotice("Choose XERXES's model first with /model.")
      setSuperagentPicker('model')
      void loadSuperagentConfig()
      return true
    }
    if (!rest) {
      setSuperagentPane('chat')
      setSuperagentNotice(undefined)
      setSuperagentPicker('effort')
      return true
    }
    const lower = rest.toLowerCase()
    const nextEffort = lower === 'default' || lower === 'none' || lower === 'off' ? null : rest
    const ok = await saveSuperagentConfig({
      machineId: saved.machineId,
      profile: saved.profile,
      model: saved.model,
      effort: nextEffort
    })
    if (ok) {
      setSuperagentNotice(`XERXES thinking effort set to ${nextEffort ?? 'default'}.`)
    } else {
      const err = $superagent.get().hub.supervisorConfig.saveError
      setSuperagentNotice(err ? `Could not set effort: ${err}` : 'Could not update XERXES effort.')
    }
    return true
  }

  if (cmd === 'autopilot') {
    const tokens = rest ? rest.split(/\s+/) : []
    const sub = (tokens[0] ?? 'status').toLowerCase()
    const target = tokens[1]?.trim() || '*'
    if (sub === 'status' || sub === '') {
      await loadSuperagentAutopilot()
      setSuperagentNotice(summarizeAutopilot($superagent.get()))
      return true
    }
    if (sub === 'on' || sub === 'auto' || sub === 'observe') {
      const mode: 'auto' | 'observe' = sub === 'observe' ? 'observe' : 'auto'
      const ok = await saveSuperagentAutopilot({ workspaceId: target, enabled: true, mode })
      if (ok) {
        setSuperagentNotice(`Autopilot enabled (${mode}) for ${target === '*' ? 'all workspaces' : target}.`)
      } else {
        const err = $superagent.get().hub.autopilot.saveError
        setSuperagentNotice(err ? `Autopilot refused: ${err}` : 'Could not enable Autopilot.')
      }
      return true
    }
    if (sub === 'off' || sub === 'disable') {
      const ok = await saveSuperagentAutopilot({ workspaceId: target, enabled: false })
      if (ok) {
        setSuperagentNotice(`Autopilot turned off for ${target === '*' ? 'all workspaces' : target}.`)
      } else {
        const err = $superagent.get().hub.autopilot.saveError
        setSuperagentNotice(err ? `Autopilot refused: ${err}` : 'Could not turn off Autopilot.')
      }
      return true
    }
    setSuperagentNotice('Usage: /autopilot [on|off|observe|status] [workspace_id|*]')
    return true
  }

  if (cmd === 'safety') {
    const sub = (rest.split(/\s+/)[0] ?? 'status').toLowerCase()
    if (sub === 'status' || sub === '') {
      await loadSuperagentControl()
      setSuperagentNotice(summarizeSafety($superagent.get()))
      return true
    }
    if (sub === 'pause') {
      const ok = await toggleSuperagentPause(true)
      setSuperagentNotice(ok ? 'XERXES paused. Type /safety resume to continue.' : ($superagent.get().control?.error ?? 'Could not pause XERXES.'))
      return true
    }
    if (sub === 'resume' || sub === 'unpause') {
      const ok = await toggleSuperagentPause(false)
      setSuperagentNotice(ok ? 'XERXES resumed.' : ($superagent.get().control?.error ?? 'Could not resume XERXES.'))
      return true
    }
    if (sub === 'kill') {
      setSuperagentNotice('Kill requires explicit owner confirmation in Hub/Desktop safety controls; use /safety pause here.')
      return true
    }
    setSuperagentNotice('Usage: /safety [pause|resume|status]')
    return true
  }

  if (cmd === 'chat') {
    setSuperagentPicker(null)
    setSuperagentPane('chat')
    setSuperagentNotice(undefined)
    return true
  }
  if (cmd === 'agents' || cmd === 'dots') {
    setSuperagentPicker(null)
    setSuperagentPane('agents')
    setSuperagentNotice(undefined)
    void loadSuperagentDots()
    return true
  }
  if (cmd === 'agent') {
    if (!rest) {
      setSuperagentPicker(null)
      setSuperagentPane('agents')
      setSuperagentNotice(undefined)
      void loadSuperagentDots()
      return true
    }
    await selectSuperagentDot(rest)
    return true
  }
  if (cmd === 'jobs') {
    setSuperagentPicker(null)
    setSuperagentPane('jobs')
    setSuperagentNotice(undefined)
    void loadSuperagentJobs()
    return true
  }
  if (cmd === 'memory' || cmd === 'schedules' || cmd === 'watches') {
    setSuperagentPicker(null)
    setSuperagentPane('memory')
    setSuperagentNotice(undefined)
    void loadSuperagentMemoryAndSchedules()
    return true
  }
  if (cmd === 'inbox') {
    setSuperagentPicker(null)
    setSuperagentPane('inbox')
    setSuperagentNotice(undefined)
    void loadSuperagentInbox()
    return true
  }
  if (cmd === 'briefing') {
    setSuperagentPicker(null)
    setSuperagentPane('chat')
    setSuperagentNotice(undefined)
    void sendToSuperagent('Generate a concise executive briefing covering active Dots, jobs, world watchers, fleet health, and unread inbox items.')
    return true
  }
  if (cmd === 'fleet') {
    setSuperagentPicker(null)
    setSuperagentPane('fleet')
    setSuperagentNotice(undefined)
    return true
  }
  if (cmd === 'help') {
    setSuperagentNotice('Commands: /model, /effort, /agents (/dots), /agent <name|main>, /watches, /inbox, /briefing, /local, /hub, /autopilot, /safety, /jobs, /memory, /fleet')
    return true
  }

  setSuperagentNotice(`Unknown Superagent command "/${cmd}". Type /help for available commands.`)
  return true
}

/** Tear everything down (process exit and tests). */
export function disposeSuperagent(): void {
  teardownHubConnection()
  localOpened = false
  opening = undefined
  $superagent.set({ phase: 'idle', mode: 'local', pane: 'chat', hub: initialHubState() })
}
