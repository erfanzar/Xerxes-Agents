// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { UsageReportView } from '../auth/usageView.js'
import type { HubEvent, WorkspaceHealth } from '../hub/protocol.js'
import type { ConnectionStatus } from './bridge.js'
import { foldSummaryEvent, presenceChips, type HistoryPage, type PresenceEntry, type SupervisorConfirmation, type SupervisorMessage, type SupervisorStep } from './hubParsers.js'
import {
  AUTOPILOT_ALL_ID, taskKey, type AutopilotRow, type AutopilotView, type DeviceView, type MachineView, type PresenceChip, type SupervisorChoice, type SupervisorConfigStatus, type SupervisorConfigView, type SupervisorOptions,
  type TaskOptions, type TaskSummary, type WatchRow, type WatchView, type WorkspaceDiffResult, type WorkspaceView,
} from './hubTypes.js'
import { EMPTY_TAIL, RESOLUTIONS, foldSessionEvent, type Block, type PendingInteraction, type SessionTail } from './sessionFold.js'
import type { AgentRow, AgentStep, TaskStatus, TodoItem } from './taskTypes.js'
import { compactObj } from './wireSchema.js'

/** Framework-agnostic immutable state & store for Hub clients (compatible with useSyncExternalStore). Browser-safe. */

export const OLDER_BLOCKS_LIMIT = 360
export const SUPERVISOR_MESSAGE_LIMIT = 100
export const SUPERVISOR_STEP_LIMIT = 60

export type ConfigPhase = 'idle' | 'requested' | 'accepted' | 'rejected' | 'unknown'
export type LoadPhase = 'idle' | 'loading' | 'ready' | 'error'
export type DecisionKind = 'once' | 'deny' | 'session'
export type SupervisorPhase = 'idle' | 'loading' | 'ready' | 'unsupported' | 'error'
export type AutopilotThreadPhase = 'idle' | 'loading' | 'ready' | 'hidden' | 'error'
export type InboxStatusFilter = 'all' | 'needs_you' | 'working' | 'failed' | 'idle'

export interface ConfigField { readonly effective?: string; readonly requested?: string; readonly phase: ConfigPhase; readonly message?: string }
export interface DecisionState { readonly phase: 'sending' | 'failed' | 'unknown' | 'resolved'; readonly decision: DecisionKind; readonly message?: string; readonly by?: string; readonly already?: boolean }
export interface SendState { readonly phase: 'idle' | 'sending' | 'failed' | 'unknown'; readonly message?: string; readonly commandId?: string }
export interface AgentsState { readonly phase: LoadPhase; readonly rows: readonly AgentRow[]; readonly error?: string }
export interface AgentDetailState { readonly phase: LoadPhase; readonly agentId?: string; readonly agent?: AgentRow; readonly steps: readonly AgentStep[]; readonly truncated: boolean; readonly error?: string }
export interface TaskOptionsState { readonly phase: LoadPhase; readonly options?: TaskOptions; readonly error?: string; readonly unsupported?: boolean }
export interface WorkspaceDiffState { readonly phase: LoadPhase; readonly result?: WorkspaceDiffResult; readonly error?: string; readonly unsupported?: boolean }

/** Requests one task is waiting on, read without opening it. `signature` names the task summary the read was made for. */
export interface TaskRequestsState {
  readonly phase: 'loading' | 'ready' | 'error'
  readonly signature: string
  readonly items: readonly PendingInteraction[]
  readonly complete: boolean
  readonly decisions: Readonly<Record<string, DecisionState>>
  readonly error?: string
}

export const IDLE_AGENTS: AgentsState = Object.freeze({ phase: 'idle' as const, rows: [] })
export const IDLE_AGENT_DETAIL: AgentDetailState = Object.freeze({ phase: 'idle' as const, steps: [], truncated: false })
export const IDLE_TASK_OPTIONS: TaskOptionsState = Object.freeze({ phase: 'idle' as const })
export const IDLE_WORKSPACE_DIFF: WorkspaceDiffState = Object.freeze({ phase: 'idle' as const })
export const INITIAL_CONFIG: ConfigField = Object.freeze({ phase: 'idle' as const })

export interface SelectedSession {
  readonly workspaceId: string
  readonly sessionId: string
  readonly agents: AgentsState
  readonly agentDetail: AgentDetailState
  readonly options: TaskOptionsState
  readonly diff: WorkspaceDiffState
  readonly pendingChecked?: boolean
  readonly phase: 'loading' | 'ready' | 'error'
  readonly error?: string
  readonly tail: SessionTail
  readonly older: readonly Block[]
  readonly historyActionIds: readonly string[]
  readonly olderCursor?: string | number
  readonly hasOlder: boolean
  readonly loadingOlder: boolean
  readonly olderError?: string
  readonly model: ConfigField
  readonly effort: ConfigField
  readonly mode: ConfigField
  readonly goal: ConfigField & { readonly revision?: number }
  readonly decisions: Readonly<Record<string, DecisionState>>
  readonly send: SendState
}

export interface SupervisorState {
  readonly phase: SupervisorPhase
  readonly threadId?: string
  readonly messages: readonly SupervisorMessage[]
  readonly confirmations: readonly SupervisorConfirmation[]
  readonly busy: boolean
  readonly working?: boolean
  readonly workingSince?: number | null
  readonly steps?: readonly SupervisorStep[]
  readonly error?: string
}

export interface UsageExtras {
  readonly billableCostUsd?: number
  readonly subscriptionLabel?: string
  readonly inputTokens: number
  readonly outputTokens: number
  readonly unavailable: readonly string[]
}

export type UsageState =
  | { readonly phase: 'idle' }
  | { readonly phase: 'loading'; readonly report?: UsageReportView; readonly extras?: UsageExtras }
  | { readonly phase: 'ready'; readonly report: UsageReportView; readonly extras?: UsageExtras }
  | { readonly phase: 'error'; readonly message: string; readonly report?: UsageReportView; readonly extras?: UsageExtras }

export interface MachinesState { readonly phase: LoadPhase; readonly list: readonly MachineView[]; readonly error?: string }
export interface DevicesState {
  readonly phase: LoadPhase; readonly list: readonly DeviceView[]; readonly canRevokeAll: boolean; readonly revokingId?: string; readonly error?: string; readonly unsupported?: boolean
  /** Signing out this device failed. Kept apart from `error`, which is about loading the list. */
  readonly revokeError?: { readonly deviceId: string; readonly message: string }
}
export interface SupervisorOptionsState { readonly phase: LoadPhase; readonly options?: SupervisorOptions; readonly error?: string }

export interface SupervisorConfigState {
  readonly phase: LoadPhase
  readonly status: SupervisorConfigStatus | 'unknown'
  readonly config?: SupervisorChoice
  readonly canEdit: boolean
  readonly message?: string
  readonly error?: string
  readonly options: SupervisorOptionsState
  readonly saving: boolean
  readonly saveError?: string
}

export interface AutopilotState {
  readonly phase: LoadPhase
  readonly canEdit: boolean
  readonly rows: readonly AutopilotRow[]
  readonly all?: AutopilotRow
  readonly error?: string
  readonly savingId?: string
  readonly saveError?: string
  readonly unsupported: boolean
}

export interface AutopilotPatch { readonly phase?: LoadPhase; readonly error?: string; readonly savingId?: string | undefined; readonly saveError?: string; readonly unsupported?: boolean }

export interface AutopilotThreadState {
  readonly phase: AutopilotThreadPhase
  readonly threadId?: string
  readonly messages: readonly SupervisorMessage[]
  readonly confirmations: readonly SupervisorConfirmation[]
  readonly working?: boolean
  readonly steps?: readonly SupervisorStep[]
  readonly error?: string
}

export interface WatchState {
  readonly phase: LoadPhase
  readonly canEdit: boolean
  readonly rows: readonly WatchRow[]
  readonly error?: string
  readonly savingKey?: string
  readonly saveError?: string
  readonly unsupported: boolean
}

export interface WatchPatch { readonly phase?: LoadPhase; readonly error?: string; readonly savingKey?: string | undefined; readonly saveError?: string; readonly unsupported?: boolean }

export interface HubState {
  readonly connection: ConnectionStatus
  readonly selfUserId?: string
  readonly workspaces: Readonly<Record<string, WorkspaceView>>
  readonly workspaceOrder: readonly string[]
  readonly tasks: Readonly<Record<string, TaskSummary>>
  readonly inboxLoaded: boolean
  readonly inboxError?: string
  readonly presence: Readonly<Record<string, readonly PresenceEntry[]>>
  readonly selected?: SelectedSession
  readonly requests: Readonly<Record<string, TaskRequestsState>>
  readonly usage: UsageState
  readonly supervisor: SupervisorState
  readonly machines: MachinesState
  readonly devices: DevicesState
  readonly supervisorConfig: SupervisorConfigState
  readonly autopilot: AutopilotState
  readonly autopilotThread: AutopilotThreadState
  readonly watch: WatchState
}

export type HubAction =
  | { readonly type: 'connection'; readonly status: ConnectionStatus }
  | { readonly type: 'self'; readonly userId: string }
  | { readonly type: 'workspaces'; readonly list: readonly WorkspaceView[] }
  | { readonly type: 'workspaceHealth'; readonly workspaceId: string; readonly health: WorkspaceHealth }
  | { readonly type: 'summaries'; readonly workspaceId: string; readonly tasks: readonly TaskSummary[] }
  | { readonly type: 'inboxLoaded' }
  | { readonly type: 'inboxError'; readonly message: string | undefined }
  | { readonly type: 'events'; readonly events: readonly HubEvent[]; readonly tail?: boolean }
  | { readonly type: 'presence'; readonly workspaceId: string; readonly sessionId?: string; readonly entries: readonly PresenceEntry[] }
  | { readonly type: 'select'; readonly workspaceId: string; readonly sessionId: string }
  | { readonly type: 'deselect' }
  | { readonly type: 'historyLoaded'; readonly workspaceId: string; readonly sessionId: string; readonly page: HistoryPage; readonly throughIds: readonly string[] }
  | { readonly type: 'pendingRestored'; readonly workspaceId: string; readonly sessionId: string; readonly pending: readonly PendingInteraction[]; readonly complete?: boolean; readonly throughIds?: readonly string[] }
  | { readonly type: 'requests'; readonly workspaceId: string; readonly sessionId: string; readonly state: Omit<TaskRequestsState, 'decisions'> }
  | { readonly type: 'requestDecision'; readonly workspaceId: string; readonly sessionId: string; readonly interactionId: string; readonly state: DecisionState }
  | { readonly type: 'agents'; readonly workspaceId: string; readonly sessionId: string; readonly state: AgentsState }
  | { readonly type: 'agentDetail'; readonly workspaceId: string; readonly sessionId: string; readonly state: AgentDetailState }
  | { readonly type: 'taskOptions'; readonly workspaceId: string; readonly sessionId: string; readonly state: TaskOptionsState }
  | { readonly type: 'workspaceDiff'; readonly workspaceId: string; readonly sessionId: string; readonly state: WorkspaceDiffState }
  | { readonly type: 'sessionReady'; readonly workspaceId: string; readonly sessionId: string }
  | { readonly type: 'sessionReset'; readonly workspaceId: string; readonly sessionId: string }
  | { readonly type: 'sessionError'; readonly workspaceId: string; readonly sessionId: string; readonly message: string }
  | { readonly type: 'olderLoading' }
  | { readonly type: 'olderLoaded'; readonly blocks: readonly Block[]; readonly cursor?: string | number; readonly hasMore: boolean; readonly todos?: readonly TodoItem[]; readonly todosCallId?: string }
  | { readonly type: 'olderFailed'; readonly message: string }
  | { readonly type: 'decision'; readonly interactionId: string; readonly state: DecisionState | undefined; readonly workspaceId?: string; readonly sessionId?: string }
  | { readonly type: 'send'; readonly state: SendState; readonly workspaceId?: string; readonly sessionId?: string }
  | { readonly type: 'config'; readonly field: 'model' | 'effort' | 'mode' | 'goal'; readonly value: Partial<ConfigField> & { readonly revision?: number }; readonly workspaceId?: string; readonly sessionId?: string }
  | { readonly type: 'usage'; readonly state: UsageState }
  | { readonly type: 'supervisor'; readonly patch: Partial<Omit<SupervisorState, 'error'>> & { readonly error?: string | undefined } }
  | { readonly type: 'supervisorMessages'; readonly messages: readonly SupervisorMessage[] }
  | { readonly type: 'supervisorConfirmations'; readonly confirmations: readonly SupervisorConfirmation[] }
  | { readonly type: 'supervisorConfirmation'; readonly id: string; readonly patch: Partial<SupervisorConfirmation> }
  | { readonly type: 'threadRefreshed'; readonly thread: 'shared' | 'autopilot'; readonly threadId?: string; readonly messages: readonly SupervisorMessage[]; readonly confirmations: readonly SupervisorConfirmation[]; readonly working: boolean; readonly workingSince?: number | null }
  | { readonly type: 'machines'; readonly state: MachinesState }
  | { readonly type: 'devices'; readonly state: DevicesState }
  | { readonly type: 'supervisorConfigView'; readonly view: SupervisorConfigView }
  | { readonly type: 'supervisorConfig'; readonly patch: Partial<Pick<SupervisorConfigState, 'phase' | 'error' | 'saving' | 'saveError' | 'status'>> }
  | { readonly type: 'supervisorConfigOptions'; readonly state: SupervisorOptionsState }
  | { readonly type: 'autopilotView'; readonly view: AutopilotView }
  | { readonly type: 'autopilotRow'; readonly row: AutopilotRow }
  | { readonly type: 'autopilot'; readonly patch: AutopilotPatch }
  | { readonly type: 'autopilotThread'; readonly patch: Partial<AutopilotThreadState> }
  | { readonly type: 'autopilotThreadMessages'; readonly messages: readonly SupervisorMessage[] }
  | { readonly type: 'supervisorStep'; readonly thread: 'shared' | 'autopilot'; readonly step: SupervisorStep }
  | { readonly type: 'autopilotThreadConfirmations'; readonly confirmations: readonly SupervisorConfirmation[] }
  | { readonly type: 'autopilotThreadConfirmation'; readonly id: string; readonly patch: Partial<SupervisorConfirmation> }
  | { readonly type: 'watchView'; readonly view: WatchView }
  | { readonly type: 'watchRow'; readonly row: WatchRow }
  | { readonly type: 'watch'; readonly patch: WatchPatch }

export const initialAutopilot = (): AutopilotState => ({ phase: 'idle', canEdit: false, rows: [], unsupported: false })
export const initialAutopilotThread = (): AutopilotThreadState => ({ phase: 'idle', messages: [], confirmations: [] })
export const initialWatch = (): WatchState => ({ phase: 'idle', canEdit: false, rows: [], unsupported: false })
export const initialSupervisorConfig = (): SupervisorConfigState => ({ phase: 'idle', status: 'unknown', canEdit: false, options: { phase: 'idle' }, saving: false })
export const watchKey = (workspaceId: string, taskId: string): string => `${workspaceId}\u001f${taskId}`
export const presenceKey = (workspaceId: string, sessionId?: string): string => `${workspaceId}\u001f${sessionId ?? ''}`
export const autopilotPendingCount = (state: Pick<HubState, 'autopilotThread'>): number =>
  state.autopilotThread.confirmations.filter(c => c.state === 'pending' && c.auto !== true).length
export const activeWatchRows = (state: Pick<HubState, 'watch'>): readonly WatchRow[] => state.watch.rows.filter(r => r.active)
export const watchRowFor = (state: Pick<HubState, 'watch'>, workspaceId: string, taskId: string): WatchRow | undefined =>
  state.watch.rows.find(r => r.workspaceId === workspaceId && r.taskId === taskId)
export const activeAutopilotRows = (state: Pick<HubState, 'autopilot'>): readonly AutopilotRow[] => state.autopilot.rows.filter(r => r.active)

export function isHubOwner(state: Pick<HubState, 'autopilot' | 'watch'>): boolean {
  if (state.autopilot.canEdit) return true
  const autopilotKnown = state.autopilot.phase === 'ready' && !state.autopilot.unsupported
  return !autopilotKnown && state.watch.canEdit
}

export function autopilotThreadAvailable(state: Pick<HubState, 'autopilot' | 'autopilotThread' | 'selfUserId' | 'watch'>): boolean {
  if (!isHubOwner(state) || state.selfUserId === undefined || state.autopilotThread.phase === 'hidden') return false
  return state.autopilot.all?.active === true || state.autopilot.rows.some(r => r.active) || state.watch.rows.some(r => r.active) || autopilotPendingCount(state) > 0
}

export function withStep(steps: readonly SupervisorStep[] | undefined, step: SupervisorStep): readonly SupervisorStep[] {
  const current = (steps ?? []).filter(item => item.turnId === step.turnId)
  const index = current.findIndex(item => item.id === step.id)
  if (index !== -1) return current.map((item, i) => (i === index ? { ...step, at: item.at } : item))
  const next = [...current, step]
  return next.length > SUPERVISOR_STEP_LIMIT ? next.slice(next.length - SUPERVISOR_STEP_LIMIT) : next
}

export function initialHubState(): HubState {
  return {
    connection: { state: 'connecting' }, workspaces: {}, workspaceOrder: [], tasks: {}, inboxLoaded: false, presence: {}, requests: {},
    usage: { phase: 'idle' }, supervisor: { phase: 'idle', messages: [], confirmations: [], busy: false },
    machines: { phase: 'idle', list: [] }, devices: { phase: 'idle', list: [], canRevokeAll: false },
    supervisorConfig: initialSupervisorConfig(), autopilot: initialAutopilot(), autopilotThread: initialAutopilotThread(), watch: initialWatch(),
  }
}

const bounded = <T>(items: readonly T[], limit: number): readonly T[] => (items.length > limit ? items.slice(items.length - limit) : items)
const upsertRow = <T>(rows: readonly T[], item: T, match: (row: T) => boolean): readonly T[] => {
  const i = rows.findIndex(match)
  return i === -1 ? [...rows, item] : rows.map((row, idx) => (idx === i ? item : row))
}
const appendUniqueMessages = (existing: readonly SupervisorMessage[], incoming: readonly SupervisorMessage[]): readonly SupervisorMessage[] | undefined => {
  const known = new Set(existing.map(m => m.id))
  const added = incoming.filter(m => !known.has(m.id))
  return added.length === 0 ? undefined : bounded([...existing, ...added], SUPERVISOR_MESSAGE_LIMIT)
}
const mergeConfirmations = (existing: readonly SupervisorConfirmation[], incoming: readonly SupervisorConfirmation[]): readonly SupervisorConfirmation[] => {
  const byId = new Map(existing.map(c => [c.id, c]))
  for (const c of incoming) {
    // A live update leaves out the full request. Keep what was already read.
    const known = c.needsDetail ? byId.get(c.id) : undefined
    if (known?.detail === undefined && known?.localOnly === undefined) { byId.set(c.id, c); continue }
    const { needsDetail: _n, ...rest } = c
    byId.set(c.id, { ...rest, ...compactObj({ detail: known.detail, localOnly: known.localOnly }) })
  }
  return bounded([...byId.values()], 50)
}
const patchConfirmation = (list: readonly SupervisorConfirmation[], id: string, patch: Partial<SupervisorConfirmation>): readonly SupervisorConfirmation[] =>
  list.map(c => {
    if (c.id !== id) return c
    if (patch.state === undefined) return { ...c, ...patch }
    // A new state ends the last failed answer, so an old one is never offered again.
    const { failedDecision: _f, ...rest } = c
    return { ...rest, ...patch }
  })

function applyEntityPatch<S extends { readonly phase: LoadPhase; readonly error?: string; readonly saveError?: string }, K extends 'savingId' | 'savingKey'>(
  current: S,
  rawPatch: { readonly phase?: LoadPhase; readonly error?: string; readonly saveError?: string; readonly unsupported?: boolean } & Partial<Record<K, string | undefined>>,
  saveField: K,
): S {
  const { [saveField]: patchSaving, ...patch } = rawPatch
  const next = { ...current, ...patch } as Record<string, unknown>
  if (rawPatch.phase !== undefined && rawPatch.error === undefined) delete next.error
  if (saveField in rawPatch) {
    if (patchSaving === undefined) delete next[saveField]
    else {
      next[saveField] = patchSaving
      if (rawPatch.saveError === undefined) delete next.saveError
    }
  }
  return next as S
}

function freshSelected(workspaceId: string, sessionId: string): SelectedSession {
  return {
    workspaceId, sessionId, agents: IDLE_AGENTS, agentDetail: IDLE_AGENT_DETAIL, options: IDLE_TASK_OPTIONS, diff: IDLE_WORKSPACE_DIFF,
    phase: 'loading', tail: EMPTY_TAIL, older: [], historyActionIds: [], hasOlder: false, loadingOlder: false,
    model: INITIAL_CONFIG, effort: INITIAL_CONFIG, mode: INITIAL_CONFIG, goal: INITIAL_CONFIG, decisions: {}, send: { phase: 'idle' },
  }
}

function syncConfig(selected: SelectedSession): SelectedSession {
  const eff = selected.tail.effective
  const sync = <F extends ConfigField>(field: F, value: string | undefined): F => {
    if (value === undefined) return field
    const applied = field.requested !== undefined && field.requested === value
    const { requested: _r, message: _m, ...rest } = field
    return applied && (field.phase === 'accepted' || field.phase === 'requested' || field.phase === 'unknown')
      ? ({ ...rest, effective: value, phase: 'idle' } as F) : ({ ...field, effective: value } as F)
  }
  const model = sync(selected.model, eff.model), effort = sync(selected.effort, eff.effort)
  const mode = sync(selected.mode, eff.mode), goal = sync(selected.goal, eff.goal)
  return model === selected.model && effort === selected.effort && mode === selected.mode && goal === selected.goal
    ? selected : { ...selected, model, effort, mode, goal }
}

/** Drop requests the moment they are answered anywhere, or their turn ends. New ones are re-read from the Hub. */
function closeRequests(requests: HubState['requests'], key: string, event: HubEvent): HubState['requests'] {
  const entry = requests[key]
  if (entry === undefined) return requests
  if (event.type === 'turn_begin' || event.type === 'turn_end') {
    const { [key]: _closed, ...rest } = requests
    return rest
  }
  if (!RESOLUTIONS.has(event.type)) return requests
  const id = event.payload.request_id ?? event.payload.id
  const items = entry.items.filter(i => i.id !== id)
  return items.length === entry.items.length ? requests : { ...requests, [key]: { ...entry, items } }
}

function applyEvents(state: HubState, events: readonly HubEvent[], foldTail: boolean): HubState {
  let tasks = state.tasks
  let requests = state.requests
  let selected = state.selected
  let historyTools: Set<string> | undefined
  for (const event of events) {
    const sessionId = event.session_id
    if (sessionId === undefined) continue
    const key = taskKey(event.workspace_id, sessionId)
    requests = closeRequests(requests, key, event)
    const next = foldSummaryEvent(event.workspace_id, tasks[key], event)
    if (next !== tasks[key]) {
      const copy = { ...tasks }
      if (next === undefined) delete copy[key]
      else copy[key] = next
      tasks = copy
    }
    if (!foldTail || !selected || selected.workspaceId !== event.workspace_id || selected.sessionId !== sessionId) continue
    const input = { id: event.event_id, type: event.type, payload: event.payload, ...compactObj({ actor: event.actor }) }
    const folded = foldSessionEvent(selected.tail, input)
    let tail = folded
    if (event.type === 'tool_call') {
      historyTools ??= new Set(selected.older.flatMap(b => (b.kind === 'tool' ? [b.callId] : [])))
      tail = { ...folded, blocks: folded.blocks.filter(b => b.kind !== 'tool' || !historyTools!.has(b.callId)) }
    }
    const older = event.type === 'tool_result' ? foldSessionEvent({ ...EMPTY_TAIL, blocks: selected.older }, input).blocks : selected.older
    if (older !== selected.older) historyTools = undefined
    if (tail !== selected.tail || older !== selected.older) {
      const decisions: Record<string, DecisionState> = { ...selected.decisions }
      for (const id of Object.keys(selected.decisions)) {
        if (!tail.pending.some(item => item.id === id) && selected.tail.pending.some(item => item.id === id)) {
          const mine = selected.decisions[id]
          if (mine?.phase === 'sending') delete decisions[id]
          else if (mine) decisions[id] = { ...mine, phase: 'resolved', ...compactObj({ by: tail.resolved[id]?.by }) }
        }
      }
      selected = syncConfig({ ...selected, tail, older, decisions })
    }
  }
  return tasks === state.tasks && selected === state.selected && requests === state.requests ? state : { ...state, tasks, requests, ...compactObj({ selected }) }
}

const SUFFIX_MATCH_MIN = 80
const IMAGE_OMIT_LINE_RE = /^\[image omitted:\s*\d+(?:\.\d+)?\s*(?:B|KB|MB)\]$/i
const liveText = (live: string): string => (live.endsWith('…') ? live.slice(0, -1) : live).trim()
const normalizeUserBlockText = (text: string): string => text.split('\n').filter(l => !IMAGE_OMIT_LINE_RE.test(l.trim())).join('\n').trim()

function coveredBy(block: { readonly kind: 'assistant' | 'thinking'; readonly text: string }, history: readonly Block[], ended: boolean): boolean {
  const text = liveText(block.text)
  if (!text) return false
  const same = history.flatMap(item => (item.kind === 'assistant' || item.kind === 'thinking') && item.kind === block.kind ? [item.text] : [])
  if (same.some(stored => stored.trim().startsWith(text))) return true
  const newest = same.at(-1)
  return newest !== undefined && (ended || text.length >= SUFFIX_MATCH_MIN) && newest.includes(text)
}

function reconcileHistory(selected: SelectedSession, page: HistoryPage, throughIds: readonly string[]): SelectedSession {
  const pageIds = new Set(page.actionIds)
  const firstOverlap = selected.historyActionIds.findIndex(id => pageIds.has(id))
  const prefixIds = new Set(firstOverlap < 0 ? [] : selected.historyActionIds.slice(0, firstOverlap))
  const prefix = selected.older.filter(b => b.historyActionId !== undefined && prefixIds.has(b.historyActionId))
  const history = [...prefix, ...page.blocks]
  const tools = new Set(history.flatMap(b => (b.kind === 'tool' ? [b.callId] : [])))
  const through = new Set(throughIds)
  const ended = selected.tail.status === 'idle' || selected.tail.status === 'failed'
  let covered = -1
  selected.tail.blocks.forEach((block, index) => {
    if (block.kind === 'tool' && tools.has(block.callId)) covered = index
    else if (block.kind === 'user' && through.has(block.id) && page.blocks.some(item =>
      item.kind === 'user' && normalizeUserBlockText(item.text) === normalizeUserBlockText(block.text)
      && (item.images === block.images || block.images === 0 || (item.images > 0 && block.images > 0)),
    )) covered = index
    else if ((block.kind === 'assistant' || block.kind === 'thinking') && through.has(block.id) && coveredBy(block, history, ended)) covered = index
  })
  const live = selected.tail.blocks.slice(covered + 1).flatMap((block): Block[] => {
    if (block.kind === 'tool') return tools.has(block.callId) ? [] : [block]
    if (block.kind === 'notice') return !ended || block.error ? [block] : []
    if ((block.kind === 'assistant' || block.kind === 'thinking') && ended) {
      if (through.has(block.id)) return []
      if (block.streaming) return [{ ...block, streaming: false }]
    }
    return [block]
  })
  const historyTodos = page.todos !== undefined && page.todosCallId !== undefined && (selected.tail.todosCallId === undefined || tools.has(selected.tail.todosCallId))
  const { error: _error, olderCursor: _cursor, ...rest } = selected
  const keepCursor = prefixIds.size > 0
  const cursor = keepCursor ? selected.olderCursor : page.cursor
  return {
    ...rest, phase: 'ready',
    older: bounded(history, OLDER_BLOCKS_LIMIT),
    historyActionIds: bounded([...prefixIds, ...page.actionIds], OLDER_BLOCKS_LIMIT),
    tail: { ...selected.tail, blocks: live, ...compactObj({ acp: page.acp, todos: historyTodos ? page.todos : undefined, todosCallId: historyTodos ? page.todosCallId : undefined }) },
    hasOlder: keepCursor ? selected.hasOlder : page.hasMore,
    ...compactObj({ olderCursor: cursor }),
  }
}

function scopedSelected(state: HubState, action: { readonly workspaceId?: string; readonly sessionId?: string }): SelectedSession | undefined {
  const s = state.selected
  if (!s) return undefined
  if (action.workspaceId !== undefined && action.workspaceId !== s.workspaceId) return undefined
  if (action.sessionId !== undefined && action.sessionId !== s.sessionId) return undefined
  return s
}

export function reduceHub(state: HubState, action: HubAction): HubState {
  switch (action.type) {
    case 'connection': return { ...state, connection: action.status }
    case 'self': return { ...state, selfUserId: action.userId }
    case 'workspaces': {
      const map: Record<string, WorkspaceView> = {}
      for (const w of action.list) map[w.id] = w
      return { ...state, workspaces: map, workspaceOrder: action.list.map(w => w.id) }
    }
    case 'workspaceHealth': {
      const found = state.workspaces[action.workspaceId]
      return !found || found.health === action.health ? state : { ...state, workspaces: { ...state.workspaces, [found.id]: { ...found, health: action.health } } }
    }
    case 'summaries': {
      const tasks: Record<string, TaskSummary> = {}
      for (const [k, t] of Object.entries(state.tasks)) if (t.workspaceId !== action.workspaceId) tasks[k] = t
      for (const t of action.tasks) tasks[taskKey(t.workspaceId, t.id)] = t
      const requests = Object.fromEntries(Object.entries(state.requests).filter(([k]) => tasks[k] !== undefined))
      return { ...state, tasks, requests }
    }
    case 'inboxLoaded': {
      if (state.inboxLoaded && state.inboxError === undefined) return state
      const { inboxError: _e, ...rest } = state
      return { ...rest, inboxLoaded: true }
    }
    case 'inboxError': {
      if (action.message === undefined) {
        if (state.inboxError === undefined) return state
        const { inboxError: _e, ...rest } = state
        return rest
      }
      return state.inboxError === action.message ? state : { ...state, inboxError: action.message }
    }
    case 'events': return applyEvents(state, action.events, action.tail !== false)
    case 'presence': return { ...state, presence: { ...state.presence, [presenceKey(action.workspaceId, action.sessionId)]: action.entries } }
    case 'select': {
      if (state.selected?.workspaceId === action.workspaceId && state.selected.sessionId === action.sessionId) return state
      const fresh = freshSelected(action.workspaceId, action.sessionId)
      const task = state.tasks[taskKey(action.workspaceId, action.sessionId)]
      return { ...state, selected: task ? syncConfig({ ...fresh, tail: { ...fresh.tail, title: task.title, status: task.status, effective: { model: task.model, goal: task.goalSummary } } }) : fresh }
    }
    case 'deselect': {
      if (!state.selected) return state
      const { selected: _s, ...rest } = state
      return rest
    }
    case 'pendingRestored': {
      const s = scopedSelected(state, action)
      if (!s) return state
      const fresh = action.pending.filter(item => s.tail.resolved[item.id] === undefined)
      if (action.complete === true) {
        const served = new Set(fresh.map(i => i.id))
        const before = new Set(action.throughIds ?? s.tail.pending.map(i => i.id))
        const pending = [...fresh, ...s.tail.pending.filter(i => !served.has(i.id) && !before.has(i.id))]
        const same = pending.length === s.tail.pending.length && pending.every((item, i) => s.tail.pending[i]?.id === item.id)
        // Still waiting on the Hub, so an answer we could not confirm did not land. Let the person answer again.
        const reopened = Object.entries(s.decisions).filter(([id, d]) => d.phase === 'unknown' && served.has(id)).map(([id]) => id)
        if (same && reopened.length === 0 && s.pendingChecked === true) return state
        const decisions = reopened.length === 0 ? s.decisions : Object.fromEntries(Object.entries(s.decisions).filter(([id]) => !reopened.includes(id)))
        return { ...state, selected: { ...s, decisions, pendingChecked: true, tail: same ? s.tail : { ...s.tail, pending } } }
      }
      const known = new Set(s.tail.pending.map(i => i.id))
      const added = fresh.filter(i => !known.has(i.id))
      if (added.length === 0) return s.pendingChecked === true ? state : { ...state, selected: { ...s, pendingChecked: true } }
      return { ...state, selected: { ...s, pendingChecked: true, tail: { ...s.tail, pending: [...s.tail.pending, ...added] } } }
    }
    case 'requests': {
      const key = taskKey(action.workspaceId, action.sessionId), previous = state.requests[key]
      // A late answer must not bring back requests that were closed or superseded while it was on its way.
      if (action.state.phase !== 'loading' && previous?.signature !== action.state.signature) return state
      const known = previous?.decisions ?? {}
      // The Hub still lists the request, so an answer we could not confirm did not land. Let the person answer again.
      const decisions = action.state.phase !== 'ready' ? known
        : Object.fromEntries(Object.entries(known).filter(([id, d]) => d.phase !== 'unknown' || !action.state.items.some(i => i.id === id)))
      const items = action.state.items.filter(i => decisions[i.id]?.phase !== 'resolved')
      return { ...state, requests: { ...state.requests, [key]: { ...action.state, items, decisions } } }
    }
    case 'requestDecision': {
      const key = taskKey(action.workspaceId, action.sessionId), entry = state.requests[key]
      if (entry === undefined) return state
      const items = action.state.phase === 'resolved' ? entry.items.filter(i => i.id !== action.interactionId) : entry.items
      return { ...state, requests: { ...state.requests, [key]: { ...entry, items, decisions: { ...entry.decisions, [action.interactionId]: action.state } } } }
    }
    case 'agents': { const s = scopedSelected(state, action); return s ? { ...state, selected: { ...s, agents: action.state } } : state }
    case 'agentDetail': {
      const s = scopedSelected(state, action)
      if (!s) return state
      if (action.state.phase !== 'loading' && action.state.phase !== 'idle' && action.state.agentId !== s.agentDetail.agentId) return state
      return { ...state, selected: { ...s, agentDetail: action.state } }
    }
    case 'taskOptions': {
      const s = scopedSelected(state, action)
      if (!s) return state
      const opts = action.state.options
      if (!opts) return { ...state, selected: { ...s, options: action.state } }
      const nextTail: SessionTail = {
        ...s.tail,
        effective: { ...s.tail.effective, ...compactObj({ model: opts.effective.model, effort: opts.effective.effort, mode: opts.effective.mode, goal: opts.effective.goal }) },
        ...compactObj({ title: opts.effective.title, acp: opts.acp }),
      }
      return { ...state, selected: syncConfig({ ...s, options: action.state, tail: nextTail }) }
    }
    case 'workspaceDiff': { const s = scopedSelected(state, action); return s ? { ...state, selected: { ...s, diff: action.state } } : state }
    case 'historyLoaded': { const s = scopedSelected(state, action); return s ? { ...state, selected: reconcileHistory(s, action.page, action.throughIds) } : state }
    case 'sessionReady': {
      const s = scopedSelected(state, action)
      if (!s || s.phase === 'ready') return state
      const { error: _e, ...rest } = s
      return { ...state, selected: { ...rest, phase: 'ready' } }
    }
    case 'sessionReset': {
      const s = scopedSelected(state, action)
      if (!s) return state
      const { error: _e, olderCursor: _oc, olderError: _oe, ...rest } = s
      return { ...state, selected: { ...rest, phase: 'loading', tail: EMPTY_TAIL, older: [], historyActionIds: [], hasOlder: false, loadingOlder: false } }
    }
    case 'sessionError': {
      const s = scopedSelected(state, action)
      return s ? { ...state, selected: { ...s, phase: s.phase === 'ready' ? 'ready' : 'error', error: action.message } } : state
    }
    case 'olderLoading': return state.selected ? { ...state, selected: { ...state.selected, loadingOlder: true } } : state
    case 'olderLoaded': {
      const s = state.selected
      if (!s) return state
      const { olderError: _oe, olderCursor: _oc, ...rest } = s
      const known = new Set(s.older.map(b => b.id))
      const combined = [...action.blocks.filter(b => !known.has(b.id)), ...s.older]
      const older = bounded(combined, OLDER_BLOCKS_LIMIT)
      const historyActionIds = [...new Set(older.flatMap(b => (b.historyActionId === undefined ? [] : [b.historyActionId])))]
      const tail = s.tail.todos === undefined && action.todos !== undefined && action.todosCallId !== undefined
        ? { ...s.tail, todos: action.todos, todosCallId: action.todosCallId } : s.tail
      return { ...state, selected: { ...rest, tail, older, historyActionIds, loadingOlder: false, hasOlder: action.hasMore && combined.length < OLDER_BLOCKS_LIMIT, ...compactObj({ olderCursor: action.cursor }) } }
    }
    case 'olderFailed': return state.selected ? { ...state, selected: { ...state.selected, loadingOlder: false, olderError: action.message } } : state
    case 'decision': {
      const s = scopedSelected(state, action)
      if (!s) return state
      const decisions = { ...s.decisions }
      if (action.state === undefined) delete decisions[action.interactionId]
      else decisions[action.interactionId] = action.state
      return { ...state, selected: { ...s, decisions } }
    }
    case 'send': { const s = scopedSelected(state, action); return s ? { ...state, selected: { ...s, send: action.state } } : state }
    case 'config': {
      const s = scopedSelected(state, action)
      if (!s) return state
      const next = { ...s[action.field], ...action.value }
      if (action.value.phase !== undefined && action.value.message === undefined) delete (next as { message?: string }).message
      return { ...state, selected: { ...s, [action.field]: next } }
    }
    case 'usage': return { ...state, usage: action.state }
    case 'supervisor': {
      const { error: patchError, ...patch } = action.patch
      const next: SupervisorState = { ...state.supervisor, ...patch, ...compactObj({ error: patchError }) }
      const clears = 'error' in action.patch ? patchError === undefined : action.patch.phase !== undefined || action.patch.busy === true || action.patch.working === true
      if (clears) delete (next as { error?: string }).error
      // Opening a different thread must not keep the other thread's messages.
      if (patch.threadId === undefined || patch.threadId === state.supervisor.threadId) return { ...state, supervisor: next }
      const moved = { ...next, messages: next.messages.filter(m => m.threadId === undefined ? state.supervisor.threadId === undefined : m.threadId === patch.threadId) }
      if (state.supervisor.threadId !== undefined) { delete (moved as { steps?: unknown }).steps; return { ...state, supervisor: { ...moved, confirmations: [] } } }
      return { ...state, supervisor: moved }
    }
    case 'supervisorStep': return action.thread === 'shared'
      ? { ...state, supervisor: { ...state.supervisor, steps: withStep(state.supervisor.steps, action.step) } }
      : { ...state, autopilotThread: { ...state.autopilotThread, steps: withStep(state.autopilotThread.steps, action.step) } }
    case 'threadRefreshed': {
      const current = action.thread === 'shared' ? state.supervisor : state.autopilotThread
      const moved = action.threadId !== undefined && current.threadId !== undefined && action.threadId !== current.threadId
      const target = moved ? { messages: [], confirmations: [] } : current
      const byId = new Map(target.messages.map(m => [m.id, m]))
      for (const m of action.messages) byId.set(m.id, m)
      const messages = bounded([...byId.values()].sort((a, b) => Date.parse(a.at) - Date.parse(b.at)), SUPERVISOR_MESSAGE_LIMIT)
      const confirmations = mergeConfirmations(target.confirmations, action.confirmations)
      const patch = { phase: 'ready' as const, messages, confirmations, working: action.working, ...compactObj({ threadId: action.threadId }) }
      if (action.thread === 'shared') { const { error: _e, ...rest } = state.supervisor; if (moved) delete (rest as { steps?: unknown }).steps; return { ...state, supervisor: { ...rest, ...patch, workingSince: action.workingSince ?? null } } }
      const { error: _e, ...rest } = state.autopilotThread
      return { ...state, autopilotThread: { ...rest, ...patch } }
    }
    case 'supervisorMessages': {
      const messages = appendUniqueMessages(state.supervisor.messages, action.messages)
      return messages ? { ...state, supervisor: { ...state.supervisor, messages } } : state
    }
    case 'supervisorConfirmations': return { ...state, supervisor: { ...state.supervisor, confirmations: mergeConfirmations(state.supervisor.confirmations, action.confirmations) } }
    case 'supervisorConfirmation': return { ...state, supervisor: { ...state.supervisor, confirmations: patchConfirmation(state.supervisor.confirmations, action.id, action.patch) } }
    case 'machines': return { ...state, machines: action.state }
    case 'devices': return { ...state, devices: action.state }
    case 'supervisorConfigView': {
      const { config: _c, message: _m, error: _e, saveError: _se, ...rest } = state.supervisorConfig
      return { ...state, supervisorConfig: { ...rest, phase: 'ready', status: action.view.status, canEdit: action.view.canEdit, saving: false, ...compactObj({ config: action.view.config, message: action.view.message }) } }
    }
    case 'supervisorConfig': {
      const next = { ...state.supervisorConfig, ...action.patch }
      if (action.patch.phase !== undefined && action.patch.error === undefined) delete (next as { error?: string }).error
      if (action.patch.saving === true && action.patch.saveError === undefined) delete (next as { saveError?: string }).saveError
      return { ...state, supervisorConfig: next }
    }
    case 'supervisorConfigOptions': return { ...state, supervisorConfig: { ...state.supervisorConfig, options: action.state } }
    case 'autopilotView': {
      const { error: _e, saveError: _se, savingId: _sid, all: _a, ...rest } = state.autopilot
      return { ...state, autopilot: { ...rest, phase: 'ready', canEdit: action.view.canEdit, rows: action.view.workspaces, unsupported: false, ...compactObj({ all: action.view.all }) } }
    }
    case 'autopilotRow': return action.row.workspaceId === AUTOPILOT_ALL_ID
      ? { ...state, autopilot: { ...state.autopilot, all: action.row } }
      : { ...state, autopilot: { ...state.autopilot, rows: upsertRow(state.autopilot.rows, action.row, r => r.workspaceId === action.row.workspaceId) } }
    case 'autopilotThread': {
      const next: AutopilotThreadState = { ...state.autopilotThread, ...action.patch }
      if (action.patch.phase !== undefined && action.patch.error === undefined) delete (next as { error?: string }).error
      return { ...state, autopilotThread: next }
    }
    case 'autopilotThreadMessages': {
      const messages = appendUniqueMessages(state.autopilotThread.messages, action.messages)
      return messages ? { ...state, autopilotThread: { ...state.autopilotThread, messages } } : state
    }
    case 'autopilotThreadConfirmations': return { ...state, autopilotThread: { ...state.autopilotThread, confirmations: mergeConfirmations(state.autopilotThread.confirmations, action.confirmations) } }
    case 'autopilotThreadConfirmation': return { ...state, autopilotThread: { ...state.autopilotThread, confirmations: patchConfirmation(state.autopilotThread.confirmations, action.id, action.patch) } }
    case 'autopilot': return { ...state, autopilot: applyEntityPatch(state.autopilot, action.patch, 'savingId') }
    case 'watchView': {
      const { error: _e, saveError: _se, savingKey: _sk, ...rest } = state.watch
      return { ...state, watch: { ...rest, phase: 'ready', canEdit: action.view.canEdit, rows: action.view.watches, unsupported: false } }
    }
    case 'watchRow': return { ...state, watch: { ...state.watch, rows: upsertRow(state.watch.rows, action.row, r => r.workspaceId === action.row.workspaceId && r.taskId === action.row.taskId) } }
    case 'watch': return { ...state, watch: applyEntityPatch(state.watch, action.patch, 'savingKey') }
  }
}

// ── selectors & store ─────────────────────────────────────────────────

export interface InboxFilter { readonly workspaceId?: string; readonly status?: InboxStatusFilter }
export interface InboxCounts { readonly needsYou: number; readonly working: number; readonly failed: number; readonly total: number; readonly unavailable: number }
export interface ConnectionBanner { readonly tone: 'busy' | 'problem'; readonly text: string }
export interface HubStore { getSnapshot(): HubState; subscribe(listener: () => void): () => void; dispatch(action: HubAction): void }
export interface HubStoreOptions { readonly coalesceMs?: number }

const RANK: Readonly<Record<TaskStatus, number>> = { needs_you: 0, working: 1, failed: 2, unknown: 3, idle: 4 }

export function workspaceAvailable(workspace: WorkspaceView | undefined): boolean {
  return workspace !== undefined && workspace.health !== 'offline' && workspace.health !== 'needs_operator'
}

export function orderTasks(tasks: readonly TaskSummary[], workspaces: Readonly<Record<string, WorkspaceView>>): readonly TaskSummary[] {
  const keyed = tasks.map(t => ({ t, u: workspaceAvailable(workspaces[t.workspaceId]) ? 0 : 1, r: RANK[t.status], ms: Date.parse(t.updatedAt) }))
  keyed.sort((a, b) => {
    if (a.u !== b.u) return a.u - b.u
    if (a.r !== b.r) return a.r - b.r
    const time = b.ms - a.ms
    if (time !== 0 && !Number.isNaN(time)) return time
    return a.t.id < b.t.id ? -1 : a.t.id > b.t.id ? 1 : 0
  })
  return keyed.map(k => k.t)
}

export function inboxTasks(state: HubState, filter: InboxFilter = {}): readonly TaskSummary[] {
  const status = filter.status ?? 'all'
  return orderTasks(Object.values(state.tasks).filter(t =>
    (filter.workspaceId === undefined || t.workspaceId === filter.workspaceId) && (status === 'all' || t.status === status),
  ), state.workspaces)
}

export function inboxCounts(state: HubState): InboxCounts {
  let needsYou = 0, working = 0, failed = 0, unavailable = 0
  const tasks = Object.values(state.tasks)
  for (const t of tasks) {
    if (!workspaceAvailable(state.workspaces[t.workspaceId])) { unavailable += 1; continue }
    if (t.status === 'needs_you') needsYou += 1
    else if (t.status === 'working') working += 1
    else if (t.status === 'failed') failed += 1
  }
  return { needsYou, working, failed, total: tasks.length, unavailable }
}

export const requestSignature = (task: Pick<TaskSummary, 'pendingCount' | 'interactionIds'>): string => `${task.pendingCount}:${task.interactionIds.join(',')}`

/** Reachable tasks that wait for a person, longest wait first. */
export function tasksNeedingYou(state: HubState): readonly TaskSummary[] {
  const waited = (t: TaskSummary): number => { const ms = Date.parse(t.updatedAt); return Number.isNaN(ms) ? Infinity : ms }
  return Object.values(state.tasks)
    .filter(t => (t.status === 'needs_you' || t.pendingCount > 0) && workspaceAvailable(state.workspaces[t.workspaceId]))
    .sort((a, b) => waited(a) - waited(b) || (a.id < b.id ? -1 : 1))
}

export interface WaitingRequest { readonly task: TaskSummary; readonly item: PendingInteraction; readonly decision: DecisionState | undefined }

/** Everything waiting for a person: requests this client has read, and tasks whose request it has not (or cannot). */
export function waitingRequests(state: HubState): { readonly ready: readonly WaitingRequest[]; readonly unread: readonly TaskSummary[] } {
  const ready: WaitingRequest[] = [], unread: TaskSummary[] = []
  for (const task of tasksNeedingYou(state)) {
    const entry = state.requests[taskKey(task.workspaceId, task.id)]
    if (entry !== undefined && entry.items.length > 0) {
      for (const item of entry.items) ready.push({ task, item, decision: entry.decisions[item.id] })
      continue
    }
    // Just answered here, and the task summary has not caught up yet: nothing is waiting any more.
    const answered = (id: string): boolean => entry?.decisions[id]?.phase === 'resolved'
    const settled = entry !== undefined && (task.interactionIds.length > 0
      ? task.pendingCount <= task.interactionIds.length && task.interactionIds.every(answered)
      : entry.signature === requestSignature(task) && Object.keys(entry.decisions).some(answered))
    if (!settled) unread.push(task)
  }
  return { ready, unread }
}

export const presenceFor = (state: HubState, workspaceId: string, sessionId?: string): readonly PresenceChip[] =>
  presenceChips(state.presence[presenceKey(workspaceId, sessionId)] ?? [], state.selfUserId)

export function canMutate(state: HubState, workspaceId: string): boolean {
  const workspace = state.workspaces[workspaceId]
  return state.connection.state === 'live' && workspaceAvailable(workspace) && workspace?.health !== 'stale' && workspace?.readOnly !== true
}

export function connectionBanner(status: ConnectionStatus): ConnectionBanner | undefined {
  switch (status.state) {
    case 'live': return undefined
    case 'connecting': return { tone: 'busy', text: 'Connecting…' }
    case 'replaying': return { tone: 'busy', text: 'Catching up…' }
    case 'reconnecting': return { tone: 'problem', text: 'Reconnecting — status may be outdated' }
    case 'revoked': return { tone: 'problem', text: status.reason }
    case 'closed': return { tone: 'problem', text: 'Disconnected' }
  }
}

export function createHubStore(initial: HubState = initialHubState(), options: HubStoreOptions = {}): HubStore {
  let state = initial
  const listeners = new Set<() => void>()
  let timer: ReturnType<typeof setTimeout> | undefined
  const flush = (): void => { timer = undefined; for (const listener of [...listeners]) listener() }
  return {
    getSnapshot: () => state,
    subscribe(listener) { listeners.add(listener); return () => { listeners.delete(listener) } },
    dispatch(action) {
      const next = reduceHub(state, action)
      if (next === state) return
      state = next
      const wait = options.coalesceMs ?? 0
      if (wait <= 0) flush()
      else timer ??= setTimeout(flush, wait)
    },
  }
}
