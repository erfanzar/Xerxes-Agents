// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AutopilotInput, SupervisorConfigInput, SupervisorOptionsInput } from '../../client/hubController.js'
import { parseAutopilotView, parseConfirmation, parseRiskPreview, parseSupervisorMessage, parseSupervisorStep, parseWorkingSince, type SupervisorAttachment, type SupervisorConfirmation, type SupervisorMessage, type SupervisorStep } from '../../client/hubParsers.js'
import { initialHubState, initialSupervisorConfig, withStep, type AutopilotState, type HubState } from '../../client/hubStore.js'
import type { AutopilotRow, EffortOption, MachineView, ModelOption, ProfileOption, WorkspaceView } from '../../client/hubTypes.js'
import { CONTROL_METRICS, parseSuperagentControl, type ControlMetric, type SuperagentControlClient, type SuperagentControlPatch, type SuperagentControlSnapshot, type SuperagentControlView } from '../../client/superagentControl.js'
import { createNeedsClient, type NeedsClient } from '../../client/needs.js'
import { upsertById } from '../../client/superagentCore.js'
import { compactObj, isPlainObject, mapFiltered, num as numOpt, trimStr } from '../../client/wireSchema.js'
import { EMPTY_SUPERAGENT_TODOS, type SuperagentTodoList } from './SuperagentTodos.js'
import { todoItemsOf } from './todoState.js'

export interface LocalDaemonBridge {
  call(method: string, params?: Record<string, unknown>): Promise<unknown>
  onEvent(handler: (event: { type: string; payload: Record<string, unknown> }) => void): () => void
}

function localMessage(raw: unknown): SupervisorMessage | undefined {
  const message = parseSupervisorMessage(raw)
  if (message?.role !== 'user' || !isPlainObject(raw) || !Array.isArray(raw.attachments)) return message
  const attachments = raw.attachments.slice(0, 4).flatMap<SupervisorAttachment>(a =>
    isPlainObject(a) && typeof a.id === 'string' && /^[a-f0-9]{32}$/.test(a.id) && typeof a.name === 'string'
      && (a.kind === 'image' || a.kind === 'video') ? [{ id: a.id, name: a.name, kind: a.kind }] : [])
  return { ...message, attachments }
}
export interface DesktopDotEntry {
  readonly id: string; readonly name: string; readonly role: string; readonly status: 'active' | 'paused' | 'retired'
  readonly depth: number; readonly parentDotId?: string; readonly cadenceCron?: string; readonly nextWakeAt?: string
  readonly lastWakeAt?: string; readonly lastSummary?: string; readonly silentTicks: number; readonly wakeCount: number
  readonly memoryCount: number; readonly createdAt: string
}
export interface DesktopInboxEntry {
  readonly id: string; readonly sourceKind: 'main' | 'dot' | 'watch'; readonly sourceId?: string; readonly sourceName: string
  readonly kind: 'briefing' | 'alert' | 'decision' | 'finding' | 'error'; readonly priority: 'low' | 'normal' | 'high' | 'urgent'
  readonly title: string; readonly body: string; readonly read: boolean; readonly createdAt: string
}
export interface DesktopWatchEntry {
  readonly id: string; readonly name: string; readonly kind: 'github' | 'web' | 'webhook'; readonly target: string
  readonly cadenceSeconds: number; readonly enabled: boolean; readonly dotId?: string; readonly lastCheckAt?: string
  readonly lastChangeAt?: string; readonly lastPreview?: string; readonly lastError?: string
  readonly checkCount?: number; readonly changeCount: number
}
export interface DesktopMemoryEntry {
  readonly key: string; readonly value: string; readonly scope: string; readonly kind?: string; readonly updatedAt?: string
}
export interface DesktopScheduleEntry {
  readonly id: string; readonly timezone?: string; readonly cron: string; readonly prompt: string
  readonly enabled: boolean; readonly nextRunAt?: string; readonly lastError?: string
  /** Repeated failed checks paused it, not a person. */
  readonly autoPaused?: true
}
export interface DesktopJobEntry {
  readonly id: string; readonly title: string; readonly status: string; readonly workspaceLabel?: string
  readonly updatedAt?: string; readonly summary?: string; readonly criteria?: readonly string[]; readonly attempts?: string
  readonly strategy?: string; readonly blockedBy?: readonly string[]
  readonly evidence?: readonly { summary: string; verdict: string; attempt: number }[]
}
type PanelName = 'dots' | 'watches' | 'inbox' | 'jobs'
export interface VoiceEvent { readonly id: string; readonly sentence?: string; readonly stop?: string }
export interface LocalSuperagentSnapshot {
  readonly liveVoice?: boolean
  readonly panelErrors: Readonly<Partial<Record<PanelName, string>>>
  /** Folders of the projects on this computer, by project ID. */
  readonly projectDirs: Readonly<Record<string, string>>
  readonly hub: HubState; readonly hostname: string; readonly dots: readonly DesktopDotEntry[]; readonly dotsLoading: boolean
  readonly activeDotId: string | null; readonly activeDot: DesktopDotEntry | null; readonly inbox: readonly DesktopInboxEntry[]
  readonly inboxLoading: boolean; readonly inboxUnread: number; readonly watches: readonly DesktopWatchEntry[]; readonly watchesLoading: boolean
  readonly memory: readonly DesktopMemoryEntry[]; readonly schedules: readonly DesktopScheduleEntry[]
  readonly jobs: readonly DesktopJobEntry[]; readonly jobsLoading: boolean; readonly notice?: string
  /** Live checklist of the conversation on screen (main thread or the active Satrap). */
  readonly todos: SuperagentTodoList
}
export interface LocalSuperagentSession {
  readonly controlClient: SuperagentControlClient
  readonly needsClient: NeedsClient
  subscribe(listener: () => void): () => void
  getSnapshot(): LocalSuperagentSnapshot
  open(dotId?: string | null): Promise<void>
  selectDot(dotId: string | null): Promise<void>
  send(text: string, voiceId?: string, attachmentIds?: readonly string[]): Promise<boolean>
  onVoice(listener: (event: VoiceEvent) => void): () => void
  cancel(messageId?: string): Promise<boolean>
  respond(confirmationId: string, decision: 'confirm' | 'cancel'): Promise<void>
  loadModelOptions(input: SupervisorOptionsInput): Promise<void>
  saveModel(input: SupervisorConfigInput): Promise<boolean>
  saveAutopilot(input: AutopilotInput): Promise<boolean>
  loadDots(): Promise<void>
  controlDot(dotId: string, action: 'pause' | 'resume' | 'retire' | 'wake_now'): Promise<void>
  loadInbox(): Promise<void>
  markInboxRead(target: string): Promise<void>
  generateBriefing(): Promise<void>
  loadWatches(): Promise<void>
  controlWatch(watchId: string, action: 'toggle' | 'remove' | 'check_now', enabled?: boolean): Promise<void>
  controlSchedule(scheduleId: string, action: 'toggle' | 'remove', enabled?: boolean): Promise<void>
  loadJobs(): Promise<void>
  dispose(): void
}

const LOCAL_MACHINE_ID = 'local'
/** Any other project ID belongs to a linked computer. */
const LOCAL_PROJECT_ID = /^(?:local|ws-[0-9a-f]{12})$/
const DEFAULT_EFFORTS: readonly EffortOption[] = [
  { effort: 'low', label: 'Low' }, { effort: 'medium', label: 'Medium' }, { effort: 'high', label: 'High' }, { effort: 'xhigh', label: 'Extra high' },
]
const num = (v: unknown, fb = 0): number => numOpt(v) ?? fb
/** Structured wire only. Assistant text is never parsed into a checklist. */
export function parseSuperagentTodos(raw: unknown): SuperagentTodoList | undefined {
  if (!isPlainObject(raw)) return undefined
  const revision = numOpt(raw.revision), items = todoItemsOf(raw.items)
  return revision === undefined || !Number.isSafeInteger(revision) || revision < 0 || items === null ? undefined : { revision, items }
}
const errText = (e: unknown, fb: string): string => (e instanceof Error ? e.message : fb)
function isoTime(v: unknown): string | undefined {
  if (typeof v === 'string' && v.trim() !== '' && Number.isFinite(Date.parse(v))) return v.trim()
  if (typeof v === 'number' && Number.isFinite(v) && v > 0) {
    const d = new Date(v > 1e11 ? v : v * 1000)
    if (Number.isFinite(d.getTime())) return d.toISOString()
  }
  return undefined
}

function parseDot(raw: unknown): DesktopDotEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const id = trimStr(raw.id), name = trimStr(raw.name)
  if (!id || !name) return undefined
  return {
    id, name, role: trimStr(raw.role ?? raw.charter) ?? 'Autonomous Satrap',
    status: raw.status === 'paused' || raw.status === 'retired' ? raw.status : 'active',
    depth: num(raw.depth, 1), silentTicks: num(raw.silent_ticks ?? raw.silentTicks),
    wakeCount: num(raw.wake_count ?? raw.wakeCount), memoryCount: num(raw.memory_count ?? raw.memoryCount),
    createdAt: isoTime(raw.created_at ?? raw.createdAt) ?? new Date().toISOString(),
    ...compactObj({
      parentDotId: trimStr(raw.parent_dot_id ?? raw.parentDotId), cadenceCron: trimStr(raw.cadence_cron ?? raw.cadenceCron),
      nextWakeAt: isoTime(raw.next_wake_at ?? raw.nextWakeAt), lastWakeAt: isoTime(raw.last_wake_at ?? raw.lastWakeAt),
      lastSummary: trimStr(raw.last_summary ?? raw.lastSummary),
    }),
  }
}

function parseInboxItem(raw: unknown): DesktopInboxEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const id = trimStr(raw.id), title = trimStr(raw.title)
  if (!id || !title) return undefined
  const sourceKind = raw.source_kind === 'dot' || raw.source_kind === 'watch' ? raw.source_kind : 'main'
  return {
    id, sourceKind, title, body: typeof raw.body === 'string' ? raw.body : '',
    sourceName: trimStr(raw.source_name ?? raw.sourceName ?? raw.dot_name ?? raw.dotName) ?? (sourceKind === 'main' ? 'Xerxes' : sourceKind),
    kind: raw.kind === 'briefing' || raw.kind === 'alert' || raw.kind === 'decision' || raw.kind === 'error' ? raw.kind : 'finding',
    priority: raw.priority === 'low' || raw.priority === 'high' || raw.priority === 'urgent' ? raw.priority : 'normal',
    read: raw.read === true || (raw.read_at !== undefined && raw.read_at !== null),
    createdAt: isoTime(raw.created_at ?? raw.createdAt) ?? new Date().toISOString(),
    ...compactObj({ sourceId: trimStr(raw.source_id ?? raw.sourceId) }),
  }
}

function parseWatch(raw: unknown): DesktopWatchEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const id = trimStr(raw.id), name = trimStr(raw.name)
  if (!id || !name) return undefined
  const chk = raw.check_count ?? raw.checkCount
  return {
    id, name, kind: raw.kind === 'github' || raw.kind === 'webhook' ? raw.kind : 'web',
    target: trimStr(raw.target) ?? '', cadenceSeconds: num(raw.interval_seconds ?? raw.cadence_seconds ?? raw.cadenceSeconds, 300),
    enabled: raw.enabled !== false, changeCount: num(raw.change_count ?? raw.changeCount),
    ...compactObj({
      dotId: trimStr(raw.dot_id ?? raw.dotId), lastCheckAt: isoTime(raw.last_checked_at ?? raw.last_check_at ?? raw.lastCheckAt),
      lastChangeAt: isoTime(raw.last_changed_at ?? raw.last_change_at ?? raw.lastChangeAt),
      lastPreview: trimStr(raw.last_preview ?? raw.lastPreview), lastError: trimStr(raw.last_error ?? raw.lastError),
      checkCount: typeof chk === 'number' ? num(chk) : undefined,
    }),
  }
}

function parseMemory(raw: unknown): DesktopMemoryEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const key = trimStr(raw.key)
  if (!key) return undefined
  const src = raw.text ?? raw.value
  return {
    key, value: typeof src === 'string' ? src : src == null ? '' : JSON.stringify(src),
    scope: trimStr(raw.workspace_hint ?? raw.scope) ?? 'global',
    ...compactObj({ kind: trimStr(raw.kind), updatedAt: trimStr(raw.updated_at ?? raw.updatedAt) }),
  }
}

function parseSchedule(raw: unknown): DesktopScheduleEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const id = trimStr(raw.id)
  if (!id) return undefined
  return {
    id, cron: trimStr(raw.cron_expr ?? raw.cron ?? raw.expression) ?? '',
    prompt: trimStr(raw.prompt ?? raw.name ?? raw.label ?? raw.reason) ?? '',
    enabled: raw.enabled !== false && raw.paused !== true,
    ...compactObj({ timezone: trimStr(raw.timezone), nextRunAt: isoTime(raw.next_run_at ?? raw.nextRunAt), lastError: trimStr(raw.last_error) }),
    ...(raw.auto_paused === true ? { autoPaused: true as const } : {}),
  }
}

function parseJob(raw: unknown): DesktopJobEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const id = trimStr(raw.id)
  if (!id) return undefined
  const title = trimStr(raw.title ?? raw.name ?? raw.objective) ?? id
  const summary = trimStr(raw.summary ?? raw.objective)
  const strs = (list: unknown) => Array.isArray(list) ? list.filter((i): i is string => Boolean(trimStr(i))) : []
  const criteria = strs(raw.criteria), blockedBy = strs(raw.blocked_by)
  const evidence = mapFiltered(raw.evidence, e => isPlainObject(e) && trimStr(e.summary) ? { summary: trimStr(e.summary)!, verdict: trimStr(e.verdict) ?? '', attempt: num(e.attempt) } : undefined)
  return {
    id, title, status: trimStr(raw.status ?? raw.state) ?? 'active',
    ...compactObj({
      strategy: trimStr(raw.strategy),
      attempts: typeof raw.attempt === 'number' && typeof raw.max_attempts === 'number' ? `${raw.attempt} of ${raw.max_attempts}` : undefined,
      criteria: criteria.length ? criteria : undefined, blockedBy: blockedBy.length ? blockedBy : undefined,
      evidence: evidence.length ? evidence : undefined,
      workspaceLabel: trimStr(raw.workspace_label ?? raw.workspaceLabel ?? raw.workspace_id),
      updatedAt: isoTime(raw.updated_at ?? raw.updatedAt), summary: summary && summary !== title ? summary : undefined,
    }),
  }
}

function parseLocalConfig(raw: unknown, hostname: string): HubState['supervisorConfig'] {
  const base = { ...initialSupervisorConfig(), phase: 'ready' as const, canEdit: true }
  if (!isPlainObject(raw)) return { ...base, status: 'unconfigured' }
  const profile = trimStr(raw.profile), model = trimStr(raw.model)
  if (!profile || !model) return { ...base, status: 'unconfigured' }
  return { ...base, status: 'configured', config: { machineId: LOCAL_MACHINE_ID, machineLabel: hostname, profile, model, effort: raw.effort === null ? null : trimStr(raw.effort) ?? null } }
}

const localMachine = (hostname: string, workspaceIds: readonly string[] = []): MachineView =>
  ({ id: LOCAL_MACHINE_ID, label: hostname, health: 'online', readOnly: false, modelsSupported: true, workspaceIds })
const makeLocalAutopilotRow = (enabled: boolean, mode: 'auto' | 'observe'): AutopilotRow =>
  ({ workspaceId: '*', label: 'All local workspaces', enabled, instruction: '', expiresAt: null, enabledBy: null, updatedAt: null, active: enabled, mode })

function localAutopilot(raw: Record<string, unknown>): AutopilotState {
  const view = parseAutopilotView(raw.autopilot_settings)
  if (view) return { phase: 'ready', canEdit: view.canEdit, rows: view.workspaces, ...(view.all ? { all: view.all } : {}), unsupported: false }
  if (raw.autopilot_settings !== undefined) throw new Error('Invalid Autopilot settings')
  const legacy = raw.autopilot
  const all = isPlainObject(legacy) ? makeLocalAutopilotRow(legacy.enabled === true, legacy.mode === 'observe' ? 'observe' : 'auto') : undefined
  return { phase: 'ready', canEdit: true, rows: [], ...(all ? { all } : {}), unsupported: false }
}

function parseControlSnapshot(raw: unknown): SuperagentControlSnapshot {
  if (isPlainObject(raw) && isPlainObject(raw.control) && isPlainObject(raw.usage)) return parseSuperagentControl(raw)
  const src = isPlainObject(raw) ? raw : {}, usage = isPlainObject(src.usage) ? src.usage : {}, saved = isPlainObject(src.limits) ? src.limits : {}
  const limits: Partial<Record<ControlMetric, number>> = {}
  for (const key of CONTROL_METRICS) { const value = saved[key]; if (typeof value === 'number') limits[key] = value }
  return {
    revision: num(src.revision), paused: src.paused === true, killed: src.killed === true, limits,
    usage: {
      actions: num(usage.actions), wakes: num(usage.wakes), modelCalls: num(usage.modelCalls ?? usage.model_calls),
      tokens: typeof usage.tokens === 'number' ? usage.tokens : null, usd: typeof usage.usd === 'number' ? usage.usd : null,
    },
  }
}

/** Folders of the projects on this computer, from the `workspaces` of `superagent.open`. */
const localProjectDirs = (raw: unknown): Record<string, string> => Object.fromEntries((Array.isArray(raw) ? raw : []).flatMap((item: unknown) => {
  if (!isPlainObject(item)) return []
  const id = trimStr(item.id), dir = trimStr(item.project_dir)
  return id && dir && LOCAL_PROJECT_ID.test(id) ? [[id, dir] as const] : []
}))

// A snapshot can arrive after newer events. Only carry forward entries touched
// during this request, so that a refresh can still drop obsolete history.
function changedSince<T>(previous: readonly T[], current: readonly T[]): readonly T[] {
  if (previous === current) return []
  const seen = new Set(previous)
  return current.filter(item => !seen.has(item))
}

export function createLocalSuperagentSession(bridge: LocalDaemonBridge): LocalSuperagentSession {
  let disposed = false
  const voiceListeners = new Set<(event: VoiceEvent) => void>()
  const listeners = new Set<() => void>(), controlListeners = new Set<() => void>()
  let controlView: SuperagentControlView = { phase: 'idle' }
  const publishControl = (next: SuperagentControlView): void => { controlView = next; for (const l of controlListeners) l() }

  let snapshot: LocalSuperagentSnapshot = {
    hub: {
      ...initialHubState(), connection: { state: 'live' }, selfUserId: 'local-owner',
      machines: { phase: 'ready', list: [localMachine('This Mac')] },
      supervisor: { phase: 'loading', busy: false, messages: [], confirmations: [] },
      supervisorConfig: { ...initialSupervisorConfig(), phase: 'loading', canEdit: true },
      autopilot: { phase: 'ready', canEdit: true, rows: [], unsupported: false },
      watch: { phase: 'ready', canEdit: true, rows: [], unsupported: true },
    },
    hostname: 'This Mac', projectDirs: {}, panelErrors: {}, dots: [], dotsLoading: false, activeDotId: null, activeDot: null,
    inbox: [], inboxLoading: false, inboxUnread: 0, watches: [], watchesLoading: false,
    memory: [], schedules: [], jobs: [], jobsLoading: false,
    todos: EMPTY_SUPERAGENT_TODOS,
  }
  const update = (fn: (prev: LocalSuperagentSnapshot) => LocalSuperagentSnapshot): void => {
    if (disposed) return
    snapshot = fn(snapshot)
    for (const l of listeners) l()
  }
  const patchSup = (fn: (s: HubState['supervisor']) => HubState['supervisor']): void =>
    update(p => ({ ...p, hub: { ...p.hub, supervisor: fn(p.hub.supervisor) } }))
  const patchCfg = (fn: (c: HubState['supervisorConfig'], p: LocalSuperagentSnapshot) => HubState['supervisorConfig']): void =>
    update(p => ({ ...p, hub: { ...p.hub, supervisorConfig: fn(p.hub.supervisorConfig, p) } }))
  const applyDots = (dots: readonly DesktopDotEntry[]): void =>
    update(p => ({ ...p, dots, activeDot: p.activeDotId === null ? null : dots.find(d => d.id === p.activeDotId) ?? p.activeDot }))

  const controlClient: SuperagentControlClient = {
    getSnapshot: () => controlView,
    subscribe: l => { controlListeners.add(l); return () => { controlListeners.delete(l) } },
    async load() {
      if (disposed) return
      publishControl({ phase: 'loading', ...(controlView.data === undefined ? {} : { data: controlView.data }) })
      try {
        const res = await bridge.call('superagent.list', { kind: 'control' })
        if (!disposed) publishControl({ phase: 'ready', data: parseControlSnapshot(isPlainObject(res) ? res.control ?? res : res) })
      } catch (e) { if (!disposed) publishControl({ phase: 'error', error: errText(e, 'Unable to read controls') }) }
    },
    async save(patch: SuperagentControlPatch) {
      const { data } = controlView
      if (disposed || data === undefined) return false
      publishControl({ phase: 'saving', data })
      try {
        const res = await bridge.call('superagent.safety', { ...patch, revision: data.revision })
        if (disposed) return false
        if (!isPlainObject(res) || res.ok !== true || !isPlainObject(res.control)) throw new Error((isPlainObject(res) && trimStr(res.error)) || 'The change was not confirmed')
        publishControl({ phase: 'ready', data: parseControlSnapshot(res.control) })
        return true
      } catch (e) {
        if (!disposed) publishControl({ phase: 'error', data, error: errText(e, 'Unable to update controls') })
        return false
      }
    },
    dispose: () => { controlListeners.clear() },
  }

  const needsClient = createNeedsClient({
    allowed: () => !disposed,
    request: change => bridge.call('superagent.needs', change === undefined ? {} : { ...change }),
    isUnsupported: e => e instanceof Error && e.message.startsWith('Unknown method'),
  })

  const lookedUp = new Set<string>()
  /** A project added while this page is open is not in what `open` returned, so its folder is looked up once. */
  const findNewProjects = async (): Promise<void> => {
    if (disposed || snapshot.hub.supervisor.phase !== 'ready') return
    const unknown = needsClient.getSnapshot().items.flatMap(({ taskId, workspaceId: id }) =>
      taskId !== undefined && id !== undefined && LOCAL_PROJECT_ID.test(id) && snapshot.projectDirs[id] === undefined && !lookedUp.has(id) ? [id] : [])
    if (unknown.length === 0) return
    for (const id of unknown) lookedUp.add(id)
    try {
      const raw = await bridge.call('superagent.open', {})
      if (!isPlainObject(raw) || raw.ok !== true) throw new Error('The projects could not be read')
      update(p => ({ ...p, projectDirs: localProjectDirs(raw.workspaces) }))
    } catch {
      // The row says that this window cannot open the task. The next read of the list tries again.
      for (const id of unknown) lookedUp.delete(id)
    }
  }
  needsClient.subscribe(() => { void findNewProjects() })

  let activityRevision = 0, openRevision = 0, turnRevision = 0
  const loadRunPreview = async (card: SupervisorConfirmation): Promise<void> => {
    if (card.tool === 'risk.execute' && card.state === 'pending' && !card.auto) {
      try {
        const riskPreview = parseRiskPreview(await bridge.call('superagent.list', { kind: 'risk_preview', confirmation_id: card.id }))
        if (!disposed && riskPreview) patchSup(s => s.confirmations.includes(card) ? { ...s, confirmations: s.confirmations.map(c => c === card ? { ...c, riskPreview } : c) } : s)
      } catch { /* Older daemons only provide a summary. */ }
      return
    }
    if (card.tool !== 'workspace.run' || card.state !== 'pending' || card.auto) return
    try {
      const raw = await bridge.call('superagent.list', { kind: 'run_preview', confirmation_id: card.id })
      if (disposed || !isPlainObject(raw) || raw.ok !== true || typeof raw.preview !== 'string') return
      const runPreview = { text: raw.preview, kind: raw.kind === 'argv' ? 'argv' as const : 'script' as const, ...(typeof raw.cwd === 'string' ? { cwd: raw.cwd } : {}) }
      // A response or a thread change may have replaced this card while the preview loaded.
      patchSup(s => s.confirmations.includes(card) ? { ...s, confirmations: s.confirmations.map(c => c === card ? { ...c, runPreview } : c) } : s)
    } catch { /* Older daemons only provide a summary. */ }
  }

  const unsubEvents = bridge.onEvent(event => {
    if (disposed || event.type !== 'superagent_event') return
    const p = event.payload, kind = trimStr(p.kind)
    if (!kind) return
    const sameThread = (trimStr(p.dot_id) ?? null) === snapshot.activeDotId
    if (kind === 'voice' && sameThread && !snapshot.activeDotId) {
      const id = trimStr(p.message_id), sentence = trimStr(p.sentence), stop = trimStr(p.stop)
      if (id && (sentence || stop)) for (const listener of voiceListeners) listener({ id, ...compactObj({ sentence, stop }) })
    }
    else if (kind === 'message' && sameThread) { const m = localMessage(p.message); if (m) patchSup(s => ({ ...s, messages: upsertById(s.messages, m, 10_000) })) }
    else if (kind === 'step' && sameThread) { const st = parseSupervisorStep(p.step); if (st) patchSup(s => ({ ...s, steps: withStep(s.steps, st) })) }
    else if ((kind === 'status' || kind === 'working') && sameThread && typeof p.working === 'boolean') {
      activityRevision++
      const working = p.working
      if (working && !snapshot.hub.supervisor.working) turnRevision++
      patchSup(s => ({ ...s, working, busy: working, workingSince: parseWorkingSince(working, p.working_since), ...(working && !s.working ? { steps: [] } : {}) }))
    } else if (kind === 'confirmation') {
      const c = parseConfirmation(p.confirmation)
      if (c && (sameThread || snapshot.hub.supervisor.confirmations.some(prev => prev.id === c.id))) {
        patchSup(s => ({ ...s, confirmations: upsertById(s.confirmations, c, 10_000) }))
        void loadRunPreview(c)
      }
    }
    else if (kind === 'needs') void needsClient.load()
    // Paused, stopped or limited from the phone or another window.
    else if (kind === 'control') publishControl({ phase: 'ready', data: parseControlSnapshot(p.control) })
    else if (kind === 'config') patchCfg((c, prev) => ({ ...parseLocalConfig(p.config, prev.hostname), options: c.options }))
    else if (kind === 'autopilot') {
      // Autopilot can expire, or change in another window, while this page is open.
      try { const autopilot = localAutopilot(p); update(prev => ({ ...prev, hub: { ...prev.hub, autopilot: { ...autopilot, ...compactObj({ savingId: prev.hub.autopilot.savingId }) } } })) } catch { /* keep the last readable settings */ }
    }
    else if (kind === 'dots' && Array.isArray(p.dots)) applyDots(mapFiltered(p.dots, parseDot))
    else if (kind === 'todos' && sameThread) {
      // Revisions only move forward, so a late event never rolls the list back.
      const todos = parseSuperagentTodos(p.todos)
      if (todos) update(prev => todos.revision >= prev.todos.revision ? { ...prev, todos } : prev)
    }
    else if (kind === 'inbox') {
      const incoming = parseInboxItem(p.item)
      update(prev => ({ ...prev, inboxUnread: num(p.unread_count, prev.inboxUnread), inbox: incoming ? [incoming, ...prev.inbox.filter(i => i.id !== incoming.id)] : prev.inbox }))
    }
  })

  const open = async (dotId?: string | null): Promise<void> => {
    const targetDotId = dotId === undefined ? snapshot.activeDotId : dotId
    const request = ++openRevision, opening = ++activityRevision, turn = turnRevision
    const current = () => !disposed && request === openRevision
    update(p => ({ ...p, activeDotId: targetDotId, activeDot: p.dots.find(d => d.id === targetDotId) ?? null,
      todos: targetDotId !== p.activeDotId ? EMPTY_SUPERAGENT_TODOS : p.todos,
      hub: { ...p.hub, supervisor: targetDotId !== p.activeDotId
      ? { phase: 'loading', busy: false, messages: [], confirmations: [] }
      : { ...p.hub.supervisor, phase: p.hub.supervisor.messages.length ? 'ready' : 'loading' } } }))
    const before = snapshot, previous = before.hub.supervisor
    try {
      const raw = await bridge.call('superagent.open', targetDotId ? { dot_id: targetDotId } : {})
      if (!current()) return
      if (!isPlainObject(raw) || raw.ok !== true) {
        patchSup(s => ({ ...s, phase: 'error', error: isPlainObject(raw) && typeof raw.error === 'string' ? raw.error : 'Local Superagent is unavailable.' }))
        return
      }
      const hostname = trimStr(raw.hostname) ?? 'This Mac'
      const live = snapshot.hub.supervisor
      let messages: readonly SupervisorMessage[] = mapFiltered(raw.messages, localMessage)
      let confirmations: readonly SupervisorConfirmation[] = mapFiltered(raw.confirmations, parseConfirmation)
      for (const m of changedSince(previous.messages, live.messages)) messages = upsertById(messages, m, 10_000)
      for (const c of changedSince(previous.confirmations, live.confirmations)) confirmations = upsertById(confirmations, c, 10_000)
      const steps = turn !== turnRevision ? live.steps ?? [] : [
        ...mapFiltered(raw.steps, parseSupervisorStep), ...changedSince(previous.steps ?? [], live.steps ?? []),
      ].reduce<readonly SupervisorStep[]>(withStep, [])
      const dots = before.dots === snapshot.dots ? mapFiltered(raw.dots, parseDot) : snapshot.dots
      const activeDot = parseDot(raw.active_dot) ?? (targetDotId ? dots.find(d => d.id === targetDotId) ?? null : null)
      if ((activeDot?.id ?? null) !== targetDotId) throw new Error('The requested Satrap is unavailable. Choose another conversation.')
      const workspaces: Record<string, WorkspaceView> = {}, workspaceIds: string[] = [], projectDirs = localProjectDirs(raw.workspaces)
      if (Array.isArray(raw.workspaces)) {
        for (const item of raw.workspaces) {
          if (!isPlainObject(item)) continue
          const id = trimStr(item.id)
          if (!id) continue
          workspaceIds.push(id)
          workspaces[id] = { id, label: trimStr(item.label) ?? id, health: 'online', models: [], efforts: [] }
        }
      }
      const autopilot = localAutopilot(raw)
      if (raw.control !== undefined) publishControl({ phase: 'ready', data: parseControlSnapshot(raw.control) })
      const working = opening === activityRevision ? raw.working === true : snapshot.hub.supervisor.busy
      const workingSince = opening === activityRevision ? parseWorkingSince(working, raw.working_since) : snapshot.hub.supervisor.workingSince ?? null
      update(p => ({
        ...p, hostname, projectDirs, dots, activeDot, liveVoice: raw.live_voice === true, inboxUnread: p.inbox === before.inbox ? num(raw.inbox_unread) : p.inboxUnread,
        todos: (() => { const opened = parseSuperagentTodos(raw.todos) ?? EMPTY_SUPERAGENT_TODOS; return p.todos.revision > opened.revision ? p.todos : opened })(),
        hub: {
          ...p.hub, connection: { state: 'live' }, selfUserId: 'local-owner',
          machines: { phase: 'ready', list: [localMachine(hostname, workspaceIds)] }, workspaces,
          supervisor: { phase: 'ready', busy: working, working, workingSince, messages, confirmations, steps },
          supervisorConfig: p.hub.supervisorConfig.config !== before.hub.supervisorConfig.config ? p.hub.supervisorConfig
            : { ...parseLocalConfig(raw.config, hostname), options: p.hub.supervisorConfig.options },
          autopilot: p.hub.autopilot === before.hub.autopilot ? autopilot : p.hub.autopilot,
        },
      }))
      for (const card of confirmations) void loadRunPreview(card)
    } catch (e) { if (current()) patchSup(s => ({ ...s, phase: 'error', error: errText(e, 'Unable to connect to Local Superagent.') })) }
  }

  const send = async (text: string, voiceId?: string, attachmentIds?: readonly string[]): Promise<boolean> => {
    if (attachmentIds?.length && (snapshot.activeDotId || disposed || (voiceId && attachmentIds.length !== 1))) return false
    if (voiceId && (disposed || snapshot.activeDotId || !snapshot.liveVoice)) return false
    const request = openRevision, revision = activityRevision
    const current = () => !disposed && request === openRevision
    try {
      const raw = await bridge.call('superagent.send', voiceId ? { text, source: 'voice', message_id: voiceId, ...(attachmentIds?.length ? { attachment_ids: attachmentIds } : {}) }
        : snapshot.activeDotId ? { text, dot_id: snapshot.activeDotId } : { text, ...(attachmentIds?.length ? { attachment_ids: attachmentIds } : {}) })
      if (voiceId) {
        // A permission or card may have arrived before its desktop event.
        if (current() && isPlainObject(raw) && raw.approval_pending === true) {
          for (const listener of voiceListeners) listener({ id: voiceId, stop: 'approval_pending' })
          return false
        }
        return isPlainObject(raw) && raw.accepted === true && raw.message_id === voiceId
      }
      if (!isPlainObject(raw) || raw.accepted !== true) {
        if (current()) patchSup(s => ({ ...s, error: isPlainObject(raw) && typeof raw.error === 'string' ? raw.error : 'Message was not accepted.' }))
        return false
      }
      if (current()) patchSup(({ error: _error, ...s }) => revision === activityRevision ? { ...s, working: true, busy: true } : s)
      return true
    } catch (e) { if (current()) patchSup(s => ({ ...s, error: errText(e, 'Send failed') })); return false }
  }

  const callFallback = async (primary: [string, Record<string, unknown>], fallback: [string, Record<string, unknown>], ok: (v: unknown) => boolean): Promise<unknown> => {
    let res: unknown
    try { res = await bridge.call(primary[0], primary[1]) } catch { res = await bridge.call(fallback[0], fallback[1]) }
    if (!ok(res)) { try { const fb = await bridge.call(fallback[0], fallback[1]); if (ok(fb)) res = fb } catch { /* keep primary */ } }
    return res
  }

  const loadModelOptions = async (input: SupervisorOptionsInput): Promise<void> => {
    patchCfg(c => ({ ...c, options: { ...c.options, phase: 'loading' } }))
    try {
      const rawProviders = await callFallback(['provider_list', {}], ['provider.list', {}], v => isPlainObject(v) && (Array.isArray(v.profiles) || Array.isArray(v.providers)))
      const items = isPlainObject(rawProviders) ? (Array.isArray(rawProviders.profiles) ? rawProviders.profiles : Array.isArray(rawProviders.providers) ? rawProviders.providers : []) : []
      const profiles = mapFiltered<ProfileOption>(items, item => {
        if (!isPlainObject(item)) return undefined
        const name = trimStr(item.name ?? item.profile)
        return name ? { name, label: trimStr(item.label) ?? name, provider: trimStr(item.provider) ?? name, defaultModel: trimStr(item.model) ?? '' } : undefined
      })
      const chosenProfile = input.profile ?? snapshot.hub.supervisorConfig.config?.profile ?? profiles[0]?.name
      const models: ModelOption[] = []
      let efforts: readonly EffortOption[] = []
      if (chosenProfile) {
        const rawCat = await callFallback(['provider_models', { profile_name: chosenProfile }], ['model.catalog', { profile: chosenProfile }], v => isPlainObject(v) && Array.isArray(v.models))
        const rawModels = isPlainObject(rawCat) && Array.isArray(rawCat.models) ? rawCat.models : []
        for (const e of rawModels) {
          if (typeof e === 'string' && e.trim()) models.push({ id: e.trim(), label: e.trim() })
          else if (isPlainObject(e) && trimStr(e.id ?? e.model)) { const id = trimStr(e.id ?? e.model)!; models.push({ id, label: trimStr(e.name ?? e.label) ?? id }) }
        }
        if (!models.length) { const fb = profiles.find(p => p.name === chosenProfile)?.defaultModel; if (fb) models.push({ id: fb, label: fb }) }
        if (input.model ?? snapshot.hub.supervisorConfig.config?.model ?? models[0]?.id) efforts = DEFAULT_EFFORTS
      }
      if (disposed) return
      const chosenModel = input.model ?? (chosenProfile === snapshot.hub.supervisorConfig.config?.profile ? snapshot.hub.supervisorConfig.config?.model : undefined) ?? models[0]?.id
      patchCfg(c => ({
        ...c,
        options: {
          phase: 'ready',
          options: {
            machineId: LOCAL_MACHINE_ID, profiles, models, efforts, defaultEffort: null,
            ...compactObj({ profile: chosenProfile, model: chosenModel }),
          },
        },
      }))
    } catch (e) { if (!disposed) patchCfg(c => ({ ...c, options: { phase: 'error', error: errText(e, 'Unable to load local models') } })) }
  }

  const saveModel = async (input: SupervisorConfigInput): Promise<boolean> => {
    patchCfg(c => ({ ...c, saving: true }))
    try {
      const res = await bridge.call('superagent.config', { profile: input.profile, model: input.model, effort: input.effort })
      if (disposed) return false
      if (!isPlainObject(res) || res.ok !== true) {
        patchCfg(c => ({ ...c, saving: false, saveError: isPlainObject(res) && typeof res.error === 'string' ? res.error : 'Could not save local model.' }))
        return false
      }
      patchCfg((c, prev) => ({ ...parseLocalConfig(res.config, prev.hostname), options: c.options, saving: false }))
      return true
    } catch (e) { if (!disposed) patchCfg(c => ({ ...c, saving: false, saveError: errText(e, 'Could not save model') })); return false }
  }

  const saveAutopilot = async (input: AutopilotInput): Promise<boolean> => {
    if (snapshot.hub.autopilot.savingId !== undefined) return false
    const targetId = input.workspaceId
    update(p => ({ ...p, hub: { ...p.hub, autopilot: { ...p.hub.autopilot, savingId: targetId } } }))
    try {
      const res = await bridge.call('superagent.control', { autopilot: {
        workspace_id: targetId, enabled: input.enabled, ...compactObj({ mode: input.mode, instruction: input.instruction, expires_at: input.expiresAt }),
      } })
      if (disposed) return false
      if (!isPlainObject(res) || res.ok !== true || !isPlainObject(res.autopilot)) throw new Error('Autopilot change was not confirmed')
      const autopilot = localAutopilot(res)
      update(p => ({ ...p, hub: { ...p.hub, autopilot } }))
      return true
    } catch (e) {
      if (!disposed) update(p => { const { savingId: _s, ...rest } = p.hub.autopilot; return { ...p, hub: { ...p.hub, autopilot: { ...rest, saveError: errText(e, 'Autopilot save failed') } } } })
      return false
    }
  }

  // A failed refresh must not replace the last successful list with an empty state.
  // Serialize actions with refreshes for the same tab, leaving other tabs usable.
  const runPanel = async (panel: PanelName, task: () => Promise<void>): Promise<void> => {
    const loading = `${panel}Loading` as const
    if (disposed || snapshot[loading]) return
    update(p => {
      const { [panel]: _previous, ...panelErrors } = p.panelErrors
      return { ...p, [loading]: true, panelErrors }
    })
    try {
      await task()
      update(p => ({ ...p, [loading]: false }))
    } catch (e) {
      update(p => ({ ...p, [loading]: false, panelErrors: { ...p.panelErrors, [panel]: errText(e, 'Request failed.') } }))
    }
  }

  const checked = (raw: unknown, field?: string): Record<string, unknown> => {
    if (!isPlainObject(raw) || raw.ok !== true || (field && !Array.isArray(raw[field])))
      throw new Error((isPlainObject(raw) && trimStr(raw.error)) || 'Could not verify the response. Refresh to check the latest status.')
    return raw
  }
  const list = async (kind: string, field = kind) => checked(await bridge.call('superagent.list', { kind }), field)[field]
  const refreshDots = async (): Promise<void> => {
    const before = snapshot.dots
    const dots = mapFiltered(await list('dots'), parseDot)
    if (before === snapshot.dots) applyDots(dots)
  }
  const refreshWatches = async (): Promise<void> => {
    const [watches, memory, schedules] = await Promise.all([list('watches'), list('memory', 'entries'), list('schedules')])
    update(p => ({
      ...p, watches: mapFiltered(watches, parseWatch), memory: mapFiltered(memory, parseMemory),
      schedules: mapFiltered(schedules, parseSchedule),
    }))
  }

  return {
    controlClient, needsClient,
    subscribe: l => { listeners.add(l); return () => { listeners.delete(l) } },
    getSnapshot: () => snapshot,
    open,
    selectDot: dotId => open(dotId),
    send,
    onVoice(listener) { voiceListeners.add(listener); return () => { voiceListeners.delete(listener) } },
    async cancel(messageId) {
      const request = openRevision
      try {
        if (messageId !== undefined && snapshot.activeDotId) return false
        if (snapshot.activeDotId && !snapshot.dots.some(d => d.id === snapshot.activeDotId))
          throw new Error('This Satrap is unavailable. Refresh to check its status.')
        const r = await bridge.call('superagent.cancel', messageId !== undefined ? { message_id: messageId } : snapshot.activeDotId ? { dot_id: snapshot.activeDotId } : {})
        if (isPlainObject(r) && r.cancelled === true) return true
        if (messageId !== undefined) return false
        throw new Error('Could not stop this turn. Check its status and try again.')
      } catch (e) {
        if (request === openRevision) patchSup(s => ({ ...s, error: errText(e, 'Could not stop this turn.') }))
        return false
      }
    },
    async respond(confirmationId, decision) {
      const card = snapshot.hub.supervisor.confirmations.find(c => c.id === confirmationId)
      if (!card || card.state !== 'pending' || card.auto || disposed) return
      const sending: SupervisorConfirmation = { ...card, state: 'confirming' }
      patchSup(({ error: _error, ...s }) => ({ ...s, confirmations: upsertById(s.confirmations, sending, 10_000) }))
      try {
        const result = await bridge.call('superagent.respond', { confirmation_id: confirmationId, decision })
        if (!isPlainObject(result) || result.ok !== true) throw new Error('Could not verify the decision. Refresh to check the action.')
        const outcome = parseConfirmation({ id: confirmationId, state: result.state })
        if (!outcome || outcome.state === 'pending') throw new Error('The decision is still pending. Refresh to check the action.')
        patchSup(s => ({ ...s, confirmations: s.confirmations.map(c => c === sending ? { ...c, state: outcome.state } : c) }))
      } catch (e) {
        patchSup(s => s.confirmations.includes(sending)
          ? { ...s, confirmations: s.confirmations.map(c => c === sending ? card : c), error: errText(e, 'Unable to submit the decision.') } : s)
      }
    },
    loadModelOptions, saveModel, saveAutopilot,
    loadDots: () => runPanel('dots', refreshDots),
    controlDot: (dotId, action) => runPanel('dots', async () => {
      const before = snapshot.dots
      const res = checked(await bridge.call('superagent.control', { dot: { id: dotId, action } }))
      if (disposed || before !== snapshot.dots) return
      if (Array.isArray(res.dots)) applyDots(mapFiltered(res.dots, parseDot))
      else await refreshDots()
    }),
    loadInbox: () => runPanel('inbox', async () => {
      const before = snapshot.inbox
      const raw = checked(await bridge.call('superagent.list', { kind: 'inbox', limit: 50 }), 'items')
      const items = mapFiltered(raw.items, parseInboxItem)
      update(p => {
        const incoming = changedSince(before, p.inbox)
        const ids = new Set(incoming.map(i => i.id))
        return { ...p, inbox: [...incoming, ...items.filter(i => !ids.has(i.id))],
          inboxUnread: incoming.length ? p.inboxUnread : num(raw.unread_count, items.filter(i => !i.read).length) }
      })
    }),
    markInboxRead: target => runPanel('inbox', async () => {
      const seen = new Set(snapshot.inbox)
      const res = checked(await bridge.call('superagent.control', { inbox_read: target }))
      if (typeof res.unread_count !== 'number') throw new Error('Could not verify read status. Refresh the inbox.')
      const count = res.unread_count
      update(p => {
        const inbox = p.inbox.map(i => seen.has(i) && (target === 'all' || i.id === target) ? { ...i, read: true } : i)
        return { ...p, inbox, inboxUnread: Math.max(count, inbox.filter(i => !i.read).length) }
      })
    }),
    async generateBriefing() {
      await send('Generate an executive briefing using briefing_generate covering active Satraps, recent World Watch changes, Inbox items, and current workspace status.')
    },
    loadWatches: () => runPanel('watches', refreshWatches),
    controlWatch: (watchId, action, enabled) => runPanel('watches', async () => {
      checked(await bridge.call('superagent.control', { watch: { id: watchId, action, ...(enabled === undefined ? {} : { enabled }) } }))
      if (!disposed) await refreshWatches()
    }),
    controlSchedule: (id, action, enabled) => runPanel('watches', async () => {
      const res = checked(await bridge.call('superagent.control', { schedule: { id, action, ...(enabled === undefined ? {} : { enabled }) } }))
      // A runtime older than this app ignores the request and still answers ok.
      if (!isPlainObject(res.schedule)) throw new Error('The schedule was not changed. Restart Xerxes to finish updating, then try again.')
      if (!disposed) await refreshWatches()
    }),
    loadJobs: () => runPanel('jobs', async () => {
      const jobs = mapFiltered(await list('jobs'), parseJob)
      update(p => ({ ...p, jobs }))
    }),
    dispose() { disposed = true; unsubEvents(); voiceListeners.clear(); listeners.clear(); controlClient.dispose(); needsClient.dispose() },
  }
}
