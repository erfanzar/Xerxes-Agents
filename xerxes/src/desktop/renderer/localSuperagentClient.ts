// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Local-first Superagent client for Xerxes Desktop & VS Code.
 *
 * Talks directly to the local Bun daemon's `superagent.*` JSON-RPC methods and
 * `superagent_event` notifications via `window.xerxes`, mapping local state
 * into the same `HubState` + Dot-class autonomy state (Dots, Inbox, World
 * Watchers, Memory, Schedules, Jobs) that `SupervisorView` renders.
 */

import type { AutopilotInput, SupervisorConfigInput, SupervisorOptionsInput } from '../../client/hubController.js'
import { parseConfirmation, parseSupervisorMessage, parseSupervisorStep, type SupervisorConfirmation, type SupervisorMessage, type SupervisorStep } from '../../client/hubParsers.js'
import { initialHubState, initialSupervisorConfig, withStep, type HubState } from '../../client/hubStore.js'
import type { AutopilotRow, EffortOption, MachineView, ModelOption, ProfileOption, WorkspaceView } from '../../client/hubTypes.js'
import { parseSuperagentControl, type SuperagentControlClient, type SuperagentControlPatch, type SuperagentControlSnapshot, type SuperagentControlView } from '../../client/superagentControl.js'
import { isRecord } from '../../hub/protocol.js'

export interface LocalDaemonBridge {
  call(method: string, params?: Record<string, unknown>): Promise<unknown>
  onEvent(handler: (event: { type: string; payload: Record<string, unknown> }) => void): () => void
}

export interface DesktopDotEntry {
  readonly id: string
  readonly name: string
  readonly role: string
  readonly status: 'active' | 'paused' | 'retired'
  readonly depth: number
  readonly parentDotId?: string
  readonly cadenceCron?: string
  readonly nextWakeAt?: string
  readonly lastWakeAt?: string
  readonly lastSummary?: string
  readonly silentTicks: number
  readonly wakeCount: number
  readonly memoryCount: number
  readonly createdAt: string
}

export interface DesktopInboxEntry {
  readonly id: string
  readonly sourceKind: 'main' | 'dot' | 'watch'
  readonly sourceId?: string
  readonly sourceName: string
  readonly kind: 'briefing' | 'alert' | 'decision' | 'finding' | 'error'
  readonly priority: 'low' | 'normal' | 'high' | 'urgent'
  readonly title: string
  readonly body: string
  readonly read: boolean
  readonly createdAt: string
}

export interface DesktopWatchEntry {
  readonly id: string
  readonly name: string
  readonly kind: 'github' | 'web' | 'webhook'
  readonly target: string
  readonly cadenceSeconds: number
  readonly enabled: boolean
  readonly dotId?: string
  readonly lastCheckAt?: string
  readonly lastChangeAt?: string
  readonly lastPreview?: string
  readonly lastError?: string
  readonly checkCount?: number
  readonly changeCount: number
}

export interface DesktopMemoryEntry {
  readonly key: string
  readonly value: string
  readonly scope: string
  readonly kind?: string
  readonly updatedAt?: string
}

export interface DesktopScheduleEntry {
  readonly id: string
  readonly timezone?: string
  readonly cron: string
  readonly prompt: string
  readonly enabled: boolean
  readonly nextRunAt?: string
}

export interface DesktopJobEntry {
  readonly id: string
  readonly title: string
  readonly status: string
  readonly workspaceLabel?: string
  readonly updatedAt?: string
  readonly summary?: string
  readonly criteria?: readonly string[]
  readonly attempts?: string
  readonly strategy?: string
  readonly blockedBy?: readonly string[]
  readonly evidence?: readonly { summary: string; verdict: string; attempt: number }[]
}

export interface LocalSuperagentSnapshot {
  readonly hub: HubState
  readonly hostname: string
  readonly dots: readonly DesktopDotEntry[]
  readonly dotsLoading: boolean
  readonly activeDotId: string | null
  readonly activeDot: DesktopDotEntry | null
  readonly inbox: readonly DesktopInboxEntry[]
  readonly inboxLoading: boolean
  readonly inboxUnread: number
  readonly watches: readonly DesktopWatchEntry[]
  readonly watchesLoading: boolean
  readonly memory: readonly DesktopMemoryEntry[]
  readonly schedules: readonly DesktopScheduleEntry[]
  readonly jobs: readonly DesktopJobEntry[]
  readonly jobsLoading: boolean
  readonly notice?: string
}

export interface LocalSuperagentSession {
  readonly controlClient: SuperagentControlClient
  subscribe(listener: () => void): () => void
  getSnapshot(): LocalSuperagentSnapshot
  open(dotId?: string | null): Promise<void>
  selectDot(dotId: string | null): Promise<void>
  send(text: string): Promise<boolean>
  cancel(): Promise<boolean>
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
  loadJobs(): Promise<void>
  dispose(): void
}

const LOCAL_MACHINE_ID = 'local'

function str(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim() !== '' ? value.trim() : undefined
}

function isoTime(value: unknown): string | undefined {
  if (typeof value === 'string' && value.trim() !== '' && Number.isFinite(Date.parse(value))) return value.trim()
  if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
    const ms = value > 1e11 ? value : value * 1000
    const d = new Date(ms)
    if (Number.isFinite(d.getTime())) return d.toISOString()
  }
  return undefined
}

function num(value: unknown, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback
}

function parseDot(raw: unknown): DesktopDotEntry | undefined {
  if (!isRecord(raw)) return undefined
  const id = str(raw.id)
  const name = str(raw.name)
  if (!id || !name) return undefined
  const status = raw.status === 'paused' || raw.status === 'retired' ? raw.status : 'active'
  const parentDotId = str(raw.parent_dot_id ?? raw.parentDotId)
  const cadenceCron = str(raw.cadence_cron ?? raw.cadenceCron)
  const nextWakeAt = isoTime(raw.next_wake_at ?? raw.nextWakeAt)
  const lastWakeAt = isoTime(raw.last_wake_at ?? raw.lastWakeAt)
  const lastSummary = str(raw.last_summary ?? raw.lastSummary)
  return {
    id,
    name,
    role: str(raw.role ?? raw.charter) ?? 'Autonomous Satrap',
    status,
    depth: num(raw.depth, 1),
    ...(parentDotId === undefined ? {} : { parentDotId }),
    ...(cadenceCron === undefined ? {} : { cadenceCron }),
    ...(nextWakeAt === undefined ? {} : { nextWakeAt }),
    ...(lastWakeAt === undefined ? {} : { lastWakeAt }),
    ...(lastSummary === undefined ? {} : { lastSummary }),
    silentTicks: num(raw.silent_ticks ?? raw.silentTicks, 0),
    wakeCount: num(raw.wake_count ?? raw.wakeCount, 0),
    memoryCount: num(raw.memory_count ?? raw.memoryCount, 0),
    createdAt: isoTime(raw.created_at ?? raw.createdAt) ?? new Date().toISOString(),
  }
}

function parseInboxItem(raw: unknown): DesktopInboxEntry | undefined {
  if (!isRecord(raw)) return undefined
  const id = str(raw.id)
  const title = str(raw.title)
  if (!id || !title) return undefined
  const sourceKind = raw.source_kind === 'dot' || raw.source_kind === 'watch' ? raw.source_kind : 'main'
  const sourceId = str(raw.source_id ?? raw.sourceId)
  const kind = raw.kind === 'briefing' || raw.kind === 'alert' || raw.kind === 'decision' || raw.kind === 'error'
    ? raw.kind : 'finding'
  const priority = raw.priority === 'low' || raw.priority === 'high' || raw.priority === 'urgent'
    ? raw.priority : 'normal'
  return {
    id,
    sourceKind,
    ...(sourceId === undefined ? {} : { sourceId }),
    sourceName: str(raw.source_name ?? raw.sourceName ?? raw.dot_name ?? raw.dotName) ?? (sourceKind === 'main' ? 'XERXES' : sourceKind),
    kind,
    priority,
    title,
    body: typeof raw.body === 'string' ? raw.body : '',
    read: raw.read === true || raw.read_at !== undefined && raw.read_at !== null,
    createdAt: isoTime(raw.created_at ?? raw.createdAt) ?? new Date().toISOString(),
  }
}

function parseWatch(raw: unknown): DesktopWatchEntry | undefined {
  if (!isRecord(raw)) return undefined
  const id = str(raw.id)
  const name = str(raw.name)
  if (!id || !name) return undefined
  const kind = raw.kind === 'github' || raw.kind === 'webhook' ? raw.kind : 'web'
  const dotId = str(raw.dot_id ?? raw.dotId)
  const lastCheckAt = isoTime(raw.last_checked_at ?? raw.last_check_at ?? raw.lastCheckAt)
  const lastChangeAt = isoTime(raw.last_changed_at ?? raw.last_change_at ?? raw.lastChangeAt)
  const lastPreview = str(raw.last_preview ?? raw.lastPreview)
  const lastError = str(raw.last_error ?? raw.lastError)
  return {
    id,
    name,
    kind,
    target: str(raw.target) ?? '',
    cadenceSeconds: num(raw.interval_seconds ?? raw.cadence_seconds ?? raw.cadenceSeconds, 300),
    enabled: raw.enabled !== false,
    ...(dotId === undefined ? {} : { dotId }),
    ...(lastCheckAt === undefined ? {} : { lastCheckAt }),
    ...(lastChangeAt === undefined ? {} : { lastChangeAt }),
    ...(lastPreview === undefined ? {} : { lastPreview }),
    ...(lastError === undefined ? {} : { lastError }),
    ...(typeof (raw.check_count ?? raw.checkCount) === 'number' ? { checkCount: num(raw.check_count ?? raw.checkCount) } : {}),
    changeCount: num(raw.change_count ?? raw.changeCount, 0),
  }
}

function parseMemory(raw: unknown): DesktopMemoryEntry | undefined {
  if (!isRecord(raw)) return undefined
  const key = str(raw.key)
  if (!key) return undefined
  const source = raw.text ?? raw.value
  const value = typeof source === 'string' ? source : source == null ? '' : JSON.stringify(source)
  const kind = str(raw.kind)
  const updatedAt = str(raw.updated_at ?? raw.updatedAt)
  return {
    key,
    value,
    scope: str(raw.workspace_hint ?? raw.scope) ?? 'global',
    ...(kind ? { kind } : {}),
    ...(updatedAt === undefined ? {} : { updatedAt }),
  }
}

function parseSchedule(raw: unknown): DesktopScheduleEntry | undefined {
  if (!isRecord(raw)) return undefined
  const id = str(raw.id)
  if (!id) return undefined
  const nextRunAt = isoTime(raw.next_run_at ?? raw.nextRunAt)
  const timezone = str(raw.timezone)
  return {
    id,
    cron: str(raw.cron_expr ?? raw.cron ?? raw.expression) ?? '',
    ...(timezone ? { timezone } : {}),
    prompt: str(raw.prompt ?? raw.name ?? raw.label ?? raw.reason) ?? '',
    enabled: raw.enabled !== false && raw.paused !== true,
    ...(nextRunAt === undefined ? {} : { nextRunAt }),
  }
}

function parseJob(raw: unknown): DesktopJobEntry | undefined {
  if (!isRecord(raw)) return undefined
  const id = str(raw.id)
  if (!id) return undefined
  const workspaceLabel = str(raw.workspace_label ?? raw.workspaceLabel ?? raw.workspace_id)
  const updatedAt = str(raw.updated_at ?? raw.updatedAt)
  const title = str(raw.title ?? raw.name ?? raw.objective) ?? id
  const summary = str(raw.summary ?? raw.objective)
  const strategy = str(raw.strategy)
  const strings = (list: unknown) => Array.isArray(list) ? list.filter((item): item is string => !!str(item)) : []
  const criteria = strings(raw.criteria), blockedBy = strings(raw.blocked_by)
  const evidence = Array.isArray(raw.evidence) ? raw.evidence.flatMap(entry => {
    if (!isRecord(entry)) return []
    const note = str(entry.summary)
    return note ? [{ summary: note, verdict: str(entry.verdict) ?? '', attempt: num(entry.attempt) }] : []
  }) : []
  return {
    id,
    title,
    ...(strategy ? { strategy } : {}),
    ...(typeof raw.attempt === 'number' && typeof raw.max_attempts === 'number' ? { attempts: raw.attempt + ' of ' + raw.max_attempts } : {}),
    ...(criteria.length ? { criteria } : {}),
    ...(blockedBy.length ? { blockedBy } : {}),
    ...(evidence.length ? { evidence } : {}),
    status: str(raw.status ?? raw.state) ?? 'active',
    ...(workspaceLabel === undefined ? {} : { workspaceLabel }),
    ...(updatedAt === undefined ? {} : { updatedAt }),
    ...(summary === undefined || summary === title ? {} : { summary }),
  }
}

function parseLocalConfig(raw: unknown, hostname: string): HubState['supervisorConfig'] {
  if (!isRecord(raw)) {
    return { ...initialSupervisorConfig(), phase: 'ready', status: 'unconfigured', canEdit: true }
  }
  const profile = str(raw.profile)
  const model = str(raw.model)
  if (!profile || !model) {
    return { ...initialSupervisorConfig(), phase: 'ready', status: 'unconfigured', canEdit: true }
  }
  const effort = raw.effort === null ? null : str(raw.effort) ?? null
  return {
    ...initialSupervisorConfig(),
    phase: 'ready',
    status: 'configured',
    canEdit: true,
    config: {
      machineId: LOCAL_MACHINE_ID,
      machineLabel: hostname,
      profile,
      model,
      effort,
    },
  }
}

function localMachine(hostname: string, workspaceIds: readonly string[] = []): MachineView {
  return {
    id: LOCAL_MACHINE_ID,
    label: hostname,
    health: 'online',
    readOnly: false,
    modelsSupported: true,
    workspaceIds,
  }
}

function makeLocalAutopilotRow(enabled: boolean, mode: 'auto' | 'observe'): AutopilotRow {
  return {
    workspaceId: '*',
    label: 'All local workspaces',
    enabled,
    instruction: '',
    expiresAt: null,
    enabledBy: null,
    updatedAt: null,
    active: enabled,
    mode,
  }
}

function upsertMessage(list: readonly SupervisorMessage[], item: SupervisorMessage): readonly SupervisorMessage[] {
  const index = list.findIndex(existing => existing.id === item.id)
  if (index === -1) return [...list, item]
  return [...list.slice(0, index), item, ...list.slice(index + 1)]
}

function upsertConfirmation(list: readonly SupervisorConfirmation[], item: SupervisorConfirmation): readonly SupervisorConfirmation[] {
  const index = list.findIndex(existing => existing.id === item.id)
  if (index === -1) return [...list, item]
  return [...list.slice(0, index), item, ...list.slice(index + 1)]
}

function parseControlSnapshot(raw: unknown): SuperagentControlSnapshot {
  if (isRecord(raw) && isRecord(raw.control) && isRecord(raw.usage)) {
    return parseSuperagentControl(raw)
  }
  const source = isRecord(raw) ? raw : {}
  const usage = isRecord(source.usage) ? source.usage : {}
  return {
    revision: num(source.revision, 0),
    paused: source.paused === true,
    killed: source.killed === true,
    limits: {},
    usage: {
      actions: num(usage.actions, 0),
      wakes: num(usage.wakes, 0),
      modelCalls: num(usage.modelCalls ?? usage.model_calls, 0),
      tokens: typeof usage.tokens === 'number' ? usage.tokens : null,
      usd: typeof usage.usd === 'number' ? usage.usd : null,
    },
  }
}

/**
 * Create a reactive Local Superagent session backed directly by the local Bun
 * daemon (`superagent.*` RPCs and `superagent_event`).
 */
export function createLocalSuperagentSession(bridge: LocalDaemonBridge): LocalSuperagentSession {
  let disposed = false
  const listeners = new Set<() => void>()
  const controlListeners = new Set<() => void>()
  let controlView: SuperagentControlView = { phase: 'idle' }

  const publishControl = (next: SuperagentControlView): void => {
    controlView = next
    for (const listener of controlListeners) listener()
  }

  let snapshot: LocalSuperagentSnapshot = {
    hub: {
      ...initialHubState(),
      connection: { state: 'live' },
      selfUserId: 'local-owner',
      machines: { phase: 'ready', list: [localMachine('This Mac')] },
      supervisor: { phase: 'loading', busy: false, messages: [], confirmations: [] },
      supervisorConfig: { ...initialSupervisorConfig(), phase: 'loading', canEdit: true },
      autopilot: { phase: 'ready', canEdit: true, rows: [], unsupported: false },
      watch: { phase: 'ready', canEdit: true, rows: [], unsupported: true },
    },
    hostname: 'This Mac',
    dots: [],
    dotsLoading: false,
    activeDotId: null,
    activeDot: null,
    inbox: [],
    inboxLoading: false,
    inboxUnread: 0,
    watches: [],
    watchesLoading: false,
    memory: [],
    schedules: [],
    jobs: [],
    jobsLoading: false,
  }

  const update = (patch: (prev: LocalSuperagentSnapshot) => LocalSuperagentSnapshot): void => {
    if (disposed) return
    snapshot = patch(snapshot)
    for (const listener of listeners) listener()
  }

  const controlClient: SuperagentControlClient = {
    getSnapshot: () => controlView,
    subscribe(listener) {
      controlListeners.add(listener)
      return () => { controlListeners.delete(listener) }
    },
    async load() {
      if (disposed) return
      publishControl({ phase: 'loading', ...(controlView.data === undefined ? {} : { data: controlView.data }) })
      try {
        const res = await bridge.call('superagent.list', { kind: 'control' })
        if (disposed) return
        const rawControl = isRecord(res) ? res.control ?? res : res
        publishControl({ phase: 'ready', data: parseControlSnapshot(rawControl) })
      } catch (error) {
        if (!disposed) publishControl({ phase: 'error', error: error instanceof Error ? error.message : 'Unable to read controls' })
      }
    },
    async save(patch: SuperagentControlPatch) {
      if (disposed) return false
      if (typeof patch.paused !== 'boolean') {
        publishControl({ phase: 'error', ...(controlView.data === undefined ? {} : { data: controlView.data }), error: 'Local Superagent currently supports pausing and resuming directly.' })
        return false
      }
      publishControl({ phase: 'saving', ...(controlView.data === undefined ? {} : { data: controlView.data }) })
      try {
        const res = await bridge.call('superagent.control', { paused: patch.paused })
        if (disposed) return false
        const rawControl = isRecord(res) ? res.control ?? res : res
        publishControl({ phase: 'ready', data: parseControlSnapshot(rawControl) })
        return true
      } catch (error) {
        if (!disposed) publishControl({ phase: 'error', ...(controlView.data === undefined ? {} : { data: controlView.data }), error: error instanceof Error ? error.message : 'Unable to update controls' })
        return false
      }
    },
    dispose() {
      controlListeners.clear()
    },
  }

  const unsubEvents = bridge.onEvent(event => {
    if (disposed || event.type !== 'superagent_event') return
    const payload = event.payload
    const kind = str(payload.kind)
    if (!kind) return
    const eventDotId = str(payload.dot_id) ?? null
    const matchesCurrentThread = eventDotId === snapshot.activeDotId

    if (kind === 'message' && matchesCurrentThread) {
      const parsed = parseSupervisorMessage(payload.message)
      if (!parsed) return
      update(prev => ({
        ...prev,
        hub: {
          ...prev.hub,
          supervisor: {
            ...prev.hub.supervisor,
            messages: upsertMessage(prev.hub.supervisor.messages, parsed),
          },
        },
      }))
      return
    }
    if (kind === 'step' && matchesCurrentThread) {
      const parsed = parseSupervisorStep(payload.step)
      if (!parsed) return
      update(prev => ({
        ...prev,
        hub: {
          ...prev.hub,
          supervisor: {
            ...prev.hub.supervisor,
            steps: withStep(prev.hub.supervisor.steps, parsed),
          },
        },
      }))
      return
    }
    if (kind === 'working' && matchesCurrentThread) {
      const working = payload.working === true
      update(prev => ({
        ...prev,
        hub: {
          ...prev.hub,
          supervisor: {
            ...prev.hub.supervisor,
            working,
            busy: working,
          },
        },
      }))
      return
    }
    if (kind === 'confirmation') {
      const parsed = parseConfirmation(payload.confirmation)
      if (!parsed) return
      update(prev => ({
        ...prev,
        hub: {
          ...prev.hub,
          supervisor: {
            ...prev.hub.supervisor,
            confirmations: upsertConfirmation(prev.hub.supervisor.confirmations, parsed),
          },
        },
      }))
      return
    }
    if (kind === 'config') {
      update(prev => ({
        ...prev,
        hub: {
          ...prev.hub,
          supervisorConfig: {
            ...parseLocalConfig(payload.config, prev.hostname),
            options: prev.hub.supervisorConfig.options,
          },
        },
      }))
      return
    }
    if (kind === 'dots' && Array.isArray(payload.dots)) {
      const dots = payload.dots.map(parseDot).filter((d): d is DesktopDotEntry => d !== undefined)
      update(prev => ({
        ...prev,
        dots,
        activeDot: prev.activeDotId === null ? null : dots.find(d => d.id === prev.activeDotId) ?? prev.activeDot,
      }))
      return
    }
    if (kind === 'inbox') {
      const unread = num(payload.unread_count, snapshot.inboxUnread)
      const incoming = parseInboxItem(payload.item)
      update(prev => ({
        ...prev,
        inboxUnread: unread,
        inbox: incoming ? [incoming, ...prev.inbox.filter(i => i.id !== incoming.id)] : prev.inbox,
      }))
    }
  })

  const open = async (dotId?: string | null): Promise<void> => {
    const targetDotId = dotId === undefined ? snapshot.activeDotId : dotId
    update(prev => ({
      ...prev,
      activeDotId: targetDotId,
      hub: {
        ...prev.hub,
        supervisor: { ...prev.hub.supervisor, phase: prev.hub.supervisor.messages.length ? 'ready' : 'loading' },
      },
    }))
    try {
      const raw = await bridge.call('superagent.open', targetDotId ? { dot_id: targetDotId } : {})
      if (disposed) return
      if (!isRecord(raw) || raw.ok !== true) {
        const message = isRecord(raw) && typeof raw.error === 'string' ? raw.error : 'Local Superagent is unavailable.'
        update(prev => ({
          ...prev,
          hub: {
            ...prev.hub,
            supervisor: { ...prev.hub.supervisor, phase: 'error', error: message },
          },
        }))
        return
      }
      const hostname = str(raw.hostname) ?? 'This Mac'
      const messages = (Array.isArray(raw.messages) ? raw.messages : [])
        .map(parseSupervisorMessage)
        .filter((m): m is SupervisorMessage => m !== undefined)
      const confirmations = (Array.isArray(raw.confirmations) ? raw.confirmations : [])
        .map(parseConfirmation)
        .filter((c): c is SupervisorConfirmation => c !== undefined)
      const steps = (Array.isArray(raw.steps) ? raw.steps : [])
        .map(parseSupervisorStep)
        .filter((s): s is SupervisorStep => s !== undefined)
      const dots = (Array.isArray(raw.dots) ? raw.dots : [])
        .map(parseDot)
        .filter((d): d is DesktopDotEntry => d !== undefined)
      const activeDot = parseDot(raw.active_dot) ?? (targetDotId ? dots.find(d => d.id === targetDotId) ?? null : null)
      const inboxUnread = num(raw.inbox_unread, 0)
      const workspaces: Record<string, WorkspaceView> = {}
      const workspaceIds: string[] = []
      if (Array.isArray(raw.workspaces)) {
        for (const item of raw.workspaces) {
          if (!isRecord(item)) continue
          const id = str(item.id)
          if (!id) continue
          workspaceIds.push(id)
          workspaces[id] = {
            id,
            label: str(item.label) ?? id,
            health: 'online',
            models: [],
            efforts: [],
          }
        }
      }
      const autopilotRaw = isRecord(raw.autopilot) ? raw.autopilot : undefined
      const autopilotAll: AutopilotRow | undefined = autopilotRaw === undefined ? undefined : makeLocalAutopilotRow(
        autopilotRaw.enabled === true,
        autopilotRaw.mode === 'observe' ? 'observe' : 'auto',
      )
      if (raw.control !== undefined) {
        publishControl({ phase: 'ready', data: parseControlSnapshot(raw.control) })
      }
      const working = raw.working === true
      update(prev => ({
        ...prev,
        hostname,
        dots,
        activeDotId: activeDot?.id ?? null,
        activeDot,
        inboxUnread,
        hub: {
          ...prev.hub,
          connection: { state: 'live' },
          selfUserId: 'local-owner',
          machines: { phase: 'ready', list: [localMachine(hostname, workspaceIds)] },
          workspaces,
          supervisor: {
            phase: 'ready',
            busy: working,
            working,
            messages,
            confirmations,
            steps,
          },
          supervisorConfig: {
            ...parseLocalConfig(raw.config, hostname),
            options: prev.hub.supervisorConfig.options,
          },
          autopilot: {
            phase: 'ready',
            canEdit: true,
            ...(autopilotAll === undefined ? {} : { all: autopilotAll }),
            rows: [],
            unsupported: false,
          },
        },
      }))
    } catch (error) {
      if (disposed) return
      const message = error instanceof Error ? error.message : 'Unable to connect to Local Superagent.'
      update(prev => ({
        ...prev,
        hub: {
          ...prev.hub,
          supervisor: { ...prev.hub.supervisor, phase: 'error', error: message },
        },
      }))
    }
  }

  const selectDot = async (dotId: string | null): Promise<void> => {
    await open(dotId)
  }

  const send = async (text: string): Promise<boolean> => {
    try {
      const params: Record<string, unknown> = { text }
      if (snapshot.activeDotId) params.dot_id = snapshot.activeDotId
      const raw = await bridge.call('superagent.send', params)
      if (disposed) return false
      if (!isRecord(raw) || raw.accepted !== true) {
        const message = isRecord(raw) && typeof raw.error === 'string' ? raw.error : 'Message was not accepted.'
        update(prev => ({
          ...prev,
          hub: { ...prev.hub, supervisor: { ...prev.hub.supervisor, error: message } },
        }))
        return false
      }
      update(prev => ({
        ...prev,
        hub: { ...prev.hub, supervisor: { ...prev.hub.supervisor, working: true, busy: true } },
      }))
      return true
    } catch (error) {
      if (!disposed) {
        update(prev => ({
          ...prev,
          hub: { ...prev.hub, supervisor: { ...prev.hub.supervisor, error: error instanceof Error ? error.message : 'Send failed' } },
        }))
      }
      return false
    }
  }

  const cancel = async (): Promise<boolean> => {
    try {
      const params: Record<string, unknown> = snapshot.activeDotId ? { dot_id: snapshot.activeDotId } : {}
      const raw = await bridge.call('superagent.cancel', params)
      return isRecord(raw) && raw.cancelled === true
    } catch {
      return false
    }
  }

  const respond = async (confirmationId: string, decision: 'confirm' | 'cancel'): Promise<void> => {
    await bridge.call('superagent.respond', { confirmation_id: confirmationId, decision })
  }

  const loadModelOptions = async (input: SupervisorOptionsInput): Promise<void> => {
    update(prev => ({
      ...prev,
      hub: {
        ...prev.hub,
        supervisorConfig: {
          ...prev.hub.supervisorConfig,
          options: { ...prev.hub.supervisorConfig.options, phase: 'loading' },
        },
      },
    }))
    try {
      let rawProviders: unknown
      try {
        rawProviders = await bridge.call('provider_list', {})
      } catch {
        rawProviders = await bridge.call('provider.list', {})
      }
      if (!isRecord(rawProviders) || (!Array.isArray(rawProviders.profiles) && !Array.isArray(rawProviders.providers))) {
        try {
          const fallbackProviders = await bridge.call('provider.list', {})
          if (isRecord(fallbackProviders) && (Array.isArray(fallbackProviders.profiles) || Array.isArray(fallbackProviders.providers))) {
            rawProviders = fallbackProviders
          }
        } catch {
          // keep primary result
        }
      }
      const providerItems = isRecord(rawProviders) && Array.isArray(rawProviders.profiles)
        ? rawProviders.profiles
        : isRecord(rawProviders) && Array.isArray(rawProviders.providers)
          ? rawProviders.providers
          : []
      const profiles: ProfileOption[] = providerItems
        .map(item => {
          if (!isRecord(item)) return undefined
          const name = str(item.name ?? item.profile)
          if (!name) return undefined
          const defaultModel = str(item.model) ?? ''
          return {
            name,
            label: str(item.label) ?? name,
            provider: str(item.provider) ?? name,
            defaultModel,
          }
        })
        .filter((p): p is ProfileOption => p !== undefined)

      const chosenProfile = input.profile ?? snapshot.hub.supervisorConfig.config?.profile ?? profiles[0]?.name
      const models: ModelOption[] = []
      let efforts: EffortOption[] = []
      if (chosenProfile) {
        let rawCatalog: unknown
        try {
          rawCatalog = await bridge.call('provider_models', { profile_name: chosenProfile })
        } catch {
          rawCatalog = await bridge.call('model.catalog', { profile: chosenProfile })
        }
        if (!isRecord(rawCatalog) || !Array.isArray(rawCatalog.models)) {
          try {
            const fallbackCatalog = await bridge.call('model.catalog', { profile: chosenProfile })
            if (isRecord(fallbackCatalog) && Array.isArray(fallbackCatalog.models)) {
              rawCatalog = fallbackCatalog
            }
          } catch {
            // keep primary result
          }
        }
        const rawModels = isRecord(rawCatalog) && Array.isArray(rawCatalog.models) ? rawCatalog.models : []
        for (const entry of rawModels) {
          if (typeof entry === 'string' && entry.trim()) {
            models.push({ id: entry.trim(), label: entry.trim() })
          } else if (isRecord(entry)) {
            const id = str(entry.id ?? entry.model)
            if (!id) continue
            const label = str(entry.name ?? entry.label) ?? id
            models.push({ id, label })
          }
        }
        if (models.length === 0) {
          const fallback = profiles.find(p => p.name === chosenProfile)?.defaultModel
          if (fallback) models.push({ id: fallback, label: fallback })
        }
        const chosenModel = input.model ?? snapshot.hub.supervisorConfig.config?.model ?? models[0]?.id
        if (chosenModel) {
          efforts = [
            { effort: 'low', label: 'Low' },
            { effort: 'medium', label: 'Medium' },
            { effort: 'high', label: 'High' },
            { effort: 'xhigh', label: 'Extra high' },
          ]
        }
      }
      if (disposed) return
      const chosenModel = input.model ?? (chosenProfile === snapshot.hub.supervisorConfig.config?.profile ? snapshot.hub.supervisorConfig.config?.model : undefined) ?? models[0]?.id
      update(prev => ({
        ...prev,
        hub: {
          ...prev.hub,
          supervisorConfig: {
            ...prev.hub.supervisorConfig,
            options: {
              phase: 'ready',
              options: {
                machineId: LOCAL_MACHINE_ID,
                profiles,
                ...(chosenProfile === undefined ? {} : { profile: chosenProfile }),
                models,
                ...(chosenModel === undefined ? {} : { model: chosenModel }),
                efforts,
                defaultEffort: null,
              },
            },
          },
        },
      }))
    } catch (error) {
      if (disposed) return
      update(prev => ({
        ...prev,
        hub: {
          ...prev.hub,
          supervisorConfig: {
            ...prev.hub.supervisorConfig,
            options: { phase: 'error', error: error instanceof Error ? error.message : 'Unable to load local models' },
          },
        },
      }))
    }
  }

  const saveModel = async (input: SupervisorConfigInput): Promise<boolean> => {
    update(prev => ({
      ...prev,
      hub: {
        ...prev.hub,
        supervisorConfig: { ...prev.hub.supervisorConfig, saving: true },
      },
    }))
    try {
      const res = await bridge.call('superagent.config', {
        profile: input.profile,
        model: input.model,
        effort: input.effort,
      })
      if (disposed) return false
      if (!isRecord(res) || res.ok !== true) {
        const message = isRecord(res) && typeof res.error === 'string' ? res.error : 'Could not save local model.'
        update(prev => ({
          ...prev,
          hub: { ...prev.hub, supervisorConfig: { ...prev.hub.supervisorConfig, saving: false, saveError: message } },
        }))
        return false
      }
      update(prev => ({
        ...prev,
        hub: {
          ...prev.hub,
          supervisorConfig: {
            ...parseLocalConfig(res.config, prev.hostname),
            options: prev.hub.supervisorConfig.options,
            saving: false,
          },
        },
      }))
      return true
    } catch (error) {
      if (!disposed) {
        update(prev => ({
          ...prev,
          hub: {
            ...prev.hub,
            supervisorConfig: {
              ...prev.hub.supervisorConfig,
              saving: false,
              saveError: error instanceof Error ? error.message : 'Could not save model',
            },
          },
        }))
      }
      return false
    }
  }

  const saveAutopilot = async (input: AutopilotInput): Promise<boolean> => {
    const targetId = input.workspaceId ?? '*'
    update(prev => ({ ...prev, hub: { ...prev.hub, autopilot: { ...prev.hub.autopilot, savingId: targetId } } }))
    try {
      const res = await bridge.call('superagent.control', {
        autopilot: {
          workspace_id: targetId,
          enabled: input.enabled,
          ...(input.mode === undefined ? {} : { mode: input.mode }),
        },
      })
      if (disposed) return false
      const ap = isRecord(res) && isRecord(res.autopilot) ? res.autopilot : undefined
      const row = makeLocalAutopilotRow(
        ap ? ap.enabled === true : input.enabled,
        ap?.mode === 'observe' || input.mode === 'observe' ? 'observe' : 'auto',
      )
      update(prev => {
        const { savingId: _s, saveError: _e, ...rest } = prev.hub.autopilot
        return {
          ...prev,
          hub: {
            ...prev.hub,
            autopilot: { ...rest, all: row },
          },
        }
      })
      return true
    } catch (error) {
      if (!disposed) {
        update(prev => {
          const { savingId: _s, ...rest } = prev.hub.autopilot
          return {
            ...prev,
            hub: {
              ...prev.hub,
              autopilot: { ...rest, saveError: error instanceof Error ? error.message : 'Autopilot save failed' },
            },
          }
        })
      }
      return false
    }
  }

  const loadDots = async (): Promise<void> => {
    update(prev => ({ ...prev, dotsLoading: true }))
    try {
      const raw = await bridge.call('superagent.list', { kind: 'dots' })
      if (disposed) return
      const dots = isRecord(raw) && Array.isArray(raw.dots)
        ? raw.dots.map(parseDot).filter((d): d is DesktopDotEntry => d !== undefined)
        : []
      update(prev => ({
        ...prev,
        dots,
        dotsLoading: false,
        activeDot: prev.activeDotId === null ? null : dots.find(d => d.id === prev.activeDotId) ?? prev.activeDot,
      }))
    } catch {
      if (!disposed) update(prev => ({ ...prev, dotsLoading: false }))
    }
  }

  const controlDot = async (dotId: string, action: 'pause' | 'resume' | 'retire' | 'wake_now'): Promise<void> => {
    const res = await bridge.call('superagent.control', { dot: { id: dotId, action } })
    if (disposed) return
    if (isRecord(res) && Array.isArray(res.dots)) {
      const dots = res.dots.map(parseDot).filter((d): d is DesktopDotEntry => d !== undefined)
      update(prev => ({
        ...prev,
        dots,
        activeDot: prev.activeDotId === null ? null : dots.find(d => d.id === prev.activeDotId) ?? prev.activeDot,
      }))
    } else {
      await loadDots()
    }
  }

  const loadInbox = async (): Promise<void> => {
    update(prev => ({ ...prev, inboxLoading: true }))
    try {
      const raw = await bridge.call('superagent.list', { kind: 'inbox', limit: 50 })
      if (disposed) return
      const inbox = isRecord(raw) && Array.isArray(raw.items)
        ? raw.items.map(parseInboxItem).filter((i): i is DesktopInboxEntry => i !== undefined)
        : []
      const inboxUnread = isRecord(raw) ? num(raw.unread_count, inbox.filter(i => !i.read).length) : 0
      update(prev => ({ ...prev, inbox, inboxUnread, inboxLoading: false }))
    } catch {
      if (!disposed) update(prev => ({ ...prev, inboxLoading: false }))
    }
  }

  const markInboxRead = async (target: string): Promise<void> => {
    const res = await bridge.call('superagent.control', { inbox_read: target })
    if (disposed) return
    const unread = isRecord(res) ? num(res.unread_count, 0) : 0
    update(prev => ({
      ...prev,
      inboxUnread: unread,
      inbox: prev.inbox.map(item => (target === 'all' || item.id === target ? { ...item, read: true } : item)),
    }))
  }

  const generateBriefing = async (): Promise<void> => {
    await send('Generate an executive briefing using briefing_generate covering active Satraps, recent World Watch changes, Inbox items, and current workspace status.')
  }

  const loadWatches = async (): Promise<void> => {
    update(prev => ({ ...prev, watchesLoading: true }))
    try {
      const [watchesRaw, memoryRaw, schedulesRaw] = await Promise.all([
        bridge.call('superagent.list', { kind: 'watches' }),
        bridge.call('superagent.list', { kind: 'memory' }),
        bridge.call('superagent.list', { kind: 'schedules' }),
      ])
      if (disposed) return
      const watches = isRecord(watchesRaw) && Array.isArray(watchesRaw.watches)
        ? watchesRaw.watches.map(parseWatch).filter((w): w is DesktopWatchEntry => w !== undefined)
        : []
      const memory = isRecord(memoryRaw) && Array.isArray(memoryRaw.entries)
        ? memoryRaw.entries.map(parseMemory).filter((m): m is DesktopMemoryEntry => m !== undefined)
        : []
      const schedules = isRecord(schedulesRaw) && Array.isArray(schedulesRaw.schedules)
        ? schedulesRaw.schedules.map(parseSchedule).filter((s): s is DesktopScheduleEntry => s !== undefined)
        : []
      update(prev => ({ ...prev, watches, memory, schedules, watchesLoading: false }))
    } catch {
      if (!disposed) update(prev => ({ ...prev, watchesLoading: false }))
    }
  }

  const controlWatch = async (watchId: string, action: 'toggle' | 'remove' | 'check_now', enabled?: boolean): Promise<void> => {
    await bridge.call('superagent.control', {
      watch: {
        id: watchId,
        action,
        ...(enabled === undefined ? {} : { enabled }),
      },
    })
    if (!disposed) await loadWatches()
  }

  const loadJobs = async (): Promise<void> => {
    update(prev => ({ ...prev, jobsLoading: true }))
    try {
      const raw = await bridge.call('superagent.list', { kind: 'jobs' })
      if (disposed) return
      const jobs = isRecord(raw) && Array.isArray(raw.jobs)
        ? raw.jobs.map(parseJob).filter((j): j is DesktopJobEntry => j !== undefined)
        : []
      update(prev => ({ ...prev, jobs, jobsLoading: false }))
    } catch {
      if (!disposed) update(prev => ({ ...prev, jobsLoading: false }))
    }
  }

  return {
    controlClient,
    subscribe(listener) {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
    getSnapshot: () => snapshot,
    open,
    selectDot,
    send,
    cancel,
    respond,
    loadModelOptions,
    saveModel,
    saveAutopilot,
    loadDots,
    controlDot,
    loadInbox,
    markInboxRead,
    generateBriefing,
    loadWatches,
    controlWatch,
    loadJobs,
    dispose() {
      disposed = true
      unsubEvents()
      listeners.clear()
      controlClient.dispose()
    },
  }
}
