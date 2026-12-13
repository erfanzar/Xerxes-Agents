// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { basename, dirname, resolve } from 'node:path'
import { mkdir } from 'node:fs/promises'

import { ValidationError } from '../core/errors.js'
import { errorMessage } from '../executors/toolRegistry.js'
import { triggerSoftGc } from '../runtime/memoryGuard.js'
import type { StreamEvent, ToolResult } from '../streaming/events.js'
import type { ChatMessage, MessageContent } from '../types/messages.js'
import {
  defaultSwarmStorageDirectory, formatNarratorFeedbackText, parseBoardPostText,
  SwarmBoardStore, type PersistedSwarmState,
} from './board.js'
import {
  assertValidChannelName, computeChannelSummaries, createMainChannel, defaultChannelsForRole,
  memberCanSeeChannel, normalizeWorkerChannelList, roleHasWildcardChannels,
} from './channels.js'
import {
  buildSwarmCoordinatorPromptOverlay, buildSwarmWorkerPromptOverlay,
  buildWorkerModelSwitchPrompt, buildWorkerStartupPrompt, buildWorkerWakePrompt,
} from './prompts.js'
import {
  canManageWorker, expandPlannedWorkers, isNarratorName, resolveTargetMembers,
  roleForMemberName, toMemberSnapshot,
} from './roster.js'
import {
  MAX_RETAINED_WORKER_TOOL_CONTENT_CHARS, normalizeWorkerHistory, sanitizeForkedMessages,
  type SwarmWorkerRunnerPort,
} from './runner.js'
import {
  COORDINATOR_NAME, isSwarmKillSignal, isSwarmParkSignal, MAIN_CHANNEL, SWARM_OPEN_BOARD_MARKDOWN,
  SwarmKillSignal, SwarmParkSignal, USER_BOARD_AUTHOR, WILDCARD_CHANNEL,
  type SwarmActivateResult, type SwarmAddInput, type SwarmAddResult,
  type SwarmApplyWinnerPatchOptions, type SwarmApplyWinnerPatchResult, type SwarmBoardMessage,
  type SwarmCandidateComparisonResult, type SwarmCandidateInput,
  type SwarmChannelActionInput, type SwarmChannelActionResult, type SwarmChannelRecord, type SwarmChannelSummary,
  type SwarmCompareCandidatesOptions, type SwarmCoordinatorWakeEvent, type SwarmEventListener,
  type SwarmExportedMemberPatch, type SwarmExportMemberPatchOptions, type SwarmForkMessagesPort,
  type SwarmInspectMessage, type SwarmKillInput, type SwarmKillResult,
  type SwarmLifecycleEvent, type SwarmLifecycleEventKind, type SwarmMemberActivitySnapshot,
  type SwarmMemberInspectResult, type SwarmMemberPatchInspection, type SwarmMemberRecord,
  type SwarmMemberSnapshot, type SwarmModelCatalogPort, type SwarmModelInfo,
  type SwarmOverviewSnapshot, type SwarmOverviewUpdateInput, type SwarmOverviewUpdateResult,
  type SwarmPostMessageInput, type SwarmPostMessageResult, type SwarmRankedCandidatePatch,
  type SwarmReadBoardInput, type SwarmReadBoardResult, type SwarmRosterStatusEntry,
  type SwarmStatusSnapshot, type SwarmSwitchModelInput, type SwarmSwitchModelResult,
  type SwarmTitleInput, type SwarmTitleResult, type SwarmUserPostInput,
  type SwarmWaitInput, type SwarmWaitResult, type SwarmWorkerErrorInfo,
  type SwarmWorkerToolActivity, type SwarmWorkerWakeReason,
  type SwarmWorkspaceAllocation, type SwarmWorkspacePort,
} from './types.js'
import {
  CoordinatorWaitHub, doesMessageReviveStoppedWorker, doesMessageWakeCoordinator,
  doesMessageWakeWorker, formatBoardWakeNotice, formatWorkerErrorWakeNotice, isQuotaOrCapacityError,
} from './wakeup.js'
import { applyWorkspacePatch, createDefaultSwarmWorkspacePort, inspectIsolatedWorkspacePatch } from './workspaces.js'

export interface SwarmManagerOptions {
  readonly sessionId: string; readonly workspaceDir?: string; readonly storageDir?: string; readonly workspaceRootDir?: string
  readonly coordinatorModel?: string; readonly coordinatorModelDisplayName?: string
  readonly modelCatalog?: SwarmModelCatalogPort; readonly workspacePort?: SwarmWorkspacePort
  readonly forkMessages?: SwarmForkMessagesPort; readonly workerRunner?: SwarmWorkerRunnerPort
  readonly onEvent?: SwarmEventListener; readonly onCoordinatorWake?: (event: SwarmCoordinatorWakeEvent) => void
  readonly onCoordinatorModelSwitch?: (model: SwarmModelInfo) => Promise<void> | void; readonly now?: () => Date
}

interface PendingWorkerJob { readonly reason: SwarmWorkerWakeReason; readonly prompt: string }
interface MutableWorkerActivity {
  phase: 'idle' | 'thinking' | 'responding' | 'tool'; summary: string | undefined
  activeTools: SwarmWorkerToolActivity[]; recentTools: SwarmWorkerToolActivity[]
  liveText: string; updatedAt: string | undefined; lastEmitMs: number
  lastEmittedPhase: 'idle' | 'thinking' | 'responding' | 'tool' | undefined; lastEmittedSignature: string
}

const MAX_RECENT_TOOLS = 20, MAX_LIVE_TEXT_PREVIEW_CHARS = 400
const ACTIVITY_PHASE_TRANSITION_THROTTLE_MS = 250, ACTIVITY_SAME_PHASE_THROTTLE_MS = 500
const MAX_EVICTED_INSPECT_CACHE = 4, MAX_WARM_IDLE_WORKER_HISTORIES = 8
const DEFAULT_INSPECT_LIMIT = 60, MAX_INSPECT_LIMIT = 200
const MAX_INSPECT_TOOL_TEXT_CHARS = 1200, MAX_INSPECT_MESSAGE_TEXT_CHARS = 4000
const MAX_TOOL_RESULT_PREVIEW_CHARS = 240, MAX_TOOL_ARGS_PREVIEW_CHARS = 240

const TOOL_LABELS: readonly (readonly [ReadonlySet<string>, string, string])[] = [
  [new Set(['read', 'readfile', 'read_file', 'view_file']), 'Reading', 'Reading file…'],
  [new Set(['write', 'writefile', 'write_file', 'edit', 'editfile', 'edit_file', 'applypatch', 'apply_patch']), 'Editing', 'Editing file…'],
  [new Set(['bash', 'bashtool', 'exec_command', 'run_command']), 'Running', 'Running bash…'],
  [new Set(['grep', 'greptool', 'glob', 'globtool', 'grep_search']), 'Searching', 'Searching workspace…'],
]
const STATIC_TOOL_LABELS: Readonly<Record<string, string>> = {
  read_board: 'Reading swarm board…', post_message: 'Posting to swarm board…',
  swarm_wait: 'Parking on board…', swarm_overview: 'Updating swarm overview…',
}

function markWorkerActive(member: SwarmMemberRecord): void {
  // A parked turn's failure no longer describes the worker once it resumes.
  delete member.error
  member.state = 'working'
}

export class SwarmManager {
  readonly sessionId: string
  readonly workspaceDir: string
  readonly storageDir: string

  private readonly boardStore: SwarmBoardStore
  private readonly workspacePort: SwarmWorkspacePort
  private readonly modelCatalog: SwarmModelCatalogPort | undefined
  private readonly forkMessagesPort: SwarmForkMessagesPort | undefined
  private workerRunner: SwarmWorkerRunnerPort | undefined
  private readonly nowClock: () => Date
  private readonly eventListeners = new Set<SwarmEventListener>()
  private readonly coordinatorWakeListeners = new Set<(event: SwarmCoordinatorWakeEvent) => void>()
  private readonly onCoordinatorModelSwitchHook: ((model: SwarmModelInfo) => Promise<void> | void) | undefined
  private readonly coordinatorWaitHub = new CoordinatorWaitHub()

  private swarmTitle = ''
  private coordinatorActivated = false
  private coordinatorModelId: string
  private coordinatorModelDisplay: string
  private coordinatorState: 'working' | 'waiting' = 'waiting'
  private coordinatorParkedSince: number | undefined
  private coordinatorMentionsOnly: boolean | undefined
  private coordinatorLastRead = 0
  private coordinatorLastPostSeq: number | undefined
  private coordinatorLastPostTime: string | undefined
  private headSeq = 0
  private overviewState: SwarmOverviewSnapshot | null = null
  private readonly channels = new Map<string, SwarmChannelRecord>()
  private readonly members = new Map<string, SwarmMemberRecord>()
  private readonly memberNames = new Set<string>()
  private readonly messages: SwarmBoardMessage[] = []
  private readonly messagesBySeq = new Map<number, SwarmBoardMessage>()
  private readonly memberHistories = new Map<string, ChatMessage[]>()
  private readonly evictedInspectCache = new Map<string, ChatMessage[]>()
  private readonly memberActivities = new Map<string, MutableWorkerActivity>()
  private readonly activeWorkerTurns = new Map<string, AbortController>()
  private readonly runningWorkerLoops = new Map<string, Promise<void>>()
  private readonly pendingWorkerJobs = new Map<string, PendingWorkerJob[]>()
  private readonly explicitParkInTurn = new Set<string>()
  private initialized = false
  private disposed = false

  constructor(options: SwarmManagerOptions) {
    if (!options.sessionId.trim()) throw new ValidationError('sessionId', 'must be a non-empty string')
    this.sessionId = options.sessionId.trim()
    this.workspaceDir = resolve(options.workspaceDir ?? process.cwd())
    this.storageDir = resolve(options.storageDir ?? defaultSwarmStorageDirectory(this.workspaceDir, this.sessionId))
    this.nowClock = options.now ?? (() => new Date())
    this.boardStore = new SwarmBoardStore(this.storageDir)
    this.workspacePort = options.workspacePort ?? createDefaultSwarmWorkspacePort(
      options.workspaceRootDir === undefined ? {} : { rootDir: options.workspaceRootDir },
    )
    this.modelCatalog = options.modelCatalog
    this.forkMessagesPort = options.forkMessages
    this.workerRunner = options.workerRunner
    this.onCoordinatorModelSwitchHook = options.onCoordinatorModelSwitch
    this.coordinatorModelId = options.coordinatorModel?.trim() || 'default'
    this.coordinatorModelDisplay = options.coordinatorModelDisplayName?.trim() || this.coordinatorModelId
    this.channels.set(MAIN_CHANNEL, createMainChannel(this.nowIso()))
    if (options.onEvent) this.eventListeners.add(options.onEvent)
    if (options.onCoordinatorWake) this.coordinatorWakeListeners.add(options.onCoordinatorWake)
  }

  static async open(options: SwarmManagerOptions): Promise<SwarmManager> {
    const manager = new SwarmManager(options)
    await manager.initialize()
    return manager
  }

  async initialize(): Promise<void> {
    if (this.initialized) return
    const loaded = await this.boardStore.load({
      sessionId: this.sessionId, workspaceDir: this.workspaceDir,
      coordinatorModel: this.coordinatorModelId, coordinatorModelDisplayName: this.coordinatorModelDisplay,
      nowIso: this.nowIso(), includeInactiveHistories: false,
    })
    if (loaded) {
      const s = loaded.state
      this.swarmTitle = s.title; this.coordinatorActivated = s.coordinator_activated
      this.coordinatorModelId = s.coordinator_model; this.coordinatorModelDisplay = s.coordinator_model_display_name
      this.coordinatorLastRead = s.coordinator_last_read_seq
      this.coordinatorLastPostSeq = s.coordinator_last_post_seq; this.coordinatorLastPostTime = s.coordinator_last_post_time
      this.headSeq = s.head; this.overviewState = s.overview
      this.channels.clear()
      for (const ch of s.channels) this.channels.set(ch.name, ch)
      if (!this.channels.has(MAIN_CHANNEL)) this.channels.set(MAIN_CHANNEL, createMainChannel(this.nowIso()))
      this.members.clear(); this.memberNames.clear()
      for (const m of s.members) { this.members.set(m.name, { ...m, channels: [...m.channels] }); this.memberNames.add(m.name) }
      this.messages.length = 0; this.messagesBySeq.clear()
      for (const msg of loaded.messages) { this.messages.push(msg); this.messagesBySeq.set(msg.seq, msg) }
      this.memberHistories.clear(); this.evictedInspectCache.clear()
      for (const [name, history] of loaded.histories.entries()) {
        if (!this.members.get(name)?.killed) this.memberHistories.set(name, history)
      }
    }
    this.initialized = true
  }

  setWorkerRunner(runner: SwarmWorkerRunnerPort | undefined): void { this.workerRunner = runner }
  setCoordinatorModel(modelId: string, displayName?: string): void {
    if (!modelId.trim()) return
    this.coordinatorModelId = modelId.trim()
    this.coordinatorModelDisplay = displayName?.trim() || this.coordinatorModelId
  }

  setCoordinatorState(state: 'working' | 'waiting', park?: { readonly parked_since?: number; readonly mentions_only?: boolean }): void {
    const nextParked = state === 'waiting' ? park?.parked_since : undefined
    const nextMentions = state === 'waiting' ? park?.mentions_only : undefined
    const changed = this.coordinatorState !== state || this.coordinatorParkedSince !== nextParked || this.coordinatorMentionsOnly !== nextMentions
    this.coordinatorState = state; this.coordinatorParkedSince = nextParked; this.coordinatorMentionsOnly = nextMentions
    if (changed && this.isActive()) this.emitLifecycleEvent('member_updated', { member: this.buildCoordinatorSnapshot() })
  }

  coordinatorModel(): string { return this.coordinatorModelId }
  coordinatorLastReadSeq(): number { return this.coordinatorLastRead }
  head(): number { return this.headSeq }
  isActive(): boolean { return this.members.size > 0 }
  hasLivingWorkers(): boolean { for (const m of this.members.values()) if (!m.killed) return true; return false }
  inMemoryHistoryCount(): number { return this.memberHistories.size }
  isCoordinatorActivated(): boolean { return this.coordinatorActivated }
  getMember(name: string): SwarmMemberSnapshot | undefined { const r = this.members.get(name); return r ? this.buildMemberSnapshot(r) : undefined }
  getMemberHistory(name: string): ChatMessage[] { const h = this.resolveMemberHistorySync(name); return h ? structuredClone(h) : [] }

  recordWorkerStreamEvent(memberName: string, event: StreamEvent): void {
    const record = this.members.get(memberName)
    if (!record || record.killed) return
    const act = this.getOrCreateWorkerActivity(memberName)
    const now = this.nowClock(), nowMs = now.getTime(), nowIso = now.toISOString()
    let emitMode: 'none' | 'throttled' | 'immediate' = 'none'

    switch (event.type) {
      case 'provider_wait':
      case 'compaction':
      case 'thinking': {
        const active = event.type === 'thinking' || event.active
        if (active && act.activeTools.length === 0) {
          act.phase = 'thinking'; act.summary = event.type === 'compaction' ? 'Compacting context…' : 'Thinking…'
          act.updatedAt = nowIso; emitMode = 'throttled'
        }
        break
      }
      case 'text':
        if (event.text) {
          const combined = act.liveText + event.text
          act.liveText = combined.length > MAX_LIVE_TEXT_PREVIEW_CHARS ? combined.slice(-MAX_LIVE_TEXT_PREVIEW_CHARS) : combined
        }
        if (act.activeTools.length === 0) { act.phase = 'responding'; act.summary = 'Responding…'; act.updatedAt = nowIso; emitMode = 'throttled' }
        break
      case 'tool_start': {
        const info = summarizeToolCall(event.call.function.name, event.call.function.arguments)
        const entry: SwarmWorkerToolActivity = {
          id: event.call.id, name: event.call.function.name,
          ...(info.summary === undefined ? {} : { summary: info.summary }), status: 'running', started_at: nowIso,
        }
        const idx = act.activeTools.findIndex(t => t.id === event.call.id)
        if (idx >= 0) act.activeTools[idx] = entry; else act.activeTools.push(entry)
        act.phase = 'tool'; act.summary = info.label; act.updatedAt = nowIso; emitMode = 'immediate'
        break
      }
      case 'tool_end': {
        const idx = act.activeTools.findIndex(t => t.id === event.result.toolCallId)
        const prev = idx >= 0 ? act.activeTools.splice(idx, 1)[0] : undefined
        const preview = collapseWhitespace(event.result.result, MAX_TOOL_RESULT_PREVIEW_CHARS) || undefined
        act.recentTools.push({
          id: event.result.toolCallId, name: event.result.name,
          ...(prev?.summary === undefined ? {} : { summary: prev.summary }),
          status: isToolResultError(event.result) ? 'error' : 'done',
          started_at: prev?.started_at ?? nowIso, finished_at: nowIso,
          ...(preview === undefined ? {} : { result_preview: preview }),
        })
        if (act.recentTools.length > MAX_RECENT_TOOLS) act.recentTools.splice(0, act.recentTools.length - MAX_RECENT_TOOLS)
        const latest = act.activeTools.at(-1)
        act.phase = latest ? 'tool' : 'thinking'
        act.summary = latest ? formatRunningToolLabel(latest.name, latest.summary) : 'Thinking…'
        act.updatedAt = nowIso; emitMode = 'immediate'
        break
      }
      case 'provider_retry':
        act.phase = 'thinking'; act.summary = event.final ? 'Provider failed' : `Retrying provider (${event.attempt})…`
        act.updatedAt = nowIso; emitMode = 'immediate'
        break
      case 'turn_done':
        act.phase = 'idle'; act.summary = undefined; act.activeTools = []; act.liveText = ''; act.updatedAt = nowIso; emitMode = 'immediate'
        break
      default: break
    }
    if (emitMode === 'none') return
    const sig = computeActivitySignature(act)
    if (sig === act.lastEmittedSignature) return
    if (emitMode === 'throttled' && act.lastEmitMs > 0) {
      const win = act.phase === act.lastEmittedPhase ? ACTIVITY_SAME_PHASE_THROTTLE_MS : ACTIVITY_PHASE_TRANSITION_THROTTLE_MS
      if (nowMs - act.lastEmitMs < win) return
    }
    act.lastEmitMs = nowMs; act.lastEmittedPhase = act.phase; act.lastEmittedSignature = sig
    this.emitLifecycleEvent('member_activity', { member: this.buildMemberSnapshot(record), activity: this.snapshotMemberActivity(memberName) })
  }

  inspectMember(name: string, options?: { readonly limit?: number }): SwarmMemberInspectResult {
    const cleanName = name.trim()
    if (!cleanName) throw new ValidationError('name', 'member name must not be empty')
    const reqLimit = options?.limit
    const limit = typeof reqLimit === 'number' && Number.isFinite(reqLimit) ? Math.min(MAX_INSPECT_LIMIT, Math.max(1, Math.trunc(reqLimit))) : DEFAULT_INSPECT_LIMIT
    if (cleanName === COORDINATOR_NAME) {
      return {
        session_id: this.sessionId, member: this.buildCoordinatorSnapshot(), conversation_id: this.memberConversationId(COORDINATOR_NAME),
        activity: { phase: this.coordinatorState === 'working' ? 'responding' : 'idle', ...(this.coordinatorState === 'working' ? { summary: 'Coordinating…' } : {}), active_tools: [], recent_tools: [] },
        messages: [], total_messages: 0,
      }
    }
    const record = this.members.get(cleanName)
    if (!record) throw new ValidationError('name', `unknown swarm member "${cleanName}"`, cleanName)
    const visible = (this.resolveMemberHistorySync(record.name) ?? []).filter(m => m.role !== 'system')
    const start = Math.max(0, visible.length - limit)
    return {
      session_id: this.sessionId, member: this.buildMemberSnapshot(record), conversation_id: this.memberConversationId(record.name),
      activity: this.snapshotMemberActivity(record.name),
      messages: visible.slice(start).map((m, i) => toInspectMessage(m, start + i)),
      total_messages: visible.length,
    }
  }

  buildWorkerPromptOverlay(name: string): string {
    const record = this.members.get(name)
    if (!record) throw new ValidationError('name', `unknown swarm member "${name}"`, name)
    return buildSwarmWorkerPromptOverlay(this.buildMemberSnapshot(record))
  }

  buildCoordinatorPromptOverlay(): string {
    return buildSwarmCoordinatorPromptOverlay({
      sessionId: this.sessionId, ...(this.swarmTitle ? { title: this.swarmTitle } : {}),
      active: this.isActive(), head: this.headSeq, lastReadSeq: this.coordinatorLastRead,
    })
  }

  status(): SwarmStatusSnapshot {
    const members: SwarmMemberSnapshot[] = [this.buildCoordinatorSnapshot()]
    for (const r of this.members.values()) members.push(this.buildMemberSnapshot(r))
    return {
      active: this.isActive(), session_id: this.sessionId, title: this.swarmTitle, board: 'local',
      open_board: SWARM_OPEN_BOARD_MARKDOWN, head: this.headSeq, tail_from_seq: 1,
      overview: this.overviewState ? { ...this.overviewState } : null,
      channels: computeChannelSummaries(this.channels.values(), this.members.values()),
      members,
    }
  }

  onEvent(listener: SwarmEventListener): () => void { this.eventListeners.add(listener); return () => { this.eventListeners.delete(listener) } }
  onCoordinatorWake(listener: (event: SwarmCoordinatorWakeEvent) => void): () => void { this.coordinatorWakeListeners.add(listener); return () => { this.coordinatorWakeListeners.delete(listener) } }

  async activate(enabled = true): Promise<SwarmActivateResult> {
    this.coordinatorActivated = enabled
    await this.boardStore.saveState(this.snapshotStateForPersistence())
    const overlay = this.buildCoordinatorPromptOverlay()
    this.emitLifecycleEvent('activated')
    return { ok: true, active: enabled, prompt_overlay: overlay }
  }

  async setTitle(input: SwarmTitleInput): Promise<SwarmTitleResult> {
    const caller = this.normalizeCaller(input.caller)
    if (caller !== COORDINATOR_NAME) throw new ValidationError('action', 'only coordinator may set the swarm title', caller)
    const trimmed = input.title.trim()
    if (!trimmed) throw new ValidationError('title', 'must be a non-empty string')
    if (trimmed.length > 120) throw new ValidationError('title', 'must be at most 120 characters', trimmed)
    this.swarmTitle = trimmed
    await this.boardStore.saveState(this.snapshotStateForPersistence())
    this.emitLifecycleEvent('titled')
    return { status: 'titled', title: this.swarmTitle, open_board: SWARM_OPEN_BOARD_MARKDOWN }
  }

  async listModels(options: { readonly all?: boolean } = {}): Promise<{ readonly models: SwarmModelInfo[]; readonly default_model: string }> {
    const all = options.all ?? false
    if (!this.modelCatalog) {
      return { models: [{ id: this.coordinatorModelId, display_name: this.coordinatorModelDisplay, suggested: true }], default_model: this.coordinatorModelId }
    }
    const raw = await this.modelCatalog.listModels({ all })
    const filtered = !all && raw.some(i => i.suggested !== undefined) ? raw.filter(i => i.suggested !== false) : raw
    return { models: filtered.map(i => ({ ...i })), default_model: this.coordinatorModelId }
  }

  async add(input: SwarmAddInput): Promise<SwarmAddResult> {
    const caller = this.normalizeCaller(input.caller)
    const callerMember = this.assertLivingCallerOrCoordinator(caller)

    const existingGroups = new Set<string>(), killedNames = new Set<string>()
    for (const m of this.members.values()) {
      if (m.group) existingGroups.add(m.group)
      if (m.killed) killedNames.add(m.name)
    }
    const planned = expandPlannedWorkers({
      baseName: input.name, brief: input.brief,
      ...(input.n === undefined ? {} : { n: input.n }), ...(input.tasks === undefined ? {} : { tasks: input.tasks }),
      existingNames: this.memberNames, existingGroups, killedNames,
    })

    const defaultModelId = callerMember ? callerMember.model : this.coordinatorModelId
    const defaultModelDisplay = callerMember ? callerMember.model_display_name : this.coordinatorModelDisplay
    const resolvedModel = await this.resolveModelSelection(input.model ?? defaultModelId, input.model !== undefined, defaultModelDisplay)

    let forkedTemplate: ChatMessage[] | undefined
    if (input.fork !== undefined) {
      const forkName = input.fork.trim()
      if (!forkName) throw new ValidationError('fork', 'must name "coordinator" or an existing swarm member')
      if (forkName !== COORDINATOR_NAME && !this.members.has(forkName)) throw new ValidationError('fork', `unknown fork source "${forkName}"`, forkName)
      const fromPort = await this.forkMessagesPort?.(forkName)
      const rawHistory = fromPort !== undefined ? fromPort
        : forkName === COORDINATOR_NAME ? []
        : this.memberHistories.get(forkName) ?? this.evictedInspectCache.get(forkName) ?? (await this.boardStore.loadMemberHistory(forkName)) ?? []
      forkedTemplate = sanitizeForkedMessages(rawHistory)
    }

    const explicitChannels = input.channels?.length ? input.channels.map(ch => assertValidChannelName(ch, 'channels')) : undefined
    if (explicitChannels) {
      for (const chName of explicitChannels) this.requireOpenChannel(chName, 'channels', `channel "#${chName}" does not exist; create it first`)
    }
    const inheritedChannels = callerMember ? callerMember.channels.filter(ch => ch !== WILDCARD_CHANNEL && !this.channels.get(ch)?.archived) : [MAIN_CHANNEL]
    const requestedChannels = explicitChannels ?? (inheritedChannels.length ? inheritedChannels : [MAIN_CHANNEL])
    const briefChannel = requestedChannels[0] ?? MAIN_CHANNEL
    const briefChRec = this.channels.get(briefChannel)
    if (!briefChRec || briefChRec.archived) throw new ValidationError('channels', `cannot post startup brief to unavailable channel "#${briefChannel}"`, briefChannel)

    const workspaceMode = input.workspace ?? 'inherit'
    const baseWorkspaceDir = callerMember ? callerMember.workspace_path : this.workspaceDir
    const allocations: SwarmWorkspaceAllocation[] = []
    try {
      for (const slice of planned) {
        allocations.push(await this.workspacePort.createWorkspace({ mode: workspaceMode, baseDir: baseWorkspaceDir, memberName: slice.name, sessionId: this.sessionId }))
      }
    } catch (error) {
      await Promise.all(allocations.map((alloc, i) => this.workspacePort.cleanupWorkspace({
        mode: alloc.mode, baseDir: baseWorkspaceDir, workspacePath: alloc.path,
        memberName: planned[i]?.name ?? 'unknown', sessionId: this.sessionId,
        ...(alloc.handle_id === undefined ? {} : { handleId: alloc.handle_id }),
      }).catch(() => undefined)))
      throw error
    }

    const createdRecords: SwarmMemberRecord[] = [], briefMessages: SwarmBoardMessage[] = [], time = this.nowIso()
    for (const [index, slice] of planned.entries()) {
      const alloc = allocations[index]!, role = roleForMemberName(slice.name)
      const record: SwarmMemberRecord = {
        name: slice.name, ...(slice.group === undefined ? {} : { group: slice.group }), role, added_by: caller,
        model: resolvedModel.id, model_display_name: resolvedModel.display_name,
        workspace: workspaceMode, workspace_path: alloc.path,
        ...(alloc.handle_id === undefined ? {} : { workspace_handle_id: alloc.handle_id }),
        ...(alloc.base_head === undefined ? {} : { workspace_base_head: alloc.base_head }),
        channels: roleHasWildcardChannels(role) ? defaultChannelsForRole(role) : normalizeWorkerChannelList(role, requestedChannels),
        state: this.workerRunner ? 'working' : 'waiting', killed: false, last_read_seq: this.headSeq,
      }
      this.members.set(record.name, record); this.memberNames.add(record.name); createdRecords.push(record)
      this.memberHistories.set(record.name, forkedTemplate ? structuredClone(forkedTemplate) : [])

      const briefMsg: SwarmBoardMessage = {
        seq: ++this.headSeq, agent: caller, channel: briefChannel, text: `@${slice.name} ${slice.effectiveBrief}`,
        mentions: [slice.name], channel_mentions: [], broadcast: false, time, kind: 'brief',
      }
      this.recordBoardMessage(briefMsg); briefMessages.push(briefMsg)
    }

    if (callerMember) { callerMember.last_post_seq = this.headSeq; callerMember.last_post_time = time }
    else if (caller === COORDINATOR_NAME) {
      this.coordinatorLastRead = Math.max(this.coordinatorLastRead, this.headSeq)
      this.coordinatorLastPostSeq = this.headSeq; this.coordinatorLastPostTime = time
    }

    for (const r of createdRecords) { r.last_read_seq = this.headSeq; r.parked_since = this.headSeq; r.mentions_only = r.role !== 'narrator' }
    const persisted = this.snapshotStateForPersistence()
    for (const r of createdRecords) await this.boardStore.saveMemberHistory(r.name, this.memberHistories.get(r.name) ?? [])
    await this.boardStore.appendMessagesAndSaveState(briefMessages, persisted)

    const skipNew = new Set(createdRecords.map(r => r.name))
    for (const r of createdRecords) this.emitLifecycleEvent('member_added', { member: this.buildMemberSnapshot(r) })
    for (const msg of briefMessages) { this.emitLifecycleEvent('message_posted', { message: msg }); this.routeWakeupsForMessage(msg, skipNew) }
    for (const [i, r] of createdRecords.entries()) {
      this.scheduleWorkerJob(r, { reason: 'startup', prompt: buildWorkerStartupPrompt({ memberName: r.name, briefSeq: briefMessages[i]!.seq, channel: briefMessages[i]!.channel, effectiveBrief: planned[i]!.effectiveBrief }) })
    }

    return {
      status: 'added', added: createdRecords.map(r => this.buildMemberSnapshot(r)),
      brief_seqs: briefMessages.map(m => m.seq), channel: briefChannel, head: this.headSeq,
      open_board: SWARM_OPEN_BOARD_MARKDOWN, note: `Include open_board on its own line when reporting to the user: ${SWARM_OPEN_BOARD_MARKDOWN}`,
    }
  }

  async switchModel(input: SwarmSwitchModelInput): Promise<SwarmSwitchModelResult> {
    const caller = this.normalizeCaller(input.caller)
    const callerMember = this.assertLivingCallerOrCoordinator(caller)
    const targetName = input.name?.trim() || caller
    const trimmedReason = input.reason?.trim()

    if (targetName === COORDINATOR_NAME) {
      if (caller !== COORDINATOR_NAME) throw new ValidationError('name', 'workers may not switch the coordinator model', targetName)
      if (!input.model?.trim()) throw new ValidationError('model', 'specify a target model from swarm{action:"models"} when switching yourself')
      const resolved = await this.resolveModelSelection(input.model, true)
      const previousModel = this.coordinatorModelId
      this.coordinatorModelId = resolved.id; this.coordinatorModelDisplay = resolved.display_name
      await this.onCoordinatorModelSwitchHook?.(resolved)
      await this.boardStore.saveState(this.snapshotStateForPersistence())
      this.emitLifecycleEvent('member_updated', { member: this.buildCoordinatorSnapshot() })
      return { status: 'switched', name: COORDINATOR_NAME, previous_model: previousModel, model: resolved.id, model_display_name: resolved.display_name, resumed: false, ...(trimmedReason ? { reason: trimmedReason } : {}) }
    }

    const target = this.members.get(targetName)
    if (!target) throw new ValidationError('name', `unknown swarm member "${targetName}"`, targetName)
    if (target.killed) throw new ValidationError('name', `worker "${target.name}" was killed and cannot be switched`, targetName)
    if (targetName !== caller && !canManageWorker(caller, target)) {
      throw new ValidationError('name', `worker "${caller}" may only switch its own model or helpers it added ("${target.name}" was added by "${target.added_by ?? COORDINATOR_NAME}")`, targetName)
    }
    if (targetName !== caller && target.state === 'working') {
      throw new ValidationError('name', `worker "${target.name}" is currently working; wait until it is waiting or stopped before switching its model`, targetName)
    }

    let requestedModel = input.model?.trim(), explicitModel = Boolean(requestedModel)
    if (!explicitModel) {
      if (targetName === caller) throw new ValidationError('model', 'specify a target model from swarm{action:"models"} when switching yourself')
      requestedModel = callerMember ? callerMember.model : this.coordinatorModelId
    }
    const fallbackDisplay = callerMember ? callerMember.model_display_name : this.coordinatorModelDisplay
    const resolved = await this.resolveModelSelection(requestedModel!, explicitModel, fallbackDisplay)
    const previousModel = target.model
    target.model = resolved.id; target.model_display_name = resolved.display_name; delete target.error

    const shouldResume = targetName !== caller
    if (shouldResume && this.workerRunner) target.state = 'working'
    await this.boardStore.saveState(this.snapshotStateForPersistence())
    this.emitLifecycleEvent('member_updated', { member: this.buildMemberSnapshot(target) })
    if (shouldResume) {
      this.scheduleWorkerJob(target, {
        reason: 'model_switch',
        prompt: buildWorkerModelSwitchPrompt({ previousModel, nextModel: resolved.display_name, lastReadSeq: target.last_read_seq, ...(trimmedReason ? { reason: trimmedReason } : {}) }),
      })
    }
    return {
      status: 'switched', name: target.name, previous_model: previousModel, model: resolved.id,
      model_display_name: resolved.display_name, resumed: shouldResume && Boolean(this.workerRunner),
      ...(trimmedReason ? { reason: trimmedReason } : {}),
    }
  }

  async killFromHost(nameOrAll: string): Promise<SwarmKillResult> {
    const clean = nameOrAll.trim()
    return this.kill({ caller: COORDINATOR_NAME, name: clean, allowAll: clean === 'all' })
  }

  async kill(input: SwarmKillInput): Promise<SwarmKillResult> {
    const caller = this.normalizeCaller(input.caller)
    this.assertLivingCallerOrCoordinator(caller)
    const targetKey = input.name.trim()
    if (!targetKey) throw new ValidationError('name', 'must specify a worker or group name to kill')
    if (targetKey === COORDINATOR_NAME || targetKey.startsWith(`${COORDINATOR_NAME}-`)) throw new ValidationError('name', 'cannot kill coordinator', targetKey)

    let targets: SwarmMemberRecord[]
    if (targetKey === 'all') {
      if (!input.allowAll) throw new ValidationError('name', '"all" is reserved; specify the worker or group name to kill', targetKey)
      targets = [...this.members.values()].filter(m => !m.killed)
    } else {
      targets = resolveTargetMembers(this.members, targetKey)
      if (!targets.length) {
        if (resolveTargetMembers(this.members, targetKey, { includeKilled: true }).length) return { status: 'killed', killed: [] }
        throw new ValidationError('name', `unknown swarm member or group "${targetKey}"`, targetKey)
      }
      for (const m of targets) {
        if (!canManageWorker(caller, m)) {
          throw new ValidationError('name', `worker "${caller}" may only kill helpers it added ("${m.name}" was added by "${m.added_by ?? COORDINATOR_NAME}")`, m.name)
        }
      }
    }

    const killedNames: string[] = []
    for (const m of targets) {
      if (m.killed) continue
      m.killed = true; m.state = 'killed'; delete m.parked_since; delete m.mentions_only
      this.pendingWorkerJobs.delete(m.name)
      this.resetWorkerActivityToIdle(m.name, false)
      const ctrl = this.activeWorkerTurns.get(m.name)
      if (ctrl && !ctrl.signal.aborted) ctrl.abort(new SwarmKillSignal(m.name))
      const loop = this.runningWorkerLoops.get(m.name)
      if (loop && caller !== m.name) await loop.catch(() => undefined)
      const remaining = this.memberHistories.get(m.name)
      if (remaining !== undefined) { await this.boardStore.saveMemberHistory(m.name, remaining); this.memberHistories.delete(m.name) }
      this.evictedInspectCache.delete(m.name); this.memberActivities.delete(m.name)
      await this.workspacePort.cleanupWorkspace({
        mode: m.workspace, baseDir: this.resolveMemberBaseDir(m), workspacePath: m.workspace_path,
        memberName: m.name, sessionId: this.sessionId,
        ...(m.workspace_handle_id === undefined ? {} : { handleId: m.workspace_handle_id }),
      })
      killedNames.push(m.name)
    }
    if (killedNames.length) {
      await this.boardStore.saveState(this.snapshotStateForPersistence())
      for (const name of killedNames) { const r = this.members.get(name); this.emitLifecycleEvent('member_killed', r ? { member: this.buildMemberSnapshot(r) } : {}) }
      triggerSoftGc()
    }
    return { status: 'killed', killed: killedNames }
  }

  async channelAction(input: SwarmChannelActionInput): Promise<SwarmChannelActionResult> {
    const caller = this.normalizeCaller(input.caller)
    const callerMember = this.assertLivingCallerOrCoordinator(caller)
    if (input.op === 'list') return { channels: computeChannelSummaries(this.channels.values(), this.members.values()) }
    if (!input.channel) throw new ValidationError('channel', `channel name is required for ${input.op === 'create' ? 'channel create' : input.op}`)
    const chName = assertValidChannelName(input.channel, 'channel')

    switch (input.op) {
      case 'create': {
        if (this.channels.has(chName)) throw new ValidationError('channel', `channel "#${chName}" already exists`, chName)
        this.channels.set(chName, { name: chName, topic: input.topic?.trim() ?? '', created_by: caller, created_at: this.nowIso(), archived: false })
        if (callerMember && !roleHasWildcardChannels(callerMember.role) && !callerMember.channels.includes(chName)) callerMember.channels.push(chName)
        return { status: 'created', channel: await this.saveAndEmitChannel(chName) }
      }
      case 'subscribe': {
        this.requireOpenChannel(chName, 'channel')
        const targetName = input.name?.trim() || caller
        if (targetName === COORDINATOR_NAME) return { status: 'subscribed', channel: chName, members: [COORDINATOR_NAME] }
        const targets = this.resolveChannelTargets(caller, targetName, 'subscribe', true)
        for (const t of targets) if (!roleHasWildcardChannels(t.role) && !t.channels.includes(chName)) t.channels.push(chName)
        await this.saveAndEmitChannel(chName)
        return { status: 'subscribed', channel: chName, members: targets.map(t => t.name) }
      }
      case 'unsubscribe': {
        if (chName === MAIN_CHANNEL) throw new ValidationError('channel', 'cannot unsubscribe from #main', chName)
        if (!this.channels.has(chName)) throw new ValidationError('channel', `channel "#${chName}" does not exist`, chName)
        const targetName = input.name?.trim() || caller
        if (targetName === COORDINATOR_NAME) throw new ValidationError('name', 'coordinator observes all channels and cannot unsubscribe', targetName)
        const targets = this.resolveChannelTargets(caller, targetName, 'unsubscribe', false)
        for (const t of targets) {
          if (!roleHasWildcardChannels(t.role)) { const idx = t.channels.indexOf(chName); if (idx >= 0) t.channels.splice(idx, 1) }
        }
        await this.saveAndEmitChannel(chName)
        return { status: 'unsubscribed', channel: chName, members: targets.map(t => t.name) }
      }
      case 'archive': {
        if (chName === MAIN_CHANNEL) throw new ValidationError('channel', 'cannot archive #main', chName)
        const existing = this.channels.get(chName)
        if (!existing) throw new ValidationError('channel', `channel "#${chName}" does not exist`, chName)
        if (caller !== COORDINATOR_NAME && existing.created_by !== caller) {
          throw new ValidationError('channel', `only coordinator or channel creator "${existing.created_by}" may archive "#${chName}"`, chName)
        }
        this.channels.set(chName, { ...existing, archived: true })
        return { status: 'archived', channel: await this.saveAndEmitChannel(chName) }
      }
    }
  }

  async postFromUser(input: SwarmUserPostInput): Promise<SwarmPostMessageResult> {
    if (input.as_feedback) {
      const known = new Set<string>(this.memberNames)
      for (const m of this.members.values()) if (m.group) known.add(m.group)
      return this.postMessage({
        caller: USER_BOARD_AUTHOR, text: formatNarratorFeedbackText(input.text, known),
        ...(input.channel === undefined ? {} : { channel: input.channel }), kind: 'feedback',
      })
    }
    return this.postMessage({ caller: USER_BOARD_AUTHOR, text: input.text, ...(input.channel === undefined ? {} : { channel: input.channel }), kind: 'message' })
  }

  async postMessage(input: SwarmPostMessageInput): Promise<SwarmPostMessageResult> {
    const caller = input.caller?.trim() || COORDINATOR_NAME
    const callerMember = caller !== COORDINATOR_NAME && caller !== USER_BOARD_AUTHOR ? this.assertLivingCallerOrCoordinator(caller) : undefined
    const trimmedText = input.text.trim()
    if (!trimmedText) throw new ValidationError('text', 'message text must not be empty')
    const chName = input.channel ? assertValidChannelName(input.channel, 'channel') : MAIN_CHANNEL
    const chRec = this.channels.get(chName)
    if (!chRec) throw new ValidationError('channel', `channel "#${chName}" does not exist`, chName)
    if (chRec.archived) throw new ValidationError('channel', `channel "#${chName}" is archived and rejects new posts`, chName)
    if (callerMember && !memberCanSeeChannel(callerMember.role, callerMember.channels, chName)) {
      throw new ValidationError('channel', `worker "${callerMember.name}" is not subscribed to "#${chName}"`, chName)
    }

    const parsed = parseBoardPostText(trimmedText)
    for (const refCh of parsed.channel_mentions) {
      const target = this.channels.get(refCh)
      if (!target) throw new ValidationError('text', `referenced channel "@#${refCh}" does not exist`, refCh)
      if (target.archived) throw new ValidationError('text', `referenced channel "@#${refCh}" is archived`, refCh)
    }

    const time = this.nowIso()
    const message: SwarmBoardMessage = {
      seq: ++this.headSeq, agent: caller, channel: chName, text: trimmedText,
      mentions: parsed.mentions, channel_mentions: parsed.channel_mentions, broadcast: parsed.broadcast, time,
      ...(input.kind === undefined ? {} : { kind: input.kind }),
    }
    this.recordBoardMessage(message)

    if (callerMember) { callerMember.last_post_seq = message.seq; callerMember.last_post_time = time }
    else if (caller === COORDINATOR_NAME) {
      this.coordinatorLastPostSeq = message.seq; this.coordinatorLastPostTime = time
      if (this.coordinatorLastRead === message.seq - 1) this.coordinatorLastRead = message.seq
    }

    await this.boardStore.appendMessageAndSaveState(message, this.snapshotStateForPersistence())
    this.emitLifecycleEvent('message_posted', { message })
    const woken = this.routeWakeupsForMessage(message)
    return {
      status: 'posted', seq: message.seq, channel: chName, mentions: [...message.mentions],
      channel_mentions: [...message.channel_mentions], broadcast: message.broadcast, woken, message,
    }
  }

  async readBoard(input: SwarmReadBoardInput = {}): Promise<SwarmReadBoardResult> {
    const caller = input.caller?.trim() || COORDINATOR_NAME
    const callerMember = caller === COORDINATOR_NAME || caller === USER_BOARD_AUTHOR ? undefined : this.members.get(caller)
    if (caller !== COORDINATOR_NAME && caller !== USER_BOARD_AUTHOR && !callerMember) {
      throw new ValidationError('caller', `unknown swarm member "${caller}"`, caller)
    }
    const canSee = (ch: string): boolean => !callerMember || memberCanSeeChannel(callerMember.role, callerMember.channels, ch)

    if (input.status) {
      const withPreview = (snap: SwarmMemberSnapshot, lastSeq: number | undefined): SwarmRosterStatusEntry => {
        const msg = lastSeq !== undefined ? this.messagesBySeq.get(lastSeq) : undefined
        return { ...snap, ...(msg && canSee(msg.channel) ? { last_post_preview: msg.text.slice(0, 160) } : {}) }
      }
      return {
        head: this.headSeq, active: this.isActive(), title: this.swarmTitle,
        members: [
          withPreview(this.buildCoordinatorSnapshot(), this.coordinatorLastPostSeq),
          ...[...this.members.values()].map(r => withPreview(this.buildMemberSnapshot(r), r.last_post_seq)),
        ],
      }
    }

    let channelFilter: string | undefined
    if (input.channel !== undefined && input.channel !== WILDCARD_CHANNEL) {
      channelFilter = assertValidChannelName(input.channel, 'channel')
      if (!this.channels.has(channelFilter)) throw new ValidationError('channel', `channel "#${channelFilter}" does not exist`, channelFilter)
      if (!canSee(channelFilter)) throw new ValidationError('channel', `worker "${callerMember!.name}" is not subscribed to "#${channelFilter}"`, channelFilter)
    }
    const matchesView = (msg: SwarmBoardMessage): boolean => canSee(msg.channel) && (channelFilter === undefined || msg.channel === channelFilter)

    if (input.seqs !== undefined) {
      const requested = new Set(input.seqs), selected: SwarmBoardMessage[] = []
      for (const msg of this.messages) if (requested.has(msg.seq) && matchesView(msg)) selected.push(cloneBoardMessage(msg))
      return { head: this.headSeq, messages: selected }
    }

    const limit = input.limit ?? 20
    if (!Number.isInteger(limit) || limit < 1 || limit > 500) throw new ValidationError('limit', 'must be an integer between 1 and 500', limit)

    const selected: SwarmBoardMessage[] = []
    if (input.since !== undefined) {
      if (!Number.isInteger(input.since) || input.since < 0) throw new ValidationError('since', 'must be a non-negative integer', input.since)
      for (let i = this.firstIndexAfterSeq(input.since); i < this.messages.length && selected.length < limit; i += 1) {
        const msg = this.messages[i]!
        if (matchesView(msg)) selected.push(cloneBoardMessage(msg))
      }
    } else {
      for (let i = this.messages.length - 1; i >= 0 && selected.length < limit; i -= 1) {
        const msg = this.messages[i]!
        if (matchesView(msg)) selected.push(cloneBoardMessage(msg))
      }
      selected.reverse()
    }

    const highestReturned = selected.at(-1)?.seq
    if (highestReturned !== undefined) await this.advanceCallerReadSeq(caller, callerMember, highestReturned)
    else if (input.since !== undefined && channelFilter === undefined) {
      const cur = callerMember ? callerMember.last_read_seq : this.coordinatorLastRead
      if (input.since <= cur && this.headSeq > cur) await this.advanceCallerReadSeq(caller, callerMember, this.headSeq)
    }
    return { head: this.headSeq, messages: selected }
  }

  async waitForBoard(input: SwarmWaitInput): Promise<SwarmWaitResult> {
    const caller = this.normalizeCaller(input.caller), since = input.since
    if (!Number.isInteger(since) || since < 0) throw new ValidationError('since', 'must be a non-negative integer', since)
    const mentionsOnly = input.mentions_only ?? true

    if (caller === COORDINATOR_NAME) {
      const immediate = this.findMessageAfter(since, msg => doesMessageWakeCoordinator(msg, since, mentionsOnly))
      if (immediate) return { status: 'woken', head: this.headSeq, last_read_seq: this.coordinatorLastRead, wake_seq: immediate.seq, message: formatBoardWakeNotice(this.headSeq, this.coordinatorLastRead) }
      this.setCoordinatorState('waiting', { parked_since: since, mentions_only: mentionsOnly })
      try {
        const waited = await this.coordinatorWaitHub.waitForMessage({
          since, mentionsOnly,
          ...(input.signal === undefined ? {} : { signal: input.signal }),
          ...(input.wakeSignal === undefined ? {} : { wakeSignal: input.wakeSignal }),
        })
        if (waited.kind === 'worker_error') {
          return { status: 'worker_error', head: this.headSeq, last_read_seq: this.coordinatorLastRead, worker_error: waited.worker_error, message: formatWorkerErrorWakeNotice(waited.worker_error) }
        }
        if (waited.kind === 'steered') {
          return { status: 'interrupted_by_steer', head: this.headSeq, last_read_seq: this.coordinatorLastRead, message: formatBoardWakeNotice(this.headSeq, this.coordinatorLastRead) }
        }
        return { status: 'woken', head: this.headSeq, last_read_seq: this.coordinatorLastRead, wake_seq: waited.message.seq, message: formatBoardWakeNotice(this.headSeq, this.coordinatorLastRead) }
      } finally { this.setCoordinatorState('working') }
    }

    const member = this.assertLivingCallerOrCoordinator(caller)
    if (!member) throw new ValidationError('caller', `unknown worker "${caller}"`, caller)
    const immediate = this.findMessageAfter(since, msg => doesMessageWakeWorker(member, msg, since, mentionsOnly, this.memberNames))
    if (immediate) return { status: 'woken', head: this.headSeq, last_read_seq: member.last_read_seq, wake_seq: immediate.seq, message: formatBoardWakeNotice(this.headSeq, member.last_read_seq) }

    member.parked_since = since; member.mentions_only = mentionsOnly; this.explicitParkInTurn.add(member.name)
    const parkSignal = new SwarmParkSignal(member.name, since, mentionsOnly)
    const activeTurn = this.activeWorkerTurns.get(member.name)
    if (activeTurn) { if (!activeTurn.signal.aborted) activeTurn.abort(parkSignal) }
    else {
      member.state = 'waiting'
      await this.boardStore.saveState(this.snapshotStateForPersistence())
      this.emitLifecycleEvent('member_updated', { member: this.buildMemberSnapshot(member) })
    }
    input.onWorkerPark?.(parkSignal)
    return { status: 'parked', head: this.headSeq, since, mentions_only: mentionsOnly }
  }

  async updateOverview(input: SwarmOverviewUpdateInput): Promise<SwarmOverviewUpdateResult> {
    const caller = this.normalizeCaller(input.caller)
    if (!isNarratorName(caller)) throw new ValidationError('caller', 'swarm_overview may only be called by a narrator member ("narrator" or "narrator-<N>")', caller)
    this.assertLivingCallerOrCoordinator(caller)
    const markdown = input.markdown.trim()
    if (!markdown) throw new ValidationError('markdown', 'overview markdown must not be empty')
    const summary = input.summary?.trim()
    const overview: SwarmOverviewSnapshot = { markdown, ...(summary ? { summary } : {}), updated_at: this.nowIso(), author: caller }
    this.overviewState = overview
    await this.boardStore.saveState(this.snapshotStateForPersistence())
    this.emitLifecycleEvent('overview_updated')
    return { status: 'updated', overview: { ...overview }, head: this.headSeq }
  }

  async wakeMember(memberName: string, prompt: string, reason: SwarmWorkerWakeReason = 'schedule'): Promise<boolean> {
    const cleanName = memberName.trim()
    if (!cleanName || cleanName === COORDINATOR_NAME || this.disposed) return false
    const member = this.members.get(cleanName)
    if (!member || member.killed) return false
    const cleanPrompt = prompt.trim()
    if (!cleanPrompt) throw new ValidationError('prompt', 'wake prompt must not be empty')
    if (this.workerRunner) {
      if (member.state !== 'working') {
        markWorkerActive(member)
        await this.boardStore.saveState(this.snapshotStateForPersistence())
        this.emitLifecycleEvent('member_updated', { member: this.buildMemberSnapshot(member) })
      }
      this.scheduleWorkerJob(member, { reason, prompt: cleanPrompt })
      return true
    }
    if (member.state === 'stopped') {
      member.state = 'waiting'
      await this.boardStore.saveState(this.snapshotStateForPersistence())
      this.emitLifecycleEvent('member_updated', { member: this.buildMemberSnapshot(member) })
    }
    return true
  }

  async inspectMemberPatch(name: string, options: { readonly targetDir?: string; readonly signal?: AbortSignal } = {}): Promise<SwarmMemberPatchInspection> {
    const member = this.resolveCandidateMemberForPatch(name)
    const parentBaseDir = this.resolveMemberBaseDir(member)
    const inspectFn = this.workspacePort.inspectWorkspacePatch?.bind(this.workspacePort) ?? inspectIsolatedWorkspacePatch
    const inspection = await inspectFn({
      mode: member.workspace, baseDir: parentBaseDir, workspacePath: member.workspace_path, memberName: member.name,
      ...(member.workspace_base_head === undefined ? {} : { baseHead: member.workspace_base_head }),
      targetDir: resolve(options.targetDir ?? parentBaseDir),
      ...(options.signal === undefined ? {} : { signal: options.signal }),
    })
    return { ...inspection, memberName: member.name, workspace: member.workspace, workspacePath: member.workspace_path }
  }

  async compareCandidatePatches(candidates: readonly (string | SwarmCandidateInput)[], options: SwarmCompareCandidatesOptions = {}): Promise<SwarmCandidateComparisonResult> {
    if (!candidates.length) throw new ValidationError('candidates', 'must provide at least one candidate worker name')
    const expanded: Array<{ readonly member: SwarmMemberRecord; readonly explicitVerified?: boolean }> = [], seen = new Set<string>()
    for (const raw of candidates) {
      const targetKey = (typeof raw === 'string' ? raw : raw.name).trim()
      const explicitVerified = typeof raw === 'string' ? undefined : raw.verified
      if (!targetKey) throw new ValidationError('candidates', 'candidate name must not be empty')
      const matched = resolveTargetMembers(this.members, targetKey)
      if (!matched.length) throw new ValidationError('candidates', `unknown swarm member or group "${targetKey}"`, targetKey)
      for (const m of matched) {
        if (m.killed) throw new ValidationError('candidates', `worker "${m.name}" was killed and its isolated workspace was cleaned up`, m.name)
        if (m.workspace === 'inherit') throw new ValidationError('workspace', `cannot compare candidate "${m.name}" using "inherit" workspace; candidates must use "share" or "branch"`, m.name)
        if (!seen.has(m.name)) { seen.add(m.name); expanded.push({ member: m, ...(explicitVerified === undefined ? {} : { explicitVerified }) }) }
      }
    }

    const resolveVerified = (name: string, explicit: boolean | undefined): boolean =>
      explicit !== undefined ? explicit : options.verified === undefined ? true
      : options.verified instanceof Map ? options.verified.get(name) === true : (options.verified as Readonly<Record<string, boolean>>)[name] === true

    const unranked = await Promise.all(expanded.map(async ({ member, explicitVerified }) => {
      const inspected = await this.inspectMemberPatch(member.name, {
        ...(options.targetDir === undefined ? {} : { targetDir: options.targetDir }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      })
      const verified = resolveVerified(member.name, explicitVerified)
      const nonEmpty = inspected.changedFiles.length > 0 && inspected.patchText.trim().length > 0
      return { ...inspected, verified, eligible: verified && nonEmpty && !inspected.hasConflictMarkers && inspected.applicable, totalLineChanges: inspected.insertions + inspected.deletions }
    }))

    unranked.sort((a, b) => {
      const aNE = a.changedFiles.length > 0 && a.patchText.trim().length > 0, bNE = b.changedFiles.length > 0 && b.patchText.trim().length > 0
      return Number(b.eligible) - Number(a.eligible) || Number(b.verified) - Number(a.verified)
        || Number(a.hasConflictMarkers) - Number(b.hasConflictMarkers) || Number(bNE) - Number(aNE)
        || Number(b.applicable) - Number(a.applicable) || a.changedFiles.length - b.changedFiles.length
        || a.totalLineChanges - b.totalLineChanges || a.deletions - b.deletions || a.memberName.localeCompare(b.memberName)
    })
    const ranked: SwarmRankedCandidatePatch[] = unranked.map((e, i) => ({ ...e, rank: i + 1 }))
    return { candidates: ranked, winner: ranked[0]?.eligible ? ranked[0] : null }
  }

  async exportMemberPatch(name: string, options: SwarmExportMemberPatchOptions = {}): Promise<SwarmExportedMemberPatch> {
    const inspected = await this.inspectMemberPatch(name, options.signal === undefined ? {} : { signal: options.signal })
    if (!options.allowConflictMarkers && inspected.hasConflictMarkers) {
      throw new ValidationError('name', `candidate "${inspected.memberName}" contains unresolved conflict markers`, name)
    }
    let outputPath: string | undefined
    if (options.outputPath !== undefined) {
      const trimmed = options.outputPath.trim()
      if (!trimmed) throw new ValidationError('outputPath', 'outputPath must be a non-empty file path')
      outputPath = resolve(trimmed)
      await mkdir(dirname(outputPath), { recursive: true })
      await Bun.write(outputPath, inspected.patchText)
    }
    return {
      memberName: inspected.memberName, workspace: inspected.workspace, workspacePath: inspected.workspacePath,
      ...(inspected.baseHead === undefined ? {} : { baseHead: inspected.baseHead }),
      changedFiles: [...inspected.changedFiles], insertions: inspected.insertions, deletions: inspected.deletions,
      patchText: inspected.patchText, ...(outputPath === undefined ? {} : { outputPath }),
    }
  }

  async applyWinnerPatchToWorkspace(name: string, targetDir = this.workspaceDir, options: SwarmApplyWinnerPatchOptions = {}): Promise<SwarmApplyWinnerPatchResult> {
    const cleanTarget = targetDir.trim()
    if (!cleanTarget) throw new ValidationError('targetDir', 'targetDir must be a non-empty directory path')
    const resolvedTarget = resolve(cleanTarget)
    const inspected = await this.inspectMemberPatch(name, { targetDir: resolvedTarget, ...(options.signal === undefined ? {} : { signal: options.signal }) })
    const isEmpty = inspected.changedFiles.length === 0 || !inspected.patchText.trim()
    if (isEmpty && !options.allowEmpty) throw new ValidationError('name', `candidate "${inspected.memberName}" has no patch changes to apply`, name)
    if (inspected.hasConflictMarkers && !options.allowConflictMarkers) throw new ValidationError('name', `candidate "${inspected.memberName}" contains unresolved conflict markers`, name)
    if (!isEmpty) {
      const applyFn = this.workspacePort.applyPatchToWorkspace?.bind(this.workspacePort) ?? applyWorkspacePatch
      await applyFn({ patchText: inspected.patchText, targetDir: resolvedTarget, ...(options.signal === undefined ? {} : { signal: options.signal }) })
    }
    return {
      status: 'applied', memberName: inspected.memberName, targetDir: resolvedTarget,
      changedFiles: [...inspected.changedFiles], insertions: inspected.insertions, deletions: inspected.deletions, patchText: inspected.patchText,
    }
  }

  async waitForIdle(): Promise<void> {
    while (this.runningWorkerLoops.size > 0) await Promise.allSettled([...this.runningWorkerLoops.values()])
    await this.boardStore.flush()
  }

  async dispose(): Promise<void> {
    this.disposed = true
    this.coordinatorWaitHub.dispose()
    this.pendingWorkerJobs.clear()
    for (const [name, ctrl] of this.activeWorkerTurns.entries()) {
      if (!ctrl.signal.aborted) ctrl.abort(new SwarmParkSignal(name, this.members.get(name)?.last_read_seq ?? 0, true))
    }
    await Promise.allSettled([...this.runningWorkerLoops.values()])
    await this.boardStore.flush()
    this.memberHistories.clear(); this.evictedInspectCache.clear(); this.memberActivities.clear()
  }

  private recordBoardMessage(msg: SwarmBoardMessage): void { this.messages.push(msg); this.messagesBySeq.set(msg.seq, msg) }

  private firstIndexAfterSeq(since: number): number {
    let lo = 0, hi = this.messages.length
    while (lo < hi) { const mid = (lo + hi) >>> 1; if (this.messages[mid]!.seq <= since) lo = mid + 1; else hi = mid }
    return lo
  }

  private findMessageAfter(since: number, pred: (msg: SwarmBoardMessage) => boolean): SwarmBoardMessage | undefined {
    for (let i = this.firstIndexAfterSeq(since); i < this.messages.length; i += 1) {
      const msg = this.messages[i]!
      if (pred(msg)) return msg
    }
    return undefined
  }

  private requireOpenChannel(chName: string, field: string, missingMsg?: string): SwarmChannelRecord {
    const rec = this.channels.get(chName)
    if (!rec) throw new ValidationError(field, missingMsg ?? `channel "#${chName}" does not exist`, chName)
    if (rec.archived) throw new ValidationError(field, `channel "#${chName}" is archived`, chName)
    return rec
  }

  private resolveChannelTargets(caller: string, targetName: string, verb: string, rejectKilled: boolean): SwarmMemberRecord[] {
    const targets = resolveTargetMembers(this.members, targetName)
    if (!targets.length) throw new ValidationError('name', `unknown living swarm member or group "${targetName}"`, targetName)
    for (const t of targets) {
      if (rejectKilled && t.killed) throw new ValidationError('name', `worker "${t.name}" was killed`, t.name)
      if (t.name !== caller && !canManageWorker(caller, t)) throw new ValidationError('name', `worker "${caller}" may only ${verb} itself or helpers it added`, t.name)
    }
    return targets
  }

  private async saveAndEmitChannel(channelName: string): Promise<SwarmChannelSummary> {
    await this.boardStore.saveState(this.snapshotStateForPersistence())
    const summary = this.findChannelSummary(channelName)!
    this.emitLifecycleEvent('channel_updated', { channel: summary })
    return summary
  }

  private enqueuePendingJob(memberName: string, job: PendingWorkerJob): void {
    const q = this.pendingWorkerJobs.get(memberName)
    if (q) q.push(job); else this.pendingWorkerJobs.set(memberName, [job])
  }

  private dequeuePendingJob(memberName: string): PendingWorkerJob | undefined {
    const q = this.pendingWorkerJobs.get(memberName)
    if (!q?.length) { this.pendingWorkerJobs.delete(memberName); return undefined }
    const next = q.shift()
    if (!q.length) this.pendingWorkerJobs.delete(memberName)
    return next
  }

  private hasPendingJobs(memberName: string): boolean { return (this.pendingWorkerJobs.get(memberName)?.length ?? 0) > 0 }

  private resolveCandidateMemberForPatch(name: string): SwarmMemberRecord {
    const clean = name.trim()
    if (!clean) throw new ValidationError('name', 'must specify a candidate worker name')
    const member = this.members.get(clean)
    if (!member) throw new ValidationError('name', `unknown swarm member "${clean}"`, clean)
    if (member.killed) throw new ValidationError('name', `worker "${member.name}" was killed and its workspace is no longer available`, clean)
    if (member.workspace === 'inherit') throw new ValidationError('workspace', `cannot inspect isolated candidate patch for "${member.name}" using "inherit" workspace; use "share" or "branch"`, clean)
    return member
  }

  private resolveMemberBaseDir(member: SwarmMemberRecord): string {
    const parent = member.added_by && member.added_by !== COORDINATOR_NAME ? this.members.get(member.added_by) : undefined
    return parent ? parent.workspace_path : this.workspaceDir
  }

  private scheduleWorkerJob(member: SwarmMemberRecord, job: PendingWorkerJob): void {
    if (!this.workerRunner || this.disposed || member.killed) {
      if (!this.workerRunner && !member.killed && member.state === 'working') member.state = 'waiting'
      return
    }
    this.enqueuePendingJob(member.name, job)
    if (this.runningWorkerLoops.has(member.name)) return
    const loop = this.runWorkerLoop(member).finally(() => { this.runningWorkerLoops.delete(member.name); this.trimIdleWorkerHistories() })
    this.runningWorkerLoops.set(member.name, loop)
  }

  private async persistWorkerHistory(member: SwarmMemberRecord, rawMessages: readonly ChatMessage[]): Promise<void> {
    const normalized = normalizeWorkerHistory(rawMessages, { clone: false, maxToolContentChars: MAX_RETAINED_WORKER_TOOL_CONTENT_CHARS })
    await this.boardStore.saveMemberHistory(member.name, normalized)
    this.memberHistories.delete(member.name)
    if (member.killed || this.disposed) this.evictedInspectCache.delete(member.name)
    else this.memberHistories.set(member.name, normalized)
  }

  private async runWorkerLoop(member: SwarmMemberRecord): Promise<void> {
    while (!this.disposed && !member.killed) {
      let nextJob = this.dequeuePendingJob(member.name)
      if (!nextJob) {
        const pendingMsg = this.findNextUnreadWakeMessage(member)
        if (!pendingMsg) break
        nextJob = { reason: 'wake', prompt: buildWorkerWakePrompt({ head: this.headSeq, wakeSeq: pendingMsg.seq, wakeAuthor: pendingMsg.agent, wakeChannel: pendingMsg.channel, lastReadSeq: member.last_read_seq }) }
      }
      if (!this.workerRunner) break
      if (member.state !== 'working') {
        markWorkerActive(member)
        await this.boardStore.saveState(this.snapshotStateForPersistence())
        this.emitLifecycleEvent('member_updated', { member: this.buildMemberSnapshot(member) })
      }
      this.beginWorkerTurnActivity(member.name)
      this.explicitParkInTurn.delete(member.name)
      const turnStartHead = this.headSeq, turnController = new AbortController()
      this.activeWorkerTurns.set(member.name, turnController)
      let historyBefore = this.memberHistories.get(member.name)
      if (historyBefore === undefined) {
        historyBefore = this.evictedInspectCache.get(member.name) ?? (await this.boardStore.loadMemberHistory(member.name)) ?? []
        this.evictedInspectCache.delete(member.name)
        this.memberHistories.set(member.name, historyBefore)
      }
      const workingMessages = [...historyBefore]
      let turnFailedError: string | undefined
      try {
        const snapshot = this.buildMemberSnapshot(member)
        const outcome = await this.workerRunner({
          swarm: this, sessionId: this.sessionId, member: snapshot, workspacePath: member.workspace_path,
          reason: nextJob.reason, prompt: nextJob.prompt, systemPromptOverlay: buildSwarmWorkerPromptOverlay(snapshot),
          messages: workingMessages, signal: turnController.signal,
        })
        await this.persistWorkerHistory(member, outcome?.messages ? [...outcome.messages] : workingMessages)
        if (outcome?.error?.trim()) turnFailedError = outcome.error.trim()
      } catch (error) {
        const abortReason: unknown = turnController.signal.aborted ? turnController.signal.reason : error
        if (!isSwarmParkSignal(abortReason) && !isSwarmKillSignal(abortReason) && !isSwarmParkSignal(error) && !isSwarmKillSignal(error)) {
          turnFailedError = errorMessage(error)
        }
        await this.persistWorkerHistory(member, workingMessages)
      } finally { this.activeWorkerTurns.delete(member.name) }

      if (member.killed || this.disposed) { this.resetWorkerActivityToIdle(member.name, false); break }
      if (!this.explicitParkInTurn.has(member.name)) {
        member.parked_since = Math.max(member.last_read_seq, turnStartHead)
        member.mentions_only = member.role !== 'narrator'
      }
      this.explicitParkInTurn.delete(member.name)

      if (turnFailedError !== undefined) {
        member.error = turnFailedError; member.state = 'waiting'
        this.resetWorkerActivityToIdle(member.name, true)
        await this.boardStore.saveState(this.snapshotStateForPersistence())
        this.emitLifecycleEvent('member_updated', { member: this.buildMemberSnapshot(member) })
        const workerError: SwarmWorkerErrorInfo = { member_name: member.name, message: turnFailedError, quota_exhausted: isQuotaOrCapacityError(turnFailedError) }
        if (!this.coordinatorWaitHub.notifyWorkerError(workerError)) {
          this.emitCoordinatorWake({
            session_id: this.sessionId, head: this.headSeq, last_read_seq: this.coordinatorLastRead,
            wake_seq: this.headSeq, reason: 'worker_error', worker_error: workerError,
            notice: formatWorkerErrorWakeNotice(workerError), status: this.status(),
          })
        }
        break
      }

      delete member.error
      if (this.hasPendingJobs(member.name) || this.findNextUnreadWakeMessage(member) !== undefined) continue
      member.state = 'waiting'
      this.resetWorkerActivityToIdle(member.name, true)
      await this.boardStore.saveState(this.snapshotStateForPersistence())
      this.trimIdleWorkerHistories()
      if (!member.killed && !this.disposed && (this.hasPendingJobs(member.name) || this.findNextUnreadWakeMessage(member) !== undefined)) continue
      this.emitLifecycleEvent('member_updated', { member: this.buildMemberSnapshot(member) })
      break
    }
  }

  private findNextUnreadWakeMessage(member: SwarmMemberRecord): SwarmBoardMessage | undefined {
    const since = member.parked_since ?? member.last_read_seq
    const mentionsOnly = member.mentions_only ?? member.role !== 'narrator'
    return this.findMessageAfter(since, msg => doesMessageWakeWorker(member, msg, since, mentionsOnly, this.memberNames))
  }

  private routeWakeupsForMessage(message: SwarmBoardMessage, skipNames: ReadonlySet<string> = new Set()): string[] {
    const woken: string[] = []
    for (const m of this.members.values()) {
      if (m.killed || skipNames.has(m.name) || m.name === message.agent) continue
      const isStopped = m.state === 'stopped'
      const shouldWake = isStopped
        ? doesMessageReviveStoppedWorker(m, message, this.memberNames)
        : m.state === 'waiting' && doesMessageWakeWorker(m, message, m.parked_since ?? m.last_read_seq, m.mentions_only ?? m.role !== 'narrator', this.memberNames)
      if (!shouldWake) continue
      woken.push(m.name)
      if (this.workerRunner) {
        markWorkerActive(m)
        this.emitLifecycleEvent('member_updated', { member: this.buildMemberSnapshot(m) })
        this.scheduleWorkerJob(m, {
          reason: isStopped ? 'revive' : 'wake',
          prompt: buildWorkerWakePrompt({ head: this.headSeq, wakeSeq: message.seq, wakeAuthor: message.agent, wakeChannel: message.channel, lastReadSeq: m.last_read_seq, ...(isStopped ? { revived: true } : {}) }),
        })
      }
    }
    const consumed = this.coordinatorWaitHub.notifyMessage(message)
    const addressesCoord = message.agent !== COORDINATOR_NAME && (message.broadcast || message.mentions.includes(COORDINATOR_NAME))
    if (consumed || addressesCoord) woken.push(COORDINATOR_NAME)
    if (!consumed && addressesCoord) {
      this.emitCoordinatorWake({
        session_id: this.sessionId, head: this.headSeq, last_read_seq: this.coordinatorLastRead,
        wake_seq: message.seq, reason: 'board', message: cloneBoardMessage(message),
        notice: formatBoardWakeNotice(this.headSeq, this.coordinatorLastRead), status: this.status(),
      })
    }
    return woken
  }

  private emitCoordinatorWake(event: SwarmCoordinatorWakeEvent): void {
    for (const listener of this.coordinatorWakeListeners) { try { listener(event) } catch { /* isolate observer failure */ } }
  }

  private async advanceCallerReadSeq(caller: string, callerMember: SwarmMemberRecord | undefined, seq: number): Promise<void> {
    if (caller === COORDINATOR_NAME) {
      if (seq > this.coordinatorLastRead) { this.coordinatorLastRead = seq; await this.boardStore.saveState(this.snapshotStateForPersistence()) }
      return
    }
    if (callerMember && seq > callerMember.last_read_seq) {
      callerMember.last_read_seq = seq
      await this.boardStore.saveState(this.snapshotStateForPersistence())
      this.emitLifecycleEvent('member_updated', { member: this.buildMemberSnapshot(callerMember) })
    }
  }

  private async resolveModelSelection(requested: string, explicit: boolean, fallbackDisplayName?: string): Promise<SwarmModelInfo> {
    const clean = requested.trim()
    if (!clean) throw new ValidationError('model', 'model identifier must not be empty')
    if (!this.modelCatalog) return { id: clean, display_name: fallbackDisplayName ?? clean }
    const catalog = await this.modelCatalog.listModels({ all: true }), lower = clean.toLowerCase()
    const match = catalog.find(i => i.id === clean || i.display_name.toLowerCase() === lower)
    if (!match) {
      if (!explicit && catalog.length === 0) return { id: clean, display_name: fallbackDisplayName ?? clean }
      throw new ValidationError('model', `model "${clean}" is not in the selectable swarm model catalog; call swarm{action:"models", all:true} to inspect options`, clean)
    }
    if (match.quota_exhausted === true && match.credits_available !== true) {
      throw new ValidationError('model', `model "${match.display_name}" (${match.id}) has exhausted its quota${match.quota_resets ? ` (quota resets ${match.quota_resets})` : ''} and is not covered by fallback credits`, clean)
    }
    return match
  }

  private normalizeCaller(caller: string | undefined): string { return caller?.trim() || COORDINATOR_NAME }

  private assertLivingCallerOrCoordinator(caller: string): SwarmMemberRecord | undefined {
    if (caller === COORDINATOR_NAME) return undefined
    const member = this.members.get(caller)
    if (!member) throw new ValidationError('caller', `unknown swarm member "${caller}"`, caller)
    if (member.killed) throw new ValidationError('caller', `worker "${caller}" has been killed`, caller)
    return member
  }

  private findChannelSummary(channelName: string): SwarmChannelSummary | undefined {
    const ch = this.channels.get(channelName)
    if (!ch) return undefined
    let subscriberCount = channelName === MAIN_CHANNEL ? 1 : 0
    for (const m of this.members.values()) {
      if (m.killed) continue
      if (channelName === MAIN_CHANNEL || m.channels.includes(channelName)) subscriberCount += 1
    }
    return { name: ch.name, topic: ch.topic, created_by: ch.created_by, archived: ch.archived, subscriber_count: subscriberCount }
  }

  private snapshotStateForPersistence(): PersistedSwarmState {
    return {
      version: 1, session_id: this.sessionId, workspace_dir: this.workspaceDir, title: this.swarmTitle,
      coordinator_activated: this.coordinatorActivated, coordinator_model: this.coordinatorModelId,
      coordinator_model_display_name: this.coordinatorModelDisplay, coordinator_last_read_seq: this.coordinatorLastRead,
      ...(this.coordinatorLastPostSeq === undefined ? {} : { coordinator_last_post_seq: this.coordinatorLastPostSeq }),
      ...(this.coordinatorLastPostTime === undefined ? {} : { coordinator_last_post_time: this.coordinatorLastPostTime }),
      head: this.headSeq, overview: this.overviewState ? { ...this.overviewState } : null,
      channels: [...this.channels.values()].map(ch => ({ ...ch })),
      members: [...this.members.values()].map(m => ({ ...m, channels: [...m.channels] })),
    }
  }

  private memberConversationId(name: string): string { return `${this.sessionId}:swarm:${name}` }

  private buildCoordinatorSnapshot(): SwarmMemberSnapshot {
    return {
      name: COORDINATOR_NAME, role: 'coordinator', model: this.coordinatorModelId, model_display_name: this.coordinatorModelDisplay,
      workspace: 'inherit', workspace_path: this.workspaceDir, channels: [WILDCARD_CHANNEL], state: this.coordinatorState, killed: false,
      conversation_id: this.memberConversationId(COORDINATOR_NAME),
      ...(this.coordinatorParkedSince === undefined ? {} : { parked_since: this.coordinatorParkedSince }),
      ...(this.coordinatorMentionsOnly === undefined ? {} : { mentions_only: this.coordinatorMentionsOnly }),
      last_read_seq: this.coordinatorLastRead,
      ...(this.coordinatorLastPostSeq === undefined ? {} : { last_post_seq: this.coordinatorLastPostSeq }),
      ...(this.coordinatorLastPostTime === undefined ? {} : { last_post_time: this.coordinatorLastPostTime }),
    }
  }

  private buildMemberSnapshot(record: SwarmMemberRecord): SwarmMemberSnapshot {
    const currentActivity = record.state === 'working' && !record.killed ? this.memberActivities.get(record.name)?.summary : undefined
    return toMemberSnapshot(record, { conversationId: this.memberConversationId(record.name), ...(currentActivity === undefined ? {} : { currentActivity }) })
  }

  private trimIdleWorkerHistories(): void {
    if (this.memberHistories.size <= MAX_WARM_IDLE_WORKER_HISTORIES) return
    const isBusy = (name: string): boolean => {
      const r = this.members.get(name)
      return Boolean(r && !r.killed && (r.state === 'working' || this.activeWorkerTurns.has(name) || this.runningWorkerLoops.has(name)))
    }
    const idleNames: string[] = []
    for (const name of this.memberHistories.keys()) if (!isBusy(name)) idleNames.push(name)
    for (let i = 0; i < idleNames.length - MAX_WARM_IDLE_WORKER_HISTORIES; i += 1) this.memberHistories.delete(idleNames[i]!)
  }

  private resolveMemberHistorySync(memberName: string): ChatMessage[] | undefined {
    const live = this.memberHistories.get(memberName)
    if (live !== undefined) return live
    const cached = this.evictedInspectCache.get(memberName)
    if (cached !== undefined) { this.evictedInspectCache.delete(memberName); this.evictedInspectCache.set(memberName, cached); return cached }
    if (!this.members.has(memberName)) return undefined
    const loaded = this.boardStore.loadMemberHistorySync(memberName)
    if (loaded === undefined) return undefined
    this.evictedInspectCache.set(memberName, loaded)
    while (this.evictedInspectCache.size > MAX_EVICTED_INSPECT_CACHE) {
      const oldest = this.evictedInspectCache.keys().next().value
      if (oldest === undefined) break
      this.evictedInspectCache.delete(oldest)
    }
    return loaded
  }

  private getOrCreateWorkerActivity(memberName: string): MutableWorkerActivity {
    let existing = this.memberActivities.get(memberName)
    if (!existing) {
      existing = { phase: 'idle', summary: undefined, activeTools: [], recentTools: [], liveText: '', updatedAt: undefined, lastEmitMs: 0, lastEmittedPhase: undefined, lastEmittedSignature: '' }
      this.memberActivities.set(memberName, existing)
    }
    return existing
  }

  private beginWorkerTurnActivity(memberName: string): void {
    const a = this.getOrCreateWorkerActivity(memberName)
    a.phase = 'thinking'; a.summary = 'Thinking…'; a.activeTools = []; a.liveText = ''
    a.updatedAt = this.nowIso(); a.lastEmitMs = 0; a.lastEmittedPhase = undefined; a.lastEmittedSignature = ''
  }

  private resetWorkerActivityToIdle(memberName: string, emitIfChanged: boolean): void {
    const a = this.memberActivities.get(memberName)
    if (!a) return
    const wasActive = a.phase !== 'idle' || a.activeTools.length > 0 || a.summary !== undefined || a.liveText.length > 0
    a.phase = 'idle'; a.summary = undefined; a.activeTools = []; a.liveText = ''
    a.updatedAt = this.nowIso(); a.lastEmitMs = this.nowClock().getTime(); a.lastEmittedPhase = 'idle'
    a.lastEmittedSignature = computeActivitySignature(a)
    if (emitIfChanged && wasActive) {
      const r = this.members.get(memberName)
      if (r) this.emitLifecycleEvent('member_activity', { member: this.buildMemberSnapshot(r), activity: this.snapshotMemberActivity(memberName) })
    }
  }

  private snapshotMemberActivity(memberName: string): SwarmMemberActivitySnapshot {
    const a = this.memberActivities.get(memberName)
    if (!a) return { phase: 'idle', active_tools: [], recent_tools: [] }
    return {
      phase: a.phase, ...(a.summary === undefined ? {} : { summary: a.summary }),
      active_tools: a.activeTools.map(t => ({ ...t })), recent_tools: a.recentTools.map(t => ({ ...t })),
      ...(a.liveText ? { live_text_preview: a.liveText } : {}), ...(a.updatedAt === undefined ? {} : { updated_at: a.updatedAt }),
    }
  }

  private emitLifecycleEvent(kind: SwarmLifecycleEventKind, extra: { readonly message?: SwarmBoardMessage; readonly member?: SwarmMemberSnapshot; readonly channel?: SwarmChannelSummary; readonly activity?: SwarmMemberActivitySnapshot } = {}): void {
    if (this.eventListeners.size === 0) return
    const event: SwarmLifecycleEvent = {
      session_id: this.sessionId, kind, head: this.headSeq, status: this.status(),
      ...(extra.message === undefined ? {} : { message: cloneBoardMessage(extra.message) }),
      ...(extra.member === undefined ? {} : { member: extra.member }),
      ...(extra.channel === undefined ? {} : { channel: extra.channel }),
      ...(extra.activity === undefined ? {} : { activity: extra.activity }),
    }
    for (const listener of this.eventListeners) { try { listener(event) } catch { /* isolate observer failure */ } }
  }

  private nowIso(): string { return this.nowClock().toISOString() }
}

function computeActivitySignature(a: MutableWorkerActivity): string {
  const last = a.recentTools.at(-1)
  return `${a.phase}|${a.summary ?? ''}|${a.liveText}|${a.activeTools.map(t => `${t.id}:${t.status}`).join(',')}|${last ? `${a.recentTools.length}:${last.id}:${last.status}` : '0'}`
}

const cloneBoardMessage = (m: SwarmBoardMessage): SwarmBoardMessage => ({
  seq: m.seq, agent: m.agent, channel: m.channel, text: m.text,
  mentions: [...m.mentions], channel_mentions: [...m.channel_mentions],
  broadcast: m.broadcast, time: m.time, ...(m.kind === undefined ? {} : { kind: m.kind }),
})

function parseArgsObject(rawArgs: unknown): Record<string, unknown> | undefined {
  if (typeof rawArgs === 'object' && rawArgs !== null && !Array.isArray(rawArgs)) return rawArgs as Record<string, unknown>
  if (typeof rawArgs === 'string' && rawArgs.trim()) {
    try { const p: unknown = JSON.parse(rawArgs.trim()); if (typeof p === 'object' && p !== null && !Array.isArray(p)) return p as Record<string, unknown> } catch { /* ignore */ }
  }
  return undefined
}

function firstNonEmptyString(rec: Record<string, unknown> | undefined, keys: readonly string[]): string | undefined {
  if (!rec) return undefined
  for (const k of keys) if (typeof rec[k] === 'string' && rec[k].trim()) return rec[k].trim()
  return undefined
}

const collapseWhitespace = (value: string, maxChars: number): string => {
  const c = value.replace(/\s+/gu, ' ').trim()
  return c.length <= maxChars ? c : `${c.slice(0, Math.max(1, maxChars - 1))}…`
}

function formatRunningToolLabel(toolName: string, summary?: string): string {
  const lower = toolName.toLowerCase()
  for (const [names, verb, fallback] of TOOL_LABELS) if (names.has(lower)) return summary ? `${verb} ${summary}` : fallback
  if (Object.hasOwn(STATIC_TOOL_LABELS, lower)) return STATIC_TOOL_LABELS[lower]!
  if (lower === 'swarm') return summary ? `Swarm ${summary}…` : 'Managing swarm…'
  return summary ? `Running ${toolName} (${summary})` : `Running ${toolName}…`
}

function summarizeToolCall(toolName: string, rawArgs: unknown): { readonly label: string; readonly summary?: string } {
  const args = parseArgsObject(rawArgs)
  const fp = firstNonEmptyString(args, ['file_path', 'path', 'target_file', 'Path', 'FilePath'])
  const cmd = firstNonEmptyString(args, ['command', 'cmd', 'CommandLine'])
  const pat = firstNonEmptyString(args, ['pattern', 'query', 'Query'])
  const act = firstNonEmptyString(args, ['action', 'Action'])
  const url = firstNonEmptyString(args, ['url', 'Url'])
  const summary = fp ? (basename(fp) || collapseWhitespace(fp, 40)) : cmd ? collapseWhitespace(cmd, 44)
    : pat ? collapseWhitespace(pat, 40) : act ? collapseWhitespace(act, 32) : url ? collapseWhitespace(url, 44) : undefined
  return { label: collapseWhitespace(formatRunningToolLabel(toolName, summary), 72), ...(summary === undefined ? {} : { summary }) }
}

const isToolResultError = (r: ToolResult): boolean =>
  !r.permitted || /^(?:Error:|\[Error:|\{"error":)/.test(r.result.trimStart())

const formatToolArgsPreview = (rawArgs: unknown, maxChars: number): string => {
  if (typeof rawArgs === 'string') return collapseWhitespace(rawArgs, maxChars)
  try { return collapseWhitespace(JSON.stringify(rawArgs ?? {}), maxChars) } catch { return '{}' }
}

const extractMessageText = (content: MessageContent): string =>
  typeof content === 'string' ? content : content.map(p => (p.type === 'text' ? p.text : '[image]')).join('\n')

const truncateInspectText = (text: string, maxChars: number): string =>
  text.length <= maxChars ? text : `${text.slice(0, maxChars)}… [truncated ${text.length - maxChars} chars]`

function toInspectMessage(msg: ChatMessage, index: number): SwarmInspectMessage {
  const rawText = extractMessageText(msg.content)
  if (msg.role === 'tool') {
    return { index, role: 'tool', text: truncateInspectText(rawText, MAX_INSPECT_TOOL_TEXT_CHARS), ...(msg.name ? { tool_name: msg.name } : {}) }
  }
  if (msg.role === 'assistant') {
    const toolCalls = msg.tool_calls?.length
      ? msg.tool_calls.map(tc => ({ id: tc.id, name: tc.function.name, args_preview: formatToolArgsPreview(tc.function.arguments, MAX_TOOL_ARGS_PREVIEW_CHARS) }))
      : undefined
    return { index, role: 'assistant', text: truncateInspectText(rawText, MAX_INSPECT_MESSAGE_TEXT_CHARS), ...(toolCalls === undefined ? {} : { tool_calls: toolCalls }) }
  }
  return { index, role: 'user', text: truncateInspectText(rawText, MAX_INSPECT_MESSAGE_TEXT_CHARS) }
}
