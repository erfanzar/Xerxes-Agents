// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { join, resolve } from 'node:path'

import { profileSessionOptions } from '../auth/profileSessionOptions.js'
import { profileQuota, type ProfileQuota } from '../auth/profileUsage.js'
import type { UsageProfile } from '../auth/usage.js'
import type { ProfileStore, ProviderProfile } from '../bridge/profiles.js'
import { ToolRegistry, type ToolExecutor } from '../executors/toolRegistry.js'
import type { HookRunner } from '../extensions/hooks.js'
import type { SkillRegistry } from '../extensions/skills.js'
import { createLlmClient, type LlmClient } from '../llms/client.js'
import type { LspManager } from '../lsp/manager.js'
import type { MCPManager } from '../mcp/manager.js'
import type { PtySessionManager } from '../operators/pty.js'
import { localOnlyActive } from '../runtime/localOnly.js'
import { GOOGLE_FORK_REFUSAL, transcriptHasGoogleData } from '../mcp/googleIsolation.js'
import { modelInventory, type ModelInventoryPort } from '../runtime/modelInventory.js'
import type { ProcessRegistry } from '../runtime/processRegistry.js'
import { runWithActiveSession } from '../runtime/sessionContext.js'
import { activeScratch } from '../runtime/sessionScratch.js'
import type { TerminalMonitors } from '../runtime/terminalMonitors.js'
import type { TerminalRegistry } from '../runtime/terminalRegistry.js'
import type { PermissionRequest, StreamEvent } from '../streaming/events.js'
import { ALWAYS_APPROVAL_TOOLS, PER_INVOCATION_APPROVAL_TOOLS, type PermissionBroker, type PermissionDecision, type PermissionMode } from '../streaming/permissions.js'
import {
  buildSwarmCoordinatorActivationNotice, COORDINATOR_NAME, createRunTurnWorkerRunner, formatBoardWakeNotice,
  resolvePersistedSwarmDirectory, SwarmManager,
  type SwarmCoordinatorWakeEvent, type SwarmLifecycleEvent, type SwarmMemberSnapshot,
  type SwarmModelCatalogPort, type SwarmModelInfo, type SwarmWorkerRunnerPort, type SwarmWorkspacePort,
} from '../swarm/index.js'
import { allocateSwarmWorkspace, cleanupSwarmWorkspace, type WorkspaceAllocationLayout } from '../swarm/workspaces.js'
import type { BackgroundCommandManager } from '../tools/backgroundCommands.js'
import type { CoreToolsOptions, ModelInventoryHost } from '../tools/index.js'
import type { ScheduleToolHost } from '../tools/scheduleTools.js'
import { createSwarmTools } from '../tools/swarmTools.js'
import type { ChatMessage, MessageContent } from '../types/messages.js'
import type { JsonObject, ToolCall } from '../types/toolCalls.js'
import { resolveProjectDirectory, xerxesHome } from './paths.js'
import type { DaemonSession, DaemonTranscriptMessage } from './runtime.js'
import { registerSwarmWorkerScheduleTools, SwarmWorkerScheduleRegistry, type SwarmWorkerTaskSnapshot } from './swarmWorkerSchedules.js'
import type { SessionSwarmTurnAdapter } from './turnRunner.js'

export { registerSwarmWorkerScheduleTools, SwarmWorkerScheduleRegistry, type SwarmWorkerTaskSnapshot } from './swarmWorkerSchedules.js'

export interface DaemonSwarmWorkspacePortOptions { readonly shareRootDir?: string; readonly branchRootDir?: string }

export function createDaemonSwarmWorkspacePort(options: DaemonSwarmWorkspacePortOptions = {}): SwarmWorkspacePort {
  const layout: WorkspaceAllocationLayout = {
    shareRootFor: common => options.shareRootDir ? resolve(options.shareRootDir) : join(common, 'xerxes-swarm-worktrees'),
    branchRootFor: baseDir => options.branchRootDir ? resolve(options.branchRootDir) : join(baseDir, '.xerxes', 'swarm-workspaces'),
    hashLength: 12,
  }
  return {
    createWorkspace: req => allocateSwarmWorkspace(req, layout),
    cleanupWorkspace: req => cleanupSwarmWorkspace(req),
  }
}

export interface DaemonSwarmModelCatalogOptions {
  readonly profileStore?: Pick<ProfileStore, 'list' | 'active' | 'get'>
  readonly defaultModel?: () => string
  readonly quotaFetcher?: (profile: UsageProfile, signal?: AbortSignal) => Promise<ProfileQuota>
  readonly extraModels?: () => Promise<readonly SwarmModelInfo[]> | readonly SwarmModelInfo[]
}

function applyProfileQuotaToModel(base: SwarmModelInfo, quota: ProfileQuota | undefined): SwarmModelInfo {
  if (!quota || quota.status !== 'available' || !quota.windows.length) return base
  const maxUsed = Math.max(...quota.windows.map(w => w.used_percent))
  const exhausted = quota.windows.find(w => w.used_percent >= 100)
  const resets = exhausted?.resets_at ?? quota.windows.find(w => w.resets_at)?.resets_at
  const note = quota.windows.map(w => `${w.label}: ${Math.round(w.used_percent)}% used`).join('; ')
  return {
    ...base, quota_remaining: Math.max(0, Math.round(100 - maxUsed)),
    ...(resets ? { quota_resets: resets } : {}), quota_exhausted: Boolean(exhausted),
    ...(note ? { quota_note: note } : {}),
  }
}

export function createDaemonSwarmModelCatalogPort(options: DaemonSwarmModelCatalogOptions = {}): SwarmModelCatalogPort {
  const fetchQuota = options.quotaFetcher ?? ((profile, signal) => profileQuota(profile, signal ? { signal } : {}))
  return {
    getDefaultModel() {
      return options.defaultModel?.()?.trim() || options.profileStore?.active()?.model?.trim() || 'default'
    },
    async listModels(listOptions = {}): Promise<readonly SwarmModelInfo[]> {
      const includeAll = listOptions.all === true, byId = new Map<string, SwarmModelInfo>()
      const defaultModelId = (options.defaultModel?.()?.trim() || options.profileStore?.active()?.model?.trim() || '').trim()
      const profiles = options.profileStore?.list() ?? []
      const activeName = options.profileStore?.active()?.name

      if (profiles.length > 0) {
        const profileByName = new Map(profiles.map(p => [p.name, p]))
        const inventoryPort: ModelInventoryPort = {
          profiles: () => profiles.map(p => ({ name: p.name, provider: p.provider, model: p.model, active: p.name === activeName })),
          quota: async (name, signal) => {
            const target = profileByName.get(name)
            return target ? fetchQuota(target, signal) : { status: 'unknown', remaining_tokens: null, reason: 'Unknown profile' }
          },
          discover: async (name) => {
            const target = profileByName.get(name)
            if (!target) return { models: [], source: 'configured' }
            const knownIds = new Set<string>()
            if (target.model.trim()) knownIds.add(target.model.trim())
            if (target.model_capabilities) for (const id of Object.keys(target.model_capabilities)) if (id.trim()) knownIds.add(id.trim())
            return { models: [...knownIds].map(id => ({ id })), source: 'configured' }
          },
          reasoning: async () => ({ efforts: [], source: 'unknown', shape: 'toggle' }),
        }

        const [providerPage, quotaEntries] = await Promise.all([
          modelInventory(inventoryPort, { limit: 50 }).catch(() => undefined),
          Promise.all(profiles.map(async p => {
            try { return [p.name, await fetchQuota(p, AbortSignal.timeout(2_500))] as const } catch { return undefined }
          })),
        ])
        const quotaByProfile = new Map(quotaEntries.filter((e): e is readonly [string, ProfileQuota] => e !== undefined))

        for (const entry of providerPage?.entries ?? []) {
          const profileName = typeof entry.provider_profile === 'string' ? entry.provider_profile : ''
          const configuredModel = typeof entry.configured_model === 'string' ? entry.configured_model.trim() : ''
          const provider = typeof entry.provider === 'string' ? entry.provider : ''
          const quota = quotaByProfile.get(profileName)
          if (configuredModel && !byId.has(configuredModel)) {
            byId.set(configuredModel, applyProfileQuotaToModel({
              id: configuredModel, display_name: profileName ? `${configuredModel} (${profileName})` : configuredModel, suggested: true,
            }, quota))
          }
          if (includeAll && profileName) {
            const modelPage = await modelInventory(inventoryPort, { provider_profile: profileName, limit: 50 }).catch(() => undefined)
            for (const me of modelPage?.entries ?? []) {
              const modelId = typeof me.model === 'string' ? me.model.trim() : ''
              if (!modelId || byId.has(modelId)) continue
              byId.set(modelId, applyProfileQuotaToModel({
                id: modelId, display_name: provider ? `${modelId} (${profileName})` : modelId,
                suggested: modelId === configuredModel || modelId === defaultModelId,
              }, quota))
            }
          }
        }
      }

      if (options.extraModels) for (const item of await options.extraModels()) byId.set(item.id, { ...item })
      if (defaultModelId && !byId.has(defaultModelId)) byId.set(defaultModelId, { id: defaultModelId, display_name: defaultModelId, suggested: true })
      return [...byId.values()]
    },
  }
}

const isMessageContent = (v: unknown): v is MessageContent =>
  typeof v === 'string' || (Array.isArray(v) && v.every(p => typeof p === 'object' && p !== null && 'type' in p))

export function transcriptMessagesToChatMessages(messages: readonly DaemonTranscriptMessage[]): ChatMessage[] {
  const result: ChatMessage[] = []
  for (const item of messages) {
    const content = item.content ?? (typeof item.text === 'string' ? item.text : undefined)
    if (item.role === 'user' && isMessageContent(content)) result.push({ role: 'user', content })
    else if (item.role === 'assistant' && isMessageContent(content)) {
      result.push({
        role: 'assistant', content,
        ...(typeof item.thinking === 'string' ? { thinking: item.thinking } : {}),
        ...(Array.isArray(item.tool_calls) ? { tool_calls: item.tool_calls as readonly ToolCall[] } : {}),
      })
    } else if (item.role === 'tool' && typeof content === 'string' && typeof item.tool_call_id === 'string') {
      result.push({ role: 'tool', content, tool_call_id: item.tool_call_id, ...(typeof item.name === 'string' ? { name: item.name } : {}) })
    }
  }
  return result
}

const PLAN_MODE_WORKER_SAFE_TOOLS = new Set([
  'read_board', 'post_message', 'swarm_wait', 'swarm_overview', 'schedule', 'manage_task', 'SkillTool',
  'LSPTool', 'list_monitors', 'list_monitor_sources', 'read_terminal_output',
  'check_command', 'list_commands', 'pty_list', 'list_schedules', 'list_available_models',
])
const KEYLESS_PROVIDERS = new Set(['ollama', 'openai-codex', 'claude-code', 'github-copilot'])
const SCHEDULE_GATED_ACTIONS = new Set(['create', 'update', 'resume', 'run'])

function isGlobalApprovalGatedCall(req: PermissionRequest): boolean {
  const name = req.toolCall.function.name
  if (ALWAYS_APPROVAL_TOOLS.has(name) || PER_INVOCATION_APPROVAL_TOOLS.has(name) || name === 'ExitPlanModeTool') return true
  const action = typeof req.inputs.action === 'string' ? req.inputs.action : ''
  return (name === 'manage_schedule' && SCHEDULE_GATED_ACTIONS.has(action))
    || (name === 'CreatorForgeTool' && (action === 'define' || action === 'undefine'))
    || (name === 'PluginManageTool' && action !== 'list' && action !== 'inspect')
}

function isPlanSafeWorkerCall(req: PermissionRequest): boolean {
  const name = req.toolCall.function.name
  if (PLAN_MODE_WORKER_SAFE_TOOLS.has(name)) return true
  if (name === 'swarm') { const a = typeof req.inputs.action === 'string' ? req.inputs.action : ''; return a === 'status' || a === 'models' }
  return false
}

export interface DaemonSwarmHostOptions {
  readonly storageRootDir?: string; readonly shareWorkspaceRootDir?: string; readonly branchWorkspaceRootDir?: string
  readonly workspacePort?: SwarmWorkspacePort; readonly modelCatalog?: SwarmModelCatalogPort
  readonly profileStore?: Pick<ProfileStore, 'list' | 'active' | 'get'>
  readonly quotaFetcher?: (profile: UsageProfile, signal?: AbortSignal) => Promise<ProfileQuota>
  readonly extraModels?: () => Promise<readonly SwarmModelInfo[]> | readonly SwarmModelInfo[]
  readonly defaultModel?: () => string; readonly fallbackLlm?: LlmClient | (() => LlmClient | undefined)
  readonly resolveWorkerLlm?: (session: DaemonSession | undefined, member: SwarmMemberSnapshot) => LlmClient | undefined
  readonly configureWorkerTools?: (params: { readonly registry: ToolRegistry; readonly member: SwarmMemberSnapshot; readonly workspacePath: string; readonly sessionId: string }) => Promise<void> | void
  readonly modelInventoryHost?: ModelInventoryHost; readonly skillRegistryForWorkspace?: (cwd: string) => SkillRegistry | undefined
  readonly scheduleHost?: ScheduleToolHost; readonly processRegistry?: ProcessRegistry; readonly backgroundCommands?: BackgroundCommandManager
  readonly ptySessions?: PtySessionManager | (() => PtySessionManager | undefined); readonly terminalRegistry?: TerminalRegistry
  readonly terminalMonitors?: TerminalMonitors; readonly lspManager?: LspManager | ((cwd: string) => LspManager | undefined)
  readonly mcpManager?: MCPManager | ((cwd: string) => MCPManager | undefined)
  readonly hookRunnerFor?: (cwd: string) => HookRunner
  readonly permissionBroker?: PermissionBroker; readonly permissionMode?: PermissionMode | ((session: DaemonSession | undefined) => PermissionMode)
  readonly sessionLookup?: (sessionId: string) => DaemonSession | undefined
  readonly onCoordinatorModelSwitch?: (sessionId: string, model: SwarmModelInfo) => Promise<void> | void
  readonly onEvent?: (event: SwarmLifecycleEvent, workspaceDir: string) => void
  readonly onCoordinatorWake?: (event: SwarmCoordinatorWakeEvent, workspaceDir: string) => void
  readonly onWorkerStreamEvent?: (sessionId: string, memberName: string, event: StreamEvent) => void
}

export class DaemonSwarmHost {
  private readonly managers = new Map<string, SwarmManager>()
  private readonly initPromises = new Map<string, Promise<SwarmManager>>()
  private readonly workspaceDirs = new Map<string, string>()
  private readonly eventListeners = new Set<(event: SwarmLifecycleEvent, workspaceDir: string) => void>()
  private readonly coordinatorWakeListeners = new Set<(event: SwarmCoordinatorWakeEvent, workspaceDir: string) => void>()
  private readonly workspacePort: SwarmWorkspacePort
  private readonly workerSchedules = new SwarmWorkerScheduleRegistry()
  private ownedBackgroundCommands: BackgroundCommandManager | undefined
  private closed = false

  constructor(private readonly options: DaemonSwarmHostOptions = {}) {
    if (options.onEvent) this.eventListeners.add(options.onEvent)
    if (options.onCoordinatorWake) this.coordinatorWakeListeners.add(options.onCoordinatorWake)
    this.workspacePort = options.workspacePort ?? createDaemonSwarmWorkspacePort({
      ...(options.shareWorkspaceRootDir === undefined ? {} : { shareRootDir: options.shareWorkspaceRootDir }),
      ...(options.branchWorkspaceRootDir === undefined ? {} : { branchRootDir: options.branchWorkspaceRootDir }),
    })
  }

  onEvent(listener: (event: SwarmLifecycleEvent, workspaceDir: string) => void): () => void {
    this.eventListeners.add(listener); return () => { this.eventListeners.delete(listener) }
  }
  onCoordinatorWake(listener: (event: SwarmCoordinatorWakeEvent, workspaceDir: string) => void): () => void {
    this.coordinatorWakeListeners.add(listener); return () => { this.coordinatorWakeListeners.delete(listener) }
  }
  peekManager(sessionId: string): SwarmManager | undefined { return this.managers.get(sessionId) }
  hasActiveSwarm(sessionId: string): boolean { return this.workerSchedules.activeCount(sessionId) > 0 || Boolean(this.managers.get(sessionId)?.hasLivingWorkers()) }
  async evictIdleManager(sessionId: string): Promise<boolean> {
    if (this.hasActiveSwarm(sessionId) || !this.managers.has(sessionId)) return false
    await this.disposeSession(sessionId); return true
  }
  activeWorkerScheduleCount(sessionId?: string, memberName?: string): number { return this.workerSchedules.activeCount(sessionId, memberName) }
  listWorkerSchedules(sessionId: string, memberName: string): SwarmWorkerTaskSnapshot[] { return this.workerSchedules.listForMember(sessionId, memberName) }

  getOrCreateSync(target: { readonly id: string; readonly cwd: string; readonly model?: string }): SwarmManager {
    const workspaceDir = resolveProjectDirectory(target.cwd || process.cwd())
    const storageDir = this.options.storageRootDir
      ? join(resolve(this.options.storageRootDir), createHash('sha256').update(`${workspaceDir}\u0000${target.id}`, 'utf8').digest('hex').slice(0, 24))
      : resolvePersistedSwarmDirectory(workspaceDir, target.id)

    const existing = this.managers.get(target.id)
    if (existing) {
      const isEmptyStaleStub = existing.storageDir !== storageDir && !existing.isActive() && !existing.isCoordinatorActivated()
        && existing.head() === 0 && !existing.status().title && existsSync(join(storageDir, 'state.json'))
      if (!isEmptyStaleStub) {
        if (target.model?.trim()) existing.setCoordinatorModel(target.model.trim())
        return existing
      }
      this.managers.delete(target.id); this.initPromises.delete(target.id)
      void existing.dispose().catch(() => undefined)
    }

    this.workspaceDirs.set(target.id, workspaceDir)
    const initialModel = target.model?.trim() || this.options.defaultModel?.()?.trim() || this.options.profileStore?.active()?.model?.trim() || 'default'
    const sessionModelCatalog: SwarmModelCatalogPort = this.options.modelCatalog ?? createDaemonSwarmModelCatalogPort({
      ...(this.options.profileStore === undefined ? {} : { profileStore: this.options.profileStore }),
      defaultModel: () => this.options.sessionLookup?.(target.id)?.model?.trim() || this.options.defaultModel?.()?.trim() || initialModel,
      ...(this.options.quotaFetcher === undefined ? {} : { quotaFetcher: this.options.quotaFetcher }),
      ...(this.options.extraModels === undefined ? {} : { extraModels: this.options.extraModels }),
    })

    let managerRef: SwarmManager | undefined
    const workerRunner = this.buildWorkerRunner(target.id, workspaceDir, () => managerRef)
    const manager = new SwarmManager({
      sessionId: target.id, workspaceDir, storageDir, coordinatorModel: initialModel,
      modelCatalog: sessionModelCatalog, workspacePort: this.workspacePort,
      forkMessages: (memberName) => {
        if (memberName === COORDINATOR_NAME) {
          const live = this.options.sessionLookup?.(target.id)
          if (!live) return []
          // Never copy a history that may hold private Google data into a worker; paraphrases count too.
          if (transcriptHasGoogleData(live.messages, live.toolExecutions, live.metadata)) throw new Error(GOOGLE_FORK_REFUSAL)
          return transcriptMessagesToChatMessages(live.messages)
        }
        return managerRef?.getMemberHistory(memberName) ?? []
      },
      ...(workerRunner === undefined ? {} : { workerRunner }),
      onCoordinatorModelSwitch: async m => { await this.options.onCoordinatorModelSwitch?.(target.id, m) },
      onEvent: (event) => {
        if (event.kind === 'message_posted' && event.message) this.workerSchedules.onBoardMessagePosted(target.id, event.message)
        else if (event.kind === 'member_killed' && event.member?.name) this.workerSchedules.cancelMember(target.id, event.member.name, 'member_killed')
        if (!this.closed) for (const l of this.eventListeners) l(event, workspaceDir)
      },
      onCoordinatorWake: (event) => { if (!this.closed) for (const l of this.coordinatorWakeListeners) l(event, workspaceDir) },
    })
    managerRef = manager
    this.managers.set(target.id, manager)
    this.initPromises.set(target.id, manager.initialize().then(() => manager))
    return manager
  }

  async ensureSession(target: { readonly id: string; readonly cwd: string; readonly model?: string }): Promise<SwarmManager> {
    const manager = this.getOrCreateSync(target)
    await this.initPromises.get(target.id)
    if (target.model?.trim()) manager.setCoordinatorModel(target.model.trim())
    return manager
  }

  coordinatorSkillInstructions(cwd: string): string {
    const reg = this.options.skillRegistryForWorkspace?.(cwd)
    return (reg?.get('immortals-coordinator') ?? reg?.get('swarm-coordinator'))?.instructions?.trim() ?? ''
  }

  async activateCoordinator(target: { readonly id: string; readonly cwd: string; readonly model?: string; readonly enabled?: boolean }): Promise<{ readonly ok: true; readonly active: boolean; readonly prompt_overlay: string }> {
    const manager = await this.ensureSession(target)
    const result = await manager.activate(target.enabled !== false)
    if (!result.active) return result
    const skill = this.coordinatorSkillInstructions(target.cwd)
    return { ok: true, active: true, prompt_overlay: skill ? `${result.prompt_overlay}\n\n${skill}` : result.prompt_overlay }
  }

  sessionTurnAdapter(session: DaemonSession): SessionSwarmTurnAdapter {
    const manager = this.getOrCreateSync(session)
    const initiallyUnlocked = manager.isActive() || manager.isCoordinatorActivated()
    const suite = createSwarmTools({ swarm: manager, caller: COORDINATOR_NAME })
    const currentVisibleTools = () => suite.visibleDefinitions({
      caller: COORDINATOR_NAME, turnStartedActive: initiallyUnlocked || manager.isActive() || manager.isCoordinatorActivated(),
    })
    const byName = new Map(suite.allTools.map(t => [t.definition.function.name, t]))

    const executor: ToolExecutor = {
      execute: async (call, context, signal) => {
        if (!currentVisibleTools().some(t => t.function.name === call.function.name)) {
          throw new Error(`Tool "${call.function.name}" is not unlocked yet; spawn at least one worker with swarm{action:"add"} first to unlock board tools.`)
        }
        const bound = byName.get(call.function.name)
        if (!bound) throw new Error(`Unknown swarm tool "${call.function.name}"`)
        const outcome = await bound.handler(parseCallArgs(call.function.arguments), context, signal)
        return typeof outcome === 'string' ? outcome : JSON.stringify(outcome)
      },
    }

    const shouldInject = manager.isCoordinatorActivated() || manager.isActive()
    const promptOverlay = shouldInject ? [manager.buildCoordinatorPromptOverlay(), this.coordinatorSkillInstructions(session.cwd)].filter(Boolean).join('\n\n') || undefined : undefined
    const activationNotice = manager.isCoordinatorActivated() && !manager.isActive()
      ? buildSwarmCoordinatorActivationNotice({ active: false, head: manager.head(), explicitInvocation: true }) : ''
    const unreadNotice = manager.isActive() && manager.head() > manager.coordinatorLastReadSeq()
      ? formatBoardWakeNotice(manager.head(), manager.coordinatorLastReadSeq()) : ''
    const contextNotice = [activationNotice, unreadNotice].filter(Boolean).join('\n\n') || undefined

    return {
      tools: currentVisibleTools(), refreshTools: currentVisibleTools, executor,
      capabilities: (name) => {
        const b = byName.get(name)
        return { concurrencySafe: b?.capabilities.concurrencySafe ?? false, interruptBehavior: b?.capabilities.interruptBehavior ?? 'block' }
      },
      ...(promptOverlay === undefined ? {} : { promptOverlay }),
      ...(contextNotice === undefined ? {} : { contextNotice }),
      onTurnStart: () => { manager.setCoordinatorState('working') },
      onTurnEnd: () => { manager.setCoordinatorState('waiting') },
    }
  }

  async disposeSession(sessionId: string): Promise<void> {
    this.workerSchedules.cancelSession(sessionId, 'session_disposed')
    const manager = this.managers.get(sessionId)
    this.managers.delete(sessionId); this.initPromises.delete(sessionId); this.workspaceDirs.delete(sessionId)
    await Promise.allSettled([
      ...(manager ? [manager.dispose()] : []),
      ...(this.ownedBackgroundCommands ? [this.ownedBackgroundCommands.disposeOwner(sessionId)] : []),
    ])
  }

  async close(): Promise<void> {
    this.closed = true; this.workerSchedules.close()
    const all = [...this.managers.values()]
    this.managers.clear(); this.initPromises.clear(); this.workspaceDirs.clear()
    await Promise.allSettled([
      ...all.map(m => m.dispose()),
      ...(this.ownedBackgroundCommands ? [this.ownedBackgroundCommands.disposeAll()] : []),
    ])
  }

  private resolveWorkerPermissionMode(sessionId: string): PermissionMode {
    const live = this.options.sessionLookup?.(sessionId)
    if (live?.interactionMode === 'plan') return 'plan'
    const cfg = typeof this.options.permissionMode === 'function' ? this.options.permissionMode(live) : this.options.permissionMode
    if (cfg !== undefined) return cfg
    const m = live?.permissionMode
    return m === 'accept-all' || m === 'auto' || m === 'manual' || m === 'plan' ? m : 'accept-all'
  }

  private buildWorkerPermissionBroker(mode: PermissionMode): PermissionBroker {
    if (this.options.permissionBroker) return this.options.permissionBroker
    return {
      request: async (req: PermissionRequest): Promise<PermissionDecision> => {
        if (isGlobalApprovalGatedCall(req)) return 'reject'
        if (mode === 'plan') return isPlanSafeWorkerCall(req) ? 'approve' : 'reject'
        if (mode === 'auto') return 'approve'
        if (mode === 'manual') { const n = req.toolCall.function.name; return n === 'read_board' || n === 'swarm_wait' ? 'approve' : 'reject' }
        return 'reject'
      },
    }
  }

  private resolveLlmForWorker(sessionId: string, member: SwarmMemberSnapshot): LlmClient | undefined {
    const custom = this.options.resolveWorkerLlm?.(this.options.sessionLookup?.(sessionId), member)
    if (custom) return custom
    const lower = member.model.trim().toLowerCase(), slashIdx = member.model.indexOf('/')
    const prefix = slashIdx > 0 ? member.model.slice(0, slashIdx).trim().toLowerCase() : ''
    const isBuiltInClaude = lower.startsWith('claude-code/') || lower.startsWith('cc/')
    const canonicalModel = lower.startsWith('cc/') ? `claude-code/${member.model.slice(3)}` : member.model

    if (this.options.profileStore) {
      const profiles = this.options.profileStore.list()
      const matched: ProviderProfile | undefined =
        profiles.find(p => p.model === member.model)
        ?? profiles.find(p => Boolean(p.model_capabilities && Object.hasOwn(p.model_capabilities, member.model)))
        ?? (prefix ? profiles.find(p => p.name.toLowerCase() === prefix || p.provider.toLowerCase() === prefix) : undefined)
        ?? (isBuiltInClaude ? undefined : this.options.profileStore.active())
      if (!matched && isBuiltInClaude) { try { return createLlmClient(canonicalModel, {}, {}) } catch { /* fall through */ } }
      if (matched && (matched.api_key || KEYLESS_PROVIDERS.has(matched.provider))) {
        try {
          return createLlmClient(canonicalModel, { provider: matched.provider, api_key: matched.api_key, base_url: matched.base_url }, profileSessionOptions(matched))
        } catch { /* fall through */ }
      }
    } else if (isBuiltInClaude) {
      try { return createLlmClient(canonicalModel, {}, {}) } catch { /* fall through */ }
    }
    return typeof this.options.fallbackLlm === 'function' ? this.options.fallbackLlm() : this.options.fallbackLlm
  }

  private buildWorkerRunner(sessionId: string, defaultWorkspaceDir: string, getManager: () => SwarmManager | undefined): SwarmWorkerRunnerPort | undefined {
    if (!this.options.resolveWorkerLlm && !this.options.fallbackLlm && !this.options.profileStore) return undefined

    return (input) => {
      const permissionMode = this.resolveWorkerPermissionMode(sessionId)
      const innerRunner = createRunTurnWorkerRunner({
        llm: (member) => {
          const client = this.resolveLlmForWorker(sessionId, member)
          if (!client) throw new Error(`No LLM provider configured to execute swarm worker "${member.name}" (${member.model})`)
          return client
        },
        configureWorkerRegistry: async ({ registry, member, workspacePath }) => {
          const rawExecute = registry.execute.bind(registry)
          registry.execute = (call, ctx, signal) => rawExecute(
            call,
            ctx.sessionId && ctx.sessionId !== sessionId ? { ...ctx, sessionId, metadata: { ...ctx.metadata, swarmWorkerSessionId: ctx.sessionId } } : ctx,
            signal,
          )
          let effectiveBg = this.options.backgroundCommands ?? this.ownedBackgroundCommands
          if (!effectiveBg) {
            const [{ BackgroundCommandManager }, { ProcessRegistry }] = await Promise.all([
              import('../tools/backgroundCommands.js'), import('../runtime/processRegistry.js'),
            ])
            effectiveBg = new BackgroundCommandManager(this.options.processRegistry ?? new ProcessRegistry(), this.options.terminalRegistry)
            this.ownedBackgroundCommands = effectiveBg
          }
          const [{ registerClaudeSkillTool, registerCoreTools }, { registerClaudeNotebookTools }] = await Promise.all([
            import('../tools/index.js'), import('../tools/claudeTools/notebook.js'),
          ])
          if (this.options.terminalMonitors) (await import('../tools/monitorTools.js')).registerMonitorTools(registry, this.options.terminalMonitors)
          const mcp = typeof this.options.mcpManager === 'function' ? this.options.mcpManager(workspacePath) : this.options.mcpManager
          if (mcp) (await import('../tools/mcpTools.js')).registerMcpTools(registry, mcp)
          const lsp = typeof this.options.lspManager === 'function' ? this.options.lspManager(workspacePath) : this.options.lspManager
          if (lsp) (await import('../tools/lspTools.js')).registerConfiguredLspTool(registry, lsp, () => workspacePath)
          const pty = typeof this.options.ptySessions === 'function' ? this.options.ptySessions() : this.options.ptySessions

          const corePaths = registerCoreTools(registry, {
            ...workerCoreToolOptions(workspacePath),
            backgroundCommands: effectiveBg,
            ...(pty === undefined ? {} : { ptySessions: pty }),
            ...(this.options.terminalRegistry === undefined ? {} : { terminals: this.options.terminalRegistry }),
            ...(this.options.terminalMonitors === undefined ? {} : {
              completionWatch: (owner: string, terminalId: string) => this.options.terminalMonitors!.start(owner, { terminalId, trigger: 'completion', durationMs: 86_400_000, maxEvents: 1 }),
            }),
            ...(localOnlyActive() ? { includeWebTools: false } : {}),
            ...(this.options.modelInventoryHost ? { modelInventory: this.options.modelInventoryHost } : {}),
          })
          registerClaudeNotebookTools(registry, corePaths)
          const skillReg = this.options.skillRegistryForWorkspace?.(workspacePath) ?? this.options.skillRegistryForWorkspace?.(defaultWorkspaceDir)
          if (skillReg) registerClaudeSkillTool(registry, skillReg, 'default', () => workspacePath)
          if (this.options.scheduleHost) (await import('../tools/scheduleTools.js')).registerScheduleTools(registry, this.options.scheduleHost)

          registerSwarmWorkerScheduleTools(registry, this.workerSchedules, {
            sessionId, memberName: member.name,
            wake: (memberName, wakePrompt) => (getManager() ?? this.managers.get(sessionId))?.wakeMember(memberName, wakePrompt, 'schedule') ?? false,
          })
          await this.options.configureWorkerTools?.({ registry, member, workspacePath, sessionId })
        },
        permissionMode,
        turnDependencies: { permissionBroker: this.buildWorkerPermissionBroker(permissionMode), ...(this.options.hookRunnerFor ? { hookRunner: this.options.hookRunnerFor(input.workspacePath) } : {}) },
        onStreamEvent: (memberName, event) => {
          (getManager() ?? this.managers.get(sessionId))?.recordWorkerStreamEvent(memberName, event)
          this.options.onWorkerStreamEvent?.(sessionId, memberName, event)
        },
      })
      return runWithActiveSession({ id: input.sessionId, workerSessionId: `${input.sessionId}:swarm:${input.member.name}`, cwd: input.workspacePath }, () => innerRunner(input))
    }
  }
}

/**
 * The file-tool part of every swarm worker registry. Workers get one file-tool set, the main
 * agent's ReadFile/WriteFile/FileEditTool/ApplyPatchTool, with the legacy duplicates removed.
 */
export function workerCoreToolOptions(workspacePath: string): Pick<CoreToolsOptions, 'workspaceRoot' | 'activeWorkspaceRoot' | 'includeCodingTools' | 'includeLegacyFileTools' | 'readOnlyRoots' | 'scratchRoot'> {
  return {
    workspaceRoot: workspacePath, activeWorkspaceRoot: () => workspacePath, includeCodingTools: true,
    includeLegacyFileTools: false, readOnlyRoots: [join(xerxesHome(), 'tool-results')], scratchRoot: activeScratch(xerxesHome()),
  }
}

function parseCallArgs(raw: JsonObject | string): JsonObject {
  if (typeof raw !== 'string') return raw
  const trimmed = raw.trim()
  if (!trimmed) return {}
  const parsed: unknown = JSON.parse(trimmed)
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) throw new Error('Tool arguments must be a JSON object')
  return parsed as JsonObject
}
