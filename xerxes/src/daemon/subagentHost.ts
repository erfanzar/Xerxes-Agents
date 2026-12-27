// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isAbsolute, resolve } from 'node:path'
import { recordCompaction } from '../context/compactionHistory.js'
import { estimateContextTokens, promptCalibration } from '../context/windowUsage.js'
import { parseWorktreeRef, parseWorktreeSource } from '../agents/worktreeOptions.js'
import { subagentCatalogForAgent, type AgentDefinition } from '../agents/definitions.js'
import {
  SUBAGENT_BLOCKED_TOOLS,
  SUBAGENT_GROUP_CONFIG_KEY,
  subagentGroupOf,
  type SubAgentGroup,
  SubAgentManager,
  type SubAgentEvent,
  type SubAgentTask,
  type SubagentTaskRunRequest,
  type SubagentWorktreePort,
  type SubagentWorktree,
  type SubagentModelSelection,
  type SubagentRetryConfiguration,
  type SubagentRetryOptions,
  type RetryableSubagentManagerPort,
} from '../agents/subagentManager.js'
import type { ContextMessage } from '../context/compressor.js'
import { ValidationError } from '../core/errors.js'
import type { ToolExecutor } from '../executors/toolRegistry.js'
import type { LlmClient, TokenUsage } from '../llms/client.js'
import type { RecoverEngine } from '../local/engineRecovery.js'
import { withCapturedModelCallScopes, type ModelCallScope } from '../llms/callBudget.js'
import { effectiveContextLimit } from '../llms/providerRegistry.js'
import type {
  SendAgentInputOptions,
  SpawnAgentOptions,
  SpawnedAgentManagerPort,
  SpawnedAgentSnapshot,
  SpawnedAgentStatus,
} from '../operators/subagents.js'
import { bootstrap, bootstrapSubagentsForAgent, NO_PROJECT_CONTEXT } from '../runtime/bootstrap.js'
import { isCodeProjectFolder } from '../runtime/objectiveGuard.js'
import { buildLeanSystemPrompt, leanLoadedToolNames, leanToolSurface, localDay, readLeanProjectInstructions } from '../runtime/leanPrompt.js'
import { skillPromptSection, type SkillRegistry } from '../extensions/skills.js'
import type { RunHistory } from '../runtime/runHistory.js'
import { runWithActiveSession } from '../runtime/sessionContext.js'
import { looksLikeSessionId, type DaemonTranscriptStore } from '../session/daemonTranscript.js'
import { FILE_READS_METADATA_KEY, fileStateTracker } from '../tools/fileState.js'
import { LSP_RUNTIME_TOOL_NAME } from '../tools/lspTools.js'
import { isMcpRuntimeToolName } from '../tools/mcpTools.js'
import type { AgentState, StreamEvent } from '../streaming/events.js'
import { runTurn, type ContextReducer } from '../streaming/loop.js'
import type { PermissionBroker, PermissionMode } from '../streaming/permissions.js'
import type { ChatMessage } from '../types/messages.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import { isPluginToolName, toolListAdmits, withPluginTools } from '../agents/toolPatterns.js'
import {
  compactMessagesIfNeeded,
  compactionCompletionPort,
  compactionThresholdTokens,
  DEFAULT_AUTO_COMPACT_THRESHOLD,
  precompactArchivePath,
  type CompactionStamp,
} from './compactionRunner.js'
import type { DaemonEvent } from './runtime.js'
import { NativeSubagentTurnCoordinator, type SubagentTurnCoordinator } from './subagentCoordinator.js'
import { claimSubagentConversation, SubagentConversationPersistence, type SubagentConversationContext } from './subagentConversations.js'
import { DaemonSubagentEventBus } from './subagentEvents.js'
import { resolveOwnedSubagentRetry } from './subagentRetryOwnership.js'
import type { DurableTaskBridge } from '../tasks/durableTaskBridge.js'
import { recordModelUsage } from '../runtime/modelUsageLedger.js'
import type { RunSafety } from '../runtime/runSafety.js'
import type { DataTrust } from '../security/boundaryTypes.js'
import { subagentBoundaryPort, type DataBoundary } from '../security/dataBoundary.js'
import { chatAgent } from './sessionBoundary.js'
import { isGoogleToolName, runAsDelegate } from '../mcp/googleIsolation.js'
import type { PrivateWork } from './privateWait.js'
import { filesNamedIn, helperStart, PRIVATE_HELPER_MAX_STEPS, PRIVATE_HELPER_REPLY_BUDGET, PRIVATE_HELPER_THINKING, privateHelperPrompt, privateHelperTools, startingWith } from './privateHelper.js'

export type { SubagentRetryOptions } from '../agents/subagentManager.js'

export type SourceProviderClient = Pick<
  NativeSubagentHostOptions,
  'llm' | 'contextLimit' | 'maxTokens' | 'maxOutputTokens' | 'temperature' | 'topK' | 'topP'
> & { readonly route: string; readonly profile?: string }

export interface NativeSubagentHostOptions {
  readonly childComputerBroker?: (parent: string, child: string) => PermissionBroker
  readonly restoreModelCallScopes?: (snapshot: SpawnedAgentSnapshot) => readonly ModelCallScope[]
  readonly agentDefinitions: ReadonlyMap<string, AgentDefinition>
  readonly autoCompactThreshold?: number
  readonly contextLimit?: (model: string) => number | undefined
  readonly cwd: string
  readonly resolveSourceWorkspace?: (sourceId: string) => string
  readonly resolveSourceClient?: (sourceId: string, model: string, explicitProfile?: string) => SourceProviderClient | undefined
  readonly resolveSourceProvider?: (sourceId: string, model: string) => string | undefined
  readonly dataBoundaryFor?: (root: string) => DataBoundary | undefined
  readonly trustOfProfile?: (profile: string | undefined, model: string) => DataTrust
  readonly sourceTrust?: (sourceId: string) => DataTrust
  /** Whether a chat was promised to stay on this computer: its own model runs here while the main one is in the cloud. */
  readonly staysLocal?: (sourceId: string) => boolean
  readonly runSafetyFor?: (sourceId: string, outputFolder: string) => Promise<RunSafety | undefined>
  readonly inheritedProviderRoute?: string
  readonly resolveProviderRoute?: (profile: string, model: string) => string
  readonly worktree?: SubagentWorktreePort
  readonly worktreeForWorkspace?: (cwd: string) => SubagentWorktreePort
  readonly runHistory?: RunHistory
  readonly disposeProcessOwner?: (owner: string) => Promise<void>
  readonly durableTaskBridge?: DurableTaskBridge
  readonly eventBus: DaemonSubagentEventBus
  readonly skills?: string
  readonly skillRegistry?: SkillRegistry
  readonly validateProviderSelection?: (profile: string, model: string, effort?: string, signal?: AbortSignal) => Promise<void>
  readonly validateInheritedSelection?: (model: string, effort?: string, signal?: AbortSignal) => Promise<void>
  readonly resolveProviderProfile?: (profile: string, model: string, expectedRoute?: string) => Pick<NativeSubagentHostOptions, 'llm' | 'contextLimit' | 'maxTokens' | 'maxOutputTokens' | 'temperature' | 'topK' | 'topP' | 'recoverEngine'>
  readonly llm: LlmClient
  /** Reload the local engine behind `llm` when it fails mid-task (see `local/engineRecovery.ts`); set only for a child's own profile route. */
  readonly recoverEngine?: RecoverEngine
  readonly maxTokens?: number
  readonly maxOutputTokens?: (model: string) => number | undefined
  readonly model: string
  readonly reasoningEffort?: string
  readonly permissionMode: PermissionMode
  readonly temperature?: number
  readonly toolExecutor: ToolExecutor
  readonly tools: readonly ToolDefinition[]
  readonly promptProfileFor?: (model: string) => 'lean' | 'full'
  readonly currentTools?: () => readonly ToolDefinition[]
  readonly topK?: number
  readonly topP?: number
  readonly transcriptStore?: DaemonTranscriptStore
}

export const SUBAGENT_RETRY_CONTINUATION_PROMPT = [
  '[Retry] Your previous attempt ended before completion (connection failure, cancellation, or an internal error).',
  'Your earlier progress is preserved in this conversation.',
  'Review what is already done, finish the remaining work, and return the final summary.',
].join(' ')

export interface NativeSubagentHost {
  readonly manager: SubAgentManager
  readonly managerPort: RetryableSubagentManagerPort
  readonly turnCoordinator: SubagentTurnCoordinator
  invalidateAll(): number
  cancelSource(sourceAgentId: string): number
  interruptSource(sourceAgentId: string): number
  /** Stops only the agents of this chat that run on a model of this computer: there is one such model, and the next request waits for it. */
  interruptLocal(sourceAgentId: string): number
  /** What this chat has the model of this computer do with private files right now. */
  privateWork(sourceAgentId: string): readonly PrivateWork[]
  steer(task: string, message: string): boolean
  retry(task: string, options?: SubagentRetryOptions): Promise<SpawnedAgentSnapshot>
  reconfigure(options: NativeSubagentHostOptions): void
}

const RECOVERED_TERMINAL_STATUSES = new Set<SpawnedAgentStatus>(['cancelled', 'closed', 'completed', 'error', 'interrupted'])
const DAEMON_RESTART_INTERRUPTION = 'Subagent execution was interrupted because its daemon process ended. The last known metadata and output were recovered from the parent transcript; use ResetAgent to rerun it.'
const DELEGATED_PROJECT_MEMORY_WRITES = new Set(['agent_memory_append', 'agent_memory_journal', 'agent_memory_write'])

/** Build the Bun delegated-turn host used by daemon and OpenTUI sessions. */
export function createNativeSubagentHost(options: NativeSubagentHostOptions): NativeSubagentHost {
  if (options.worktree && options.worktreeForWorkspace) throw new Error('Configure either worktree or worktreeForWorkspace')
  let activeGeneration = 0
  let activeOptions = options
  let activeDefinitionsFingerprint = agentDefinitionsFingerprint(options.agentDefinitions)
  const generationOptions = new Map<number, NativeSubagentHostOptions>([[activeGeneration, options]])
  const taskGenerations = new Map<string, number>()
  const owners = new Map<string, { tree: SubagentWorktree; port: SubagentWorktreePort }>()
  const owner = (tree: SubagentWorktree) => {
    const found = owners.get(tree.path)
    if (!found || found.tree.branch !== tree.branch) throw new Error('Unknown worktree allocation owner')
    return found.port
  }
  const routedWorktrees: SubagentWorktreePort | undefined = options.worktreeForWorkspace ? {
    async create(request) {
      const generation = nativeHostGeneration(request.config ?? {})
      const configuration = generation === undefined ? activeOptions : generationOptions.get(generation)
      if (!configuration) throw new Error('Worktree allocation generation is no longer available')
      taskGenerations.set(request.taskId, generation ?? activeGeneration)
      const port = options.worktreeForWorkspace!(workspaceFromConfig(request.config) ?? configuration.cwd)
      const tree = await port.create(request)
      owners.set(tree.path, { tree, port })
      return tree
    },
    isClean: tree => owner(tree).isClean(tree),
    async remove(tree) { await owner(tree).remove(tree); owners.delete(tree.path) },
  } : options.worktree

  const conversations = new SubagentConversationPersistence(options.transcriptStore)
  const historySessionIds = new Map<string, string>()
  const runningChildDepths = new Map<string, { readonly childDepth: number; readonly taskId: string }>(), privateWork = new Map<string, PrivateWork & { readonly source: string }>()

  const manager = new SubAgentManager({
    ...(routedWorktrees ? { worktree: routedWorktrees } : {}),
    idFactory: () => {
      const taskId = `subagent_${crypto.randomUUID().replaceAll('-', '').slice(0, 12)}`
      if (options.transcriptStore) historySessionIds.set(taskId, crypto.randomUUID().replaceAll('-', ''))
      return taskId
    },
    ...(options.durableTaskBridge === undefined ? {} : { durableTaskBridge: options.durableTaskBridge }),
    onEvent: event => {
      if (!event.sourceId) return
      const ev = daemonEventFromSubagent(event, historySessionIds.get(event.taskId))
      if (ev) options.eventBus.publish(event.sourceId, ev)
    },
    retainTerminalTask: (taskId: string): boolean => turnCoordinator.holds(taskId),
    onTerminalTasksEvicted: (): void => { liveManagerPort.forgetUnretainedHandles(); pruneGenerationOptions() },
    pathResolver: rawPath => rawPath,
    runner: async request => {
      const generation = nativeHostGeneration(request.config) ?? taskGenerations.get(request.task.id)
      taskGenerations.set(request.task.id, generation ?? activeGeneration)
      const configuration = generation === undefined ? activeOptions : generationOptions.get(generation)
      if (!configuration) throw new Error('Agent execution generation is no longer available; refusing a different workspace')
      const workspace = workspaceFromConfig(request.config) ?? configuration.cwd
      const execConfig = workspace === configuration.cwd ? configuration : { ...configuration, cwd: workspace }
      const history = execConfig.runHistory
      const run = request.task.sourceId ? history?.start({
        ownerSessionId: request.task.sourceId,
        workspace: request.worktree?.path ?? workspace,
        kind: 'agent',
        sourceId: request.task.id,
        title: `${request.task.title || request.task.name || request.prompt} · attempt ${request.task.attempt + 1}`,
      }) : undefined
      try {
        // Every child step (and any tool it reaches, even through a cached registry reference) runs as a delegate.
        const output = await runAsDelegate('subagent', () => runWithActiveSession({ cwd: request.worktree?.path ?? workspace }, () =>
          runNativeSubagent(request, execConfig, conversations, historySessionIds.get(request.task.id), runningChildDepths, privateWork)))
        request.cancelSignal.throwIfAborted()
        if (!output.content.trim()) throw new Error('Subagent completed without a final response')
        if (run) history?.finish(run.ownerSessionId, run.id, 'succeeded', { output: output.content })
        return output
      } catch (error) {
        if (run) {
          history?.finish(run.ownerSessionId, run.id, request.cancelSignal.aborted ? 'cancelled' : 'failed', {
            error: errorText(error),
            ...(error instanceof IncompleteSubagentTurnError ? { output: error.partialOutput } : {}),
          })
        }
        throw error
      }
    },
  })

  const liveManagerPort = new RichSubagentManagerPort(manager, options, activeGeneration, historySessionIds, runningChildDepths)
  const managerPort = new RecoverableSubagentManagerPort(liveManagerPort)
  const turnCoordinator = new NativeSubagentTurnCoordinator(manager, () => managerPort.listHandles(), undefined, undefined, s => managerPort.restoreSnapshots(s))

  const pruneGenerationOptions = (): void => {
    const live = liveManagerPort.liveGenerations()
    const retained = new Set(manager.listTasks().map(t => t.id))
    for (const retryable of manager.listRetryTasks()) retained.add(retryable.id)
    for (const [id, gen] of taskGenerations) {
      if (retained.has(id)) live.add(gen)
      else taskGenerations.delete(id)
    }
    for (const gen of generationOptions.keys()) {
      if (gen !== activeGeneration && !live.has(gen)) generationOptions.delete(gen)
    }
  }

  return {
    manager,
    managerPort,
    turnCoordinator,
    invalidateAll: () => managerPort.invalidateAll(),
    cancelSource: sourceAgentId => managerPort.invalidateSource(sourceAgentId),
    interruptSource: sourceAgentId => managerPort.interruptSource(sourceAgentId),
    interruptLocal: sourceAgentId => managerPort.interruptSource(sourceAgentId, task => options.trustOfProfile?.(task.providerProfile || undefined, task.model) === 'local'),
    privateWork: sourceAgentId => [...privateWork.values()].filter(w => w.source === sourceAgentId),
    steer: (task, message) => managerPort.steer?.(task, message) ?? false,
    retry: (task, retryOptions) => managerPort.retry(task, retryOptions ?? {}),
    reconfigure(nextOptions) {
      if (nextOptions.worktreeForWorkspace !== options.worktreeForWorkspace || nextOptions.worktree !== options.worktree || (options.worktree && nextOptions.cwd !== options.cwd)) {
        throw new Error('A native subagent host cannot change its worktree owner; create a separate host')
      }
      if (nextOptions.eventBus !== options.eventBus) throw new Error('A native subagent host cannot be moved to a different event bus')
      if (nextOptions.transcriptStore !== options.transcriptStore) throw new Error('A native subagent host cannot be moved to a different transcript store')
      const nextFp = agentDefinitionsFingerprint(nextOptions.agentDefinitions)
      if (nextFp !== activeDefinitionsFingerprint) managerPort.invalidateAll()
      else managerPort.invalidateHandlesExceeding(nextOptions.permissionMode)
      activeGeneration += 1
      activeOptions = nextOptions
      activeDefinitionsFingerprint = nextFp
      generationOptions.set(activeGeneration, nextOptions)
      managerPort.reconfigure(nextOptions, activeGeneration)
      pruneGenerationOptions()
    },
  }
}

interface HandleMetadata {
  readonly group?: SubAgentGroup
  readonly agentId: string
  closed: boolean
  readonly createdAt: string
  readonly creatorAgentId: string | undefined
  readonly generation: number
  readonly historySessionId: string | undefined
  lastInput: string | undefined
  readonly parentAgentId: string | undefined
  readonly permissionMode: PermissionMode
  readonly promptProfile: string
  readonly sourceAgentId: string | undefined
}

class RichSubagentManagerPort implements SpawnedAgentManagerPort {
  private readonly hasWorkspaceWorktreeFactory: boolean
  private readonly handles = new Map<string, HandleMetadata>()
  private readonly invalidatedHandles = new Set<string>()
  private readonly pendingResume = new Set<string>()
  private readonly retryQueues = new Map<string, Promise<SpawnedAgentSnapshot>>()

  constructor(
    private readonly manager: SubAgentManager,
    private opts: NativeSubagentHostOptions,
    private generation: number,
    private readonly historySessionIds: Map<string, string>,
    private readonly runningChildDepths: ReadonlyMap<string, { readonly childDepth: number; readonly taskId: string }>,
  ) {
    this.hasWorkspaceWorktreeFactory = opts.worktreeForWorkspace !== undefined
  }

  steer(handleId: string, message: string): boolean { return this.manager.steer(handleId, message) }
  reconfigure(options: NativeSubagentHostOptions, generation: number): void { this.opts = options; this.generation = generation }
  listHandles(): SpawnedAgentSnapshot[] { return this.manager.listTasks().map(t => this.snapshot(t)) }
  listRetryTasks(): ReturnType<SubAgentManager['listRetryTasks']> { return this.manager.listRetryTasks() }

  forgetUnretainedHandles(): void {
    const retained = new Set(this.manager.listRetryTasks().map(t => t.id))
    for (const id of this.handles.keys()) {
      if (retained.has(id)) continue
      this.handles.delete(id)
      this.historySessionIds.delete(id)
      this.invalidatedHandles.delete(id)
      this.pendingResume.delete(id)
    }
  }

  liveGenerations(): Set<number> {
    const gens = new Set<number>()
    for (const task of this.manager.listTasks()) {
      if (task.status === 'pending' || task.status === 'running') gens.add(this.handles.get(task.id)?.generation ?? this.generation)
    }
    return gens
  }

  async spawn(options: SpawnAgentOptions = {}): Promise<SpawnedAgentSnapshot> {
    options.signal?.throwIfAborted()
    const prompt = (options.message ?? options.taskDescription)?.trim()
    if (!prompt) throw new ValidationError('message', 'spawned agent input is required', prompt)
    const name = options.nickname?.trim()
    if (name && this.manager.listTasks().some(t => t.name === name && !this.handles.get(t.id)?.closed)) {
      throw new ValidationError('nickname', 'already identifies a spawned agent', name)
    }
    const requestedType = options.promptProfile?.trim() || options.agent?.name?.trim() || 'coder'
    const definition = this.resolveChildDefinition(options.creatorAgentId, requestedType)
    if (!definition) {
      throw new ValidationError('subagent_type', `is not a registered agent profile; available profiles: ${visibleDefinitionNames(this.opts.agentDefinitions).join(', ') || '(none)'}`, requestedType)
    }
    const model = stringConfig(options.agent?.model) || stringConfig(definition.model) || stringConfig(options.parentModel) || this.opts.model
    const inheritedMode = permissionModeConfig(options.permissionMode, this.opts.permissionMode)
    const fileMode = agentPermissionMode(definition, inheritedMode)
    const reqMode = delegatedPermissionExceeds(fileMode, inheritedMode) ? inheritedMode : fileMode
    const permissionMode = delegatedPermissionExceeds(reqMode, this.opts.permissionMode) ? this.opts.permissionMode : reqMode
    const workspace = this.resolveWorkspace(options.sourceAgentId)
    const sourceClient = options.sourceAgentId ? this.opts.resolveSourceClient?.(options.sourceAgentId, model, options.agent?.providerProfile) : undefined
    const providerProfile = sourceClient ? sourceClient.profile : options.agent?.providerProfile ?? (options.sourceAgentId ? this.opts.resolveSourceProvider?.(options.sourceAgentId, model) : undefined)
    if (!sourceClient) assertStaysLocal(this.opts, options.sourceAgentId, providerProfile, model)
    const providerRoute = this.captureProviderRoute(providerProfile, model, options.sourceAgentId)
    const reasoningEffort = options.agent?.reasoningEffort ?? definition.effort ?? (sourceClient ? undefined : this.opts.reasoningEffort)
    const group = subagentGroupOf(options.group)
    const task = await this.spawnResolved({
      ...(options.signal ? { signal: options.signal } : {}),
      definition,
      ...(options.isolation ? { isolation: options.isolation } : {}),
      ...(options.worktreeRef === undefined ? {} : { worktreeRef: options.worktreeRef }),
      ...(options.worktreeSource === undefined ? {} : { worktreeSource: options.worktreeSource }),
      input: prompt,
      ...(providerProfile ? { providerProfile } : {}),
      ...(reasoningEffort ? { reasoningEffort } : {}),
      model,
      workspace,
      ...(providerRoute === undefined ? {} : { providerRoute }),
      permissionMode,
      ...(options.title ? { title: options.title } : {}),
      ...(name ? { name } : {}),
      ...(options.sourceAgentId ? { sourceAgentId: options.sourceAgentId } : {}),
      ...(options.creatorAgentId ? { creatorAgentId: options.creatorAgentId } : {}),
      ...(options.parentAgentId ? { parentAgentId: options.parentAgentId } : {}),
      ...(group ? { group } : {}),
    })
    return this.snapshot(task)
  }

  private async spawnResolved(resolved: {
    readonly attempt?: number
    readonly signal?: AbortSignal
    readonly group?: SubAgentGroup
    readonly isolation?: 'worktree'
    readonly worktreeRef?: string
    readonly worktreeSource?: 'working-tree'
    readonly providerProfile?: string
    readonly reasoningEffort?: string
    readonly creatorAgentId?: string
    readonly definition: AgentDefinition
    readonly historySessionId?: string
    readonly input: string
    readonly model: string
    readonly workspace: string
    readonly providerRoute?: string
    readonly name?: string
    readonly parentAgentId?: string
    readonly permissionMode: PermissionMode
    readonly sourceAgentId?: string
    readonly taskId?: string
    readonly title?: string
  }): Promise<SubAgentTask> {
    const { definition, model, permissionMode } = resolved
    const isolation = resolved.isolation ?? definition.isolation
    if (isolation === 'worktree' && resolved.workspace !== normalizeWorkspace(this.opts.cwd, 'host workspace') && !this.hasWorkspaceWorktreeFactory) {
      throw new ValidationError('workspace', 'alternate workspaces require worktreeForWorkspace', resolved.workspace)
    }
    this.assertProviderRoute(resolved.providerProfile, model, resolved.providerRoute, resolved.sourceAgentId)
    const generation = this.generation
    resolved.signal?.throwIfAborted()
    const sourceClient = resolved.sourceAgentId ? this.opts.resolveSourceClient?.(resolved.sourceAgentId, model, resolved.providerProfile) : undefined
    if (!sourceClient) {
      if (resolved.providerProfile) await this.opts.validateProviderSelection?.(resolved.providerProfile, model, resolved.reasoningEffort, resolved.signal)
      else await this.opts.validateInheritedSelection?.(model, resolved.reasoningEffort, resolved.signal)
    }
    resolved.signal?.throwIfAborted()
    if (generation !== this.generation) throw new Error('Agent host changed during selection validation; retry the spawn')
    this.assertProviderRoute(resolved.providerProfile, model, resolved.providerRoute, resolved.sourceAgentId)
    const worktreeRef = parseWorktreeRef(resolved.worktreeRef)
    const worktreeSource = parseWorktreeSource(resolved.worktreeSource)
    if (worktreeSource && (worktreeRef || isolation !== 'worktree')) throw new ValidationError('worktree_source', 'requires isolation=worktree and no worktree_ref', worktreeSource)
    if (worktreeRef && isolation !== 'worktree') throw new ValidationError('worktree_ref', 'requires isolation=worktree', worktreeRef)
    const config = {
      ...(resolved.group ? { [SUBAGENT_GROUP_CONFIG_KEY]: resolved.group } : {}),
      ...(resolved.providerProfile ? { providerProfile: resolved.providerProfile } : {}),
      ...(resolved.reasoningEffort ? { reasoningEffort: resolved.reasoningEffort } : {}),
      model,
      _nativeSubagentWorkspace: resolved.workspace,
      ...(resolved.providerRoute === undefined ? {} : { _nativeSubagentProviderRoute: resolved.providerRoute }),
      permissionMode,
      _nativeSubagentHostGeneration: generation,
      ...(worktreeRef ? { _nativeSubagentWorktreeRef: worktreeRef } : {}),
      ...(worktreeSource ? { _nativeSubagentWorktreeSource: worktreeSource } : {}),
      ...(definition.allowedTools === null ? {} : { _toolsAllowed: [...definition.allowedTools] }),
      ...(definition.excludeTools.length ? { _toolsExcluded: [...definition.excludeTools] } : {}),
      ...(definition.tools.length ? { _toolsWhitelist: [...definition.tools] } : {}),
      ...(definition.promptMode ? { _agentPromptMode: definition.promptMode } : {}),
      ...(definition.skills?.length ? { _agentSkills: [...definition.skills] } : {}),
      ...(definition.maxTurns === undefined ? {} : { _agentMaxTurns: definition.maxTurns }),
    }
    const toolsets = subagentTools(this.opts.tools, config).map(t => t.function.name)
    const rules = Object.freeze([
      `permission:${permissionMode}`,
      'delegation:blocked',
      ...(isolation ? [`isolation:${isolation}`] : []),
      ...(definition.background ? ['background'] : []),
      ...(worktreeRef ? ['worktree-ref:' + worktreeRef] : []),
      ...(worktreeSource ? ['worktree-source:' + worktreeSource] : []),
    ])
    const parentKey = resolved.parentAgentId ?? resolved.creatorAgentId
    const childDepth = parentKey === undefined ? undefined : this.parentRunningChildDepth(parentKey)
    if (resolved.taskId && resolved.historySessionId && this.opts.transcriptStore) {
      this.historySessionIds.set(resolved.taskId, resolved.historySessionId)
    }
    const task = await this.manager.spawn({
      prompt: resolved.input,
      ...(resolved.title ? { title: resolved.title } : {}),
      ...(resolved.name ? { name: resolved.name } : {}),
      agentDefinition: definition,
      isolation,
      ...(resolved.sourceAgentId ? { sourceId: resolved.sourceAgentId } : {}),
      ...(resolved.creatorAgentId ? { creatorId: resolved.creatorAgentId } : {}),
      ...(resolved.parentAgentId ? { parentId: resolved.parentAgentId } : {}),
      ...(childDepth === undefined ? {} : { depth: childDepth }),
      ...(resolved.taskId ? { id: resolved.taskId } : {}),
      ...(resolved.attempt === undefined ? {} : { attempt: resolved.attempt }),
      model,
      rules,
      toolsets,
      config,
    })
    this.handles.set(task.id, {
      agentId: definition.name,
      closed: false,
      createdAt: new Date().toISOString(),
      creatorAgentId: resolved.creatorAgentId,
      generation,
      historySessionId: this.historySessionIds.get(task.id),
      lastInput: resolved.input,
      ...(resolved.group ? { group: resolved.group } : {}),
      parentAgentId: resolved.parentAgentId ?? resolved.creatorAgentId,
      permissionMode,
      promptProfile: definition.name,
      sourceAgentId: resolved.sourceAgentId,
    })
    return task
  }

  async retry(handleId: string | undefined, options: SubagentRetryOptions = {}): Promise<SpawnedAgentSnapshot> {
    const value = handleId?.trim()
    if (!value) throw new ValidationError('handle_id', 'spawned agent id or name is required', handleId)
    const info = this.manager.findTask(value)
    if (info === undefined) throw new ValidationError('handle_id', 'spawned agent not found', value)
    const previous = this.retryQueues.get(info.id)
    const admit = (joinExisting = false) => this.retryUnlocked(info.id, options, joinExisting && options.selection === undefined)
    const pending = previous ? previous.then(() => admit(true), () => admit()) : Promise.resolve().then(() => admit())
    this.retryQueues.set(info.id, pending)
    try { return await pending }
    finally { if (this.retryQueues.get(info.id) === pending) this.retryQueues.delete(info.id) }
  }

  private async retryUnlocked(handleId: string, options: SubagentRetryOptions, joinExisting: boolean): Promise<SpawnedAgentSnapshot> {
    const info = this.manager.findTask(handleId)
    if (info === undefined) throw new ValidationError('handle_id', 'spawned agent not found', handleId)
    if (this.invalidatedHandles.has(info.id)) {
      throw new ValidationError('handle_id', 'was invalidated when permissions were tightened; spawn a new agent under the current policy', info.id)
    }
    options.signal?.throwIfAborted()
    if (joinExisting || info.status === 'pending' || info.status === 'running') {
      if (options.selection) throw new ValidationError('selection', 'cannot reconfigure a running agent; wait for it to finish or stop it first', info.id)
      const live = this.manager.listTasks().find(c => c.id === info.id)
      if (live) return this.snapshot(live)
    }
    const metadata = this.handles.get(info.id)
    const historySessionId = this.historySessionIds.get(info.id) ?? metadata?.historySessionId
    if (historySessionId && this.opts.transcriptStore) this.historySessionIds.set(info.id, historySessionId)
    const taskRecord = this.manager.listRetryTasks().find(c => c.id === info.id)
    const workspace = taskRecord?.workspace ?? this.resolveWorkspace(taskRecord?.sourceAgentId)
    const input = options.message?.trim() || await this.continuationInput(historySessionId, metadata?.lastInput ?? '', workspace)
    let reconfigure: SubagentRetryConfiguration | undefined
    if (options.selection) {
      const savedSelection = this.manager.retryModelSelection(info.id)
      if (savedSelection === undefined) {
        throw new ValidationError('selection', 'cannot reconfigure an agent without its saved model/provider selection metadata', info.id)
      }
      reconfigure = await this.resolveRetrySelection(savedSelection, options.selection, taskRecord?.sourceAgentId, options.signal)
    }
    options.signal?.throwIfAborted()
    if (this.invalidatedHandles.has(info.id)) throw new ValidationError('handle_id', 'was invalidated while validating the provider selection', info.id)
    const pinnedMetadata = reconfigure && metadata ? { ...metadata, generation: reconfigure.hostGeneration } : undefined
    if (pinnedMetadata) this.handles.set(info.id, pinnedMetadata)
    let task: SubAgentTask
    try {
      const retried = await this.manager.retry(info.id, input, reconfigure)
      if (retried === undefined) {
        throw new ValidationError('handle_id', 'could not be retried because its runtime state never started or is gone; spawn a new agent instead', info.id)
      }
      task = retried
    } catch (error) {
      if (metadata && pinnedMetadata && this.handles.get(info.id) === pinnedMetadata) this.handles.set(info.id, metadata)
      throw error
    }
    this.pendingResume.delete(task.id)
    if (metadata) {
      this.handles.set(task.id, { ...metadata, closed: false, lastInput: input, generation: reconfigure?.hostGeneration ?? metadata.generation })
    }
    return this.snapshot(task)
  }

  private async resolveRetrySelection(
    previous: SubagentModelSelection,
    selection: SubagentModelSelection,
    sourceAgentId: string | undefined,
    signal?: AbortSignal,
  ): Promise<SubagentRetryConfiguration> {
    signal?.throwIfAborted()
    for (const [key, value] of Object.entries(selection)) {
      if (typeof value !== 'string' || !value.trim()) throw new ValidationError(key, 'must be a non-empty string', value)
    }
    const model = selection.model?.trim() ?? previous.model?.trim() ?? this.opts.model
    const requestedProfile = selection.providerProfile?.trim() ?? previous.providerProfile
    const sourceClient = sourceAgentId ? this.opts.resolveSourceClient?.(sourceAgentId, model, requestedProfile) : undefined
    const providerProfile = sourceClient ? sourceClient.profile : requestedProfile
    const reasoningEffort = selection.reasoningEffort?.trim() ?? previous.reasoningEffort
    if (!sourceClient) assertStaysLocal(this.opts, sourceAgentId, providerProfile, model)
    const providerRoute = this.captureProviderRoute(providerProfile, model, sourceAgentId)
    const hostGeneration = this.generation
    if (!sourceClient) {
      if (providerProfile) await this.opts.validateProviderSelection?.(providerProfile, model, reasoningEffort, signal)
      else await this.opts.validateInheritedSelection?.(model, reasoningEffort, signal)
    }
    signal?.throwIfAborted()
    if (hostGeneration !== this.generation) throw new Error('Agent host changed during selection validation; retry the resume')
    this.assertProviderRoute(providerProfile, model, providerRoute, sourceAgentId)
    return { model, providerProfile, reasoningEffort, providerRoute, hostGeneration }
  }

  async respawnRecovered(snapshot: SpawnedAgentSnapshot, input: string, mode: 'retry' | 'reset' = 'retry', options: SubagentRetryOptions = {}): Promise<SpawnedAgentSnapshot> {
    if (!this.opts.restoreModelCallScopes && snapshot.modelCallBindings?.length) {
      throw new ValidationError('task', 'Cannot restore delegated budget ownership in this host; dispatch new work from the parent session', snapshot.id)
    }
    const scopes = this.opts.restoreModelCallScopes?.(snapshot) ?? []
    for (const scope of scopes) scope.assertAdmission()
    const definition = this.resolveChildDefinition(snapshot.creatorAgentId, snapshot.promptProfile)
    if (!definition) {
      throw new ValidationError('subagent_type', `is not a registered agent profile; available profiles: ${visibleDefinitionNames(this.opts.agentDefinitions).join(', ') || '(none)'}`, snapshot.promptProfile)
    }
    const reconfigure = options.selection ? await this.resolveRetrySelection(snapshot, options.selection, snapshot.sourceAgentId, options.signal) : undefined
    const model = reconfigure?.model ?? (snapshot.model?.trim() || stringConfig(definition.model) || this.opts.model)
    const providerProfile = reconfigure ? reconfigure.providerProfile : snapshot.providerProfile
    const reasoningEffort = reconfigure ? reconfigure.reasoningEffort : snapshot.reasoningEffort
    const workspace = this.resolveRecoveredWorkspace(snapshot)
    const providerRoute = reconfigure ? reconfigure.providerRoute : providerRouteOf(snapshot)
    if (providerRoute === undefined && (this.opts.inheritedProviderRoute !== undefined || this.opts.resolveProviderRoute !== undefined || this.opts.resolveSourceClient !== undefined)) {
      throw new ValidationError('provider_route', 'cannot recover a child without its original provider route; dispatch new work under the current route', snapshot.id)
    }
    this.assertProviderRoute(providerProfile, model, providerRoute, snapshot.sourceAgentId)
    const requestedMode = snapshot.rules?.length ? permissionModeFromRules(snapshot.rules) : this.opts.permissionMode
    const permissionMode = delegatedPermissionExceeds(requestedMode, this.opts.permissionMode) ? this.opts.permissionMode : requestedMode
    const worktreeRefRule = snapshot.rules?.find(r => r.startsWith('worktree-ref:'))
    const task = await withCapturedModelCallScopes(scopes, () => this.spawnResolved({
      ...(options.signal ? { signal: options.signal } : {}),
      definition,
      ...(snapshot.rules?.includes('worktree-source:working-tree') ? { worktreeSource: 'working-tree' as const } : {}),
      ...(snapshot.rules?.includes('isolation:worktree') ? { isolation: 'worktree' as const } : {}),
      ...(worktreeRefRule ? { worktreeRef: worktreeRefRule.slice('worktree-ref:'.length) } : {}),
      input,
      model,
      workspace,
      ...(providerRoute === undefined ? {} : { providerRoute }),
      permissionMode,
      ...(mode === 'retry' ? { taskId: snapshot.id, attempt: (snapshot.attempt ?? 0) + 1 } : {}),
      ...(providerProfile ? { providerProfile } : {}),
      ...(reasoningEffort ? { reasoningEffort } : {}),
      ...(mode === 'retry' && snapshot.historySessionId ? { historySessionId: snapshot.historySessionId } : {}),
      ...(snapshot.name ? { name: snapshot.name } : {}),
      ...(snapshot.title ? { title: snapshot.title } : {}),
      ...(snapshot.creatorAgentId ? { creatorAgentId: snapshot.creatorAgentId } : {}),
      ...(snapshot.parentAgentId ? { parentAgentId: snapshot.parentAgentId } : {}),
      ...(snapshot.sourceAgentId ? { sourceAgentId: snapshot.sourceAgentId } : {}),
      ...(snapshot.group ? { group: snapshot.group } : {}),
    }))
    return this.snapshot(task)
  }

  async continuationInput(historySessionId: string | undefined, fallbackInput: string, workspace = this.opts.cwd): Promise<string> {
    const store = this.opts.transcriptStore
    if (!historySessionId || !store) return fallbackInput
    try {
      const transcript = await store.load(historySessionId, { currentProjectDirectory: workspace })
      if (transcript && transcript.messages.length > 0) return SUBAGENT_RETRY_CONTINUATION_PROMPT
    } catch { /* fall back to original prompt */ }
    return fallbackInput
  }

  continuationInputForSnapshot(snapshot: SpawnedAgentSnapshot): Promise<string> {
    return this.continuationInput(snapshot.historySessionId, snapshot.lastInput ?? '', this.resolveRecoveredWorkspace(snapshot))
  }

  private parentRunningChildDepth(parentKey: string): number | undefined {
    const direct = this.runningChildDepths.get(parentKey)
    if (direct) return direct.childDepth
    const runningIds = new Set([...this.runningChildDepths.values()].map(e => e.taskId))
    const candidates = new Set<string>()
    for (const t of this.manager.listTasks()) {
      if (runningIds.has(t.id) && (t.name === parentKey || t.agentDefName === parentKey)) candidates.add(t.id)
    }
    if (candidates.size !== 1) return undefined
    const [taskId] = candidates
    return taskId === undefined ? undefined : this.runningChildDepths.get(taskId)?.childDepth
  }

  invalidateHandlesExceeding(nextMode: PermissionMode): number {
    return this.invalidateMatching(m => m !== undefined && delegatedPermissionExceeds(m.permissionMode, nextMode))
  }
  invalidateAll(): number { return this.invalidateMatching(() => true) }
  invalidateSource(sourceAgentId: string): number {
    const source = sourceAgentId.trim()
    return source ? this.invalidateMatching((m, t) => (m?.sourceAgentId ?? (t.sourceId || undefined)) === source) : 0
  }

  interruptSource(sourceAgentId: string, only?: (task: SubAgentTask) => boolean): number {
    const source = sourceAgentId.trim()
    if (!source) return 0
    let cancelled = 0
    for (const task of this.manager.listTasks()) {
      const owner = this.handles.get(task.id)?.sourceAgentId ?? (task.sourceId || undefined)
      if (owner === source && (task.status === 'pending' || task.status === 'running') && (only === undefined || only(task)) && this.manager.cancel(task.id)) cancelled += 1
    }
    return cancelled
  }

  private invalidateMatching(predicate: (metadata: HandleMetadata | undefined, task: { id: string; sourceId?: string }) => boolean): number {
    let cancelled = 0
    for (const task of this.manager.listTasks()) {
      const metadata = this.handles.get(task.id)
      if (!predicate(metadata, task)) continue
      this.invalidatedHandles.add(task.id)
      this.pendingResume.delete(task.id)
      if (metadata) metadata.closed = true
      if ((task.status === 'pending' || task.status === 'running') && this.manager.cancel(task.id)) cancelled += 1
      this.historySessionIds.delete(task.id)
    }
    return cancelled
  }

  private resolveChildDefinition(creatorAgentId: string | undefined, requestedType: string): AgentDefinition | undefined {
    const defs = this.opts.agentDefinitions
    const creator = creatorAgentId?.trim()
    if (!creator) return defs.get(requestedType) ?? defs.get(canonicalProfileAlias(requestedType) ?? '')
    if (!defs.get(creator)) throw new ValidationError('creator_agent_id', 'is not a registered agent profile', creator)
    const catalog = subagentCatalogForAgent(defs, creator)
    const catalogName = Object.hasOwn(catalog, requestedType) ? requestedType : canonicalProfileAlias(requestedType)
    const ref = catalogName ? catalog[catalogName] : undefined
    if (!catalogName || !ref) {
      throw new ValidationError('subagent_type', `is not allowed by agent '${creator}'; allowed profiles: ${Object.keys(catalog).sort().join(', ') || '(none)'}`, requestedType)
    }
    const def = defs.get(ref.resolvedProfile ?? catalogName)
    if (!def) throw new ValidationError('subagent_type', `catalog entry '${catalogName}' for agent '${creator}' does not resolve to a registered profile`, requestedType)
    return def
  }

  private resolveWorkspace(sourceId: string | undefined): string {
    return normalizeWorkspace(sourceId?.trim() && this.opts.resolveSourceWorkspace ? this.opts.resolveSourceWorkspace(sourceId.trim()) : this.opts.cwd, 'source workspace')
  }

  private captureProviderRoute(profile: string | undefined, model: string, sourceId?: string): string | undefined {
    const source = sourceId ? this.opts.resolveSourceClient?.(sourceId, model, profile) : undefined
    const route = source?.route ?? (profile?.trim() ? this.opts.resolveProviderRoute?.(profile.trim(), model) : this.opts.inheritedProviderRoute)
    return route === undefined ? undefined : normalizeProviderRoute(route, 'provider route')
  }

  private assertProviderRoute(profile: string | undefined, model: string, expected: string | undefined, sourceId?: string): void {
    if (expected === undefined) return
    const current = this.captureProviderRoute(profile, model, sourceId)
    if (current === undefined || normalizeProviderRoute(current, 'provider route') !== expected) {
      throw new ValidationError('provider_route', 'provider route changed since this child was created; dispatch new work under the current route', { expected, current })
    }
  }

  private resolveRecoveredWorkspace(snapshot: SpawnedAgentSnapshot): string {
    if (snapshot.workspace !== undefined) {
      if (!snapshot.workspace) throw new ValidationError('workspace', 'persisted workspace is malformed; dispatch new work from the parent session', snapshot.workspace)
      return normalizeWorkspace(snapshot.workspace, 'persisted workspace')
    }
    return this.resolveWorkspace(snapshot.sourceAgentId)
  }

  async sendInput(handleId: string | undefined, options: SendAgentInputOptions): Promise<SpawnedAgentSnapshot> {
    const task = this.requireTask(handleId)
    const input = (options.message ?? options.taskDescription)?.trim()
    if (!input) throw new ValidationError('message', 'spawned agent input is required', input)
    if (this.invalidatedHandles.has(task.id)) throw new ValidationError('handle_id', 'was invalidated; spawn a new agent under the current policy', task.id)
    if (this.handles.get(task.id)?.closed && !this.pendingResume.has(task.id)) throw new ValidationError('handle_id', 'is closed; explicitly resume the agent before sending more work', task.id)
    if (this.pendingResume.delete(task.id)) {
      const replacement = await this.manager.reset(task.id, input)
      if (!replacement) throw new ValidationError('handle_id', 'could not restart spawned agent', task.id)
      const previous = this.handles.get(task.id)
      if (previous) {
        previous.closed = true
        this.historySessionIds.delete(task.id)
        this.handles.set(replacement.id, { ...previous, closed: false, historySessionId: this.historySessionIds.get(replacement.id), lastInput: input })
      }
      return this.snapshot(replacement)
    }
    if (!(await this.manager.sendMessage(task.id, input))) {
      if (task.status !== 'pending' && task.status !== 'running') return this.retry(task.id, { message: input })
      throw new ValidationError('handle_id', 'could not queue input while the agent is starting; retry the message after setup completes', task.id)
    }
    const metadata = this.handles.get(task.id)
    if (metadata) metadata.lastInput = input
    return this.snapshot(task)
  }

  async wait(targets: readonly string[], timeoutMs = 30_000): Promise<{ readonly completed: readonly SpawnedAgentSnapshot[]; readonly pending: readonly SpawnedAgentSnapshot[] }> {
    const result = await this.manager.waitAll(targets.map(t => this.requireTask(t).id), timeoutMs)
    return {
      completed: result.completed.map(s => this.snapshot(this.requireTask(s.id))),
      pending: result.pending.map(s => this.snapshot(this.requireTask(s.id))),
    }
  }

  resume(handleId: string): SpawnedAgentSnapshot {
    const task = this.requireTask(handleId)
    if (this.invalidatedHandles.has(task.id)) {
      throw new ValidationError('handle_id', 'was invalidated when permissions were tightened; spawn a new agent under the current policy', task.id)
    }
    this.pendingResume.add(task.id)
    const metadata = this.handles.get(task.id)
    if (metadata) metadata.closed = false
    return this.snapshot(task, 'idle')
  }

  close(handleId: string): SpawnedAgentSnapshot & { readonly previousStatus: SpawnedAgentStatus } {
    const task = this.requireTask(handleId)
    const previousStatus = spawnedStatus(task)
    this.manager.cancel(task.id)
    const metadata = this.handles.get(task.id)
    if (metadata) metadata.closed = true
    this.historySessionIds.delete(task.id)
    return { ...this.snapshot(task, 'closed'), previousStatus }
  }

  private requireTask(idOrName: string | undefined): SubAgentTask {
    const value = idOrName?.trim()
    const tasks = this.manager.listTasks()
    const task = value ? tasks.find(c => c.id === value || c.name === value) : tasks.filter(c => !this.handles.get(c.id)?.closed).at(-1)
    if (!task) throw new ValidationError('handle_id', 'spawned agent not found', value)
    return task
  }

  private snapshot(task: SubAgentTask, statusOverride?: SpawnedAgentStatus): SpawnedAgentSnapshot {
    const metadata = this.handles.get(task.id) ?? {
      agentId: task.agentDefName || task.name,
      closed: false,
      createdAt: new Date().toISOString(),
      creatorAgentId: task.creatorId || undefined,
      generation: this.generation,
      historySessionId: this.historySessionIds.get(task.id),
      lastInput: task.prompt,
      parentAgentId: task.parentId || undefined,
      permissionMode: permissionModeFromRules(task.rules),
      promptProfile: task.agentDefName || 'coder',
      sourceAgentId: task.sourceId || undefined,
    }
    this.handles.set(task.id, metadata)
    const status = statusOverride ?? spawnedStatus(task)
    return Object.freeze({
      agentId: metadata.agentId,
      ...(metadata.group ? { group: metadata.group } : {}),
      modelCallBindings: task.modelCallBindings,
      ...(task.providerRoute === undefined ? {} : { providerRoute: task.providerRoute }),
      ...(task.workspace === undefined ? {} : { workspace: task.workspace }),
      attempt: task.attempt,
      closed: metadata.closed || status === 'closed',
      createdAt: metadata.createdAt,
      ...(task.error ? { error: task.error } : {}),
      ...(metadata.historySessionId ? { historySessionId: metadata.historySessionId } : {}),
      id: task.id,
      ...(task.providerProfile ? { providerProfile: task.providerProfile } : {}),
      ...(task.reasoningEffort ? { reasoningEffort: task.reasoningEffort } : {}),
      ...(metadata.lastInput ? { lastInput: metadata.lastInput } : {}),
      ...(task.result === undefined ? {} : { lastOutput: task.result, completionSummary: task.result.slice(0, 500) }),
      name: task.name,
      title: task.title,
      ...(task.creatorId ? { creatorAgentId: task.creatorId } : {}),
      ...(task.parentId ? { parentAgentId: task.parentId } : {}),
      ...(task.model ? { model: task.model } : {}),
      rules: task.rules,
      toolsets: task.toolsets,
      ...(task.apiCalls === undefined ? {} : { apiCalls: task.apiCalls }),
      toolCalls: task.toolCallsCount,
      ...(task.inputTokens === undefined ? {} : { inputTokens: task.inputTokens }),
      ...(task.cacheReadTokens === undefined ? {} : { cacheReadTokens: task.cacheReadTokens }),
      ...(task.cacheCreationTokens === undefined ? {} : { cacheCreationTokens: task.cacheCreationTokens }),
      ...(task.outputTokens === undefined ? {} : { outputTokens: task.outputTokens }),
      ...(task.reasoningTokens === undefined ? {} : { reasoningTokens: task.reasoningTokens }),
      filesRead: Object.freeze([...task.readFiles].sort()),
      filesWritten: Object.freeze([...task.writtenFiles].sort()),
      promptProfile: metadata.promptProfile,
      queueSize: task.inboxSize,
      ...(metadata.sourceAgentId ? { sourceAgentId: metadata.sourceAgentId } : {}),
      status,
      updatedAt: new Date(task.lastActivityAt ?? Date.now()).toISOString(),
    })
  }
}

class RecoverableSubagentManagerPort implements SpawnedAgentManagerPort {
  private readonly recovered = new Map<string, SpawnedAgentSnapshot>()
  private readonly pendingRestart = new Set<string>()
  private readonly tombstones = new Set<string>()
  private readonly inputQueues = new Map<string, Promise<SpawnedAgentSnapshot>>()

  constructor(private readonly live: RichSubagentManagerPort) {}

  steer(handleId: string, message: string): boolean { return this.live.steer(handleId, message) }
  reconfigure(options: NativeSubagentHostOptions, generation: number): void { this.live.reconfigure(options, generation) }
  interruptSource(sourceAgentId: string, only?: (task: SubAgentTask) => boolean): number { return this.live.interruptSource(sourceAgentId, only) }
  invalidateHandlesExceeding(nextMode: PermissionMode): number { return this.live.invalidateHandlesExceeding(nextMode) }

  restoreSnapshots(snapshots: readonly SpawnedAgentSnapshot[]): number {
    const liveIds = new Set(this.live.listHandles().map(s => s.id))
    let restored = 0
    for (const s of snapshots) {
      if (liveIds.has(s.id) || this.recovered.has(s.id) || this.tombstones.has(s.id)) continue
      this.recovered.set(s.id, RECOVERED_TERMINAL_STATUSES.has(s.status)
        ? s
        : Object.freeze({ ...s, closed: false, error: DAEMON_RESTART_INTERRUPTION, queueSize: 0, status: 'interrupted', updatedAt: new Date().toISOString() }))
      restored += 1
    }
    return restored
  }

  listHandles(): SpawnedAgentSnapshot[] {
    const live = this.live.listHandles()
    const liveIds = new Set(live.map(s => s.id))
    return [...live, ...[...this.recovered.values()].filter(s => !liveIds.has(s.id))]
      .sort((a, b) => a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id))
  }

  async spawn(options: SpawnAgentOptions = {}): Promise<SpawnedAgentSnapshot> {
    const nickname = options.nickname?.trim()
    if (nickname && [...this.recovered.values()].some(s => !s.closed && s.name === nickname)) {
      throw new ValidationError('nickname', 'already identifies a spawned agent', nickname)
    }
    return this.live.spawn(options)
  }

  async sendInput(handleId: string | undefined, options: SendAgentInputOptions): Promise<SpawnedAgentSnapshot> {
    const id = this.findLive(handleId)?.id ?? this.findRecovered(handleId)?.id ?? handleId ?? ''
    const previous = this.inputQueues.get(id)
    const deliver = () => this.deliverInput(handleId, options)
    const pending = previous ? previous.then(deliver, deliver) : Promise.resolve().then(deliver)
    this.inputQueues.set(id, pending)
    try { return await pending }
    finally { if (this.inputQueues.get(id) === pending) this.inputQueues.delete(id) }
  }

  private async deliverInput(handleId: string | undefined, options: SendAgentInputOptions): Promise<SpawnedAgentSnapshot> {
    if (this.findLive(handleId)) return this.live.sendInput(handleId, options)
    const recovered = this.findRecovered(handleId)
    if (!recovered) return this.live.sendInput(handleId, options)
    const input = (options.message ?? options.taskDescription)?.trim()
    if (!input) throw new ValidationError('message', 'spawned agent input is required', input)
    if (!this.pendingRestart.has(recovered.id)) {
      if (recovered.closed) throw new ValidationError('handle_id', 'is closed; explicitly resume the agent before sending more work', recovered.id)
      return this.retry(recovered.id, { message: input })
    }
    this.pendingRestart.delete(recovered.id)
    const replacement = await this.live.respawnRecovered(recovered, input, 'reset').catch(err => { this.pendingRestart.add(recovered.id); throw err })
    this.recovered.delete(recovered.id)
    this.pendingRestart.delete(recovered.id)
    this.tombstones.add(recovered.id)
    return replacement
  }

  async wait(targets: readonly string[], timeoutMs = 30_000): Promise<{ readonly completed: readonly SpawnedAgentSnapshot[]; readonly pending: readonly SpawnedAgentSnapshot[] }> {
    const active: string[] = []
    const archived: SpawnedAgentSnapshot[] = []
    for (const target of targets) {
      const live = this.findLive(target)
      if (live) { active.push(live.id); continue }
      const recovered = this.findRecovered(target)
      if (!recovered) throw new ValidationError('handle_id', 'spawned agent not found', target)
      archived.push(recovered)
    }
    const liveResult = active.length ? await this.live.wait(active, timeoutMs) : { completed: [], pending: [] }
    return Object.freeze({ completed: Object.freeze([...liveResult.completed, ...archived]), pending: Object.freeze([...liveResult.pending]) })
  }

  resume(handleId: string): SpawnedAgentSnapshot {
    if (this.findLive(handleId)) return this.live.resume(handleId)
    const recovered = this.findRecovered(handleId)
    if (!recovered) return this.live.resume(handleId)
    this.pendingRestart.add(recovered.id)
    return Object.freeze({ ...recovered, closed: false, status: 'idle' })
  }

  async retry(handleId: string | undefined, options: SubagentRetryOptions = {}): Promise<SpawnedAgentSnapshot> {
    if (options.sourceAgentId !== undefined) {
      const identities = new Map([...this.recovered.values(), ...this.live.listRetryTasks()].map(t => [t.id, t]))
      handleId = resolveOwnedSubagentRetry([...identities.values()], handleId, options.sourceAgentId).id
    }
    if (this.findLive(handleId)) return this.live.retry(handleId, options)
    const recovered = this.findRecovered(handleId)
    if (!recovered) return this.live.retry(handleId, options)
    const input = options.message?.trim() || await this.live.continuationInputForSnapshot(recovered)
    if (!input.trim()) throw new ValidationError('handle_id', 'has no recorded input or persisted conversation to resume from', recovered.id)
    const replacement = await this.live.respawnRecovered(recovered, input, 'retry', options)
    this.recovered.delete(recovered.id)
    this.pendingRestart.delete(recovered.id)
    return replacement
  }

  close(handleId: string): SpawnedAgentSnapshot & { readonly previousStatus: SpawnedAgentStatus } {
    if (this.findLive(handleId)) return this.live.close(handleId)
    const recovered = this.findRecovered(handleId)
    if (!recovered) return this.live.close(handleId)
    const closed = Object.freeze({ ...recovered, closed: true, status: 'closed' as const, updatedAt: new Date().toISOString() })
    this.recovered.set(recovered.id, closed)
    this.pendingRestart.delete(recovered.id)
    return Object.freeze({ ...closed, previousStatus: recovered.status })
  }

  invalidateAll(): number {
    const cancelled = this.live.invalidateAll()
    for (const s of this.recovered.values()) this.close(s.id)
    return cancelled
  }

  invalidateSource(sourceAgentId: string): number {
    const cancelled = this.live.invalidateSource(sourceAgentId)
    for (const s of this.recovered.values()) if (s.sourceAgentId === sourceAgentId) this.close(s.id)
    return cancelled
  }

  private findLive(idOrName: string | undefined): SpawnedAgentSnapshot | undefined {
    const target = idOrName?.trim()
    return target ? this.live.listHandles().find(s => s.id === target || s.name === target) : undefined
  }

  private findRecovered(idOrName: string | undefined): SpawnedAgentSnapshot | undefined {
    const target = idOrName?.trim()
    return target ? this.recovered.get(target) ?? [...this.recovered.values()].find(s => s.name === target) : undefined
  }
}

function assertExpectedRoute(expected: string | undefined, current: string | undefined): void {
  if (expected !== undefined && current !== expected) {
    throw new ValidationError('provider_route', 'provider route changed before child execution; dispatch new work under the current route', { expected, current })
  }
}

function applyProviderOverlay(
  options: NativeSubagentHostOptions,
  overlay: Pick<NativeSubagentHostOptions, 'llm' | 'contextLimit' | 'maxTokens' | 'maxOutputTokens' | 'temperature' | 'topK' | 'topP' | 'recoverEngine'>,
): NativeSubagentHostOptions {
  // The parent's engine recovery belongs to the parent's route; a child keeps only its own profile's.
  const { maxTokens: _m, maxOutputTokens: _o, contextLimit: _c, temperature: _t, topK: _k, topP: _p, recoverEngine: _r, ...shared } = options
  return { ...shared, ...overlay }
}

/** A helper on a cloud model would take what the chat hands it off this computer. */
function assertStaysLocal(options: Pick<NativeSubagentHostOptions, 'staysLocal' | 'trustOfProfile'>, sourceId: string | undefined, profile: string | undefined, model: string): void {
  if (!sourceId || !options.staysLocal?.(sourceId) || options.trustOfProfile?.(profile, model) === 'local') return
  throw new ValidationError('model', 'runs in the cloud, and this chat stays on this computer. Leave out model, provider_profile and intelligence to use the chat\'s own model, or ask the person to send the chat to the cloud model first', model)
}

async function runNativeSubagent(
  request: SubagentTaskRunRequest,
  options: NativeSubagentHostOptions,
  conversations: SubagentConversationPersistence,
  persistedHistorySessionId: string | undefined,
  runningChildDepths: Map<string, { readonly childDepth: number; readonly taskId: string }>,
  privateWork: Map<string, PrivateWork & { readonly source: string }>,
): Promise<{ readonly content: string }> {
  const model = request.task.model.trim() || stringConfig(request.config.model) || options.model
  const providerProfile = stringConfig(request.config.providerProfile)
  const expectedRoute = providerRouteFromConfig(request.config)
  const sourceClient = request.task.sourceId ? options.resolveSourceClient?.(request.task.sourceId, model, providerProfile || undefined) : undefined
  assertExpectedRoute(expectedRoute, sourceClient?.route ?? (providerProfile ? options.resolveProviderRoute?.(providerProfile, model) : options.inheritedProviderRoute))
  request.cancelSignal.throwIfAborted()
  // Every run passes here, also one that a message, a retry or a restart starts again.
  if (!sourceClient) assertStaysLocal(options, request.task.sourceId, providerProfile || undefined, model)
  if (sourceClient) {
    options = applyProviderOverlay(options, sourceClient)
  } else {
    const effort = stringConfig(request.config.reasoningEffort) || undefined
    if (providerProfile) {
      await options.validateProviderSelection?.(providerProfile, model, effort, request.cancelSignal)
      request.cancelSignal.throwIfAborted()
      assertExpectedRoute(expectedRoute, options.resolveProviderRoute?.(providerProfile, model))
      if (!options.resolveProviderProfile) throw new Error('This host cannot route per-agent provider profiles')
      options = applyProviderOverlay(options, options.resolveProviderProfile(providerProfile, model, expectedRoute))
    } else {
      await options.validateInheritedSelection?.(model, effort, request.cancelSignal)
      request.cancelSignal.throwIfAborted()
      assertExpectedRoute(expectedRoute, options.inheritedProviderRoute)
    }
  }

  const usageProfile = sourceClient?.profile ?? (providerProfile || undefined)
  const permissionMode = permissionModeConfig(request.config.permissionMode, options.permissionMode)
  const screen = request.task.sourceId && permissionMode !== 'plan'
    ? options.childComputerBroker?.(request.task.sourceId, persistedHistorySessionId ?? request.task.id) : undefined
  const permissionBroker: PermissionBroker | undefined = permissionMode === 'auto' || screen
    ? { request: async (req, signal) => {
        if (screen && req.toolCall.function.name === 'computer_use') return screen.request(req, signal)
        return permissionMode === 'auto' && DELEGATED_PROJECT_MEMORY_WRITES.has(req.toolCall.function.name) && req.inputs.scope === 'project' ? 'approve' : 'reject'
      } }
    : undefined
  const policyTools = subagentTools(options.tools, request.config)
  const cwd = request.worktree?.path || options.cwd
  const boundaryRoot = request.task.sourceId ? options.resolveSourceWorkspace?.(request.task.sourceId) ?? options.cwd : options.cwd
  const boundary = options.dataBoundaryFor?.(boundaryRoot)
  const childTrust: DataTrust = boundary ? options.trustOfProfile?.(usageProfile, model) ?? 'cloud' : 'local'
  const notesStayHere = boundary?.wholeWorkspacePrivate === true && childTrust === 'cloud'
  const parentTrust: DataTrust = !boundary ? 'local' : !request.task.parentId && request.task.sourceId ? options.sourceTrust?.(request.task.sourceId) ?? 'cloud' : 'cloud'
  // A cloud model leads and this agent does the part that stays here: a person waits on the slow model of this computer.
  const privateHelper = boundary !== undefined && childTrust === 'local' && parentTrust === 'cloud'
  const lean = !privateHelper && options.promptProfileFor?.(model) === 'lean'
  // Lean children get the shared core-plus-loaded surface; the catalog lists only tools their policy admits.
  const leanSurface = lean ? leanToolSurface(policyTools, [], { userRequest: request.prompt }) : undefined
  const tools = privateHelper ? privateHelperTools(policyTools, request.prompt) : leanSurface ? leanSurface.tools : policyTools
  const runSafety = request.task.sourceId ? await options.runSafetyFor?.(request.task.sourceId, boundaryRoot) : undefined
  const forParent = (text: string): string => boundary
    ? boundary.filterSubagentResult(text, { childAgentId: request.task.id, childTrust, parentTrust, ...(request.task.parentId ? { parentAgentId: request.task.parentId } : {}) }).text
    : text

  const conversation: SubagentConversationContext = {
    agentId: request.task.agentDefName || request.task.id,
    ...(request.task.creatorId ? { creatorAgentId: request.task.creatorId } : {}),
    cwd,
    handleId: request.task.id,
    historySessionId: persistedHistorySessionId ?? request.task.id,
    model,
    ...(request.task.parentId ? { parentAgentId: request.task.parentId } : {}),
    ...(request.task.sourceId ? { parentSessionId: request.task.sourceId } : {}),
    permissionCeiling: options.permissionMode,
    permissionMode,
    profile: request.task.agentDefName || 'coder',
    projectRoot: options.cwd,
    rules: request.task.rules,
    title: request.task.title,
    toolsAllowed: stringList(request.config._toolsAllowed),
    toolsExcluded: stringList(request.config._toolsExcluded),
    toolsWhitelist: stringList(request.config._toolsWhitelist),
    toolsets: request.task.toolsets,
  }
  const releaseConversation = claimSubagentConversation(conversation.historySessionId)
  let state: AgentState
  try { state = await conversations.stateFor(conversation) }
  catch (error) { releaseConversation(); throw error }
  state.metadata.project_root = options.cwd

  const compactionInput: ChildCompactionRequest = { conversation, conversations, model, options, request, state }
  await compactChildConversation(compactionInput)
  runningChildDepths.set(request.task.id, { childDepth: request.depth, taskId: request.task.id })
  const source = request.task.sourceId
  if (privateHelper && source) {
    const files = filesNamedIn(request.prompt, cwd).filter(file => boundary.keptFromCloud(resolve(cwd, file), chatAgent(source)))
    privateWork.set(request.task.id, { id: request.task.id, title: request.task.title, startedAt: Date.now(), files, source })
  }

  const ownSteps = request.config._agentMaxTurns, maxSteps = typeof ownSteps === 'number' ? ownSteps : privateHelper ? PRIVATE_HELPER_MAX_STEPS : undefined
  const start = privateHelper && options.toolExecutor ? helperStart(request.prompt, cwd, tools.map(t => t.function.name)) : undefined, userMessage = start?.message ?? request.prompt
  let output = ''
  const previousMessageCount = state.messages.length
  const previousTurnCount = state.turnCount
  let lastCheckpointAt = Date.now()
  let partialAssistantContent = ''
  let partialAssistantThinking = ''
  let partialBaseMessageCount = state.messages.length
  let partialCheckpointed = false

  try {
    try {
      const preloadedSkills = stringList(request.config._agentSkills).map(name => {
        const skill = options.skillRegistry?.get(name)
        if (!skill) throw new ValidationError('skills', `preloaded skill '${name}' is unavailable; inspect /skills diagnostics`, name)
        return skillPromptSection(skill)
      })
      // An agent the person wrote keeps its own instructions; the built-in ones are about code, which this is not.
      const ownPrompt = ['user', 'project', 'plugin'].includes(options.agentDefinitions.get(request.task.agentDefName ?? '')?.source ?? '') ? request.systemPrompt : ''
      const basePrompt = privateHelper
        ? [privateHelperPrompt({ cwd, date: localDay(new Date()), toolNames: tools.map(t => t.function.name) }), ownPrompt].filter(Boolean).join('\n\n')
        : lean
        ? [buildLeanSystemPrompt({ cwd, model, documentFolder: !isCodeProjectFolder(cwd), date: localDay(new Date()), toolNames: tools.map(t => t.function.name), loadableToolNames: leanSurface?.loadableNames ?? [], projectInstructions: notesStayHere ? undefined : await readLeanProjectInstructions(cwd) }), request.systemPrompt].filter(Boolean).join('\n\n')
        : (await bootstrap({
            ...(request.config._agentPromptMode === 'replace' ? { baseSystemPrompt: request.systemPrompt } : {}),
            cwd, documentFolder: !isCodeProjectFolder(cwd), ...(notesStayHere ? NO_PROJECT_CONTEXT : {}),
            subagents: bootstrapSubagentsForAgent(options.agentDefinitions, request.task.agentDefName),
            // The skills index tells the child to use SkillTool, so only children that can call it get it.
            ...(options.skills && tools.some(t => t.function.name === 'SkillTool') ? { skills: options.skills } : {}),
            model,
            tools,
          })).systemPrompt
      const maxTokens = options.maxTokens ?? options.maxOutputTokens?.(model)
      let leanRoundNames: readonly string[] = tools.map(t => t.function.name)
      const childSystemPrompt = lean || privateHelper
        ? [basePrompt, ...preloadedSkills].filter(Boolean).join('\n\n')
        : [basePrompt, ...(request.config._agentPromptMode === 'replace' ? [] : [request.systemPrompt]), ...preloadedSkills].filter(Boolean).join('\n\n')
      const events = runTurn({
        agentId: request.task.agentDefName || request.task.id,
        ...(maxTokens === undefined ? {} : { maxTokens }),
        ...(maxSteps === undefined ? {} : { maxModelTurns: maxSteps }),
        model,
        ...(privateHelper ? { thinking: PRIVATE_HELPER_THINKING, replyBudget: PRIVATE_HELPER_REPLY_BUDGET } : stringConfig(request.config.reasoningEffort) ? { thinking: { effort: stringConfig(request.config.reasoningEffort) } } : {}),
        permissionMode,
        sessionId: conversation.historySessionId,
        state,
        systemPrompt: childSystemPrompt,
        ...(options.temperature === undefined ? {} : { temperature: options.temperature }),
        ...(options.topK === undefined ? {} : { topK: options.topK }),
        tools,
        ...(options.topP === undefined ? {} : { topP: options.topP }),
        userMessage,
      }, {
        unfinishedReply: usage => recordSubagentUsage(usage.model, usage, request, usageProfile),
        drainSteer: () => request.drainSteer(),
        ...childMidTurnCompaction(compactionInput, childSystemPrompt, tools),
        ...(lean ? {
          // Rebuilt each round from the child's policy-filtered tools so a searched tool arrives with its full schema.
          refreshTools: (current: readonly ToolDefinition[] | undefined) => {
            const permitted = options.currentTools ? subagentTools(options.currentTools(), request.config) : policyTools
            return withPluginTools(leanToolSurface(permitted, leanLoadedToolNames(state.messages), { userRequest: request.prompt }).tools, permitted.filter(t => isPluginToolName(t.function.name))) ?? current
          },
          onRoundTools: (visible: readonly ToolDefinition[] | undefined) => { leanRoundNames = (visible ?? []).map(t => t.function.name) },
          toolSearchScope: () => {
            const permitted = subagentTools(options.currentTools?.() ?? options.tools, request.config)
            return { callable: new Set(permitted.map(t => t.function.name)), mode: 'code', loadable: leanToolSurface(permitted).loadableNames }
          },
        } : options.currentTools && !privateHelper ? {
          refreshTools: (current: readonly ToolDefinition[] | undefined) => withPluginTools(
            current,
            subagentTools(options.currentTools!().filter(t => isPluginToolName(t.function.name)), request.config),
          ),
        } : {}),
        llm: start ? startingWith(options.llm, start) : options.llm,
        // A child on Xerxes's own local engine gets it back after a crash or a
        // failed GPU backend, as the main turn does, instead of failing its task.
        ...(options.recoverEngine === undefined ? {} : { recoverEngine: options.recoverEngine }),
        ...(permissionBroker === undefined ? {} : { permissionBroker }),
        ...(boundary ? { dataBoundary: subagentBoundaryPort(boundary, childTrust, request.task.id, cwd, request.task.sourceId ? chatAgent(request.task.sourceId) : undefined) } : {}),
        ...(runSafety ? { runSafety } : {}),
        // Hosts without an executor cannot run any tool call, so there is nothing for loadHidden to widen.
        toolExecutor: lean && options.toolExecutor ? {
          execute: (call, context, signal) => options.toolExecutor!.execute(call, call.function.name === 'ToolSearchTool' ? { ...context, visibleToolNames: leanRoundNames, loadHidden: true } : context, signal),
        } : options.toolExecutor,
      }, request.cancelSignal)

      const iterator = events[Symbol.asyncIterator]()
      let terminalFailure: Error | undefined
      try {
        const firstEventPromise = iterator.next()
        void firstEventPromise.catch(() => undefined)
        for (let i = 0; i < 16 && state.turnCount === previousTurnCount; i += 1) await Promise.resolve()
        if (state.turnCount > previousTurnCount) {
          await conversations.save(conversation, state, 'running')
          partialBaseMessageCount = state.messages.length
        }
        const checkpoint = async (event: StreamEvent): Promise<void> => {
          if (state.messages.length !== partialBaseMessageCount) {
            partialAssistantContent = ''
            partialAssistantThinking = ''
            partialBaseMessageCount = state.messages.length
            partialCheckpointed = false
          }
          const visibleText = reportNativeSubagentEvent(event, request, usageProfile)
          if (event.type === 'turn_done' && event.reason && event.reason !== 'completed' && event.reason !== 'objective_verified') {
            terminalFailure = new Error(
              event.reason === 'tool_budget_exhausted' && maxSteps !== undefined
                ? `Subagent reached maxTurns=${maxSteps}. Output is partial; resume this agent to continue.`
                : event.reason === 'context_overflow'
                  ? 'Subagent provider context window was exhausted'
                  : event.reason === 'provider_failed'
                    ? (sourceClient ? 'Subagent local provider request failed. Check the parent session local connection and authorization before retrying.' : 'Subagent provider request failed')
                    : `Subagent stopped before completion: ${event.reason}`,
            )
          }
          output += visibleText
          if (event.type === 'text') partialAssistantContent += visibleText
          if (event.type === 'thinking') partialAssistantThinking += event.text
          const now = Date.now()
          const timed = (event.type === 'text' || event.type === 'thinking') && (!partialCheckpointed || now - lastCheckpointAt >= 1_000)
          const committed = event.type === 'permission_request' || event.type === 'tool_start' || event.type === 'tool_end'
          if (committed || timed) {
            await conversations.save(conversation, state, 'running', undefined, timed && !committed ? { content: partialAssistantContent, thinking: partialAssistantThinking } : undefined)
            lastCheckpointAt = now
            if (timed) partialCheckpointed = true
          }
        }
        const firstEvent = await firstEventPromise
        if (!firstEvent.done) await checkpoint(firstEvent.value)
        for await (const event of iterator) await checkpoint(event)
        if (terminalFailure) throw new IncompleteSubagentTurnError(terminalFailure.message, forParent(output))
        await conversations.save(conversation, state, request.cancelSignal.aborted ? 'cancelled' : 'completed')
      } finally {
        await iterator.return(undefined)
      }
    } catch (error) {
      if (!state.messages.slice(previousMessageCount).some(m => m.role === 'user' && m.content === userMessage)) {
        state.messages.push({ role: 'user', content: userMessage })
      }
      if (state.turnCount === previousTurnCount) state.turnCount = previousTurnCount + 1
      try {
        await conversations.save(
          conversation,
          state,
          request.cancelSignal.aborted ? 'cancelled' : 'error',
          error,
          state.messages.length === partialBaseMessageCount ? { content: partialAssistantContent, thinking: partialAssistantThinking } : undefined,
        )
      } catch (persistenceError) {
        throw new AggregateError([error, persistenceError], 'Subagent run failed and its conversation could not be persisted')
      }
      throw error
    }
    return { content: forParent(latestAssistantText(state.messages) || output) }
  } finally {
    runningChildDepths.delete(request.task.id)
    privateWork.delete(request.task.id)
    await options.disposeProcessOwner?.(conversation.historySessionId).catch(error => {
      console.warn(`Could not stop background processes of subagent ${request.task.id}: ${errorText(error)}`)
    })
    releaseConversation()
  }
}

interface ChildCompactionRequest {
  readonly conversation: SubagentConversationContext
  readonly conversations: SubagentConversationPersistence
  readonly model: string
  readonly options: NativeSubagentHostOptions
  readonly request: SubagentTaskRunRequest
  readonly state: AgentState
}

function childCompactionThreshold(options: NativeSubagentHostOptions, model: string): { contextLimit: number | undefined; thresholdTokens: number } {
  const contextLimit = options.contextLimit?.(model)
  const thresholdTokens = compactionThresholdTokens(
    effectiveContextLimit({
      ...(contextLimit === undefined ? {} : { contextLimit }),
      ...(options.maxTokens === undefined ? {} : { requestedOutputTokens: options.maxTokens }),
    }),
    options.autoCompactThreshold ?? DEFAULT_AUTO_COMPACT_THRESHOLD,
  )
  return { contextLimit, thresholdTokens }
}

function recordChildCompactionState(state: AgentState, historySessionId: string, stamp: CompactionStamp): void {
  state.metadata = { ...state.metadata }
  recordCompaction(state.metadata, stamp)
  fileStateTracker.clearSession(historySessionId)
  state.metadata[FILE_READS_METADATA_KEY] = []
}

async function compactChildConversation(input: ChildCompactionRequest): Promise<void> {
  const { conversation, conversations, model, options, request, state } = input
  if (state.messages.length < 2) return
  const { thresholdTokens } = childCompactionThreshold(options, model)
  if (thresholdTokens <= 0) return
  try {
    const archivePath = childArchivePath(options.transcriptStore, conversation.historySessionId)
    const outcome = await compactMessagesIfNeeded({
      ...(archivePath === undefined ? {} : { archivePath }),
      completion: compactionCompletionPort(options.llm, model),
      messages: state.messages as unknown as ContextMessage[],
      model,
      reason: 'subagent',
      thresholdTokens,
    })
    if (!outcome.compacted) return
    state.messages.splice(0, state.messages.length, ...(outcome.messages as unknown as ChatMessage[]))
    recordChildCompactionState(state, conversation.historySessionId, outcome.stamp)
    await conversations.save(conversation, state, 'running')
    publishChildCompaction(options.eventBus, request, outcome.stamp)
  } catch (error) {
    console.warn(`Could not compact subagent ${request.task.id}: ${errorText(error)}`)
  }
}

function childMidTurnCompaction(
  input: ChildCompactionRequest,
  systemPrompt: string,
  tools: readonly ToolDefinition[],
): { contextCompactionDue?: (messages: readonly ChatMessage[], observedPromptTokens?: number) => boolean; reduceContext?: ContextReducer; roundOutputRoom?: () => number | undefined } {
  const { conversation, conversations, model, options, request, state } = input
  const { contextLimit, thresholdTokens } = childCompactionThreshold(options, model)
  if (thresholdTokens <= 0) return {}
  const calibration = promptCalibration()
  let projectedPrompt: number | undefined
  return {
    roundOutputRoom: () => contextLimit !== undefined && projectedPrompt !== undefined ? contextLimit - projectedPrompt : undefined,
    contextCompactionDue: (messages, observedPromptTokens) => {
      const projected = calibration.project(
        estimateContextTokens(messages as unknown as Record<string, unknown>[], {
          model,
          ...(systemPrompt ? { systemPrompt } : {}),
          toolSchemas: tools as unknown as Record<string, unknown>[],
        }),
        observedPromptTokens,
      )
      projectedPrompt = projected
      const last = messages.at(-1)
      return Boolean(last && last.role !== 'user' && last.role !== 'system' && projected >= thresholdTokens)
    },
    reduceContext: async (messages, signal) => {
      const archivePath = childArchivePath(options.transcriptStore, conversation.historySessionId)
      const outcome = await compactMessagesIfNeeded({
        ...(archivePath === undefined ? {} : { archivePath }),
        completion: compactionCompletionPort(options.llm, model, undefined, signal),
        messages: messages as unknown as ContextMessage[],
        model,
        reason: 'subagent',
      })
      if (!outcome.compacted) return { messages, tokensFreed: 0 }
      recordChildCompactionState(state, conversation.historySessionId, outcome.stamp)
      publishChildCompaction(options.eventBus, request, outcome.stamp)
      await conversations.save(conversation, { ...state, messages: outcome.messages as unknown as ChatMessage[] }, 'running')
      return { messages: outcome.messages as unknown as ChatMessage[], tokensFreed: Math.max(0, outcome.stamp.tokens_before - outcome.stamp.tokens_after) }
    },
  }
}

function childArchivePath(store: DaemonTranscriptStore | undefined, historySessionId: string): string | undefined {
  return store && looksLikeSessionId(historySessionId) ? precompactArchivePath(store.pathFor(historySessionId)) : undefined
}

function publishChildCompaction(bus: DaemonSubagentEventBus, request: SubagentTaskRunRequest, stamp: CompactionStamp): void {
  const sourceId = request.task.sourceId
  if (!sourceId) return
  bus.publish(sourceId, {
    type: 'subagent_event',
    payload: {
      agent_id: request.task.id,
      agent_name: request.task.agentDefName || request.task.name,
      creator_id: request.task.creatorId || null,
      depth: request.task.depth,
      goal: request.task.prompt,
      parent_id: request.task.parentId || null,
      subagent_type: request.task.agentDefName || request.task.name,
      title: request.task.title,
      event: { type: 'text_part', payload: { text: `context compacted: ${stamp.tokens_before} → ${stamp.tokens_after} tokens (${stamp.messages_summarized} message(s) summarized)` } },
    },
  })
}

function recordSubagentUsage(model: string, usage: TokenUsage, request: SubagentTaskRunRequest, profile?: string): void {
  recordModelUsage({
    model, profile, ...(request.task.sourceId ? { session: request.task.sourceId } : {}), role: 'subagent',
    inputTokens: usage.inputTokens, outputTokens: usage.outputTokens, cacheReadTokens: usage.cacheReadTokens, cacheWriteTokens: usage.cacheCreationTokens,
  })
}

function reportNativeSubagentEvent(event: StreamEvent, request: SubagentTaskRunRequest, profile?: string): string {
  if (event.type === 'text') { request.report.text(event.text); return event.text }
  if (event.type === 'thinking') { request.report.thinking(event.text); return '' }
  if (event.type === 'tool_start') {
    request.report.toolStart({ inputs: event.call.function.arguments, name: event.call.function.name, toolCallId: event.call.id })
    return ''
  }
  if (event.type === 'tool_end') {
    request.report.toolEnd({ durationMs: event.result.durationMs, name: event.result.name, permitted: event.result.permitted, result: event.result.result, toolCallId: event.result.toolCallId })
    return ''
  }
  if (event.type === 'usage_update') {
    recordSubagentUsage(event.model, event.usage, request, profile)
    request.report.usage({
      model: event.model,
      inputTokens: event.cumulative.inputTokens,
      outputTokens: event.cumulative.outputTokens,
      ...(event.cumulative.cacheReadTokens === undefined ? {} : { cacheReadTokens: event.cumulative.cacheReadTokens }),
      ...(event.cumulative.cacheCreationTokens === undefined ? {} : { cacheCreationTokens: event.cumulative.cacheCreationTokens }),
      ...(event.cumulative.reasoningTokens === undefined ? {} : { reasoningTokens: event.cumulative.reasoningTokens }),
    })
  } else if (event.type === 'turn_done') {
    request.report.usage({
      ...(event.apiCallsCount === undefined ? {} : { apiCalls: event.apiCallsCount }),
      model: event.model,
      toolCalls: event.toolCallsCount,
      ...(event.usageComplete ? {
        inputTokens: event.usage.inputTokens,
        outputTokens: event.usage.outputTokens,
        ...(event.usage.cacheReadTokens === undefined ? {} : { cacheReadTokens: event.usage.cacheReadTokens }),
        ...(event.usage.cacheCreationTokens === undefined ? {} : { cacheCreationTokens: event.usage.cacheCreationTokens }),
        ...(event.usage.reasoningTokens === undefined ? {} : { reasoningTokens: event.usage.reasoningTokens }),
      } : {}),
    })
  }
  return ''
}

function subagentTools(definitions: readonly ToolDefinition[], config: Readonly<Record<string, unknown>>): ToolDefinition[] {
  const whitelist = stringList(config._toolsWhitelist)
  const allowed = stringList(config._toolsAllowed)
  const excluded = new Set(stringList(config._toolsExcluded))
  return definitions.filter(d => {
    const name = d.function.name
    if (SUBAGENT_BLOCKED_TOOLS.has(name) || excluded.has(name) || isGoogleToolName(name)) return false
    if (whitelist.length && !toolListAdmits(whitelist, name)) return false
    return !Array.isArray(config._toolsAllowed) || toolListAdmits(allowed, name)
  })
}

export function daemonEventFromSubagent(event: SubAgentEvent, historySessionId: string | undefined): DaemonEvent | undefined {
  const isLifecycle = event.type === 'spawn' || event.type === 'done' || event.type === 'cancelled'
  const includeFiles = isLifecycle || (event.type === 'tool_end' && (event.filesRead.length > 0 || event.filesWritten.length > 0))
  const base = {
    agent_id: event.taskId,
    agent_name: event.agent,
    ...(event.group ? { group: { ...event.group } } : {}),
    title: event.title,
    creator_id: event.creatorId || null,
    depth: event.depth,
    ...(includeFiles ? { files_read: event.filesRead, files_written: event.filesWritten } : {}),
    ...(isLifecycle ? { goal: event.goal, rules: event.rules, toolsets: event.toolsets } : {}),
    ...(historySessionId ? { history_session_id: historySessionId } : {}),
    parent_id: event.parentId || null,
    model: event.model || undefined,
    ...(event.providerProfile ? { provider_profile: event.providerProfile } : {}),
    ...(event.reasoningEffort ? { reasoning_effort: event.reasoningEffort } : {}),
    tool_count: event.toolCalls,
    ...(event.apiCalls === undefined ? {} : { api_calls: event.apiCalls }),
    ...(event.inputTokens === undefined ? {} : { input_tokens: event.inputTokens }),
    ...(event.outputTokens === undefined ? {} : { output_tokens: event.outputTokens }),
    ...(event.cacheReadTokens === undefined ? {} : { cache_read_tokens: event.cacheReadTokens }),
    ...(event.cacheCreationTokens === undefined ? {} : { cache_creation_tokens: event.cacheCreationTokens }),
    ...(event.reasoningTokens === undefined ? {} : { reasoning_tokens: event.reasoningTokens }),
    ...(event.completionSummary === undefined ? {} : { summary: event.completionSummary }),
    subagent_type: event.agentType || event.agent,
    task_index: event.sequence,
  }
  const d = event.data
  const wrap = (type: string, payload: Record<string, unknown>): DaemonEvent => ({ type: 'subagent_event', payload: { ...base, event: { type, payload } } })
  switch (event.type) {
    case 'spawn': return wrap('turn_begin', { status: 'running' })
    case 'thinking': return wrap('think_part', { think: textValue(d.preview) })
    case 'text_burst': { const full = textValue(d.textFull); return wrap('text_part', { text: textValue(d.preview), ...(full ? { text_full: full } : {}) }) }
    case 'tool_start': { const full = textValue(d.inputFull); return wrap('tool_call', { arguments: textValue(d.inputPreview), ...(full ? { arguments_full: full } : {}), id: textValue(d.toolCallId), name: textValue(d.tool) }) }
    case 'tool_end': return wrap('tool_result', { duration_ms: numberValue(d.durationMs), name: textValue(d.tool), permitted: d.permitted !== false, return_value: textValue(d.resultPreview), ...(typeof d.resultFull === 'string' ? { result_full: d.resultFull } : {}), tool_call_id: textValue(d.toolCallId) })
    case 'cancelled': return wrap('turn_end', { status: 'cancelled', summary: event.completionSummary ?? textValue(d.reason), tool_count: event.toolCalls })
    case 'done': return wrap('turn_end', { status: textValue(d.status) || 'completed', summary: textValue(d.resultPreview), tool_count: numberValue(d.toolCalls) })
    case 'coordination': return wrap('text_part', { text: `re-reading ${textValue(d.path)}` })
    default: return undefined
  }
}

const canonicalProfileAlias = (req: string): string | undefined => (req === 'general-purpose' || req === 'general' ? 'coder' : req === 'explore' ? 'researcher' : undefined)
const visibleDefinitionNames = (defs: ReadonlyMap<string, AgentDefinition>): string[] => [...defs.keys()].filter(n => !n.startsWith('@catalog:')).sort()
const STATUS_MAP: Readonly<Record<SubAgentTask['status'], SpawnedAgentStatus>> = { pending: 'idle', running: 'running', completed: 'completed', cancelled: 'cancelled', failed: 'error' }
const spawnedStatus = (task: SubAgentTask): SpawnedAgentStatus => STATUS_MAP[task.status]
const permissionModeConfig = (v: unknown, fallback: PermissionMode): PermissionMode => (v === 'accept-all' || v === 'auto' || v === 'manual' || v === 'plan' ? v : fallback)

function agentPermissionMode(definition: AgentDefinition, inherited: PermissionMode): PermissionMode {
  switch (definition.permissionMode) {
    case 'acceptEdits': case 'auto': return 'auto'
    case 'dontAsk': case 'manual': return 'manual'
    case 'plan': return 'plan'
    case 'bypassPermissions': return 'accept-all'
    default: return inherited
  }
}

function permissionModeFromRules(rules: readonly string[]): PermissionMode {
  return permissionModeConfig(rules.find(r => r.startsWith('permission:'))?.slice('permission:'.length), 'manual')
}

function agentDefinitionsFingerprint(definitions: ReadonlyMap<string, AgentDefinition>): string {
  return JSON.stringify([...definitions.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([key, d]) => ({
    key, name: d.name, description: d.description, systemPrompt: d.systemPrompt, promptMode: d.promptMode,
    skills: d.skills, maxTurns: d.maxTurns, effort: d.effort, background: d.background, permissionMode: d.permissionMode,
    model: d.model, source: d.source,
    tools: d.source === 'built-in' ? d.tools.filter(t => t !== LSP_RUNTIME_TOOL_NAME && !isMcpRuntimeToolName(t)) : d.tools,
    allowedTools: d.allowedTools, excludeTools: d.excludeTools, maxDepth: d.maxDepth, isolation: d.isolation,
    subagents: Object.entries(d.subagents ?? {}).sort(([a], [b]) => a.localeCompare(b)).map(([name, s]) => ({
      name, description: s.description, path: s.path, resolvedProfile: s.resolvedProfile,
    })),
  })))
}

function delegatedPermissionExceeds(candidate: PermissionMode, ceiling: PermissionMode): boolean {
  if (candidate === ceiling || ceiling === 'accept-all') return false
  if (ceiling === 'manual') return candidate !== 'manual'
  if (ceiling === 'plan') return candidate === 'auto' || candidate === 'accept-all'
  return candidate === 'accept-all'
}

const nativeHostGeneration = (config: Readonly<Record<string, unknown>>): number | undefined => {
  const v = config._nativeSubagentHostGeneration
  return typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 ? v : undefined
}
const stringConfig = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
const stringList = (v: unknown): string[] => (Array.isArray(v) ? v.filter((i): i is string => typeof i === 'string') : [])
const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const textValue = (v: unknown): string => (typeof v === 'string' ? v : '')
const numberValue = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : 0)

class IncompleteSubagentTurnError extends Error {
  constructor(message: string, readonly partialOutput: string) { super(message); this.name = 'IncompleteSubagentTurnError' }
}

function latestAssistantText(messages: readonly { readonly content: unknown; readonly role: string }[]): string {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i]?.role === 'assistant') return typeof messages[i]!.content === 'string' ? messages[i]!.content as string : ''
  }
  return ''
}

export function subagentRetryWirePayload(snapshot: SpawnedAgentSnapshot): Record<string, unknown> {
  const providerRoute = providerRouteOf(snapshot)
  return {
    ...(snapshot.modelCallBindings === undefined ? {} : { model_call_bindings: snapshot.modelCallBindings }),
    id: snapshot.id,
    name: snapshot.name,
    title: snapshot.title,
    status: snapshot.status,
    prompt_profile: snapshot.promptProfile,
    closed: snapshot.closed,
    updated_at: snapshot.updatedAt,
    ...(snapshot.historySessionId ? { history_session_id: snapshot.historySessionId } : {}),
    ...(snapshot.error ? { error: snapshot.error } : {}),
    ...(snapshot.model ? { model: snapshot.model } : {}),
    ...(snapshot.providerProfile ? { provider_profile: snapshot.providerProfile } : {}),
    ...(snapshot.reasoningEffort ? { reasoning_effort: snapshot.reasoningEffort } : {}),
    ...(snapshot.workspace === undefined ? {} : { workspace: snapshot.workspace }),
    ...(providerRoute === undefined ? {} : { provider_route: providerRoute }),
    ...(snapshot.sourceAgentId ? { source_agent_id: snapshot.sourceAgentId } : {}),
    ...(snapshot.creatorAgentId ? { creator_agent_id: snapshot.creatorAgentId } : {}),
    ...(snapshot.parentAgentId ? { parent_agent_id: snapshot.parentAgentId } : {}),
  }
}

function workspaceFromConfig(config: Readonly<Record<string, unknown>> | undefined): string | undefined {
  if (!config || !Object.hasOwn(config, '_nativeSubagentWorkspace')) return undefined
  const v = config._nativeSubagentWorkspace
  if (typeof v !== 'string' || !v) throw new ValidationError('workspace', 'native subagent workspace is malformed', v)
  return normalizeWorkspace(v, 'native subagent workspace')
}

function providerRouteFromConfig(config: Readonly<Record<string, unknown>> | undefined): string | undefined {
  return config && Object.hasOwn(config, '_nativeSubagentProviderRoute') ? normalizeProviderRoute(config._nativeSubagentProviderRoute, 'native subagent provider route') : undefined
}

function providerRouteOf(snapshot: SpawnedAgentSnapshot): string | undefined {
  return Object.hasOwn(snapshot, 'providerRoute') ? normalizeProviderRoute(snapshot.providerRoute, 'persisted provider route') : undefined
}

function normalizeProviderRoute(value: unknown, field: string): string {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/.test(value)) {
    throw new ValidationError('provider_route', `${field} is malformed; dispatch new work under the current route`, value)
  }
  return value
}

function normalizeWorkspace(value: unknown, field: string): string {
  if (typeof value !== 'string' || !value || value.trim() !== value || value.includes('\u0000') || !isAbsolute(value)) {
    throw new ValidationError(field, 'must be a non-empty absolute path without whitespace padding or NUL bytes', value)
  }
  return resolve(value)
}
