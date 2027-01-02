// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AgentDefinition } from './definitions.js'
import { toolListAdmits, toolPatternMatches } from './toolPatterns.js'
import { captureModelCallScopes, serializeModelCallScopes, withCapturedModelCallScopes, type ModelCallBinding, type ModelCallScope } from '../llms/callBudget.js'
import { WorktreeSetupError } from './worktreeOptions.js'
import { ValidationError } from '../core/errors.js'
import { isPrivateToolName } from '../mcp/googleIsolation.js'
import { MAX_AGENT_TITLE_LENGTH, normalizeAgentTitle, SpawnedAgentManager, type SpawnedAgentManagerPort, type SpawnedAgentSnapshot } from '../operators/subagents.js'
import type { DurableTaskBridge } from '../tasks/durableTaskBridge.js'
import { inspectPatchTargets } from '../tools/applyPatchTool.js'
import { isUserQuestionTool } from '../tools/askUserPolicy.js'

export const SUBAGENT_CALLER_PROMPT =
  'You are now running as a subagent. All the user messages are sent by the main agent. ' +
  'The main agent cannot see your context; it can only see your last message when you finish the task. ' +
  'You must treat the parent agent as your caller. Do not directly ask the end user questions. ' +
  'If something is unclear, explain the ambiguity in your final summary to the parent agent. ' +
  'Stay within the delegated objective and ownership boundary; do not duplicate or broaden the parent task. ' +
  'The filesystem is shared with the parent and other agents. Preserve unrelated and concurrent changes. ' +
  'Return a distilled final summary with the outcome, concrete evidence, files read or changed, verification, and any blocker or remaining risk.'

export const SUBAGENT_BLOCKED_TOOLS = Object.freeze(new Set([
  'AgentTool', 'PlanTool', 'AwaitAgents', 'CheckAgentMessages', 'HandoffTool', 'PeekAgent', 'PluginManageTool',
  'ResetAgent', 'SendMessageTool', 'SetInteractionModeTool', 'EnterPlanModeTool', 'ExitPlanModeTool', 'SpawnAgents',
  'swarm', 'post_message', 'read_board', 'swarm_wait', 'TaskCreateTool', 'TaskGetTool', 'TaskListTool',
  'TaskOutputTool', 'TaskStopTool', 'TaskUpdateTool', 'Workflow',
  // Children never ask the end user; open questions go in the final summary for the parent.
  'AskUserQuestionTool', 'ask_user', 'clarify',
  // Only the chat the user typed in may save facts about them.
  'RememberAboutUser',
]))

const READ_FILE_TOOLS = new Set(['ReadFile', 'read_file', 'analyze_code_structure', 'FileOutlineTool', 'ViewImage', 'XlsxReader'])
const WRITE_FILE_TOOLS = new Set([
  'AppendFile', 'ApplyPatchTool', 'FileEditTool', 'NotebookEditTool', 'WriteFile', 'XlsxConvert', 'XlsxWriter',
  'delete_file', 'find_and_replace', 'copy_file', 'move_file', 'generate_image', 'replace_in_file', 'write_file',
])
const FILE_PATH_KEYS = ['file_path', 'path', 'notebook_path'] as const
const TERMINAL_STATUSES = new Set<SubAgentStatus>(['cancelled', 'completed', 'failed'])
const MAX_QUEUED_SUBAGENT_STEERS = 8, DEFAULT_THINKING_FLUSH_INTERVAL_MS = 250, MAX_THINKING_PREVIEW_CHARS = 400
const LIVE_ONLY_EVENT_FIELDS = ['inputFull', 'resultFull', 'textFull'] as const
const LIVE_ARGUMENT_CHARS = 8000, LIVE_RESULT_CHARS = 16_000, LIVE_TEXT_CHARS = 8000

export const DEFAULT_MAX_SPAWNED_AGENTS = 100
export const DEFAULT_MAX_RETAINED_TERMINAL_TASKS = 128
export const DEFAULT_MAX_ARCHIVED_TERMINAL_TASKS = 256
export const SUBAGENT_GROUP_CONFIG_KEY = '_agentGroup'

export class SpawnBudgetExhaustedError extends Error {
  constructor(readonly maxSpawnedAgents: number) {
    super(`Spawned-agent budget (${maxSpawnedAgents}) reached: cannot spawn another subagent until a live task finishes`)
    this.name = 'SpawnBudgetExhaustedError'
  }
}

export type SubAgentStatus = 'cancelled' | 'completed' | 'failed' | 'pending' | 'running'
export interface SubAgentTaskSnapshot {
  readonly attempt?: number; readonly agentDef: string; readonly apiCalls: number | undefined; readonly completionSummary: string | undefined
  readonly creatorId: string; readonly currentTool: string; readonly depth: number; readonly error: string; readonly id: string
  readonly idleMilliseconds: number | undefined; readonly inboxSize: number; readonly inputTokens: number | undefined
  readonly messagesSent: number; readonly model: string; readonly name: string; readonly outputTokens: number | undefined
  readonly parentId: string; readonly prompt: string; readonly readFiles: readonly string[]; readonly reasoningTokens: number | undefined
  readonly recentOutput: string; readonly result: string | undefined; readonly rules: readonly string[]; readonly status: SubAgentStatus
  readonly title: string; readonly toolCallsCount: number; readonly toolsets: readonly string[]; readonly worktreeBranch: string
  readonly worktreePath: string; readonly writtenFiles: readonly string[]
}
export interface SubagentModelSelection { readonly model?: string; readonly providerProfile?: string; readonly reasoningEffort?: string }
export interface SubagentRetryOptions { readonly message?: string; readonly sourceAgentId?: string; readonly selection?: SubagentModelSelection; readonly signal?: AbortSignal }
export interface RetryableSubagentManagerPort extends SpawnedAgentManagerPort { retry?(handleId: string, options: SubagentRetryOptions): Promise<SpawnedAgentSnapshot> }
export interface SubagentRetryConfiguration { readonly model: string; readonly providerProfile: string | undefined; readonly reasoningEffort: string | undefined; readonly providerRoute: string | undefined; readonly hostGeneration: number }
export interface SubAgentTaskOptions {
  readonly modelCallBindings?: readonly ModelCallBinding[]; readonly providerProfile?: string; readonly reasoningEffort?: string
  readonly providerRoute?: string; readonly workspace?: string; readonly agentDefName?: string; readonly creatorId?: string
  readonly depth?: number; readonly id?: string; readonly model?: string; readonly name?: string; readonly parentId?: string
  readonly prompt?: string; readonly rules?: readonly string[]; readonly sourceId?: string; readonly title?: string; readonly toolsets?: readonly string[]
}

export class SubAgentTask {
  readonly modelCallBindings: readonly ModelCallBinding[]; providerProfile: string | undefined; reasoningEffort: string | undefined
  providerRoute: string | undefined; readonly workspace: string | undefined; readonly agentDefName: string; readonly creatorId: string
  readonly depth: number; readonly id: string; model: string; readonly name: string; readonly parentId: string; readonly prompt: string
  readonly rules: readonly string[]; readonly sourceId: string; readonly title: string; readonly toolsets: readonly string[]
  apiCalls: number | undefined; attempt = 0; currentTool = ''; error = ''; inboxSize = 0; lastActivityAt: number | undefined
  messagesSent = 0; cacheCreationTokens: number | undefined; cacheReadTokens: number | undefined; inputTokens: number | undefined
  outputTokens: number | undefined; reasoningTokens: number | undefined; result: string | undefined; status: SubAgentStatus = 'pending'
  toolCallsCount = 0; worktreeBranch = ''; worktreePath = ''
  readonly readFiles = new Set<string>(); readonly writtenFiles = new Set<string>(); private readonly recentOutput: string[] = []

  constructor(o: SubAgentTaskOptions = {}) {
    this.modelCallBindings = Object.freeze([...(o.modelCallBindings ?? [])])
    this.providerProfile = o.providerProfile; this.reasoningEffort = o.reasoningEffort; this.providerRoute = o.providerRoute; this.workspace = o.workspace
    this.id = o.id ?? ''; this.prompt = o.prompt ?? ''; this.sourceId = o.sourceId?.trim() ?? ''; this.creatorId = o.creatorId?.trim() ?? ''
    this.parentId = o.parentId?.trim() || this.creatorId; this.depth = o.depth ?? 0; this.name = o.name?.trim() || this.id.slice(0, 8)
    this.title = normalizeAgentTitle(o.title ?? (this.name || 'Subagent')); this.agentDefName = o.agentDefName ?? ''
    this.model = o.model?.trim() ?? ''; this.rules = freezeLabels(o.rules); this.toolsets = freezeLabels(o.toolsets)
  }

  recordText(text: string, now = Date.now()): void {
    if (!text) return
    this.recentOutput.push(text)
    while (this.recentOutput.length > 32) this.recentOutput.shift()
    this.lastActivityAt = now
  }

  recentOutputText(maxChars = 2_000): string {
    const joined = this.recentOutput.join('')
    return joined.length > maxChars ? `…${joined.slice(-maxChars)}` : joined
  }

  snapshot(now = Date.now()): SubAgentTaskSnapshot {
    const summary = this.result === undefined ? undefined : this.result.slice(0, 500)
    return Object.freeze({
      id: this.id, attempt: this.attempt, name: this.name, title: this.title, prompt: this.prompt.slice(0, 200),
      status: this.status, result: summary, depth: this.depth, agentDef: this.agentDefName, creatorId: this.creatorId,
      parentId: this.parentId, model: this.model, rules: this.rules, toolsets: this.toolsets, apiCalls: this.apiCalls,
      inputTokens: this.inputTokens, outputTokens: this.outputTokens, reasoningTokens: this.reasoningTokens, completionSummary: summary,
      worktreePath: this.worktreePath, worktreeBranch: this.worktreeBranch, error: this.error, messagesSent: this.messagesSent,
      inboxSize: this.inboxSize, currentTool: this.currentTool, toolCallsCount: this.toolCallsCount,
      readFiles: Object.freeze([...this.readFiles].sort().slice(0, 20)), writtenFiles: Object.freeze([...this.writtenFiles].sort().slice(0, 20)),
      recentOutput: this.recentOutputText(), idleMilliseconds: this.lastActivityAt === undefined ? undefined : Math.max(0, now - this.lastActivityAt),
    })
  }
}

export interface SubagentWorktree { readonly branch: string; readonly path: string }
export interface SubagentWorktreePort {
  create(request: { readonly taskId: string; readonly taskName: string; readonly config?: Readonly<Record<string, unknown>>; readonly signal?: AbortSignal }): Promise<SubagentWorktree>
  isClean(worktree: SubagentWorktree): Promise<boolean>; remove(worktree: SubagentWorktree): Promise<void>
}
export interface SubagentToolStart { readonly inputs: Readonly<Record<string, unknown>>; readonly name: string; readonly toolCallId: string }
export interface SubagentToolEnd { readonly durationMs?: number; readonly name: string; readonly permitted: boolean; readonly result: string; readonly toolCallId: string }
export interface SubagentRunReporter { text(text: string): void; thinking(text: string): void; toolEnd(event: SubagentToolEnd): void; toolStart(event: SubagentToolStart): void; usage(event: SubagentUsage): void }
export interface SubagentUsage { readonly apiCalls?: number; readonly cacheCreationTokens?: number; readonly cacheReadTokens?: number; readonly inputTokens?: number; readonly model: string; readonly outputTokens?: number; readonly reasoningTokens?: number; readonly toolCalls?: number }
export interface SubagentTaskRunRequest { readonly cancelSignal: AbortSignal; readonly drainSteer: () => readonly string[]; readonly config: Readonly<Record<string, unknown>>; readonly depth: number; readonly prompt: string; readonly report: SubagentRunReporter; readonly systemPrompt: string; readonly task: SubAgentTask; readonly worktree?: SubagentWorktree }
export interface SubagentTaskRunResult { readonly content: string }
export type SubagentTaskRunner = (request: SubagentTaskRunRequest) => Promise<SubagentTaskRunResult | string> | SubagentTaskRunResult | string
export interface SubAgentGroup { readonly id: string; readonly label?: string; readonly phase?: string; readonly key?: string }

export function subagentGroupOf(value: unknown): SubAgentGroup | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  const r = value as Record<string, unknown>
  const text = (f: unknown, limit: number) => typeof f === 'string' && f.trim() ? f.trim().slice(0, limit) : undefined
  const id = text(r.id, 128)
  if (!id) return undefined
  const label = text(r.label, 200), phase = text(r.phase, 200), key = text(r.key, 64)
  return Object.freeze({ id, ...(label ? { label } : {}), ...(phase ? { phase } : {}), ...(key ? { key } : {}) })
}

export interface SubAgentEvent {
  readonly group?: SubAgentGroup; readonly providerProfile?: string; readonly reasoningEffort?: string; readonly agent: string
  readonly agentType: string; readonly apiCalls: number | undefined; readonly completionSummary: string | undefined; readonly creatorId: string
  readonly data: Readonly<Record<string, unknown>>; readonly depth: number; readonly filesRead: readonly string[]; readonly cacheCreationTokens: number | undefined
  readonly cacheReadTokens: number | undefined; readonly filesWritten: readonly string[]; readonly goal: string; readonly inputTokens: number | undefined
  readonly model: string; readonly outputTokens: number | undefined; readonly parentId: string; readonly reasoningTokens: number | undefined
  readonly rules: readonly string[]; readonly sequence: number; readonly sourceId: string; readonly taskId: string; readonly timestamp: string
  readonly title: string; readonly toolCalls: number; readonly toolsets: readonly string[]; readonly type: string
}
export interface SubAgentManagerOptions {
  readonly durableTaskBridge?: DurableTaskBridge; readonly idFactory?: () => string; readonly maxConcurrent?: number; readonly maxDepth?: number
  readonly maxSpawnedAgents?: number; readonly maxRetainedTerminalTasks?: number; readonly maxRetainedTerminalHandles?: number
  readonly now?: () => Date; readonly onEvent?: (event: SubAgentEvent) => void; readonly onTerminalTasksEvicted?: () => void
  readonly pathResolver?: (rawPath: string) => string | undefined; readonly retainTerminalTask?: (taskId: string) => boolean
  readonly runner: SubagentTaskRunner; readonly thinkingFlushIntervalMs?: number; readonly worktree?: SubagentWorktreePort
}
export interface SpawnSubAgentOptions {
  readonly agentDefinition?: AgentDefinition; readonly attempt?: number; readonly config?: Readonly<Record<string, unknown>>
  readonly creatorId?: string; readonly depth?: number; readonly id?: string; readonly isolation?: string; readonly model?: string
  readonly name?: string; readonly parentId?: string; readonly prompt: string; readonly rules?: readonly string[]
  readonly sourceId?: string; readonly systemPrompt?: string; readonly title?: string; readonly toolsets?: readonly string[]
}
export interface WaitForOptions { readonly extraWake?: () => boolean; readonly timeoutMs?: number }
export interface FilteredSubagentTools<T extends Record<string, unknown>> { readonly execute: SubagentToolExecutor | undefined; readonly toolSchemas: readonly T[] }
export type SubagentToolExecutor = (toolName: string, inputs: Readonly<Record<string, unknown>>) => Promise<string> | string
export interface FilterSubagentToolsOptions<T extends Record<string, unknown>> { readonly config?: Readonly<Record<string, unknown>>; readonly isSubagent: boolean; readonly toolExecutor?: SubagentToolExecutor; readonly toolSchemas?: readonly T[] }
export interface SubAgentTaskRef { readonly archived: boolean; readonly id: string; readonly name: string; readonly status: SubAgentStatus }

interface TaskRuntime {
  readonly modelCallScopes: readonly ModelCallScope[]; readonly agentDefinition: AgentDefinition | undefined; config: Readonly<Record<string, unknown>>
  readonly isolation: string; readonly originalPrompt: string; readonly originalSystemPrompt: string; readonly systemPrompt: string
  readonly toolInputs: Map<string, Readonly<Record<string, unknown>>>; worktree: SubagentWorktree | undefined
  attempt: number; cleanup: Promise<void> | undefined; emittedSpawn: boolean; monitor: Promise<void> | undefined; run: Promise<string> | undefined; currentAttemptId: string | undefined
}
interface ArchivedSubagentTask {
  readonly id: string; readonly name: string; readonly status: SubAgentStatus; readonly sourceId: string; readonly model: string
  readonly config: Readonly<Record<string, unknown>>; readonly runtime: Pick<TaskRuntime, 'agentDefinition' | 'config' | 'isolation' | 'modelCallScopes' | 'originalPrompt' | 'originalSystemPrompt'>
  readonly task: Pick<SubAgentTask, 'apiCalls' | 'attempt' | 'creatorId' | 'depth' | 'error' | 'id' | 'inputTokens' | 'model' | 'name' | 'outputTokens' | 'parentId' | 'reasoningTokens' | 'result' | 'rules' | 'sourceId' | 'status' | 'title' | 'toolCallsCount' | 'toolsets'>
  readonly readFiles: readonly string[]; readonly writtenFiles: readonly string[]
}
interface ThinkingBurst { readonly timer: ReturnType<typeof setTimeout>; tail: string; truncated: boolean }

/** Agent-facing compatibility manager built on the native `SpawnedAgentManager`. */
export class SubAgentManager {
  readonly maxDepth: number; readonly maxSpawnedAgents: number; maxConcurrent: number; readonly tasks = new Map<string, SubAgentTask>()
  private readonly archivedTerminalTasks = new Map<string, ArchivedSubagentTask>(); private readonly durableTaskBridge: DurableTaskBridge | undefined
  private readonly eventSink: (event: SubAgentEvent) => void; private readonly gate: ConcurrencyGate; private readonly handleManager: SpawnedAgentManager
  private readonly idFactory: () => string; private readonly mailbox: SubAgentEvent[] = []; private readonly maxRetainedTerminalTasks: number
  private sequence = 0; private readonly now: () => Date; private readonly onTerminalTasksEvicted: () => void
  private readonly retainTerminalTask: (taskId: string) => boolean; private readonly pathResolver: (rawPath: string) => string | undefined
  private runner: SubagentTaskRunner; private readonly runtimes = new Map<string, TaskRuntime>(); private readonly resets = new Map<string, Promise<SubAgentTask | undefined>>()
  private readonly setups = new Map<string, Promise<void>>(); private readonly setupControllers = new Map<string, AbortController>()
  private readonly steerQueues = new Map<string, string[]>(); private readonly tasksByName = new Map<string, string>()
  private readonly textBurst = new Map<string, string[]>(); private readonly thinkingBurst = new Map<string, ThinkingBurst>()
  private readonly thinkingFlushIntervalMs: number; private readonly waiters = new Set<() => void>(); private readonly worktree: SubagentWorktreePort | undefined

  constructor(options: SubAgentManagerOptions) {
    if (typeof options.runner !== 'function') throw new TypeError('runner must be a function')
    this.durableTaskBridge = options.durableTaskBridge; this.runner = options.runner
    this.maxConcurrent = positiveIntegerOrInfinity(options.maxConcurrent ?? Number.POSITIVE_INFINITY, 'maxConcurrent')
    this.maxDepth = positiveIntegerOrInfinity(options.maxDepth ?? Number.POSITIVE_INFINITY, 'maxDepth')
    this.maxSpawnedAgents = positiveIntegerOrInfinity(options.maxSpawnedAgents ?? DEFAULT_MAX_SPAWNED_AGENTS, 'maxSpawnedAgents')
    this.maxRetainedTerminalTasks = positiveInteger(options.maxRetainedTerminalTasks ?? DEFAULT_MAX_RETAINED_TERMINAL_TASKS, 'maxRetainedTerminalTasks')
    this.gate = new ConcurrencyGate(this.maxConcurrent); this.now = options.now ?? (() => new Date())
    this.idFactory = options.idFactory ?? (() => `subagent_${crypto.randomUUID().replaceAll('-', '').slice(0, 12)}`)
    this.eventSink = options.onEvent ?? (() => undefined); this.onTerminalTasksEvicted = options.onTerminalTasksEvicted ?? (() => undefined)
    this.retainTerminalTask = options.retainTerminalTask ?? (() => false); this.pathResolver = options.pathResolver ?? (p => p)
    this.thinkingFlushIntervalMs = positiveInteger(options.thinkingFlushIntervalMs ?? DEFAULT_THINKING_FLUSH_INTERVAL_MS, 'thinkingFlushIntervalMs')
    this.worktree = options.worktree
    this.handleManager = new SpawnedAgentManager({
      idFactory: this.idFactory, ...(options.maxRetainedTerminalHandles === undefined ? {} : { maxRetainedTerminalHandles: options.maxRetainedTerminalHandles }),
      now: this.now, runner: async (req, sig) => this.runTaskInput(req.handleId, req.input, sig),
    })
  }

  steer(taskId: string, message: string): boolean {
    const task = this.tasks.get(taskId), cleaned = message.trim()
    if (!task || !cleaned || TERMINAL_STATUSES.has(task.status)) return false
    const queue = this.steerQueues.get(taskId) ?? []
    if (queue.length >= MAX_QUEUED_SUBAGENT_STEERS) return false
    queue.push(cleaned); this.steerQueues.set(taskId, queue); task.lastActivityAt = this.now().valueOf()
    return true
  }

  private drainSteers(taskId: string): readonly string[] { const q = this.steerQueues.get(taskId) ?? []; this.steerQueues.delete(taskId); return q }

  ensureCapacity(minConcurrent: number): boolean {
    const req = positiveInteger(minConcurrent, 'minConcurrent')
    if (req > this.maxConcurrent) { this.maxConcurrent = req; this.gate.increaseTo(req) }
    return true
  }

  setRunner(runner: SubagentTaskRunner): void {
    if (typeof runner !== 'function') throw new TypeError('runner must be a function')
    this.runner = runner
  }

  async spawn(options: SpawnSubAgentOptions): Promise<SubAgentTask> {
    this.compactTerminalTasks(); this.assertSpawnBudget()
    const parentTask = this.resolveTask(options.parentId ?? options.creatorId ?? '')
    const depth = parentTask !== undefined ? parentTask.depth + 1 : (options.depth ?? 0)
    const depthLimit = effectiveMaxDepth(options.agentDefinition, this.maxDepth)
    const attempt = options.attempt ?? 0
    if (!Number.isSafeInteger(attempt) || attempt < 0) throw new ValidationError('attempt', 'must be a non-negative integer', attempt)
    const taskId = this.claimTaskId(options.id === undefined ? this.idFactory() : options.id)
    const isolation = options.isolation?.trim() || options.agentDefinition?.isolation || ''
    const config = effectiveConfig(options.config ?? {}, options.agentDefinition)
    const systemPrompt = effectiveSystemPrompt(options.systemPrompt ?? '', options.agentDefinition)
    const modelCallScopes = captureModelCallScopes()
    const task = new SubAgentTask({
      modelCallBindings: serializeModelCallScopes(modelCallScopes), ...configSelectionOptions(config), id: taskId, prompt: options.prompt, depth,
      title: options.title === undefined ? titleFromPrompt(options.prompt, options.name) : normalizeAgentTitle(options.title),
      model: options.model?.trim() || stringValue(config.model), rules: options.rules ?? runtimePolicyRules(config, isolation),
      toolsets: options.toolsets ?? configuredToolsets(config),
      ...(options.name === undefined ? {} : { name: options.name }), ...(options.agentDefinition === undefined ? {} : { agentDefName: options.agentDefinition.name }),
      ...(options.sourceId === undefined ? {} : { sourceId: options.sourceId }), ...(options.creatorId === undefined ? {} : { creatorId: options.creatorId }),
      ...(options.parentId === undefined ? {} : { parentId: options.parentId }),
    })
    task.attempt = attempt
    this.tasks.set(task.id, task)
    if (options.name?.trim()) this.tasksByName.set(options.name.trim(), task.id)
    if (this.durableTaskBridge) {
      await this.durableTaskBridge.taskCreated({ id: task.id, objective: task.prompt, creatorId: task.creatorId || 'subagent', dependencies: [], ...(task.parentId === undefined ? {} : { parentId: task.parentId }) }).catch(() => undefined)
    }
    if (depth >= depthLimit.limit) { await this.fail(task, `Max depth (${depthLimit.limit}, from ${depthLimit.source}) exceeded: cannot spawn at depth ${depth}`); return task }
    this.runtimes.set(task.id, {
      modelCallScopes, agentDefinition: options.agentDefinition, config, isolation, originalPrompt: options.prompt,
      originalSystemPrompt: options.systemPrompt ?? '', systemPrompt, toolInputs: new Map(), worktree: undefined, attempt,
      cleanup: undefined, currentAttemptId: undefined, emittedSpawn: false, monitor: undefined, run: undefined,
    })

    let worktree: SubagentWorktree | undefined, setup: PromiseWithResolvers<void> | undefined, prompt = options.prompt
    if (isolation === 'worktree') {
      if (!this.worktree) { await this.fail(task, "isolation='worktree' requires a configured worktree port"); return task }
      setup = Promise.withResolvers<void>(); this.setups.set(task.id, setup.promise)
      const controller = new AbortController(); this.setupControllers.set(task.id, controller)
      try {
        worktree = await this.worktree.create({ taskId: task.id, taskName: task.name, config, signal: controller.signal })
        task.worktreePath = worktree.path; task.worktreeBranch = worktree.branch
        prompt = `${prompt}\n\n[Note: You are working in an isolated git worktree at ${worktree.path} (branch: ${worktree.branch}). Keep your changes available for review. Commit only when the user has authorized it.]`
      } catch (error) {
        if (error instanceof WorktreeSetupError) { task.worktreePath = error.worktree.path; task.worktreeBranch = error.worktree.branch }
        if (!TERMINAL_STATUSES.has(task.status)) await this.fail(task, `Failed to create worktree: ${errorMessage(error)}`)
        this.finishSetup(task.id, setup); return task
      }
    }
    this.runtimes.get(task.id)!.worktree = worktree
    if (TERMINAL_STATUSES.has(task.status)) { await this.cleanupWorktree(task); if (setup) this.finishSetup(task.id, setup); return task }
    try {
      await this.spawnHandle(task, prompt, systemPrompt)
      const rt = this.runtimes.get(task.id)
      if (rt) rt.monitor = this.monitor(task, rt.attempt)
    } catch (error) { await this.fail(task, errorMessage(error)); await this.cleanupWorktree(task) }
    finally { if (setup) this.finishSetup(task.id, setup) }
    return task
  }

  async wait(taskIdOrName: string, timeoutMs?: number): Promise<SubAgentTask | undefined> {
    const task = this.resolveTask(taskIdOrName)
    if (!task) return undefined
    const waitMs = timeoutMs ?? 30_000
    if (!Number.isFinite(waitMs) || waitMs < 0) throw new TypeError('timeoutMs must be a non-negative finite number')
    const deadline = Date.now() + Math.ceil(waitMs)
    const setup = this.setups.get(task.id)
    if (setup) {
      const rem = Math.max(0, deadline - Date.now())
      if (!rem) return task
      const delay = timeout(rem); await Promise.race([setup, delay.promise]); delay.dispose()
      if (this.setups.get(task.id) === setup) return task
    }
    if (TERMINAL_STATUSES.has(task.status)) return task
    const rem = Math.max(0, deadline - Date.now())
    if (!rem || !this.handleManager.hasHandle(task.id)) return task
    const w = await this.handleManager.wait([task.id], rem)
    const snap = w.completed[0] ?? w.pending[0]
    if (snap) this.synchronize(task, snap)
    return task
  }

  async waitAll(taskIds?: readonly string[], timeoutMs?: number): Promise<{ readonly completed: readonly SubAgentTaskSnapshot[]; readonly pending: readonly SubAgentTaskSnapshot[] }> {
    const tasks = (taskIds ?? [...this.tasks.keys()]).map(id => this.resolveTask(id)).filter((t): t is SubAgentTask => t !== undefined)
    await Promise.all(tasks.map(t => this.wait(t.id, timeoutMs)))
    const completed: SubAgentTaskSnapshot[] = [], pending: SubAgentTaskSnapshot[] = []
    for (const t of tasks) (TERMINAL_STATUSES.has(t.status) ? completed : pending).push(t.snapshot(this.now().valueOf()))
    return Object.freeze({ completed: Object.freeze(completed), pending: Object.freeze(pending) })
  }

  async sendMessage(taskIdOrName: string, message: string): Promise<boolean> {
    const task = this.resolveTask(taskIdOrName)
    if (!task || TERMINAL_STATUSES.has(task.status) || !message.trim()) return false
    try {
      const snapshot = await this.handleManager.sendInput(task.id, { message })
      task.messagesSent += 1; this.synchronize(task, snapshot)
      this.postEvent(task, 'message', { messagePreview: message.slice(0, 200) })
      return true
    } catch (error) {
      if (!(error instanceof ValidationError)) console.error(`SubAgentManager failed to deliver input to task '${task.id}': ${errorMessage(error)}`)
      return false
    }
  }

  cancel(taskIdOrName: string): boolean {
    const task = this.resolveTask(taskIdOrName)
    if (!task || TERMINAL_STATUSES.has(task.status)) return false
    this.flushThinkingBurst(task)
    this.setupControllers.get(task.id)?.abort(new Error('Subagent setup cancelled'))
    if (this.handleManager.hasHandle(task.id)) this.handleManager.close(task.id)
    task.status = 'cancelled'; task.result ??= '[Sub-agent was cancelled.]'; task.lastActivityAt = this.now().valueOf()
    this.postEvent(task, 'cancelled', { reason: 'explicit_cancel' })
    this.durableTaskBridge?.taskCancelled(task.id, 'explicit_cancel').catch(() => undefined)
    const inFlight = this.runtimes.get(task.id)?.run
    if (inFlight) void inFlight.then(() => this.cleanupWorktree(task), () => this.cleanupWorktree(task))
    else void this.cleanupWorktree(task)
    return true
  }

  cancelAll(): number { let n = 0; for (const t of this.tasks.values()) if (this.cancel(t.id)) n += 1; return n }

  async reset(taskIdOrName: string, newPrompt = ''): Promise<SubAgentTask | undefined> {
    const task = this.resolveTask(taskIdOrName)
    if (!task) return undefined
    const pending = this.resets.get(task.id)
    if (pending) return pending
    const reset = this.resetUnlocked(task, newPrompt)
    this.resets.set(task.id, reset)
    try { return await reset } finally { if (this.resets.get(task.id) === reset) this.resets.delete(task.id) }
  }

  private async resetUnlocked(task: SubAgentTask, newPrompt: string): Promise<SubAgentTask | undefined> {
    const rt = this.runtimes.get(task.id)
    if (!rt) return undefined
    this.cancel(task.id)
    if (rt.run) await rt.run.then(() => undefined, () => undefined)
    await this.cleanupWorktree(task)
    return withCapturedModelCallScopes(rt.modelCallScopes, () => this.spawn({
      prompt: newPrompt.trim() || rt.originalPrompt, config: rt.config, systemPrompt: rt.originalSystemPrompt, depth: task.depth,
      isolation: rt.isolation, name: task.name, title: task.title, sourceId: task.sourceId, creatorId: task.creatorId, parentId: task.parentId,
      model: task.model, rules: task.rules, toolsets: task.toolsets, ...(rt.agentDefinition ? { agentDefinition: rt.agentDefinition } : {}),
    }))
  }

  async retry(taskIdOrName: string, input = '', reconfigure?: SubagentRetryConfiguration): Promise<SubAgentTask | undefined> {
    let task = this.resolveTask(taskIdOrName)
    if (task && (this.setups.has(task.id) || !TERMINAL_STATUSES.has(task.status))) {
      if (reconfigure) throw new ValidationError('selection', 'cannot reconfigure a running agent; wait for it to finish or stop it first', task.id)
      return task
    }
    if (!task && !this.resolveArchivedTask(taskIdOrName)) return undefined
    this.assertSpawnBudget()
    if (!task) task = this.rebuildArchivedTask(taskIdOrName)
    const rt = task ? this.runtimes.get(task.id) : undefined
    if (!task || !rt) return undefined
    const prev = {
      error: task.error, result: task.result, status: task.status, config: rt.config, worktree: rt.worktree,
      worktreePath: task.worktreePath, worktreeBranch: task.worktreeBranch,
      selection: { model: task.model, providerProfile: task.providerProfile, reasoningEffort: task.reasoningEffort, providerRoute: task.providerRoute },
    }
    task.status = 'pending'; task.error = ''; task.result = undefined; task.currentTool = ''; task.lastActivityAt = this.now().valueOf()
    const attempt = ++rt.attempt
    task.attempt = attempt; rt.emittedSpawn = false
    const message = input.trim() || rt.originalPrompt
    const setup = Promise.withResolvers<void>(), controller = new AbortController()
    this.setups.set(task.id, setup.promise); this.setupControllers.set(task.id, controller)
    let allocatedWorktree = false
    try {
      if (rt.run) await rt.run.then(() => undefined, () => undefined)
      controller.signal.throwIfAborted()
      if (reconfigure) {
        const { providerProfile: _p, reasoningEffort: _e, _nativeSubagentProviderRoute: _r, ...preserved } = rt.config
        rt.config = Object.freeze({
          ...preserved, model: reconfigure.model,
          ...(reconfigure.providerProfile === undefined ? {} : { providerProfile: reconfigure.providerProfile }),
          ...(reconfigure.reasoningEffort === undefined ? {} : { reasoningEffort: reconfigure.reasoningEffort }),
          ...(reconfigure.providerRoute === undefined ? {} : { _nativeSubagentProviderRoute: reconfigure.providerRoute }),
          _nativeSubagentHostGeneration: reconfigure.hostGeneration,
        })
        Object.assign(task, { model: reconfigure.model, providerProfile: reconfigure.providerProfile, reasoningEffort: reconfigure.reasoningEffort, providerRoute: reconfigure.providerRoute })
      }
      if (rt.isolation === 'worktree') { await this.recreateRetryWorktree(task, rt, controller.signal); allocatedWorktree = true }
      controller.signal.throwIfAborted()
      const handle = this.handleManager.listHandles().find(c => c.id === task.id)
      if (!handle) await this.spawnHandle(task, message, rt.systemPrompt)
      else { if (handle.closed) this.handleManager.resume(task.id); await this.handleManager.sendInput(task.id, { message }) }
      rt.monitor = this.monitor(task, attempt)
      this.postEvent(task, 'retry', { attempt, inputPreview: message.slice(0, 200) })
      return task
    } catch (error) {
      if (controller.signal.aborted) { await this.cleanupWorktree(task); return task }
      if (error instanceof WorktreeSetupError) { task.worktreePath = error.worktree.path; task.worktreeBranch = error.worktree.branch; await this.fail(task, errorMessage(error)); throw error }
      if (allocatedWorktree) { await this.cleanupWorktree(task); rt.worktree = prev.worktree; rt.cleanup = undefined; task.worktreePath = prev.worktreePath; task.worktreeBranch = prev.worktreeBranch }
      task.status = prev.status; task.error = prev.error; task.result = prev.result; rt.config = prev.config; Object.assign(task, prev.selection)
      throw error
    } finally { this.finishSetup(task.id, setup) }
  }

  retryModelSelection(taskIdOrName: string): SubagentModelSelection | undefined {
    const task = this.resolveTask(taskIdOrName), archived = task ? undefined : this.resolveArchivedTask(taskIdOrName)
    const model = task?.model ?? archived?.model
    if (model === undefined) return undefined
    const providerProfile = task?.providerProfile ?? stringValue(archived?.config.providerProfile)
    const reasoningEffort = task?.reasoningEffort ?? stringValue(archived?.config.reasoningEffort)
    return { model, ...(providerProfile ? { providerProfile } : {}), ...(reasoningEffort ? { reasoningEffort } : {}) }
  }

  findTask(taskIdOrName: string): SubAgentTaskRef | undefined {
    const value = taskIdOrName.trim()
    if (!value) return undefined
    const live = this.resolveTask(value)
    if (live) return Object.freeze({ archived: false, id: live.id, name: live.name, status: live.status })
    const a = this.resolveArchivedTask(value)
    return a ? Object.freeze({ archived: true, id: a.id, name: a.name, status: a.status }) : undefined
  }

  listTasks(): SubAgentTask[] { return [...this.tasks.values()] }

  listRetryTasks(): readonly { readonly id: string; readonly name: string; readonly sourceAgentId: string; readonly workspace?: string }[] {
    const live = this.listTasks().map(t => ({ id: t.id, name: t.name, sourceAgentId: t.sourceId, ...(t.workspace === undefined ? {} : { workspace: t.workspace }) }))
    const seen = new Set(live.map(t => t.id))
    return [...live, ...[...this.archivedTerminalTasks.values()].filter(t => !seen.has(t.id)).map(t => {
      const ws = stringValue(t.config._nativeSubagentWorkspace)
      return { id: t.id, name: t.name, sourceAgentId: t.sourceId, ...(ws ? { workspace: ws } : {}) }
    })]
  }

  listSnapshots(): SubAgentTaskSnapshot[] { const now = this.now().valueOf(); return this.listTasks().map(t => t.snapshot(now)) }
  getByName(name: string): SubAgentTask | undefined { return this.resolveTask(name) }
  getResult(taskIdOrName: string): string | undefined { return this.resolveTask(taskIdOrName)?.result }

  postEvent(task: SubAgentTask, type: string, data: Readonly<Record<string, unknown>> = {}): void {
    const config = this.runtimes.get(task.id)?.config ?? this.archivedTerminalTasks.get(task.id)?.config
    const group = subagentGroupOf(config?.[SUBAGENT_GROUP_CONFIG_KEY])
    const event = Object.freeze({
      ...(group ? { group } : {}), ...(typeof config?.providerProfile === 'string' ? { providerProfile: config.providerProfile } : {}),
      ...(typeof config?.reasoningEffort === 'string' ? { reasoningEffort: config.reasoningEffort } : {}),
      sequence: ++this.sequence, taskId: task.id, agent: task.name, title: task.title, agentType: task.agentDefName,
      creatorId: task.creatorId, parentId: task.parentId, depth: task.depth, goal: task.prompt, sourceId: task.sourceId,
      model: task.model, rules: task.rules, toolsets: task.toolsets, toolCalls: task.toolCallsCount, apiCalls: task.apiCalls,
      inputTokens: task.inputTokens, outputTokens: task.outputTokens, cacheReadTokens: task.cacheReadTokens,
      cacheCreationTokens: task.cacheCreationTokens, reasoningTokens: task.reasoningTokens,
      filesRead: Object.freeze([...task.readFiles].sort()), filesWritten: Object.freeze([...task.writtenFiles].sort()),
      completionSummary: task.result === undefined ? undefined : task.result.slice(0, 500),
      type, timestamp: this.now().toISOString(), data: Object.freeze({ ...data }),
    })
    this.mailbox.push(LIVE_ONLY_EVENT_FIELDS.some(f => f in data) ? Object.freeze({ ...event, data: Object.freeze(withoutLiveOnlyFields(data)) }) : event)
    if (this.mailbox.length > 512) this.mailbox.shift()
    task.lastActivityAt = this.now().valueOf()
    try { this.eventSink(event) } catch (error) { console.error(`SubAgentManager event sink failed for '${type}' event on task '${task.id}': ${errorMessage(error)}`) }
    this.notifyWaiters()
  }

  drainMailbox(sinceSequence = 0): SubAgentEvent[] {
    const events = this.mailbox.filter(e => e.sequence > sinceSequence)
    if (events.length !== this.mailbox.length) { this.mailbox.length = 0; this.mailbox.push(...events) }
    return events
  }
  peekMailbox(sinceSequence = 0): SubAgentEvent[] { return this.mailbox.filter(e => e.sequence > sinceSequence) }
  latestSequence(): number { return this.sequence }

  async waitFor(predicate: () => boolean, options: WaitForOptions = {}): Promise<boolean> {
    const timeoutMs = options.timeoutMs
    if (timeoutMs !== undefined && (!Number.isFinite(timeoutMs) || timeoutMs < 0)) throw new TypeError('timeoutMs must be a non-negative finite number')
    const deadline = timeoutMs === undefined ? undefined : Date.now() + timeoutMs
    for (;;) {
      if (predicate()) return true
      if (options.extraWake?.()) return false
      const rem = deadline === undefined ? 1_000 : Math.max(0, deadline - Date.now())
      if (!rem) return false
      const { promise, resolve } = Promise.withResolvers<void>()
      this.waiters.add(resolve)
      const delay = timeout(Math.min(rem, 50))
      await Promise.race([promise, delay.promise])
      this.waiters.delete(resolve); delay.dispose()
    }
  }

  recordToolFileAccess(task: SubAgentTask, toolName: string, inputs: Readonly<Record<string, unknown>>, options: { readonly permitted?: boolean; readonly phase: 'end' | 'start'; readonly result?: string }): void {
    const paths = this.toolFilePaths(toolName, inputs)
    if (!paths.length) return
    if (READ_FILE_TOOLS.has(toolName) && options.phase === 'start') { for (const p of paths) task.readFiles.add(p); return }
    if (!WRITE_FILE_TOOLS.has(toolName) || options.phase !== 'end' || options.permitted === false || options.result?.trimStart().startsWith('Error:')) return
    for (const path of paths) {
      task.writtenFiles.add(path)
      let notified = 0
      for (const reader of this.tasks.values()) {
        if (reader.id === task.id || TERMINAL_STATUSES.has(reader.status) || !reader.readFiles.has(path)) continue
        notified += 1
        void this.sendMessage(reader.id, `[Swarm coordination] \`${path}\` changed in another subagent (${task.name}). Re-read or inspect the diff before relying on earlier file context.`)
        this.postEvent(reader, 'coordination', { path, writer: task.name })
      }
      this.postEvent(task, 'file_write', { path, readersNotified: notified })
    }
  }

  async shutdown(): Promise<void> {
    for (const id of [...this.thinkingBurst.keys()]) { const t = this.tasks.get(id); if (t) this.flushThinkingBurst(t) }
    this.cancelAll()
    try {
      await Promise.all([...this.setups.values()])
      await Promise.all([...this.runtimes.values()].flatMap(r => r.monitor ? [r.monitor] : []))
    } finally {
      for (const b of this.thinkingBurst.values()) clearTimeout(b.timer)
      this.thinkingBurst.clear()
    }
  }

  async close(): Promise<void> { await this.shutdown() }

  summary(): string {
    const tasks = this.listTasks()
    return [
      '# Sub-Agent Tasks', '', `Total: ${tasks.length}`,
      `Running: ${tasks.filter(t => t.status === 'running').length}`, `Completed: ${tasks.filter(t => t.status === 'completed').length}`, '',
      ...tasks.map(t => `- **${t.name}**${t.agentDefName ? ` (${t.agentDefName})` : ''} [${t.status}]${t.worktreeBranch ? ` [worktree: ${t.worktreeBranch}]` : ''} — ${t.prompt.slice(0, 60)}`),
    ].join('\n')
  }

  private assertSpawnBudget(): void {
    let live = 0
    for (const t of this.tasks.values()) if (!TERMINAL_STATUSES.has(t.status) || this.setups.has(t.id)) live += 1
    if (live >= this.maxSpawnedAgents) throw new SpawnBudgetExhaustedError(this.maxSpawnedAgents)
  }

  private spawnHandle(task: SubAgentTask, message: string, systemPrompt: string): Promise<SpawnedAgentSnapshot> {
    return this.handleManager.spawn({
      nickname: task.id, message,
      agent: { id: task.id, name: task.name, ...(task.model ? { model: task.model } : {}), ...(systemPrompt ? { systemPrompt } : {}) },
      title: task.title, ...(task.creatorId ? { creatorAgentId: task.creatorId } : {}),
      ...(task.parentId ? { parentAgentId: task.parentId } : {}), rules: task.rules, toolsets: task.toolsets,
    })
  }

  private runTaskInput(handleId: string, input: string, signal: AbortSignal): Promise<string> {
    const rt = this.runtimes.get(handleId)
    const promise = withCapturedModelCallScopes(rt?.modelCallScopes ?? [], () => this.executeTaskInput(handleId, input, signal, rt?.attempt ?? 0))
    if (rt) { rt.run = promise; const clear = (): void => { if (rt.run === promise) rt.run = undefined }; void promise.then(clear, clear) }
    return promise
  }

  private async executeTaskInput(handleId: string, input: string, signal: AbortSignal, attempt: number): Promise<string> {
    const task = this.tasks.get(handleId), rt = this.runtimes.get(handleId)
    if (!task || !rt) throw new Error(`Unknown subagent task '${handleId}'`)
    const release = await this.gate.acquire(signal)
    try {
      if (signal.aborted) throw abortError(signal)
      if (rt.attempt !== attempt) throw new Error(`Subagent task '${handleId}' attempt was superseded by a retry`)
      task.status = 'running'; task.lastActivityAt = this.now().valueOf(); rt.currentAttemptId = crypto.randomUUID()
      if (this.durableTaskBridge) await this.durableTaskBridge.attemptStarted({ id: rt.currentAttemptId, taskId: task.id, executorId: task.agentDefName || 'subagent' }).catch(() => undefined)
      if (!rt.emittedSpawn) {
        rt.emittedSpawn = true
        this.postEvent(task, 'spawn', { agentType: task.agentDefName, prompt: task.prompt.slice(0, 200), depth: task.depth, isolation: rt.isolation })
      }
      const chunksBefore = task.recentOutputText().length
      const output = await this.runner({
        drainSteer: () => this.drainSteers(handleId), prompt: input, config: rt.config, systemPrompt: rt.systemPrompt,
        depth: task.depth + 1, task, cancelSignal: signal,
        report: {
          text: t => { if (rt.attempt === attempt) this.reportText(task, t) },
          thinking: t => { if (rt.attempt === attempt) this.reportThinking(task, t) },
          toolStart: e => { if (rt.attempt === attempt) this.reportToolStart(task, rt, e) },
          toolEnd: e => { if (rt.attempt === attempt) this.reportToolEnd(task, rt, e) },
          usage: e => { if (rt.attempt === attempt) this.reportUsage(task, e) },
        },
        ...(rt.worktree === undefined ? {} : { worktree: rt.worktree }),
      })
      if (signal.aborted) throw abortError(signal)
      const content = outputText(output)
      task.result = content
      if (task.recentOutputText().length === chunksBefore) this.reportText(task, content)
      return content
    } catch (error) {
      this.flushThinkingBurst(task)
      if (this.runtimes.get(handleId)?.attempt !== attempt) throw error
      if (signal.aborted || task.status === 'cancelled') { task.status = 'cancelled'; task.result ??= '[Sub-agent was cancelled.]' }
      else {
        task.status = 'failed'; task.error = errorMessage(error)
        const partial = error !== null && typeof error === 'object' && 'partialOutput' in error && typeof error.partialOutput === 'string' ? error.partialOutput.trim() : ''
        task.result = partial ? `${partial}\n\n[Partial result: ${task.error}]` : `Error: ${task.error}`
        this.postEvent(task, 'error', { error: task.error })
      }
      throw error
    } finally { this.flushThinkingBurst(task); this.flushTextBurst(task); release() }
  }

  private async monitor(task: SubAgentTask, attempt: number): Promise<void> {
    while (!TERMINAL_STATUSES.has(task.status)) {
      const res = await this.handleManager.wait([task.id], 60_000)
      if (this.runtimes.get(task.id)?.attempt !== attempt) return
      const snap = res.completed[0] ?? res.pending[0]
      if (snap) this.synchronize(task, snap)
    }
    const rt = this.runtimes.get(task.id)
    if (rt?.attempt !== attempt) return
    if (rt.run) await rt.run.then(() => undefined, () => undefined)
    this.flushThinkingBurst(task); this.flushTextBurst(task)
    this.postEvent(task, 'done', {
      status: task.status, error: task.error, resultPreview: (task.result ?? '').slice(0, 500), toolCalls: task.toolCallsCount,
      ...(task.apiCalls === undefined ? {} : { apiCalls: task.apiCalls }), ...(task.inputTokens === undefined ? {} : { inputTokens: task.inputTokens }),
      ...(task.outputTokens === undefined ? {} : { outputTokens: task.outputTokens }), ...(task.reasoningTokens === undefined ? {} : { reasoningTokens: task.reasoningTokens }),
      filesRead: [...task.readFiles].sort(), filesWritten: [...task.writtenFiles].sort(),
    })
    if (this.durableTaskBridge && rt.currentAttemptId !== undefined) {
      if (task.status === 'completed') await this.durableTaskBridge.attemptCompleted(rt.currentAttemptId, { deliveryId: `delivery-${task.id}-${rt.attempt}`, output: task.result ?? '' }).catch(() => undefined)
      else if (task.status === 'failed') await this.durableTaskBridge.attemptFailed(rt.currentAttemptId, { error: task.error, retryable: this.runtimes.has(task.id) }).catch(() => undefined)
    }
    await this.cleanupWorktree(task); this.compactTerminalTasks()
  }

  private synchronize(task: SubAgentTask, snap: SpawnedAgentSnapshot): void {
    if (snap.lastOutput !== undefined && snap.status !== 'error') task.result = snap.lastOutput
    if (snap.error !== undefined && snap.error !== 'cancelled') task.error = snap.error
    task.inboxSize = snap.queueSize; task.lastActivityAt = this.now().valueOf()
    if (snap.status === 'completed') task.status = 'completed'
    else if (snap.status === 'cancelled' || snap.status === 'closed' || snap.status === 'interrupted') { task.status = 'cancelled'; task.result ??= '[Sub-agent was cancelled.]' }
    else if (snap.status === 'error') { task.status = 'failed'; task.result ??= `Error: ${task.error || 'subagent execution failed'}` }
    else if (!TERMINAL_STATUSES.has(task.status)) task.status = 'running'
  }

  private async fail(task: SubAgentTask, error: string): Promise<void> {
    this.flushThinkingBurst(task)
    task.status = 'failed'; task.error = error; task.result = error; task.lastActivityAt = this.now().valueOf()
    this.postEvent(task, 'error', { error })
    this.postEvent(task, 'done', { status: task.status, error, resultPreview: error, toolCalls: 0 })
    if (this.durableTaskBridge) {
      const attemptId = crypto.randomUUID()
      try {
        await this.durableTaskBridge.attemptStarted({ id: attemptId, taskId: task.id, executorId: task.agentDefName || 'subagent' })
        await this.durableTaskBridge.attemptFailed(attemptId, { error, retryable: false })
      } catch { /* best-effort */ }
    }
    this.compactTerminalTasks()
  }

  private compactTerminalTasks(): void {
    let terminal = 0
    for (const t of this.tasks.values()) if (TERMINAL_STATUSES.has(t.status)) terminal += 1
    if (terminal <= this.maxRetainedTerminalTasks) return
    let evicted = false
    for (const [id, task] of this.tasks) {
      if (terminal <= this.maxRetainedTerminalTasks) break
      if (!TERMINAL_STATUSES.has(task.status) || this.retainTerminalTask(id)) continue
      this.archiveTerminalTask(task)
      const burst = this.thinkingBurst.get(id); if (burst) clearTimeout(burst.timer)
      this.thinkingBurst.delete(id); this.textBurst.delete(id); this.runtimes.delete(id); this.steerQueues.delete(id)
      for (const [name, tid] of this.tasksByName) if (tid === id) this.tasksByName.delete(name)
      this.tasks.delete(id); terminal -= 1; evicted = true
    }
    if (evicted) this.onTerminalTasksEvicted()
  }

  private archiveTerminalTask(t: SubAgentTask): void {
    const r = this.runtimes.get(t.id)
    if (!r) return
    this.archivedTerminalTasks.delete(t.id)
    if (this.archivedTerminalTasks.size >= DEFAULT_MAX_ARCHIVED_TERMINAL_TASKS) {
      const oldest = this.archivedTerminalTasks.keys().next().value
      if (oldest !== undefined) this.archivedTerminalTasks.delete(oldest)
    }
    this.archivedTerminalTasks.set(t.id, {
      id: t.id, name: t.name, status: t.status, sourceId: t.sourceId, model: t.model, config: r.config,
      runtime: { agentDefinition: r.agentDefinition, config: r.config, isolation: r.isolation, modelCallScopes: r.modelCallScopes, originalPrompt: r.originalPrompt, originalSystemPrompt: r.originalSystemPrompt },
      task: { apiCalls: t.apiCalls, attempt: t.attempt, creatorId: t.creatorId, depth: t.depth, error: t.error, id: t.id, inputTokens: t.inputTokens, model: t.model, name: t.name, outputTokens: t.outputTokens, parentId: t.parentId, reasoningTokens: t.reasoningTokens, result: t.result, rules: t.rules, sourceId: t.sourceId, status: t.status, title: t.title, toolCallsCount: t.toolCallsCount, toolsets: t.toolsets },
      readFiles: Object.freeze([...t.readFiles].sort().slice(0, 100)), writtenFiles: Object.freeze([...t.writtenFiles].sort().slice(0, 100)),
    })
  }

  private resolveArchivedTask(idOrName: string): ArchivedSubagentTask | undefined {
    const direct = this.archivedTerminalTasks.get(idOrName)
    if (direct) return direct
    let match: ArchivedSubagentTask | undefined
    for (const a of this.archivedTerminalTasks.values()) if (a.name === idOrName) match = a
    return match
  }

  private rebuildArchivedTask(idOrName: string): SubAgentTask | undefined {
    const a = this.resolveArchivedTask(idOrName)
    if (!a) return undefined
    this.archivedTerminalTasks.delete(a.id)
    const { task: at, runtime: ar } = a
    const task = new SubAgentTask({
      modelCallBindings: serializeModelCallScopes(ar.modelCallScopes), ...configSelectionOptions(ar.config),
      id: at.id, prompt: ar.originalPrompt, depth: at.depth, title: at.title, model: at.model, rules: at.rules, toolsets: at.toolsets,
      ...(at.name ? { name: at.name } : {}), ...(ar.agentDefinition ? { agentDefName: ar.agentDefinition.name } : {}),
      ...(at.sourceId ? { sourceId: at.sourceId } : {}), ...(at.creatorId ? { creatorId: at.creatorId } : {}), ...(at.parentId ? { parentId: at.parentId } : {}),
    })
    Object.assign(task, { apiCalls: at.apiCalls, attempt: at.attempt, error: at.error, inputTokens: at.inputTokens, outputTokens: at.outputTokens, reasoningTokens: at.reasoningTokens, result: at.result, status: at.status, toolCallsCount: at.toolCallsCount })
    for (const p of a.readFiles) task.readFiles.add(p)
    for (const p of a.writtenFiles) task.writtenFiles.add(p)
    this.tasks.set(task.id, task)
    if (task.name) this.tasksByName.set(task.name, task.id)
    this.runtimes.set(task.id, {
      ...ar, systemPrompt: effectiveSystemPrompt(ar.originalSystemPrompt, ar.agentDefinition), toolInputs: new Map(),
      worktree: undefined, attempt: at.attempt, cleanup: undefined, currentAttemptId: undefined, emittedSpawn: false, monitor: undefined, run: undefined,
    })
    return task
  }

  private reportText(task: SubAgentTask, text: string): void {
    if (!text) return
    task.recordText(text, this.now().valueOf())
    const chunks = this.textBurst.get(task.id) ?? []
    chunks.push(text); this.textBurst.set(task.id, chunks)
    if (chunks.join('').length >= 512) this.flushTextBurst(task)
  }

  private reportThinking(task: SubAgentTask, text: string): void {
    if (!text) return
    task.lastActivityAt = this.now().valueOf()
    let burst = this.thinkingBurst.get(task.id)
    if (!burst) {
      const timer = setTimeout(() => this.flushThinkingBurst(task), this.thinkingFlushIntervalMs)
      timer.unref?.()
      burst = { tail: '', truncated: false, timer }; this.thinkingBurst.set(task.id, burst)
    }
    const combined = `${burst.tail}${text}`
    if (burst.truncated || combined.length > MAX_THINKING_PREVIEW_CHARS) { burst.tail = combined.slice(-(MAX_THINKING_PREVIEW_CHARS - 1)); burst.truncated = true }
    else burst.tail = combined
  }

  private reportToolStart(task: SubAgentTask, rt: TaskRuntime, e: SubagentToolStart): void {
    this.flushThinkingBurst(task)
    task.currentTool = e.name; task.toolCallsCount += 1; task.lastActivityAt = this.now().valueOf()
    rt.toolInputs.set(e.toolCallId, e.inputs); this.flushTextBurst(task)
    this.recordToolFileAccess(task, e.name, e.inputs, { phase: 'start' })
    const inputFull = fullToolInput(e.inputs)
    this.postEvent(task, 'tool_start', { tool: e.name, toolCallId: e.toolCallId, inputPreview: previewToolInput(e.inputs), ...(inputFull === undefined ? {} : { inputFull }) })
  }

  private reportToolEnd(task: SubAgentTask, rt: TaskRuntime, e: SubagentToolEnd): void {
    this.flushThinkingBurst(task); task.currentTool = ''; task.lastActivityAt = this.now().valueOf()
    const inputs = rt.toolInputs.get(e.toolCallId) ?? {}; rt.toolInputs.delete(e.toolCallId)
    this.recordToolFileAccess(task, e.name, inputs, { phase: 'end', permitted: e.permitted, result: e.result })
    this.postEvent(task, 'tool_end', {
      tool: e.name, toolCallId: e.toolCallId, permitted: e.permitted, ...(e.durationMs === undefined ? {} : { durationMs: e.durationMs }),
      resultPreview: e.result.slice(0, 200), resultFull: clipLive(e.result, LIVE_RESULT_CHARS),
    })
  }

  private reportUsage(task: SubAgentTask, u: SubagentUsage): void {
    if (u.apiCalls !== undefined) task.apiCalls = u.apiCalls
    if (u.toolCalls !== undefined) task.toolCallsCount = u.toolCalls
    if (u.model.trim()) task.model = u.model.trim()
    task.inputTokens = u.inputTokens; task.outputTokens = u.outputTokens; task.cacheReadTokens = u.cacheReadTokens
    task.cacheCreationTokens = u.cacheCreationTokens; task.reasoningTokens = u.reasoningTokens
  }

  private flushTextBurst(task: SubAgentTask): void {
    const chunks = this.textBurst.get(task.id)
    if (!chunks?.length) return
    this.textBurst.delete(task.id)
    const text = chunks.join('')
    this.postEvent(task, 'text_burst', { chars: text.length, preview: text.length > 400 ? `…${text.slice(-400)}` : text, textFull: clipLive(text, LIVE_TEXT_CHARS) })
  }

  private flushThinkingBurst(task: SubAgentTask): void {
    const burst = this.thinkingBurst.get(task.id)
    if (!burst) return
    clearTimeout(burst.timer); this.thinkingBurst.delete(task.id)
    this.postEvent(task, 'thinking', { preview: burst.truncated ? `…${burst.tail}` : burst.tail })
  }

  private async recreateRetryWorktree(task: SubAgentTask, rt: TaskRuntime, signal: AbortSignal): Promise<void> {
    if (!this.worktree) throw new Error("isolation='worktree' requires a configured worktree port")
    if (rt.cleanup) await rt.cleanup
    signal.throwIfAborted()
    const wt = await this.worktree.create({ taskId: task.id, taskName: task.name, config: rt.config, signal })
    rt.worktree = wt; rt.cleanup = undefined; task.worktreePath = wt.path; task.worktreeBranch = wt.branch
  }

  private finishSetup(taskId: string, setup: PromiseWithResolvers<void>): void {
    if (this.setups.get(taskId) === setup.promise) { this.setups.delete(taskId); this.setupControllers.delete(taskId) }
    setup.resolve(); this.notifyWaiters()
  }

  private async cleanupWorktree(task: SubAgentTask): Promise<void> {
    const rt = this.runtimes.get(task.id), wt = rt?.worktree, port = this.worktree
    if (!rt || !wt || !port) return
    if (rt.cleanup) return rt.cleanup
    rt.cleanup = (async () => {
      try { if (await port.isClean(wt)) { await port.remove(wt); this.postEvent(task, 'worktree_removed', { path: wt.path, branch: wt.branch }) } }
      catch (error) { this.postEvent(task, 'worktree_cleanup_error', { error: errorMessage(error) }) }
    })()
    return rt.cleanup
  }

  private toolFilePaths(toolName: string, inputs: Readonly<Record<string, unknown>>): string[] {
    if (!READ_FILE_TOOLS.has(toolName) && !WRITE_FILE_TOOLS.has(toolName)) return []
    const paths = new Set<string>()
    const sources: unknown[] = toolName === 'ApplyPatchTool' ? (typeof inputs.patch === 'string' && inputs.patch ? [...inspectPatchTargets(inputs.patch).writePaths] : [])
      : toolName === 'ViewImage' ? (Array.isArray(inputs.images) ? inputs.images.map((i: unknown) => typeof i === 'object' && i !== null && 'path' in i ? i.path : undefined) : [])
      : toolName === 'XlsxConvert' || toolName === 'generate_image' ? [inputs.output_path]
        : toolName === 'copy_file' ? [inputs.destination] : toolName === 'move_file' ? [inputs.source, inputs.destination] : FILE_PATH_KEYS.map(k => inputs[k])
    for (const value of sources) {
      for (const raw of typeof value === 'string' ? [value] : Array.isArray(value) ? value.filter((x): x is string => typeof x === 'string') : []) {
        if (!raw || raw.includes('\0')) continue
        const resolved = this.pathResolver(raw)
        if (resolved) paths.add(resolved)
      }
    }
    return [...paths]
  }

  private resolveTask(idOrName: string): SubAgentTask | undefined { return this.tasks.get(idOrName) ?? this.tasks.get(this.tasksByName.get(idOrName) ?? '') }
  private claimTaskId(raw: string): string { const id = raw.trim(); if (!id || this.tasks.has(id)) throw new Error(`Subagent id '${id}' is unavailable`); return id }
  private notifyWaiters(): void { for (const r of this.waiters) r(); this.waiters.clear() }
}

export function filterSubagentTools<T extends Record<string, unknown>>(options: FilterSubagentToolsOptions<T>): FilteredSubagentTools<T> {
  const c = options.config ?? {}, wl = stringList(c._toolsWhitelist), al = stringList(c._toolsAllowed), ex = stringList(c._toolsExcluded)
  const blockDel = options.isSubagent && c._allowSubagentDelegation !== true
  const denied = (n: string): string => `Error: tool '${n}' is not allowed for this agent.`
  const admits = (n: string): boolean => Boolean(n && n !== '\0') && !(blockDel && SUBAGENT_BLOCKED_TOOLS.has(n))
    && !(options.isSubagent && (isPrivateToolName(n) || isUserQuestionTool(n)))
    && (!wl.length || toolListAdmits(wl, n)) && (!al.length || toolListAdmits(al, n)) && (!ex.length || !toolListAdmits(ex, n))
  const schemas = options.toolSchemas
  const names = schemas ? new Set(schemas.flatMap(s => typeof s.name === 'string' && s.name ? [s.name] : [])) : undefined
  const toolSchemas = Object.freeze(schemas ? schemas.filter(s => typeof s.name === 'string' && admits(s.name)) : [])
  const execute = options.toolExecutor === undefined ? undefined
    : (name: string, inputs: Readonly<Record<string, unknown>>) => ((!names || names.has(name)) && admits(name) ? options.toolExecutor!(name, inputs) : denied(name))
  return Object.freeze({ toolSchemas, execute })
}

function configSelectionOptions(c: Readonly<Record<string, unknown>>): Partial<SubAgentTaskOptions> {
  const ws = stringValue(c._nativeSubagentWorkspace)
  return {
    ...(typeof c.providerProfile === 'string' ? { providerProfile: c.providerProfile } : {}),
    ...(typeof c.reasoningEffort === 'string' ? { reasoningEffort: c.reasoningEffort } : {}),
    ...(typeof c._nativeSubagentProviderRoute === 'string' ? { providerRoute: c._nativeSubagentProviderRoute } : {}),
    ...(ws ? { workspace: ws } : {}),
  }
}

function effectiveMaxDepth(def: AgentDefinition | undefined, managerDefault: number): { readonly limit: number; readonly source: string } {
  const v: unknown = def?.maxDepth
  return typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= managerDefault
    ? { limit: v, source: `agent definition '${def?.name ?? 'unknown'}'` } : { limit: managerDefault, source: 'manager default' }
}

function effectiveConfig(config: Readonly<Record<string, unknown>>, def: AgentDefinition | undefined): Readonly<Record<string, unknown>> {
  const eff: Record<string, unknown> = { ...config }
  if (!def) return Object.freeze(eff)
  if (def.model && !eff.model) eff.model = def.model
  const allowed = intersectToolLists(stringList(config._toolsAllowed), def.allowedTools)
  if (allowed !== undefined) eff._toolsAllowed = allowed
  const whitelist = intersectToolLists(stringList(config._toolsWhitelist), def.tools.length ? def.tools : null)
  if (whitelist !== undefined) eff._toolsWhitelist = whitelist
  const excluded = [...new Set([...stringList(config._toolsExcluded), ...def.excludeTools])]
  if (excluded.length) eff._toolsExcluded = excluded
  return Object.freeze(eff)
}

function intersectToolLists(caller: readonly string[], def: readonly string[] | null): string[] | undefined {
  if (def === null) return caller.length ? [...caller] : undefined
  if (!caller.length) return def.length ? [...def] : ['\0']
  const out = new Set<string>()
  for (const l of caller) for (const r of def) {
    const lw = l.length > 1 && l.endsWith('*'), rw = r.length > 1 && r.endsWith('*')
    const hit = !lw && !rw ? (l === r ? l : undefined)
      : !lw ? (toolPatternMatches(r, l) ? l : undefined) : !rw ? (toolPatternMatches(l, r) ? r : undefined)
        : l.slice(0, -1).startsWith(r.slice(0, -1)) ? l : r.slice(0, -1).startsWith(l.slice(0, -1)) ? r : undefined
    if (hit !== undefined) out.add(hit)
  }
  return out.size ? [...out] : ['\0']
}

function titleFromPrompt(prompt: string, name?: string): string {
  const first = prompt.replace(/\r\n?/gu, '\n').split('\n').find(l => l.trim())
  const clean = (first ?? name ?? 'Subagent').trim().replace(/^(?:#{1,6}|[-+*>]|\d+[.)])\s+/u, '')
  return normalizeAgentTitle([...(clean || name || 'Subagent')].slice(0, MAX_AGENT_TITLE_LENGTH).join('').trimEnd() || 'Subagent')
}
function freezeLabels(vs: readonly string[] | undefined): readonly string[] {
  return !vs?.length ? Object.freeze([]) : Object.freeze([...new Set(vs.filter(v => typeof v === 'string').map(v => v.replace(/[\t\r\n]+/gu, ' ').replace(/\s+/gu, ' ').trim()).filter(Boolean))])
}

function configuredToolsets(c: Readonly<Record<string, unknown>>): readonly string[] {
  const wl = stringList(c._toolsWhitelist), al = stringList(c._toolsAllowed), ex = stringList(c._toolsExcluded)
  const constrained = wl.length ? (al.length ? (intersectToolLists(wl, al) ?? []) : wl) : al
  return freezeLabels(constrained.filter(n => n !== '\0' && !toolListAdmits(ex, n)))
}

function runtimePolicyRules(c: Readonly<Record<string, unknown>>, isolation: string): readonly string[] {
  const p = stringValue(c.permissionMode)
  return freezeLabels([...(p ? [`permission:${p}`] : []), c._allowSubagentDelegation === true ? 'delegation:allowed' : 'delegation:blocked', ...(isolation ? [`isolation:${isolation}`] : [])])
}
/** Every child gets the caller framing, with or without a definition prompt or base prompt. */
function effectiveSystemPrompt(base: string, def: AgentDefinition | undefined): string {
  if (def?.systemPrompt) return `${SUBAGENT_CALLER_PROMPT}\n\n${def.systemPrompt.trim()}\n\n${base}`
  return base.trim() ? `${SUBAGENT_CALLER_PROMPT}\n\n${base}` : SUBAGENT_CALLER_PROMPT
}

function outputText(output: SubagentTaskRunResult | string): string {
  const content = typeof output === 'string' ? output : output.content
  if (typeof content !== 'string') throw new TypeError('subagent runner must return a string or { content: string }')
  if (!content.trim()) throw new Error('Subagent completed without a final response')
  return content
}

function withoutLiveOnlyFields(data: Readonly<Record<string, unknown>>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(data).filter(([k]) => !(LIVE_ONLY_EVENT_FIELDS as readonly string[]).includes(k)))
}
function clipLive(v: string, max: number): string { return v.length <= max ? v : `${v.slice(0, max - 1)}…` }
function fullToolInput(inputs: Readonly<Record<string, unknown>>): string | undefined {
  try { const j = JSON.stringify(inputs); return typeof j === 'string' ? clipLive(j, LIVE_ARGUMENT_CHARS) : undefined } catch { return undefined }
}

function previewToolInput(inputs: Readonly<Record<string, unknown>>): string {
  const pieces: string[] = []
  for (const [k, v] of Object.entries(inputs)) {
    const t = Array.isArray(v) ? v.map(String).join(' ') : String(v)
    pieces.push(`${k}=${t.length > 60 ? `${t.slice(0, 57)}…` : t}`)
    if (pieces.join(', ').length > 200) break
  }
  return pieces.join(', ').slice(0, 200)
}

function stringList(v: unknown): string[] { return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [] }
function stringValue(v: unknown): string { return typeof v === 'string' ? v.trim() : '' }
function positiveInteger(v: number, name: string): number { if (!Number.isSafeInteger(v) || v <= 0) throw new TypeError(`${name} must be a positive safe integer`); return v }
function positiveIntegerOrInfinity(v: number, name: string): number { return v === Number.POSITIVE_INFINITY ? v : positiveInteger(v, name) }
function errorMessage(e: unknown): string { return e instanceof Error ? e.message : String(e) }
function abortError(s: AbortSignal): Error { return s.reason instanceof Error ? s.reason : new Error('Subagent was cancelled') }

function timeout(ms: number): { readonly dispose: () => void; readonly promise: Promise<void> } {
  let timer: ReturnType<typeof setTimeout> | undefined
  const promise = new Promise<void>(resolve => { timer = setTimeout(resolve, ms) })
  return Object.freeze({ promise, dispose: () => { if (timer !== undefined) clearTimeout(timer) } })
}

class ConcurrencyGate {
  private active = 0
  private readonly waiters: Array<{ readonly reject: (r: unknown) => void; readonly resolve: (rel: () => void) => void; readonly signal: AbortSignal; readonly onAbort: () => void }> = []
  constructor(private capacity: number) {}
  increaseTo(capacity: number): void { this.capacity = Math.max(this.capacity, capacity); this.dispatch() }
  acquire(signal: AbortSignal): Promise<() => void> {
    if (signal.aborted) return Promise.reject(abortError(signal))
    if (this.active < this.capacity) { this.active += 1; return Promise.resolve(this.release()) }
    return new Promise((resolve, reject) => {
      const onAbort = (): void => { const i = this.waiters.findIndex(w => w.signal === signal); if (i >= 0) this.waiters.splice(i, 1); reject(abortError(signal)) }
      signal.addEventListener('abort', onAbort, { once: true }); this.waiters.push({ resolve, reject, signal, onAbort })
    })
  }
  private release(): () => void {
    let released = false
    return (): void => { if (released) return; released = true; this.active = Math.max(0, this.active - 1); this.dispatch() }
  }
  private dispatch(): void {
    while (this.active < this.capacity && this.waiters.length) {
      const w = this.waiters.shift()!
      w.signal.removeEventListener('abort', w.onAbort)
      if (w.signal.aborted) { w.reject(abortError(w.signal)); continue }
      this.active += 1; w.resolve(this.release())
    }
  }
}
