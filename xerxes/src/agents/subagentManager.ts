// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AgentDefinition } from './definitions.js'
import { toolListAdmits, toolPatternMatches } from './toolPatterns.js'
import { captureModelCallScopes, serializeModelCallScopes, withCapturedModelCallScopes, type ModelCallBinding, type ModelCallScope } from '../llms/callBudget.js'
import { WorktreeSetupError } from './worktreeOptions.js'
import { ValidationError } from '../core/errors.js'
import {
  MAX_AGENT_TITLE_LENGTH,
  normalizeAgentTitle,
  SpawnedAgentManager,
  type SpawnedAgentManagerPort,
  type SpawnedAgentSnapshot,
} from '../operators/subagents.js'
import type { DurableTaskBridge } from '../tasks/durableTaskBridge.js'
import { inspectPatchTargets } from '../tools/applyPatchTool.js'

export const SUBAGENT_CALLER_PROMPT = [
  'You are now running as a subagent. All the user messages are sent by the main agent.',
  'The main agent cannot see your context; it can only see your last message when you finish the task.',
  'You must treat the parent agent as your caller. Do not directly ask the end user questions.',
  'If something is unclear, explain the ambiguity in your final summary to the parent agent.',
  'Stay within the delegated objective and ownership boundary; do not duplicate or broaden the parent task.',
  'The filesystem is shared with the parent and other agents. Preserve unrelated and concurrent changes.',
  'Return a distilled final summary with the outcome, concrete evidence, files read or changed, verification, and any blocker or remaining risk.',
].join(' ')

export const SUBAGENT_BLOCKED_TOOLS = Object.freeze(new Set([
  'AgentTool',
  'PlanTool',
  'AwaitAgents',
  'CheckAgentMessages',
  'HandoffTool',
  'PeekAgent',
  // Delegated agents use plugins; only the user-facing session installs them.
  'PluginManageTool',
  'ResetAgent',
  'SendMessageTool',
  'SetInteractionModeTool',
  'EnterPlanModeTool',
  'ExitPlanModeTool',
  'SpawnAgents',
  // Immortals board tools resolve an unknown caller to `coordinator`, so a
  // subagent must never hold them. Swarm workers get their own per-worker
  // registrations (swarm/runner.ts) that do not pass through this filter.
  'swarm',
  'post_message',
  'read_board',
  'swarm_wait',
  'TaskCreateTool',
  'TaskGetTool',
  'TaskListTool',
  'TaskOutputTool',
  'TaskStopTool',
  'TaskUpdateTool',
  'Workflow',
]))

const READ_FILE_TOOLS = new Set(['ReadFile', 'read_file', 'analyze_code_structure', 'FileOutlineTool', 'XlsxReader'])
const WRITE_FILE_TOOLS = new Set([
  'AppendFile',
  'ApplyPatchTool',
  'FileEditTool',
  'NotebookEditTool',
  'WriteFile',
  'XlsxConvert',
  'XlsxWriter',
  'delete_file',
  'find_and_replace',
  'copy_file',
  'move_file',
  'generate_image',
  'replace_in_file',
  'write_file',
])
const FILE_PATH_KEYS = ['file_path', 'path', 'notebook_path'] as const
const TERMINAL_STATUSES = new Set<SubAgentStatus>(['cancelled', 'completed', 'failed'])
/**
 * Same cap the daemon puts on main-session steering. A user hammering the
 * box while a child is mid-tool-call should not be able to queue unbounded
 * text that all lands at once on the next boundary.
 */
const MAX_QUEUED_SUBAGENT_STEERS = 8
const DEFAULT_THINKING_FLUSH_INTERVAL_MS = 250
const MAX_THINKING_PREVIEW_CHARS = 400
/** Hard ceiling on simultaneously live subagent tasks; bounds recursive fan-out. */
export const DEFAULT_MAX_SPAWNED_AGENTS = 100
/** Terminal tasks retained for inspection before the oldest are evicted. */
export const DEFAULT_MAX_RETAINED_TERMINAL_TASKS = 128

/**
 * The live-agent cap was full when a spawn was asked for. Nothing was
 * registered, so a caller that can wait (a workflow queueing its agents) may
 * retry once a live task finishes; callers that cannot wait surface it.
 */
export class SpawnBudgetExhaustedError extends Error {
  constructor(readonly maxSpawnedAgents: number) {
    super(`Spawned-agent budget (${maxSpawnedAgents}) reached: cannot spawn another subagent until a live task finishes`)
    this.name = 'SpawnBudgetExhaustedError'
  }
}

export type SubAgentStatus = 'cancelled' | 'completed' | 'failed' | 'pending' | 'running'

export interface SubAgentTaskSnapshot {
  /** Zero-based execution generation; incremented for every retry. */
  readonly attempt?: number
  readonly agentDef: string
  readonly apiCalls: number | undefined
  readonly completionSummary: string | undefined
  readonly creatorId: string
  readonly currentTool: string
  readonly depth: number
  readonly error: string
  readonly id: string
  readonly idleMilliseconds: number | undefined
  readonly inboxSize: number
  readonly inputTokens: number | undefined
  readonly messagesSent: number
  readonly model: string
  readonly name: string
  readonly outputTokens: number | undefined
  readonly parentId: string
  readonly prompt: string
  readonly readFiles: readonly string[]
  readonly reasoningTokens: number | undefined
  readonly recentOutput: string
  readonly result: string | undefined
  readonly rules: readonly string[]
  readonly status: SubAgentStatus
  readonly title: string
  readonly toolCallsCount: number
  readonly toolsets: readonly string[]
  readonly worktreeBranch: string
  readonly worktreePath: string
  readonly writtenFiles: readonly string[]
}

/** Only provider selection may change when continuing a terminal identity. */
export interface SubagentModelSelection {
  readonly model?: string
  readonly providerProfile?: string
  readonly reasoningEffort?: string
}

export interface SubagentRetryOptions {
  readonly message?: string
  /** Host-verified requester; names are resolved within this owner only. */
  readonly sourceAgentId?: string
  readonly selection?: SubagentModelSelection
  readonly signal?: AbortSignal
}

/** Native retry extension; the generic handle port and persisted shapes stay unchanged. */
export interface RetryableSubagentManagerPort extends SpawnedAgentManagerPort {
  retry?(handleId: string, options: SubagentRetryOptions): Promise<SpawnedAgentSnapshot>
}

/** Fully resolved by the host, never an arbitrary execution-config patch. */
export interface SubagentRetryConfiguration {
  readonly model: string
  readonly providerProfile: string | undefined
  readonly reasoningEffort: string | undefined
  readonly providerRoute: string | undefined
  readonly hostGeneration: number
}

export interface SubAgentTaskOptions {
  readonly modelCallBindings?: readonly ModelCallBinding[]
  readonly providerProfile?: string
  readonly reasoningEffort?: string
  readonly providerRoute?: string
  /** Absolute project root captured for this task before asynchronous setup. */
  readonly workspace?: string
  readonly agentDefName?: string
  readonly creatorId?: string
  readonly depth?: number
  readonly id?: string
  readonly model?: string
  readonly name?: string
  readonly parentId?: string
  readonly prompt?: string
  readonly rules?: readonly string[]
  /** Parent daemon session that owns this delegated task. */
  readonly sourceId?: string
  readonly title?: string
  readonly toolsets?: readonly string[]
}

/** One delegated task plus the state exposed to its parent. */
export class SubAgentTask {
  readonly modelCallBindings: readonly ModelCallBinding[]
  providerProfile: string | undefined
  reasoningEffort: string | undefined
  providerRoute: string | undefined
  readonly workspace: string | undefined
  readonly agentDefName: string
  readonly creatorId: string
  readonly depth: number
  readonly id: string
  model: string
  readonly name: string
  readonly parentId: string
  readonly prompt: string
  readonly rules: readonly string[]
  readonly sourceId: string
  readonly title: string
  readonly toolsets: readonly string[]
  apiCalls: number | undefined
  /** Zero-based execution generation; incremented synchronously before retry. */
  attempt = 0
  currentTool = ''
  error = ''
  inboxSize = 0
  lastActivityAt: number | undefined
  messagesSent = 0
  cacheCreationTokens: number | undefined
  cacheReadTokens: number | undefined
  inputTokens: number | undefined
  outputTokens: number | undefined
  reasoningTokens: number | undefined
  result: string | undefined
  status: SubAgentStatus = 'pending'
  toolCallsCount = 0
  worktreeBranch = ''
  worktreePath = ''
  readonly readFiles = new Set<string>()
  readonly writtenFiles = new Set<string>()
  private readonly recentOutput: string[] = []

  constructor(options: SubAgentTaskOptions = {}) {
    this.modelCallBindings = Object.freeze([...(options.modelCallBindings ?? [])])
    this.providerProfile = options.providerProfile
    this.reasoningEffort = options.reasoningEffort
    this.providerRoute = options.providerRoute
    this.workspace = options.workspace
    this.id = options.id ?? ''
    this.prompt = options.prompt ?? ''
    this.sourceId = options.sourceId?.trim() ?? ''
    this.creatorId = options.creatorId?.trim() ?? ''
    this.parentId = options.parentId?.trim() || this.creatorId
    this.depth = options.depth ?? 0
    this.name = options.name?.trim() || this.id.slice(0, 8)
    this.title = normalizeAgentTitle(options.title ?? (this.name || 'Subagent'))
    this.agentDefName = options.agentDefName ?? ''
    this.model = options.model?.trim() ?? ''
    this.rules = freezeLabels(options.rules)
    this.toolsets = freezeLabels(options.toolsets)
  }

  /** Push one emitted text chunk into the bounded recent-output ring. */
  recordText(text: string, now = Date.now()): void {
    if (!text) return
    this.recentOutput.push(text)
    while (this.recentOutput.length > 32) this.recentOutput.shift()
    this.lastActivityAt = now
  }

  /** Return the tail of streamed output without expanding the caller's context unboundedly. */
  recentOutputText(maxChars = 2_000): string {
    const joined = this.recentOutput.join('')
    return joined.length > maxChars ? `…${joined.slice(-maxChars)}` : joined
  }

  snapshot(now = Date.now()): SubAgentTaskSnapshot {
    return Object.freeze({
      id: this.id,
      attempt: this.attempt,
      name: this.name,
      title: this.title,
      prompt: this.prompt.slice(0, 200),
      status: this.status,
      result: this.result === undefined ? undefined : this.result.slice(0, 500),
      depth: this.depth,
      agentDef: this.agentDefName,
      creatorId: this.creatorId,
      parentId: this.parentId,
      model: this.model,
      rules: this.rules,
      toolsets: this.toolsets,
      apiCalls: this.apiCalls,
      inputTokens: this.inputTokens,
      outputTokens: this.outputTokens,
      reasoningTokens: this.reasoningTokens,
      completionSummary: this.result === undefined ? undefined : this.result.slice(0, 500),
      worktreePath: this.worktreePath,
      worktreeBranch: this.worktreeBranch,
      error: this.error,
      messagesSent: this.messagesSent,
      inboxSize: this.inboxSize,
      currentTool: this.currentTool,
      toolCallsCount: this.toolCallsCount,
      readFiles: Object.freeze([...this.readFiles].sort().slice(0, 20)),
      writtenFiles: Object.freeze([...this.writtenFiles].sort().slice(0, 20)),
      recentOutput: this.recentOutputText(),
      idleMilliseconds: this.lastActivityAt === undefined ? undefined : Math.max(0, now - this.lastActivityAt),
    })
  }
}

export interface SubagentWorktree {
  readonly branch: string
  readonly path: string
}

/** Explicit git/worktree boundary. The manager never invokes git or changes process cwd itself. */
export interface SubagentWorktreePort {
  create(request: {
    readonly taskId: string
    readonly taskName: string
    readonly config?: Readonly<Record<string, unknown>>
    readonly signal?: AbortSignal
  }): Promise<SubagentWorktree>
  isClean(worktree: SubagentWorktree): Promise<boolean>
  remove(worktree: SubagentWorktree): Promise<void>
}

export interface SubagentToolStart {
  readonly inputs: Readonly<Record<string, unknown>>
  readonly name: string
  readonly toolCallId: string
}

export interface SubagentToolEnd {
  readonly durationMs?: number
  readonly name: string
  readonly permitted: boolean
  readonly result: string
  readonly toolCallId: string
}

export interface SubagentRunReporter {
  text(text: string): void
  thinking(text: string): void
  toolEnd(event: SubagentToolEnd): void
  toolStart(event: SubagentToolStart): void
  usage(event: SubagentUsage): void
}

export interface SubagentUsage {
  readonly apiCalls?: number
  readonly cacheCreationTokens?: number
  readonly cacheReadTokens?: number
  readonly inputTokens?: number
  readonly model: string
  readonly outputTokens?: number
  readonly reasoningTokens?: number
  readonly toolCalls?: number
}

export interface SubagentTaskRunRequest {
  readonly cancelSignal: AbortSignal
  /**
   * Steering text the user has sent to this child since the last
   * provider/tool boundary, newest last. The streaming loop already accepts
   * a `drainSteer` dependency and drains it at each boundary, so a runner
   * forwards this straight through — no loop changes, and a child receives
   * a redirect with exactly the same semantics a main session does.
   *
   * Draining is destructive: each message is delivered once. A task that is
   * cancelled or superseded before its next boundary drops whatever is
   * queued, which is correct — that text was addressed to work that is no
   * longer running.
   */
  readonly drainSteer: () => readonly string[]
  readonly config: Readonly<Record<string, unknown>>
  readonly depth: number
  readonly prompt: string
  readonly report: SubagentRunReporter
  readonly systemPrompt: string
  readonly task: SubAgentTask
  readonly worktree?: SubagentWorktree
}

export interface SubagentTaskRunResult {
  readonly content: string
}

/** Caller-owned execution boundary for a subagent turn. */
export type SubagentTaskRunner = (
  request: SubagentTaskRunRequest,
) => Promise<SubagentTaskRunResult | string> | SubagentTaskRunResult | string

/**
 * The fan-out an agent belongs to: a workflow run (`id`), its name
 * (`label`) and the phase the agent ran in. Carried on the task config as
 * `_agentGroup` so it reaches every event, snapshot and saved record, which
 * is how a client draws one workflow's agents together.
 */
export interface SubAgentGroup {
  readonly id: string
  readonly label?: string
  readonly phase?: string
  /** A workflow agent's request fingerprint, so a resumed run finds the agent it already started. */
  readonly key?: string
}

/** Config key holding a task's {@link SubAgentGroup}. */
export const SUBAGENT_GROUP_CONFIG_KEY = '_agentGroup'

/** A validated group from untrusted input (config, persisted records, wire payloads). */
export function subagentGroupOf(value: unknown): SubAgentGroup | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  const record = value as Record<string, unknown>
  const text = (field: unknown, limit: number) => typeof field === 'string' && field.trim() ? field.trim().slice(0, limit) : undefined
  const id = text(record.id, 128)
  if (!id) return undefined
  const label = text(record.label, 200)
  const phase = text(record.phase, 200)
  const key = text(record.key, 64)
  return Object.freeze({ id, ...(label ? { label } : {}), ...(phase ? { phase } : {}), ...(key ? { key } : {}) })
}

export interface SubAgentEvent {
  readonly group?: SubAgentGroup
  readonly providerProfile?: string
  readonly reasoningEffort?: string
  readonly agent: string
  readonly agentType: string
  readonly apiCalls: number | undefined
  readonly completionSummary: string | undefined
  readonly creatorId: string
  readonly data: Readonly<Record<string, unknown>>
  readonly depth: number
  readonly filesRead: readonly string[]
  readonly cacheCreationTokens: number | undefined
  readonly cacheReadTokens: number | undefined
  readonly filesWritten: readonly string[]
  readonly goal: string
  readonly inputTokens: number | undefined
  readonly model: string
  readonly outputTokens: number | undefined
  readonly parentId: string
  readonly reasoningTokens: number | undefined
  readonly rules: readonly string[]
  readonly sequence: number
  readonly sourceId: string
  readonly taskId: string
  readonly timestamp: string
  readonly title: string
  readonly toolCalls: number
  readonly toolsets: readonly string[]
  readonly type: string
}

export interface SubAgentManagerOptions {
  readonly durableTaskBridge?: DurableTaskBridge
  readonly idFactory?: () => string
  readonly maxConcurrent?: number
  readonly maxDepth?: number
  /** Hard cap on pending/running subagent tasks; terminal history does not consume it. */
  readonly maxSpawnedAgents?: number
  /** Terminal tasks retained before the oldest are evicted; defaults to DEFAULT_MAX_RETAINED_TERMINAL_TASKS. */
  readonly maxRetainedTerminalTasks?: number
  /**
   * Terminal handles retained by the native layer before the oldest are
   * evicted; defaults to the native DEFAULT_MAX_RETAINED_TERMINAL_HANDLES.
   * Waits resolve from the retained task snapshot once a handle is evicted.
   */
  readonly maxRetainedTerminalHandles?: number
  readonly now?: () => Date
  readonly onEvent?: (event: SubAgentEvent) => void
  /**
   * Called after terminal tasks were evicted from the live set, so a host can
   * drop per-task state it keeps beside the manager for tasks that are gone.
   */
  readonly onTerminalTasksEvicted?: () => void
  readonly pathResolver?: (rawPath: string) => string | undefined
  /**
   * Terminal tasks a host still has to read in full, such as results a parent
   * turn is waiting to receive. Eviction skips them until the host lets go.
   */
  readonly retainTerminalTask?: (taskId: string) => boolean
  readonly runner: SubagentTaskRunner
  /** Maximum cadence for live reasoning previews from each agent. */
  readonly thinkingFlushIntervalMs?: number
  readonly worktree?: SubagentWorktreePort
}

export interface SpawnSubAgentOptions {
  readonly agentDefinition?: AgentDefinition
  /**
   * Execution generation to start at. A respawn of a task recovered after a
   * restart continues its persisted attempt count; restarting at zero would
   * reuse a generation the parent already received and drop the new result.
   */
  readonly attempt?: number
  readonly config?: Readonly<Record<string, unknown>>
  readonly creatorId?: string
  readonly depth?: number
  /**
   * Explicit stable task id. Retry paths reuse the dead task's identity so
   * the same agent (not a lookalike) continues; collisions are rejected.
   */
  readonly id?: string
  readonly isolation?: string
  readonly model?: string
  readonly name?: string
  readonly parentId?: string
  readonly prompt: string
  readonly rules?: readonly string[]
  /** Parent daemon session used to route live events without cross-session leakage. */
  readonly sourceId?: string
  readonly systemPrompt?: string
  readonly title?: string
  readonly toolsets?: readonly string[]
}

export interface WaitForOptions {
  readonly extraWake?: () => boolean
  readonly timeoutMs?: number
}

export interface FilteredSubagentTools<T extends Record<string, unknown>> {
  readonly execute: SubagentToolExecutor | undefined
  readonly toolSchemas: readonly T[]
}

export type SubagentToolExecutor = (
  toolName: string,
  inputs: Readonly<Record<string, unknown>>,
) => Promise<string> | string

export interface FilterSubagentToolsOptions<T extends Record<string, unknown>> {
  readonly config?: Readonly<Record<string, unknown>>
  readonly isSubagent: boolean
  readonly toolExecutor?: SubagentToolExecutor
  readonly toolSchemas?: readonly T[]
}

interface TaskRuntime {
  readonly modelCallScopes: readonly ModelCallScope[]
  readonly agentDefinition: AgentDefinition | undefined
  config: Readonly<Record<string, unknown>>
  readonly isolation: string
  readonly originalPrompt: string
  readonly originalSystemPrompt: string
  readonly systemPrompt: string
  readonly toolInputs: Map<string, Readonly<Record<string, unknown>>>
  worktree: SubagentWorktree | undefined
  /**
   * Monotonic attempt counter. Retry increments it synchronously so a
   * superseded attempt's settling runner or monitor can never clobber the
   * state of the new attempt.
   */
  attempt: number
  cleanup: Promise<void> | undefined
  emittedSpawn: boolean
  monitor: Promise<void> | undefined
  /** In-flight runner turn; cancellation is cooperative so monitors await it before terminal bookkeeping. */
  run: Promise<string> | undefined
  /** Stable id of the current execution attempt, used for durable event logging. */
  currentAttemptId: string | undefined
}

/**
 * Everything needed to rebuild a task evicted from live state so its stable
 * identity can be retried while its persisted conversation survives.
 */
interface ArchivedSubagentTask {
  readonly modelCallScopes: readonly ModelCallScope[]
  readonly agentDefinition: AgentDefinition | undefined
  readonly apiCalls: number | undefined
  readonly attempt: number
  readonly config: Readonly<Record<string, unknown>>
  readonly creatorId: string
  readonly depth: number
  readonly error: string
  readonly id: string
  readonly inputTokens: number | undefined
  readonly isolation: string
  readonly model: string
  readonly name: string
  readonly originalPrompt: string
  readonly originalSystemPrompt: string
  readonly outputTokens: number | undefined
  readonly parentId: string
  readonly readFiles: readonly string[]
  readonly reasoningTokens: number | undefined
  readonly result: string | undefined
  readonly rules: readonly string[]
  readonly sourceId: string
  readonly status: SubAgentStatus
  readonly title: string
  readonly toolCallsCount: number
  readonly toolsets: readonly string[]
  readonly writtenFiles: readonly string[]
}

export interface SubAgentTaskRef {
  readonly archived: boolean
  readonly id: string
  readonly name: string
  readonly status: SubAgentStatus
}

/** Evicted terminal tasks kept retryable by id or name before the oldest archive entries drop. */
export const DEFAULT_MAX_ARCHIVED_TERMINAL_TASKS = 256

interface ThinkingBurst {
  readonly timer: ReturnType<typeof setTimeout>
  tail: string
  truncated: boolean
}

/**
 * Agent-facing compatibility manager built on the native `SpawnedAgentManager`.
 *
 * This layer supplies Python-era task snapshots, mailbox events, capability
 * filtering, file-change coordination, and worktree ports while leaving
 * concrete LLM execution, git actions, and file resolution to injected hosts.
 */
export class SubAgentManager {
  readonly maxDepth: number
  readonly maxSpawnedAgents: number
  maxConcurrent: number
  private readonly archivedTerminalTasks = new Map<string, ArchivedSubagentTask>()
  private readonly durableTaskBridge: DurableTaskBridge | undefined
  private readonly eventSink: (event: SubAgentEvent) => void
  private readonly gate: ConcurrencyGate
  private readonly handleManager: SpawnedAgentManager
  private readonly idFactory: () => string
  private readonly mailbox: SubAgentEvent[] = []
  private readonly maxRetainedTerminalTasks: number
  private sequence = 0
  private readonly now: () => Date
  private readonly onTerminalTasksEvicted: () => void
  private readonly retainTerminalTask: (taskId: string) => boolean
  private readonly pathResolver: (rawPath: string) => string | undefined
  private runner: SubagentTaskRunner
  private readonly runtimes = new Map<string, TaskRuntime>()
  private readonly resets = new Map<string, Promise<SubAgentTask | undefined>>()
  /** Pre-handle worktree setup remains live for waits and spawn-budget accounting. */
  private readonly setups = new Map<string, Promise<void>>()
  private readonly setupControllers = new Map<string, AbortController>()
  /**
   * Steering messages queued per task, drained by the runner at the child's
   * next provider/tool boundary. Mirrors `DaemonRuntime.steerQueues`, which
   * is the same mechanism for main sessions.
   */
  private readonly steerQueues = new Map<string, string[]>()
  private readonly tasksByName = new Map<string, string>()
  private readonly textBurst = new Map<string, string[]>()
  private readonly thinkingBurst = new Map<string, ThinkingBurst>()
  private readonly thinkingFlushIntervalMs: number
  private readonly waiters = new Set<() => void>()
  private readonly worktree: SubagentWorktreePort | undefined
  readonly tasks = new Map<string, SubAgentTask>()

  constructor(options: SubAgentManagerOptions) {
    if (typeof options.runner !== 'function') throw new TypeError('runner must be a function')
    this.durableTaskBridge = options.durableTaskBridge
    this.runner = options.runner
    this.maxConcurrent = positiveIntegerOrInfinity(options.maxConcurrent ?? Number.POSITIVE_INFINITY, 'maxConcurrent')
    this.maxDepth = positiveIntegerOrInfinity(options.maxDepth ?? Number.POSITIVE_INFINITY, 'maxDepth')
    this.maxSpawnedAgents = positiveIntegerOrInfinity(options.maxSpawnedAgents ?? DEFAULT_MAX_SPAWNED_AGENTS, 'maxSpawnedAgents')
    this.maxRetainedTerminalTasks = positiveInteger(
      options.maxRetainedTerminalTasks ?? DEFAULT_MAX_RETAINED_TERMINAL_TASKS,
      'maxRetainedTerminalTasks',
    )
    this.gate = new ConcurrencyGate(this.maxConcurrent)
    this.now = options.now ?? (() => new Date())
    this.idFactory = options.idFactory ?? (() => `subagent_${crypto.randomUUID().replaceAll('-', '').slice(0, 12)}`)
    this.eventSink = options.onEvent ?? (() => undefined)
    this.onTerminalTasksEvicted = options.onTerminalTasksEvicted ?? (() => undefined)
    this.retainTerminalTask = options.retainTerminalTask ?? (() => false)
    this.pathResolver = options.pathResolver ?? (rawPath => rawPath)
    this.thinkingFlushIntervalMs = positiveInteger(
      options.thinkingFlushIntervalMs ?? DEFAULT_THINKING_FLUSH_INTERVAL_MS,
      'thinkingFlushIntervalMs',
    )
    this.worktree = options.worktree
    this.handleManager = new SpawnedAgentManager({
      idFactory: this.idFactory,
      ...(options.maxRetainedTerminalHandles === undefined
        ? {}
        : { maxRetainedTerminalHandles: options.maxRetainedTerminalHandles }),
      now: this.now,
      runner: async (request, signal) => this.runTaskInput(request.handleId, request.input, signal),
    })
  }

  /**
   * Queue a message for a running child. Returns false when the task is
   * unknown or already finished — a steer has nowhere to land once a task
   * is terminal, and silently accepting it would tell the user their
   * redirect was delivered when nothing will ever read it.
   */
  steer(taskId: string, message: string): boolean {
    const task = this.tasks.get(taskId)
    const cleaned = message.trim()
    if (task === undefined || !cleaned) return false
    if (TERMINAL_STATUSES.has(task.status)) return false
    const queue = this.steerQueues.get(taskId) ?? []
    if (queue.length >= MAX_QUEUED_SUBAGENT_STEERS) return false
    queue.push(cleaned)
    this.steerQueues.set(taskId, queue)
    task.lastActivityAt = this.now().valueOf()
    return true
  }

  /** Destructive read; each queued message is delivered exactly once. */
  private drainSteers(taskId: string): readonly string[] {
    const queued = this.steerQueues.get(taskId) ?? []
    this.steerQueues.delete(taskId)
    return queued
  }

  /** Increase the execution permit pool without interrupting current tasks. */
  ensureCapacity(minConcurrent: number): boolean {
    const requested = positiveInteger(minConcurrent, 'minConcurrent')
    if (requested <= this.maxConcurrent) return true
    this.maxConcurrent = requested
    this.gate.increaseTo(requested)
    return true
  }

  /** Replace the caller-owned execution port for subsequently started subagent turns. */
  setRunner(runner: SubagentTaskRunner): void {
    if (typeof runner !== 'function') throw new TypeError('runner must be a function')
    this.runner = runner
  }

  /** Spawn one delegated task. The returned task is registered before execution begins. */
  async spawn(options: SpawnSubAgentOptions): Promise<SubAgentTask> {
    this.compactTerminalTasks()
    const liveTasks = [...this.tasks.values()].filter(
      task => !TERMINAL_STATUSES.has(task.status) || this.setups.has(task.id),
    ).length
    if (liveTasks >= this.maxSpawnedAgents) throw new SpawnBudgetExhaustedError(this.maxSpawnedAgents)
    // Depth is derived server-side from the tracked parent task so a nested spawn
    // path that forgets to thread depth cannot reset the chain and bypass maxDepth.
    const parentTask = this.resolveTask(options.parentId ?? options.creatorId ?? '')
    const depth = parentTask !== undefined ? parentTask.depth + 1 : (options.depth ?? 0)
    const depthLimit = effectiveMaxDepth(options.agentDefinition, this.maxDepth)
    const attempt = options.attempt ?? 0
    if (!Number.isSafeInteger(attempt) || attempt < 0) throw new ValidationError('attempt', 'must be a non-negative integer', attempt)
    const taskId = options.id === undefined ? this.nextTaskId() : this.claimTaskId(options.id)
    const isolation = options.isolation?.trim() || options.agentDefinition?.isolation || ''
    const config = effectiveConfig(options.config ?? {}, options.agentDefinition)
    const systemPrompt = effectiveSystemPrompt(options.systemPrompt ?? '', options.agentDefinition)
    const title = options.title === undefined ? titleFromPrompt(options.prompt, options.name) : normalizeAgentTitle(options.title)
    const model = options.model?.trim() || stringValue(config.model)
    const rules = options.rules ?? runtimePolicyRules(config, isolation)
    const toolsets = options.toolsets ?? configuredToolsets(config)
    const modelCallScopes = captureModelCallScopes()
    const workspace = stringValue(config._nativeSubagentWorkspace) || undefined
    const providerProfile = typeof config.providerProfile === 'string' ? config.providerProfile : undefined
    const reasoningEffort = typeof config.reasoningEffort === 'string' ? config.reasoningEffort : undefined
    const providerRoute = typeof config._nativeSubagentProviderRoute === 'string'
      ? config._nativeSubagentProviderRoute
      : undefined
    const task = new SubAgentTask({
      modelCallBindings: serializeModelCallScopes(modelCallScopes),
      ...(providerProfile === undefined ? {} : { providerProfile }),
      ...(reasoningEffort === undefined ? {} : { reasoningEffort }),
      ...(providerRoute === undefined ? {} : { providerRoute }),
      ...(workspace === undefined ? {} : { workspace }),
      id: taskId,
      prompt: options.prompt,
      depth,
      title,
      model,
      rules,
      toolsets,
      ...(options.name === undefined ? {} : { name: options.name }),
      ...(options.agentDefinition === undefined ? {} : { agentDefName: options.agentDefinition.name }),
      ...(options.sourceId === undefined ? {} : { sourceId: options.sourceId }),
      ...(options.creatorId === undefined ? {} : { creatorId: options.creatorId }),
      ...(options.parentId === undefined ? {} : { parentId: options.parentId }),
    })
    task.attempt = attempt
    this.tasks.set(task.id, task)
    if (options.name?.trim()) this.tasksByName.set(options.name.trim(), task.id)
    if (this.durableTaskBridge !== undefined) {
      await this.durableTaskBridge.taskCreated({
        id: task.id,
        objective: task.prompt,
        creatorId: task.creatorId || 'subagent',
        dependencies: [],
        ...(task.parentId === undefined ? {} : { parentId: task.parentId }),
      }).catch(() => undefined)
    }

    if (depth >= depthLimit.limit) {
      await this.fail(task, `Max depth (${depthLimit.limit}, from ${depthLimit.source}) exceeded: cannot spawn at depth ${depth}`)
      return task
    }

    this.runtimes.set(task.id, {
      modelCallScopes,
      agentDefinition: options.agentDefinition,
      config,
      isolation,
      originalPrompt: options.prompt,
      originalSystemPrompt: options.systemPrompt ?? '',
      systemPrompt,
      toolInputs: new Map(),
      worktree: undefined,
      attempt,
      cleanup: undefined,
      currentAttemptId: undefined,
      emittedSpawn: false,
      monitor: undefined,
      run: undefined,
    })

    let worktree: SubagentWorktree | undefined
    let setup: PromiseWithResolvers<void> | undefined
    let prompt = options.prompt
    if (isolation === 'worktree') {
      if (this.worktree === undefined) {
        await this.fail(task, "isolation='worktree' requires a configured worktree port")
        return task
      }
      setup = Promise.withResolvers<void>()
      this.setups.set(task.id, setup.promise)
      const controller = new AbortController()
      this.setupControllers.set(task.id, controller)
      try {
        worktree = await this.worktree.create({ taskId: task.id, taskName: task.name, config, signal: controller.signal })
        task.worktreePath = worktree.path
        task.worktreeBranch = worktree.branch
        prompt = `${prompt}\n\n[Note: You are working in an isolated git worktree at ${worktree.path} (branch: ${worktree.branch}). Keep your changes available for review. Commit only when the user has authorized it.]`
      } catch (error) {
        if (error instanceof WorktreeSetupError) {
          task.worktreePath = error.worktree.path
          task.worktreeBranch = error.worktree.branch
        }
        if (!TERMINAL_STATUSES.has(task.status)) {
          await this.fail(task, `Failed to create worktree: ${errorMessage(error)}`)
        }
        this.finishSetup(task.id, setup)
        return task
      }
    }

    this.runtimes.get(task.id)!.worktree = worktree
    if (TERMINAL_STATUSES.has(task.status)) {
      await this.cleanupWorktree(task)
      if (setup !== undefined) this.finishSetup(task.id, setup)
      return task
    }

    try {
      await this.handleManager.spawn({
        nickname: task.id,
        message: prompt,
        agent: {
          id: task.id,
          name: task.name,
          ...(task.model ? { model: task.model } : {}),
          ...(systemPrompt ? { systemPrompt } : {}),
        },
        title: task.title,
        ...(task.creatorId ? { creatorAgentId: task.creatorId } : {}),
        ...(task.parentId ? { parentAgentId: task.parentId } : {}),
        rules: task.rules,
        toolsets: task.toolsets,
      })
      const runtime = this.runtimes.get(task.id)
      if (runtime !== undefined) runtime.monitor = this.monitor(task, runtime.attempt)
    } catch (error) {
      await this.fail(task, errorMessage(error))
      await this.cleanupWorktree(task)
    } finally {
      if (setup !== undefined) this.finishSetup(task.id, setup)
    }
    return task
  }

  /** Await the named task without discarding its current snapshot. */
  async wait(taskIdOrName: string, timeoutMs?: number): Promise<SubAgentTask | undefined> {
    const task = this.resolveTask(taskIdOrName)
    if (task === undefined) return undefined
    const waitMilliseconds = timeoutMs ?? 30_000
    if (!Number.isFinite(waitMilliseconds) || waitMilliseconds < 0) {
      throw new TypeError('timeoutMs must be a non-negative finite number')
    }
    // Whole milliseconds: the handle layer accepts only integer timeouts, and a
    // computed float (minutes * 60e3) otherwise failed the wait of a live agent.
    const deadline = Date.now() + Math.ceil(waitMilliseconds)
    const setup = this.setups.get(task.id)
    if (setup !== undefined) {
      const remaining = Math.max(0, deadline - Date.now())
      if (remaining === 0) return task
      const delay = timeout(remaining)
      await Promise.race([setup, delay.promise])
      delay.dispose()
      // Setup still registered means the timeout won; no spawned-agent handle
      // exists yet, so return the externally visible pending snapshot.
      if (this.setups.get(task.id) === setup) return task
    }
    if (TERMINAL_STATUSES.has(task.status)) return task
    const remaining = Math.max(0, deadline - Date.now())
    if (remaining === 0) return task
    // The native layer LRU-evicts settled handles while this map still retains
    // the task itself. A retained task's stored state is already its final
    // observable snapshot, so a missing handle must resolve from that snapshot
    // instead of throwing 'spawned agent not found'. Defensive: a live task
    // implies a non-inert handle, so natural divergence should not occur.
    if (!this.handleManager.hasHandle(task.id)) return task
    const wait = await this.handleManager.wait([task.id], remaining)
    const snapshot = wait.completed[0] ?? wait.pending[0]
    if (snapshot !== undefined) this.synchronize(task, snapshot)
    return task
  }

  /** Await a batch and return terminal and still-active task snapshots. */
  async waitAll(
    taskIds?: readonly string[],
    timeoutMs?: number,
  ): Promise<{ readonly completed: readonly SubAgentTaskSnapshot[]; readonly pending: readonly SubAgentTaskSnapshot[] }> {
    const tasks = (taskIds ?? [...this.tasks.keys()])
      .map(id => this.resolveTask(id))
      .filter((task): task is SubAgentTask => task !== undefined)
    await Promise.all(tasks.map(task => this.wait(task.id, timeoutMs)))
    const completed: SubAgentTaskSnapshot[] = []
    const pending: SubAgentTaskSnapshot[] = []
    for (const task of tasks) {
      if (TERMINAL_STATUSES.has(task.status)) completed.push(task.snapshot(this.now().valueOf()))
      else pending.push(task.snapshot(this.now().valueOf()))
    }
    return Object.freeze({ completed: Object.freeze(completed), pending: Object.freeze(pending) })
  }

  /** Queue follow-up input for a live task. */
  async sendMessage(taskIdOrName: string, message: string): Promise<boolean> {
    const task = this.resolveTask(taskIdOrName)
    if (task === undefined || TERMINAL_STATUSES.has(task.status) || !message.trim()) return false
    try {
      const snapshot = await this.handleManager.sendInput(task.id, { message })
      task.messagesSent += 1
      this.synchronize(task, snapshot)
      this.postEvent(task, 'message', { messagePreview: message.slice(0, 200) })
      return true
    } catch (error) {
      if (!(error instanceof ValidationError)) {
        console.error(`SubAgentManager failed to deliver input to task '${task.id}': ${errorMessage(error)}`)
      }
      return false
    }
  }

  /** Cooperatively cancel a task through the native spawned-agent manager. */
  cancel(taskIdOrName: string): boolean {
    const task = this.resolveTask(taskIdOrName)
    if (task === undefined || TERMINAL_STATUSES.has(task.status)) return false
    this.flushThinkingBurst(task)
    this.setupControllers.get(task.id)?.abort(new Error('Subagent setup cancelled'))
    if (this.handleManager.hasHandle(task.id)) this.handleManager.close(task.id)
    task.status = 'cancelled'
    task.result ??= '[Sub-agent was cancelled.]'
    task.lastActivityAt = this.now().valueOf()
    this.postEvent(task, 'cancelled', { reason: 'explicit_cancel' })
    if (this.durableTaskBridge !== undefined) {
      this.durableTaskBridge.taskCancelled(task.id, 'explicit_cancel').catch(() => undefined)
    }
    // Abort is cooperative: keep the worktree alive until the runner turn has
    // actually settled so a still-running agent never loses its checkout.
    const inFlight = this.runtimes.get(task.id)?.run
    if (inFlight !== undefined) {
      void inFlight.then(() => this.cleanupWorktree(task), () => this.cleanupWorktree(task))
    } else {
      void this.cleanupWorktree(task)
    }
    return true
  }

  /** Cancel every live task and return the number transitioned. */
  cancelAll(): number {
    let count = 0
    for (const task of this.tasks.values()) {
      if (this.cancel(task.id)) count += 1
    }
    return count
  }

  /** Cancel then respawn the same definition/configuration with an optional replacement prompt. */
  async reset(taskIdOrName: string, newPrompt = ''): Promise<SubAgentTask | undefined> {
    const task = this.resolveTask(taskIdOrName)
    if (task === undefined) return undefined
    const pending = this.resets.get(task.id)
    if (pending !== undefined) return pending
    const reset = this.resetUnlocked(task, newPrompt)
    this.resets.set(task.id, reset)
    try {
      return await reset
    } finally {
      if (this.resets.get(task.id) === reset) this.resets.delete(task.id)
    }
  }

  private async resetUnlocked(task: SubAgentTask, newPrompt: string): Promise<SubAgentTask | undefined> {
    const runtime = this.runtimes.get(task.id)
    if (runtime === undefined) return undefined
    this.cancel(task.id)
    const settling = runtime.run
    if (settling !== undefined) await settling.then(() => undefined, () => undefined)
    await this.cleanupWorktree(task)
    return withCapturedModelCallScopes(runtime.modelCallScopes, () => this.spawn({
      prompt: newPrompt.trim() || runtime.originalPrompt,
      config: runtime.config,
      systemPrompt: runtime.originalSystemPrompt,
      depth: task.depth,
      isolation: runtime.isolation,
      name: task.name,
      title: task.title,
      sourceId: task.sourceId,
      creatorId: task.creatorId,
      parentId: task.parentId,
      model: task.model,
      rules: task.rules,
      toolsets: task.toolsets,
      ...(runtime.agentDefinition === undefined ? {} : { agentDefinition: runtime.agentDefinition }),
    }))
  }

  /**
   * Start a new attempt for a terminal task while keeping its stable
   * identity: the same task id, name, profile, parentage, and delegated
   * policy. The caller supplies the attempt input — a continuation nudge
   * when the host persisted prior conversation, otherwise the original
   * prompt. Retrying a task that is already pending or running returns the
   * current task without starting anything, so duplicate retry requests
   * (double-clicks, repeated RPCs) can never double-start one agent.
   */
  async retry(taskIdOrName: string, input = '', reconfigure?: SubagentRetryConfiguration): Promise<SubAgentTask | undefined> {
    let task = this.resolveTask(taskIdOrName)
    if (task !== undefined && (this.setups.has(task.id) || !TERMINAL_STATUSES.has(task.status))) {
      if (reconfigure) throw new ValidationError('selection', 'cannot reconfigure a running agent; wait for it to finish or stop it first', task.id)
      return task
    }
    if (task === undefined && this.resolveArchivedTask(taskIdOrName) === undefined) return undefined
    const liveTasks = [...this.tasks.values()].filter(
      candidate => !TERMINAL_STATUSES.has(candidate.status) || this.setups.has(candidate.id),
    ).length
    if (liveTasks >= this.maxSpawnedAgents) throw new SpawnBudgetExhaustedError(this.maxSpawnedAgents)
    if (task === undefined) task = this.rebuildArchivedTask(taskIdOrName)
    if (task === undefined) return undefined
    const runtime = this.runtimes.get(task.id)
    // Tasks rejected before runtime registration (for example by the depth
    // ceiling) have nothing coherent to resume. Setup failures retain runtime.
    if (runtime === undefined) return undefined
    const previousError = task.error
    const previousResult = task.result
    const previousStatus = task.status
    const previousConfig = runtime.config
    const previousWorktree = runtime.worktree
    const previousWorktreePath = task.worktreePath
    const previousWorktreeBranch = task.worktreeBranch
    const previousSelection = { model: task.model, providerProfile: task.providerProfile, reasoningEffort: task.reasoningEffort, providerRoute: task.providerRoute }
    // Transition synchronously so a concurrent retry observes a non-terminal
    // status and joins this attempt instead of starting a duplicate.
    task.status = 'pending'
    task.error = ''
    task.result = undefined
    task.currentTool = ''
    task.lastActivityAt = this.now().valueOf()
    runtime.attempt += 1
    task.attempt = runtime.attempt
    runtime.emittedSpawn = false
    const attempt = runtime.attempt
    const message = input.trim() || runtime.originalPrompt
    const setup = Promise.withResolvers<void>()
    const controller = new AbortController()
    this.setups.set(task.id, setup.promise)
    this.setupControllers.set(task.id, controller)
    let allocatedRetryWorktree = false
    try {
      // A cancelled attempt may still be settling its runner turn; two turns
      // of one identity must never write the same conversation concurrently.
      const settling = runtime.run
      if (settling !== undefined) await settling.then(() => undefined, () => undefined)
      controller.signal.throwIfAborted()
      if (reconfigure) {
        const { providerProfile: _profile, reasoningEffort: _effort, _nativeSubagentProviderRoute: _route, ...preserved } = runtime.config
        runtime.config = Object.freeze({
          ...preserved,
          model: reconfigure.model,
          ...(reconfigure.providerProfile === undefined ? {} : { providerProfile: reconfigure.providerProfile }),
          ...(reconfigure.reasoningEffort === undefined ? {} : { reasoningEffort: reconfigure.reasoningEffort }),
          ...(reconfigure.providerRoute === undefined ? {} : { _nativeSubagentProviderRoute: reconfigure.providerRoute }),
          _nativeSubagentHostGeneration: reconfigure.hostGeneration,
        })
        task.model = reconfigure.model
        task.providerProfile = reconfigure.providerProfile
        task.reasoningEffort = reconfigure.reasoningEffort
        task.providerRoute = reconfigure.providerRoute
      }
      if (runtime.isolation === 'worktree') {
        await this.recreateRetryWorktree(task, runtime, controller.signal)
        allocatedRetryWorktree = true
      }
      controller.signal.throwIfAborted()
      const handle = this.handleManager.listHandles().find(candidate => candidate.id === task.id)
      if (handle === undefined) {
        // The handle manager lost this identity (for example after a process
        // restart respawn path rebuilt the task first); open a fresh handle
        // under the same id.
        await this.handleManager.spawn({
          nickname: task.id,
          message,
          agent: {
            id: task.id,
            name: task.name,
            ...(task.model ? { model: task.model } : {}),
            ...(runtime.systemPrompt ? { systemPrompt: runtime.systemPrompt } : {}),
          },
          title: task.title,
          ...(task.creatorId ? { creatorAgentId: task.creatorId } : {}),
          ...(task.parentId ? { parentAgentId: task.parentId } : {}),
          rules: task.rules,
          toolsets: task.toolsets,
        })
      } else {
        if (handle.closed) this.handleManager.resume(task.id)
        await this.handleManager.sendInput(task.id, { message })
      }
      runtime.monitor = this.monitor(task, attempt)
      this.postEvent(task, 'retry', { attempt, inputPreview: message.slice(0, 200) })
      return task
    } catch (error) {
      if (controller.signal.aborted) {
        await this.cleanupWorktree(task)
        return task
      }
      if (error instanceof WorktreeSetupError) {
        task.worktreePath = error.worktree.path
        task.worktreeBranch = error.worktree.branch
        await this.fail(task, errorMessage(error))
        throw error
      }
      if (allocatedRetryWorktree) {
        await this.cleanupWorktree(task)
        runtime.worktree = previousWorktree
        runtime.cleanup = undefined
        task.worktreePath = previousWorktreePath
        task.worktreeBranch = previousWorktreeBranch
      }
      task.status = previousStatus
      task.error = previousError
      task.result = previousResult
      runtime.config = previousConfig
      Object.assign(task, previousSelection)
      throw error
    } finally { this.finishSetup(task.id, setup) }
  }

  /** Read selection without reactivating an archived task or exposing its policy config. */
  retryModelSelection(taskIdOrName: string): SubagentModelSelection | undefined {
    const task = this.resolveTask(taskIdOrName)
    const archived = task === undefined ? this.resolveArchivedTask(taskIdOrName) : undefined
    const model = task?.model ?? archived?.model
    if (model === undefined) return undefined
    const config = archived?.config
    const providerProfile = task?.providerProfile ?? stringValue(config?.providerProfile)
    const reasoningEffort = task?.reasoningEffort ?? stringValue(config?.reasoningEffort)
    return {
      model,
      ...(providerProfile ? { providerProfile } : {}),
      ...(reasoningEffort ? { reasoningEffort } : {}),
    }
  }

  /** Resolve a live or evicted-but-archived terminal task by id or name. */
  findTask(taskIdOrName: string): SubAgentTaskRef | undefined {
    const value = taskIdOrName.trim()
    if (!value) return undefined
    const live = this.resolveTask(value)
    if (live !== undefined) {
      return Object.freeze({ archived: false, id: live.id, name: live.name, status: live.status })
    }
    const archived = this.resolveArchivedTask(value)
    return archived === undefined
      ? undefined
      : Object.freeze({ archived: true, id: archived.id, name: archived.name, status: archived.status })
  }

  listTasks(): SubAgentTask[] {
    return [...this.tasks.values()]
  }

  /** Retained retry identities include evicted tasks, without reactivating them. */
  listRetryTasks(): readonly { readonly id: string; readonly name: string; readonly sourceAgentId: string; readonly workspace?: string }[] {
    const live = this.listTasks().map(task => ({
      id: task.id, name: task.name, sourceAgentId: task.sourceId,
      ...(task.workspace === undefined ? {} : { workspace: task.workspace }),
    }))
    const retainedIds = new Set(live.map(task => task.id))
    return [...live, ...[...this.archivedTerminalTasks.values()].filter(task => !retainedIds.has(task.id)).map(task => ({
      id: task.id, name: task.name, sourceAgentId: task.sourceId,
      ...(stringValue(task.config._nativeSubagentWorkspace) ? { workspace: stringValue(task.config._nativeSubagentWorkspace) } : {}),
    }))]
  }

  listSnapshots(): SubAgentTaskSnapshot[] {
    const now = this.now().valueOf()
    return this.listTasks().map(task => task.snapshot(now))
  }

  getByName(name: string): SubAgentTask | undefined {
    return this.resolveTask(name)
  }

  getResult(taskIdOrName: string): string | undefined {
    return this.resolveTask(taskIdOrName)?.result
  }

  /** Append a bounded lifecycle event and notify asynchronous waiters. */
  postEvent(task: SubAgentTask, type: string, data: Readonly<Record<string, unknown>> = {}): void {
    const config = this.runtimes.get(task.id)?.config ?? this.archivedTerminalTasks.get(task.id)?.config
    const group = subagentGroupOf(config?.[SUBAGENT_GROUP_CONFIG_KEY])
    const event = Object.freeze({
      ...(group ? { group } : {}),
      ...(typeof config?.providerProfile === 'string' ? { providerProfile: config.providerProfile } : {}),
      ...(typeof config?.reasoningEffort === 'string' ? { reasoningEffort: config.reasoningEffort } : {}),
      sequence: ++this.sequence,
      taskId: task.id,
      agent: task.name,
      title: task.title,
      agentType: task.agentDefName,
      creatorId: task.creatorId,
      parentId: task.parentId,
      depth: task.depth,
      goal: task.prompt,
      sourceId: task.sourceId,
      model: task.model,
      rules: task.rules,
      toolsets: task.toolsets,
      toolCalls: task.toolCallsCount,
      apiCalls: task.apiCalls,
      inputTokens: task.inputTokens,
      outputTokens: task.outputTokens,
      cacheReadTokens: task.cacheReadTokens,
      cacheCreationTokens: task.cacheCreationTokens,
      reasoningTokens: task.reasoningTokens,
      filesRead: Object.freeze([...task.readFiles].sort()),
      filesWritten: Object.freeze([...task.writtenFiles].sort()),
      completionSummary: task.result === undefined ? undefined : task.result.slice(0, 500),
      type,
      timestamp: this.now().toISOString(),
      data: Object.freeze({ ...data }),
    })
    // Full tool inputs/results and text ride only on the live event; the bounded mailbox keeps previews.
    this.mailbox.push(LIVE_ONLY_EVENT_FIELDS.some(field => field in data)
      ? Object.freeze({ ...event, data: Object.freeze(withoutLiveOnlyFields(data)) })
      : event)
    if (this.mailbox.length > 512) this.mailbox.shift()
    task.lastActivityAt = this.now().valueOf()
    try {
      this.eventSink(event)
    } catch (error) {
      // A host sink failure must never reject a monitor or fail a healthy turn.
      console.error(`SubAgentManager event sink failed for '${type}' event on task '${task.id}': ${errorMessage(error)}`)
    }
    this.notifyWaiters()
  }

  /** Drain events newer than a caller cursor, dropping only events at or below that cursor. */
  drainMailbox(sinceSequence = 0): SubAgentEvent[] {
    const events = this.mailbox.filter(event => event.sequence > sinceSequence)
    if (events.length !== this.mailbox.length) {
      this.mailbox.length = 0
      this.mailbox.push(...events)
    }
    return events
  }

  /** Inspect events without consuming them. */
  peekMailbox(sinceSequence = 0): SubAgentEvent[] {
    return this.mailbox.filter(event => event.sequence > sinceSequence)
  }

  latestSequence(): number {
    return this.sequence
  }

  /** Wait reactively for a predicate, an externally supplied wake condition, or timeout. */
  async waitFor(predicate: () => boolean, options: WaitForOptions = {}): Promise<boolean> {
    const timeoutMs = options.timeoutMs
    if (timeoutMs !== undefined && (!Number.isFinite(timeoutMs) || timeoutMs < 0)) {
      throw new TypeError('timeoutMs must be a non-negative finite number')
    }
    const deadline = timeoutMs === undefined ? undefined : Date.now() + timeoutMs
    while (true) {
      if (predicate()) return true
      if (options.extraWake?.()) return false
      const remaining = deadline === undefined ? 1_000 : Math.max(0, deadline - Date.now())
      if (remaining === 0) return false
      const notification = this.nextNotification()
      const delay = timeout(Math.min(remaining, 50))
      await Promise.race([notification.promise, delay.promise])
      notification.dispose()
      delay.dispose()
    }
  }

  /** Track explicit tool file reads/writes and notify active stale readers. */
  recordToolFileAccess(
    task: SubAgentTask,
    toolName: string,
    inputs: Readonly<Record<string, unknown>>,
    options: {
      readonly permitted?: boolean
      readonly phase: 'end' | 'start'
      readonly result?: string
    },
  ): void {
    const paths = this.toolFilePaths(toolName, inputs)
    if (!paths.length) return
    if (READ_FILE_TOOLS.has(toolName) && options.phase === 'start') {
      for (const path of paths) task.readFiles.add(path)
      return
    }
    if (!WRITE_FILE_TOOLS.has(toolName) || options.phase !== 'end') return
    if (options.permitted === false || options.result?.trimStart().startsWith('Error:')) return
    for (const path of paths) {
      task.writtenFiles.add(path)
      let notified = 0
      for (const reader of this.tasks.values()) {
        if (reader.id === task.id || TERMINAL_STATUSES.has(reader.status) || !reader.readFiles.has(path)) continue
        notified += 1
        const message = `[Swarm coordination] \`${path}\` changed in another subagent (${task.name}). Re-read or inspect the diff before relying on earlier file context.`
        void this.sendMessage(reader.id, message)
        this.postEvent(reader, 'coordination', { path, writer: task.name })
      }
      this.postEvent(task, 'file_write', { path, readersNotified: notified })
    }
  }

  /** Cancel active tasks and wait for setup plus native task monitors to settle. */
  async shutdown(): Promise<void> {
    this.flushAllThinkingBursts()
    this.cancelAll()
    try {
      await Promise.all([...this.setups.values()])
      await Promise.all([...this.runtimes.values()].flatMap(runtime => runtime.monitor ? [runtime.monitor] : []))
    } finally {
      this.clearThinkingBurstTimers()
    }
  }

  async close(): Promise<void> {
    await this.shutdown()
  }

  summary(): string {
    const tasks = this.listTasks()
    const lines = [
      '# Sub-Agent Tasks',
      '',
      `Total: ${tasks.length}`,
      `Running: ${tasks.filter(task => task.status === 'running').length}`,
      `Completed: ${tasks.filter(task => task.status === 'completed').length}`,
      '',
    ]
    for (const task of tasks) {
      const worktree = task.worktreeBranch ? ` [worktree: ${task.worktreeBranch}]` : ''
      const agent = task.agentDefName ? ` (${task.agentDefName})` : ''
      lines.push(`- **${task.name}**${agent} [${task.status}]${worktree} — ${task.prompt.slice(0, 60)}`)
    }
    return lines.join('\n')
  }

  private runTaskInput(handleId: string, input: string, signal: AbortSignal): Promise<string> {
    const runtime = this.runtimes.get(handleId)
    const promise = withCapturedModelCallScopes(runtime?.modelCallScopes ?? [],
      () => this.executeTaskInput(handleId, input, signal, runtime?.attempt ?? 0))
    if (runtime !== undefined) {
      runtime.run = promise
      const clear = (): void => {
        if (runtime.run === promise) runtime.run = undefined
      }
      void promise.then(clear, clear)
    }
    return promise
  }

  private async executeTaskInput(handleId: string, input: string, signal: AbortSignal, attempt: number): Promise<string> {
    const task = this.tasks.get(handleId)
    const runtime = this.runtimes.get(handleId)
    if (task === undefined || runtime === undefined) throw new Error(`Unknown subagent task '${handleId}'`)
    const release = await this.gate.acquire(signal)
    try {
      if (signal.aborted) throw abortError(signal)
      if (runtime.attempt !== attempt) throw new Error(`Subagent task '${handleId}' attempt was superseded by a retry`)
      task.status = 'running'
      task.lastActivityAt = this.now().valueOf()
      runtime.currentAttemptId = crypto.randomUUID()
      if (this.durableTaskBridge !== undefined) {
        await this.durableTaskBridge.attemptStarted({
          id: runtime.currentAttemptId,
          taskId: task.id,
          executorId: task.agentDefName || 'subagent',
        }).catch(() => undefined)
      }
      if (!runtime.emittedSpawn) {
        runtime.emittedSpawn = true
        this.postEvent(task, 'spawn', {
          agentType: task.agentDefName,
          prompt: task.prompt.slice(0, 200),
          depth: task.depth,
          isolation: runtime.isolation,
        })
      }
      const chunksBefore = task.recentOutputText().length
      const output = await this.runner({
        drainSteer: () => this.drainSteers(handleId),
        prompt: input,
        config: runtime.config,
        systemPrompt: runtime.systemPrompt,
        depth: task.depth + 1,
        task,
        cancelSignal: signal,
        report: {
          text: text => {
            if (runtime.attempt === attempt) this.reportText(task, text)
          },
          thinking: text => {
            if (runtime.attempt === attempt) this.reportThinking(task, text)
          },
          toolStart: event => {
            if (runtime.attempt === attempt) this.reportToolStart(task, runtime, event)
          },
          toolEnd: event => {
            if (runtime.attempt === attempt) this.reportToolEnd(task, runtime, event)
          },
          usage: event => {
            if (runtime.attempt === attempt) this.reportUsage(task, event)
          },
        },
        ...(runtime.worktree === undefined ? {} : { worktree: runtime.worktree }),
      })
      if (signal.aborted) throw abortError(signal)
      const content = outputText(output)
      task.result = content
      if (task.recentOutputText().length === chunksBefore) this.reportText(task, content)
      return content
    } catch (error) {
      this.flushThinkingBurst(task)
      // A superseded attempt's late failure belongs to the dead attempt; the
      // retried task's pending/running state must survive it.
      if (this.runtimes.get(handleId)?.attempt !== attempt) throw error
      if (signal.aborted || task.status === 'cancelled') {
        task.status = 'cancelled'
        task.result ??= '[Sub-agent was cancelled.]'
      } else {
        task.status = 'failed'
        task.error = errorMessage(error)
        const partialOutput = error !== null && typeof error === 'object' && 'partialOutput' in error && typeof error.partialOutput === 'string'
          ? error.partialOutput.trim() : ''
        task.result = partialOutput ? `${partialOutput}\n\n[Partial result: ${task.error}]` : `Error: ${task.error}`
        this.postEvent(task, 'error', { error: task.error })
      }
      throw error
    } finally {
      this.flushThinkingBurst(task)
      this.flushTextBurst(task)
      release()
    }
  }

  private async monitor(task: SubAgentTask, attempt: number): Promise<void> {
    while (!TERMINAL_STATUSES.has(task.status)) {
      const result = await this.handleManager.wait([task.id], 60_000)
      // A retry bumps the attempt synchronously; a superseded monitor must
      // never synchronize a stale snapshot over the new attempt's state.
      if (this.runtimes.get(task.id)?.attempt !== attempt) return
      const snapshot = result.completed[0] ?? result.pending[0]
      if (snapshot !== undefined) this.synchronize(task, snapshot)
    }
    if (this.runtimes.get(task.id)?.attempt !== attempt) return
    const runtime = this.runtimes.get(task.id)
    // Cancellation is cooperative: never post `done` or clean up while the
    // runner turn is still settling, so late report events precede `done`.
    const inFlight = this.runtimes.get(task.id)?.run
    if (inFlight !== undefined) {
      await inFlight.then(() => undefined, () => undefined)
    }
    this.flushThinkingBurst(task)
    this.flushTextBurst(task)
    this.postEvent(task, 'done', {
      status: task.status,
      error: task.error,
      resultPreview: (task.result ?? '').slice(0, 500),
      toolCalls: task.toolCallsCount,
      ...(task.apiCalls === undefined ? {} : { apiCalls: task.apiCalls }),
      ...(task.inputTokens === undefined ? {} : { inputTokens: task.inputTokens }),
      ...(task.outputTokens === undefined ? {} : { outputTokens: task.outputTokens }),
      ...(task.reasoningTokens === undefined ? {} : { reasoningTokens: task.reasoningTokens }),
      filesRead: [...task.readFiles].sort(),
      filesWritten: [...task.writtenFiles].sort(),
    })
    if (this.durableTaskBridge !== undefined && runtime?.currentAttemptId !== undefined) {
      const attemptId = runtime.currentAttemptId
      if (task.status === 'completed') {
        await this.durableTaskBridge.attemptCompleted(attemptId, {
          deliveryId: `delivery-${task.id}-${runtime.attempt}`,
          output: task.result ?? '',
        }).catch(() => undefined)
      } else if (task.status === 'failed') {
        // Truthfully retryable: `retry()` accepts any terminal task whose
        // runtime is still registered, which is what `/agents retry` and the
        // subagent.retry RPC drive. Reporting false marked the task terminal in
        // the durable projection, so the manager's own retry then failed
        // `startAttempt` with "task is terminal" — swallowed by the catch — and
        // no retried attempt was ever recorded. The task stayed failed forever,
        // including after a retry succeeded.
        const retryable = this.runtimes.has(task.id)
        await this.durableTaskBridge.attemptFailed(attemptId, { error: task.error, retryable }).catch(() => undefined)
      }
    }
    await this.cleanupWorktree(task)
    this.compactTerminalTasks()
  }

  private synchronize(task: SubAgentTask, snapshot: SpawnedAgentSnapshot): void {
    // On a failed follow-up the handle may still carry the previous turn's
    // successful output. Keep the current attempt's error/partial result.
    if (snapshot.lastOutput !== undefined && snapshot.status !== 'error') task.result = snapshot.lastOutput
    if (snapshot.error !== undefined && snapshot.error !== 'cancelled') task.error = snapshot.error
    task.inboxSize = snapshot.queueSize
    task.lastActivityAt = this.now().valueOf()
    switch (snapshot.status) {
      case 'completed':
        task.status = 'completed'
        break
      case 'cancelled':
      case 'closed':
      case 'interrupted':
        task.status = 'cancelled'
        task.result ??= '[Sub-agent was cancelled.]'
        break
      case 'error':
        task.status = 'failed'
        task.result ??= `Error: ${task.error || 'subagent execution failed'}`
        break
      case 'idle':
      case 'running':
        if (!TERMINAL_STATUSES.has(task.status)) task.status = 'running'
        break
    }
  }

  private async fail(task: SubAgentTask, error: string): Promise<void> {
    this.flushThinkingBurst(task)
    task.status = 'failed'
    task.error = error
    task.result = error
    task.lastActivityAt = this.now().valueOf()
    this.postEvent(task, 'error', { error })
    this.postEvent(task, 'done', { status: task.status, error, resultPreview: error, toolCalls: 0 })
    if (this.durableTaskBridge !== undefined) {
      const attemptId = crypto.randomUUID()
      try {
        await this.durableTaskBridge.attemptStarted({ id: attemptId, taskId: task.id, executorId: task.agentDefName || 'subagent' })
        await this.durableTaskBridge.attemptFailed(attemptId, { error, retryable: false })
      } catch { /* durable logging is best-effort */ }
    }
    this.compactTerminalTasks()
  }

  /** Evict the oldest terminal tasks beyond the retention bound so maps never grow forever. */
  private compactTerminalTasks(): void {
    let terminal = 0
    for (const task of this.tasks.values()) {
      if (TERMINAL_STATUSES.has(task.status)) terminal += 1
    }
    if (terminal <= this.maxRetainedTerminalTasks) return
    let evicted = false
    for (const [id, task] of this.tasks) {
      if (terminal <= this.maxRetainedTerminalTasks) break
      if (!TERMINAL_STATUSES.has(task.status)) continue
      if (this.retainTerminalTask(id)) continue
      // Keep a bounded descriptor so a dead agent stays retryable by its
      // stable id or name after live-state eviction.
      this.archiveTerminalTask(task)
      const burst = this.thinkingBurst.get(id)
      if (burst !== undefined) clearTimeout(burst.timer)
      this.thinkingBurst.delete(id)
      this.textBurst.delete(id)
      this.runtimes.delete(id)
      // An evicted task will never reach another boundary, so anything still
      // queued for it is undeliverable; holding it would leak per task id.
      this.steerQueues.delete(id)
      for (const [name, taskId] of this.tasksByName) {
        if (taskId === id) this.tasksByName.delete(name)
      }
      this.tasks.delete(id)
      terminal -= 1
      evicted = true
    }
    if (evicted) this.onTerminalTasksEvicted()
  }

  private archiveTerminalTask(task: SubAgentTask): void {
    const runtime = this.runtimes.get(task.id)
    if (runtime === undefined) return
    this.archivedTerminalTasks.delete(task.id)
    if (this.archivedTerminalTasks.size >= DEFAULT_MAX_ARCHIVED_TERMINAL_TASKS) {
      const oldest = this.archivedTerminalTasks.keys().next().value
      if (oldest !== undefined) this.archivedTerminalTasks.delete(oldest)
    }
    this.archivedTerminalTasks.set(task.id, {
      modelCallScopes: runtime.modelCallScopes,
      agentDefinition: runtime.agentDefinition,
      apiCalls: task.apiCalls,
      attempt: task.attempt,
      config: runtime.config,
      creatorId: task.creatorId,
      depth: task.depth,
      error: task.error,
      id: task.id,
      inputTokens: task.inputTokens,
      isolation: runtime.isolation,
      model: task.model,
      name: task.name,
      originalPrompt: runtime.originalPrompt,
      originalSystemPrompt: runtime.originalSystemPrompt,
      outputTokens: task.outputTokens,
      parentId: task.parentId,
      readFiles: Object.freeze([...task.readFiles].sort().slice(0, 100)),
      reasoningTokens: task.reasoningTokens,
      result: task.result,
      rules: task.rules,
      sourceId: task.sourceId,
      status: task.status,
      title: task.title,
      toolCallsCount: task.toolCallsCount,
      toolsets: task.toolsets,
      writtenFiles: Object.freeze([...task.writtenFiles].sort().slice(0, 100)),
    })
  }

  /** Name collisions resolve to the most recently archived generation. */
  private resolveArchivedTask(taskIdOrName: string): ArchivedSubagentTask | undefined {
    const direct = this.archivedTerminalTasks.get(taskIdOrName)
    if (direct !== undefined) return direct
    let match: ArchivedSubagentTask | undefined
    for (const archived of this.archivedTerminalTasks.values()) {
      if (archived.name === taskIdOrName) match = archived
    }
    return match
  }

  private rebuildArchivedTask(taskIdOrName: string): SubAgentTask | undefined {
    const archived = this.resolveArchivedTask(taskIdOrName)
    if (archived === undefined) return undefined
    this.archivedTerminalTasks.delete(archived.id)
    const task = new SubAgentTask({
      modelCallBindings: serializeModelCallScopes(archived.modelCallScopes),
      ...(typeof archived.config.providerProfile === 'string' ? { providerProfile: archived.config.providerProfile } : {}),
      ...(typeof archived.config.reasoningEffort === 'string' ? { reasoningEffort: archived.config.reasoningEffort } : {}),
      ...(typeof archived.config._nativeSubagentProviderRoute === 'string' ? { providerRoute: archived.config._nativeSubagentProviderRoute } : {}),
      ...(stringValue(archived.config._nativeSubagentWorkspace) ? { workspace: stringValue(archived.config._nativeSubagentWorkspace) } : {}),
      id: archived.id,
      prompt: archived.originalPrompt,
      depth: archived.depth,
      title: archived.title,
      model: archived.model,
      rules: archived.rules,
      toolsets: archived.toolsets,
      ...(archived.name ? { name: archived.name } : {}),
      ...(archived.agentDefinition === undefined ? {} : { agentDefName: archived.agentDefinition.name }),
      ...(archived.sourceId ? { sourceId: archived.sourceId } : {}),
      ...(archived.creatorId ? { creatorId: archived.creatorId } : {}),
      ...(archived.parentId ? { parentId: archived.parentId } : {}),
    })
    task.apiCalls = archived.apiCalls
    task.attempt = archived.attempt
    task.error = archived.error
    task.inputTokens = archived.inputTokens
    task.outputTokens = archived.outputTokens
    task.reasoningTokens = archived.reasoningTokens
    task.result = archived.result
    task.status = archived.status
    task.toolCallsCount = archived.toolCallsCount
    for (const path of archived.readFiles) task.readFiles.add(path)
    for (const path of archived.writtenFiles) task.writtenFiles.add(path)
    this.tasks.set(task.id, task)
    if (task.name) this.tasksByName.set(task.name, task.id)
    this.runtimes.set(task.id, {
      agentDefinition: archived.agentDefinition,
      modelCallScopes: archived.modelCallScopes,
      config: archived.config,
      isolation: archived.isolation,
      originalPrompt: archived.originalPrompt,
      originalSystemPrompt: archived.originalSystemPrompt,
      systemPrompt: effectiveSystemPrompt(archived.originalSystemPrompt, archived.agentDefinition),
      toolInputs: new Map(),
      // The original worktree was cleaned up when the task went terminal;
      // retry recreates isolation before dispatch rather than downgrading.
      worktree: undefined,
      attempt: archived.attempt,
      cleanup: undefined,
      currentAttemptId: undefined,
      emittedSpawn: false,
      monitor: undefined,
      run: undefined,
    })
    return task
  }

  private reportText(task: SubAgentTask, text: string): void {
    if (!text) return
    task.recordText(text, this.now().valueOf())
    const chunks = this.textBurst.get(task.id) ?? []
    chunks.push(text)
    this.textBurst.set(task.id, chunks)
    if (chunks.join('').length >= 512) this.flushTextBurst(task)
  }

  private reportThinking(task: SubAgentTask, text: string): void {
    if (!text) return
    task.lastActivityAt = this.now().valueOf()
    const current = this.thinkingBurst.get(task.id)
    if (current !== undefined) {
      appendThinkingTail(current, text)
      return
    }
    const timer = setTimeout(() => this.flushThinkingBurst(task), this.thinkingFlushIntervalMs)
    timer.unref?.()
    const burst: ThinkingBurst = { tail: '', truncated: false, timer }
    appendThinkingTail(burst, text)
    this.thinkingBurst.set(task.id, burst)
  }

  private reportToolStart(task: SubAgentTask, runtime: TaskRuntime, event: SubagentToolStart): void {
    this.flushThinkingBurst(task)
    task.currentTool = event.name
    task.toolCallsCount += 1
    task.lastActivityAt = this.now().valueOf()
    runtime.toolInputs.set(event.toolCallId, event.inputs)
    this.flushTextBurst(task)
    this.recordToolFileAccess(task, event.name, event.inputs, { phase: 'start' })
    const inputFull = fullToolInput(event.inputs)
    this.postEvent(task, 'tool_start', {
      tool: event.name,
      toolCallId: event.toolCallId,
      inputPreview: previewToolInput(event.inputs),
      ...(inputFull === undefined ? {} : { inputFull }),
    })
  }

  private reportToolEnd(task: SubAgentTask, runtime: TaskRuntime, event: SubagentToolEnd): void {
    this.flushThinkingBurst(task)
    task.currentTool = ''
    task.lastActivityAt = this.now().valueOf()
    const inputs = runtime.toolInputs.get(event.toolCallId) ?? {}
    runtime.toolInputs.delete(event.toolCallId)
    this.recordToolFileAccess(task, event.name, inputs, {
      phase: 'end',
      permitted: event.permitted,
      result: event.result,
    })
    this.postEvent(task, 'tool_end', {
      tool: event.name,
      toolCallId: event.toolCallId,
      permitted: event.permitted,
      ...(event.durationMs === undefined ? {} : { durationMs: event.durationMs }),
      resultPreview: event.result.slice(0, 200),
      resultFull: clipLive(event.result, LIVE_RESULT_CHARS),
    })
  }

  private reportUsage(task: SubAgentTask, usage: SubagentUsage): void {
    if (usage.apiCalls !== undefined) {
      task.apiCalls = usage.apiCalls
    }
    // A mid-turn update reports tokens only; leaving the existing tool count
    // alone keeps it from flickering back to zero between rounds.
    if (usage.toolCalls !== undefined) {
      task.toolCallsCount = usage.toolCalls
    }
    if (usage.model.trim()) {
      task.model = usage.model.trim()
    }
    task.inputTokens = usage.inputTokens
    task.outputTokens = usage.outputTokens
    task.cacheReadTokens = usage.cacheReadTokens
    task.cacheCreationTokens = usage.cacheCreationTokens
    task.reasoningTokens = usage.reasoningTokens
  }

  private flushTextBurst(task: SubAgentTask): void {
    const chunks = this.textBurst.get(task.id)
    if (!chunks?.length) return
    this.textBurst.delete(task.id)
    const text = chunks.join('')
    this.postEvent(task, 'text_burst', {
      chars: text.length,
      preview: text.length > 400 ? `…${text.slice(-400)}` : text,
      textFull: clipLive(text, LIVE_TEXT_CHARS),
    })
  }

  private flushThinkingBurst(task: SubAgentTask): void {
    const burst = this.thinkingBurst.get(task.id)
    if (burst === undefined) return
    clearTimeout(burst.timer)
    this.thinkingBurst.delete(task.id)
    this.postEvent(task, 'thinking', {
      preview: burst.truncated ? `…${burst.tail}` : burst.tail,
    })
  }

  private flushAllThinkingBursts(): void {
    for (const taskId of [...this.thinkingBurst.keys()]) {
      const task = this.tasks.get(taskId)
      if (task !== undefined) this.flushThinkingBurst(task)
    }
  }

  private clearThinkingBurstTimers(): void {
    for (const burst of this.thinkingBurst.values()) clearTimeout(burst.timer)
    this.thinkingBurst.clear()
  }

  private async recreateRetryWorktree(task: SubAgentTask, runtime: TaskRuntime, signal: AbortSignal): Promise<void> {
    if (this.worktree === undefined) throw new Error("isolation='worktree' requires a configured worktree port")
    if (runtime.cleanup !== undefined) await runtime.cleanup
    signal.throwIfAborted()
    const worktree = await this.worktree.create({ taskId: task.id, taskName: task.name, config: runtime.config, signal })
    runtime.worktree = worktree
    runtime.cleanup = undefined
    task.worktreePath = worktree.path
    task.worktreeBranch = worktree.branch
  }

  private finishSetup(taskId: string, setup: PromiseWithResolvers<void>): void {
    if (this.setups.get(taskId) === setup.promise) { this.setups.delete(taskId); this.setupControllers.delete(taskId) }
    setup.resolve()
    this.notifyWaiters()
  }

  private async cleanupWorktree(task: SubAgentTask): Promise<void> {
    const runtime = this.runtimes.get(task.id)
    const worktree = runtime?.worktree
    const worktreePort = this.worktree
    if (runtime === undefined || worktree === undefined || worktreePort === undefined) return
    if (runtime.cleanup !== undefined) return runtime.cleanup
    runtime.cleanup = (async () => {
      try {
        if (await worktreePort.isClean(worktree)) {
          await worktreePort.remove(worktree)
          this.postEvent(task, 'worktree_removed', { path: worktree.path, branch: worktree.branch })
        }
      } catch (error) {
        this.postEvent(task, 'worktree_cleanup_error', { error: errorMessage(error) })
      }
    })()
    return runtime.cleanup
  }

  private toolFilePaths(toolName: string, inputs: Readonly<Record<string, unknown>>): string[] {
    if (!READ_FILE_TOOLS.has(toolName) && !WRITE_FILE_TOOLS.has(toolName)) return []
    const paths = new Set<string>()
    // ApplyPatchTool names its targets inside the patch; XlsxConvert reads `path`
    // and writes only `output_path`.
    const sources: unknown[] = toolName === 'ApplyPatchTool'
      ? (typeof inputs.patch === 'string' && inputs.patch ? [...inspectPatchTargets(inputs.patch).writePaths] : [])
      : toolName === 'XlsxConvert' || toolName === 'generate_image'
        ? [inputs.output_path]
        : toolName === 'copy_file'
          ? [inputs.destination]
          : toolName === 'move_file'
            ? [inputs.source, inputs.destination]
            : FILE_PATH_KEYS.map(key => inputs[key])
    for (const value of sources) {
      const candidates = typeof value === 'string' ? [value] : Array.isArray(value)
        ? value.filter((item): item is string => typeof item === 'string')
        : []
      for (const rawPath of candidates) {
        if (!rawPath || rawPath.includes('\0')) continue
        const resolved = this.pathResolver(rawPath)
        if (resolved) paths.add(resolved)
      }
    }
    return [...paths]
  }

  private resolveTask(taskIdOrName: string): SubAgentTask | undefined {
    return this.tasks.get(taskIdOrName) ?? this.tasks.get(this.tasksByName.get(taskIdOrName) ?? '')
  }

  private nextTaskId(): string {
    const id = this.idFactory()
    if (!id || this.tasks.has(id)) throw new Error(`Subagent id '${id}' is unavailable`)
    return id
  }

  /** Adopt a caller-supplied stable identity (retry paths only); duplicates are rejected. */
  private claimTaskId(raw: string): string {
    const id = raw.trim()
    if (!id || this.tasks.has(id)) throw new Error(`Subagent id '${id}' is unavailable`)
    return id
  }

  private nextNotification(): { readonly dispose: () => void; readonly promise: Promise<void> } {
    let resolvePromise: (() => void) | undefined
    const promise = new Promise<void>(resolve => {
      resolvePromise = resolve
    })
    const resolve = (): void => resolvePromise?.()
    this.waiters.add(resolve)
    return Object.freeze({
      promise,
      dispose: () => this.waiters.delete(resolve),
    })
  }

  private notifyWaiters(): void {
    for (const resolve of this.waiters) resolve()
    this.waiters.clear()
  }
}

/** Filter schemas and execution through agent-specific restrictions and recursive-delegation policy. */
export function filterSubagentTools<T extends Record<string, unknown>>(
  options: FilterSubagentToolsOptions<T>,
): FilteredSubagentTools<T> {
  const config = options.config ?? {}
  const whitelist = stringList(config._toolsWhitelist)
  const allowedTools = stringList(config._toolsAllowed)
  const excluded = stringList(config._toolsExcluded)
  const delegationBlocked = options.isSubagent && config._allowSubagentDelegation !== true
  const denied = (toolName: string): string => `Error: tool '${toolName}' is not allowed for this agent.`
  const admits = (toolName: string): boolean => {
    if (!toolName || toolName === '\0') return false
    if (delegationBlocked && SUBAGENT_BLOCKED_TOOLS.has(toolName)) return false
    if (whitelist.length && !toolListAdmits(whitelist, toolName)) return false
    if (allowedTools.length && !toolListAdmits(allowedTools, toolName)) return false
    if (excluded.length && toolListAdmits(excluded, toolName)) return false
    return true
  }
  if (options.toolSchemas === undefined) {
    // Without schemas the full allow-set is unknown, so fail closed: enforce every
    // configured restriction and the recursive-delegation guard on the executor.
    const execute = options.toolExecutor === undefined
      ? undefined
      : (toolName: string, inputs: Readonly<Record<string, unknown>>) => {
        if (!admits(toolName)) return denied(toolName)
        return options.toolExecutor!(toolName, inputs)
      }
    return Object.freeze({ toolSchemas: Object.freeze([]), execute })
  }
  const schemas = options.toolSchemas
  const schemaNames = new Set(schemas.flatMap(schema => typeof schema.name === 'string' && schema.name ? [schema.name] : []))
  const toolSchemas = Object.freeze(schemas.filter(schema => typeof schema.name === 'string' && admits(schema.name)))
  const execute = options.toolExecutor === undefined
    ? undefined
    : (toolName: string, inputs: Readonly<Record<string, unknown>>) => {
      if (!schemaNames.has(toolName) || !admits(toolName)) return denied(toolName)
      return options.toolExecutor!(toolName, inputs)
    }
  return Object.freeze({ toolSchemas, execute })
}

/**
 * Resolve the spawn depth ceiling. An unset (Infinity) definition maxDepth is
 * absent and falls back to the manager default; a finite definition value may
 * tighten but never widen the manager ceiling.
 */
function effectiveMaxDepth(
  definition: AgentDefinition | undefined,
  managerDefault: number,
): { readonly limit: number; readonly source: string } {
  const value: unknown = definition?.maxDepth
  if (typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= managerDefault) {
    return { limit: value, source: `agent definition '${definition?.name ?? 'unknown'}'` }
  }
  return { limit: managerDefault, source: 'manager default' }
}

/**
 * Layer definition tool policy over the caller's config. Definition
 * restrictions intersect with caller-supplied allow-lists so a tool-restricted
 * parent can never grant a definition-based child more tools than it holds
 * itself; exclusions union.
 */
function effectiveConfig(
  config: Readonly<Record<string, unknown>>,
  definition: AgentDefinition | undefined,
): Readonly<Record<string, unknown>> {
  const effective: Record<string, unknown> = { ...config }
  if (definition === undefined) return Object.freeze(effective)
  if (definition.model && !effective.model) effective.model = definition.model
  const allowed = intersectToolLists(stringList(config._toolsAllowed), definition.allowedTools)
  if (allowed !== undefined) effective._toolsAllowed = allowed
  const whitelist = intersectToolLists(
    stringList(config._toolsWhitelist),
    definition.tools.length ? definition.tools : null,
  )
  if (whitelist !== undefined) effective._toolsWhitelist = whitelist
  const excluded = [...new Set([...stringList(config._toolsExcluded), ...definition.excludeTools])]
  if (excluded.length) effective._toolsExcluded = excluded
  return Object.freeze(effective)
}

/**
 * Intersect caller and definition allow-lists; an absent list contributes no
 * restriction. Disjoint non-empty lists fail closed through a sentinel that
 * matches no registered tool (an empty list would read as "unrestricted").
 */
function intersectToolLists(caller: readonly string[], definition: readonly string[] | null): string[] | undefined {
  if (definition === null) return caller.length ? [...caller] : undefined
  if (!caller.length) return definition.length ? [...definition] : ['\0']
  const intersection = new Set<string>()
  for (const left of caller) {
    for (const right of definition) {
      const narrower = intersectToolPattern(left, right)
      if (narrower !== undefined) intersection.add(narrower)
    }
  }
  return intersection.size ? [...intersection] : ['\0']
}

function intersectToolPattern(left: string, right: string): string | undefined {
  const leftWildcard = left.length > 1 && left.endsWith('*')
  const rightWildcard = right.length > 1 && right.endsWith('*')
  if (!leftWildcard && !rightWildcard) return left === right ? left : undefined
  if (!leftWildcard) return toolPatternMatches(right, left) ? left : undefined
  if (!rightWildcard) return toolPatternMatches(left, right) ? right : undefined
  const leftPrefix = left.slice(0, -1)
  const rightPrefix = right.slice(0, -1)
  if (leftPrefix.startsWith(rightPrefix)) return left
  if (rightPrefix.startsWith(leftPrefix)) return right
  return undefined
}

function titleFromPrompt(prompt: string, name?: string): string {
  const firstLine = prompt.replace(/\r\n?/gu, '\n').split('\n').find(line => line.trim())
  const readable = (firstLine ?? name ?? 'Subagent')
    .trim()
    .replace(/^(?:#{1,6}|[-+*>]|\d+[.)])\s+/u, '')
  const clipped = [...(readable || name || 'Subagent')].slice(0, MAX_AGENT_TITLE_LENGTH).join('').trimEnd()
  return normalizeAgentTitle(clipped || 'Subagent')
}

function freezeLabels(values: readonly string[] | undefined): readonly string[] {
  if (!values?.length) return Object.freeze([])
  const labels = values
    .filter(value => typeof value === 'string')
    .map(value => value.replace(/[\t\r\n]+/gu, ' ').replace(/\s+/gu, ' ').trim())
    .filter(Boolean)
  return Object.freeze([...new Set(labels)])
}

function configuredToolsets(config: Readonly<Record<string, unknown>>): readonly string[] {
  const whitelist = stringList(config._toolsWhitelist)
  const explicitlyAllowed = stringList(config._toolsAllowed)
  const excluded = stringList(config._toolsExcluded)
  const constrained = whitelist.length
    ? (explicitlyAllowed.length ? (intersectToolLists(whitelist, explicitlyAllowed) ?? []) : whitelist)
    : explicitlyAllowed
  return freezeLabels(constrained.filter(name => name !== '\0' && !toolListAdmits(excluded, name)))
}

function runtimePolicyRules(config: Readonly<Record<string, unknown>>, isolation: string): readonly string[] {
  const permission = stringValue(config.permissionMode)
  return freezeLabels([
    ...(permission ? [`permission:${permission}`] : []),
    config._allowSubagentDelegation === true ? 'delegation:allowed' : 'delegation:blocked',
    ...(isolation ? [`isolation:${isolation}`] : []),
  ])
}

function effectiveSystemPrompt(base: string, definition: AgentDefinition | undefined): string {
  if (definition?.systemPrompt) return `${SUBAGENT_CALLER_PROMPT}\n\n${definition.systemPrompt.trim()}\n\n${base}`
  return base
}

function outputText(output: SubagentTaskRunResult | string): string {
  const content = typeof output === 'string' ? output : output.content
  if (typeof content !== 'string') throw new TypeError('subagent runner must return a string or { content: string }')
  if (!content.trim()) throw new Error('Subagent completed without a final response')
  return content
}

function appendThinkingTail(burst: ThinkingBurst, text: string): void {
  const combined = `${burst.tail}${text}`
  if (burst.truncated || combined.length > MAX_THINKING_PREVIEW_CHARS) {
    burst.tail = combined.slice(-(MAX_THINKING_PREVIEW_CHARS - 1))
    burst.truncated = true
    return
  }
  burst.tail = combined
}

/**
 * Event data fields carried only by the live event sink (daemon journal, Hub), never kept in
 * the mailbox: the exact tool input (JSON, clipped), tool result and text burst.
 */
const LIVE_ONLY_EVENT_FIELDS = ['inputFull', 'resultFull', 'textFull'] as const
const LIVE_ARGUMENT_CHARS = 8000
const LIVE_RESULT_CHARS = 16_000
const LIVE_TEXT_CHARS = 8000

function withoutLiveOnlyFields(data: Readonly<Record<string, unknown>>): Record<string, unknown> {
  const kept: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(data)) {
    if (!(LIVE_ONLY_EVENT_FIELDS as readonly string[]).includes(key)) kept[key] = value
  }
  return kept
}

function clipLive(value: string, max: number): string {
  return value.length <= max ? value : `${value.slice(0, max - 1)}…`
}

/** The tool input as the JSON the model sent, clipped; undefined when it cannot be serialized. */
function fullToolInput(inputs: Readonly<Record<string, unknown>>): string | undefined {
  try {
    const json = JSON.stringify(inputs)
    return typeof json === 'string' ? clipLive(json, LIVE_ARGUMENT_CHARS) : undefined
  } catch {
    // Circular or BigInt input: the preview still describes the call.
    return undefined
  }
}

function previewToolInput(inputs: Readonly<Record<string, unknown>>): string {
  const pieces: string[] = []
  for (const [key, value] of Object.entries(inputs)) {
    // An argv reads as a command line; String() would join it with commas.
    const text = Array.isArray(value) ? value.map(String).join(' ') : String(value)
    pieces.push(`${key}=${text.length > 60 ? `${text.slice(0, 57)}…` : text}`)
    if (pieces.join(', ').length > 200) break
  }
  return pieces.join(', ').slice(0, 200)
}

function stringList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : []
}

function stringValue(value: unknown): string {
  return typeof value === 'string' ? value.trim() : ''
}

function positiveInteger(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value <= 0) throw new TypeError(`${name} must be a positive safe integer`)
  return value
}

/** Positive safe integer or Infinity, the documented "unbounded" sentinel for agent limits. */
function positiveIntegerOrInfinity(value: number, name: string): number {
  if (value === Number.POSITIVE_INFINITY) return value
  return positiveInteger(value, name)
}

function nonNegativeInteger(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value < 0) throw new TypeError(`${name} must be a non-negative safe integer`)
  return value
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function abortError(signal: AbortSignal): Error {
  return signal.reason instanceof Error ? signal.reason : new Error('Subagent was cancelled')
}

function timeout(milliseconds: number): { readonly dispose: () => void; readonly promise: Promise<void> } {
  let timer: ReturnType<typeof setTimeout> | undefined
  const promise = new Promise<void>(resolve => {
    timer = setTimeout(resolve, milliseconds)
  })
  return Object.freeze({
    promise,
    dispose: () => {
      if (timer !== undefined) clearTimeout(timer)
    },
  })
}

class ConcurrencyGate {
  private active = 0
  private readonly waiters: Array<{
    readonly reject: (reason: unknown) => void
    readonly resolve: (release: () => void) => void
    readonly signal: AbortSignal
    readonly onAbort: () => void
  }> = []

  constructor(private capacity: number) {}

  increaseTo(capacity: number): void {
    this.capacity = Math.max(this.capacity, capacity)
    this.dispatch()
  }

  acquire(signal: AbortSignal): Promise<() => void> {
    if (signal.aborted) return Promise.reject(abortError(signal))
    if (this.active < this.capacity) {
      this.active += 1
      return Promise.resolve(this.release())
    }
    return new Promise((resolve, reject) => {
      const onAbort = (): void => {
        const index = this.waiters.findIndex(waiter => waiter.signal === signal)
        if (index >= 0) this.waiters.splice(index, 1)
        reject(abortError(signal))
      }
      signal.addEventListener('abort', onAbort, { once: true })
      this.waiters.push({ resolve, reject, signal, onAbort })
    })
  }

  private release(): () => void {
    let released = false
    return (): void => {
      if (released) return
      released = true
      this.active = Math.max(0, this.active - 1)
      this.dispatch()
    }
  }

  private dispatch(): void {
    while (this.active < this.capacity && this.waiters.length) {
      const waiter = this.waiters.shift()
      if (waiter === undefined) return
      waiter.signal.removeEventListener('abort', waiter.onAbort)
      if (waiter.signal.aborted) {
        waiter.reject(abortError(waiter.signal))
        continue
      }
      this.active += 1
      waiter.resolve(this.release())
    }
  }
}
